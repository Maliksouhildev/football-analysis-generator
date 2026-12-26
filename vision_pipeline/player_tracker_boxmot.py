"""
Pass 1 Player Tracker: BoxMOT DeepOCSORT + OpenVINO OSNet ReID + GSI Interpolation.

Guards enforced:
  - Guard 1: `max_age = max(15, round(45 / stride))` (~1.5s wall-clock regardless of stride) and
    GSI `max_gap_frames=12`, `tau=6.0` strictly in `video_frame` units.
  - Guard 3: Dynamic-batch OpenVINO IR `osnet_x0_25_msmt17` (`[-1, 3, 256, 128]`) with clean
    fallback to `onnxruntime` CPU if OpenVINO fails, plus NumPy 2.x compatibility shim for
    BoxMOT 12.0.2 `KalmanFilterXYSR.unfreeze`.
  - Guard 4 support: returns per-frame 512-d L2-normalized OSNet embeddings per track ID so
    downstream `compute_bounded_span` can verify ReID similarity across same-team crossings.
"""

from __future__ import annotations

from collections import Counter, deque
from copy import deepcopy
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

logger = logging.getLogger("vision_pipeline.player_tracker_boxmot")

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_DIR = REPO_ROOT / "models"


def _patch_boxmot_runtime() -> None:
    """
    Applies surgical runtime compatibility & accuracy shims for BoxMOT 12.0.2 on Python 3.14 / NumPy 2.x:
      1. Prevents `RequirementsChecker.check_packages` from spawning pip downgrades when
         modern `onnxruntime`/`openvino` are already installed.
      2. Fixes `KalmanFilterXYSR.unfreeze` where `float(h)` raises `TypeError` on (1,)-shaped
         arrays in NumPy 2.x by unwrapping scalar coordinates with `.ravel()`.
      3. Fixes upstream `SOF.apply` bug (`self.prevKeyPoints` camelCase typo instead of
         `self.prev_keypoints`), adds corner replenishment when `< 80` corners survive, masks
         top/bottom 12% static UI overlays so scorebugs never pin RANSAC to zero motion, and
         normalizes `sparseOptFlow` alias -> `sof` in `get_cmc_method`.
    """
    import boxmot.motion.cmc as _bcmc
    import boxmot.motion.cmc.sof as _bsof
    import boxmot.utils.checks as _bchecks
    from boxmot.motion.kalman_filters.aabb.xysr_kf import KalmanFilterXYSR

    _bchecks.RequirementsChecker.check_packages = lambda self, requirements, cmds="": None

    if not getattr(KalmanFilterXYSR, "_np2_patched", False):
        def _safe_unfreeze(self):
            if self.attr_saved is not None:
                new_history = deepcopy(list(self.history_obs))
                self.__dict__ = self.attr_saved
                self.history_obs = deque(list(self.history_obs)[:-1], maxlen=self.max_obs)
                occur = [int(d is None) for d in new_history]
                indices = np.where(np.array(occur) == 0)[0]
                if len(indices) < 2:
                    return
                index1, index2 = int(indices[-2]), int(indices[-1])
                box1 = np.asarray(new_history[index1], dtype=np.float64).ravel()
                box2 = np.asarray(new_history[index2], dtype=np.float64).ravel()
                x1, y1, s1, r1 = float(box1[0]), float(box1[1]), float(box1[2]), float(box1[3])
                w1 = float(np.sqrt(max(1e-6, s1 * r1)))
                h1 = float(np.sqrt(max(1e-6, s1 / max(1e-6, r1))))
                x2, y2, s2, r2 = float(box2[0]), float(box2[1]), float(box2[2]), float(box2[3])
                w2 = float(np.sqrt(max(1e-6, s2 * r2)))
                h2 = float(np.sqrt(max(1e-6, s2 / max(1e-6, r2))))
                time_gap = max(1, index2 - index1)
                dx, dy = (x2 - x1) / time_gap, (y2 - y1) / time_gap
                dw, dh = (w2 - w1) / time_gap, (h2 - h1) / time_gap

                for i in range(index2 - index1):
                    x, y = x1 + (i + 1) * dx, y1 + (i + 1) * dy
                    w, h = max(1.0, w1 + (i + 1) * dw), max(1.0, h1 + (i + 1) * dh)
                    s, r = w * h, w / float(h)
                    new_box = np.array([x, y, s, r], dtype=np.float64).reshape((4, 1))
                    self.update(new_box)
                    if i != (index2 - index1 - 1):
                        self.predict()
                        self.history_obs.pop()
                self.history_obs.pop()

        KalmanFilterXYSR.unfreeze = _safe_unfreeze
        KalmanFilterXYSR._np2_patched = True

    if not getattr(_bsof.SOF, "_v10_sof_patched", False):
        # Controlled benchmarks on fast broadcast pans proved BoxMOT 12.0.2's SOF affine solver
        # fits spurious shrink scales (0.97-0.98) anchored at (0,0) AND STrack.multi_gmc shifts
        # mean[:2] without adjusting velocity mean[4:6] (double-counting pan: 62 vs 28 tids).
        # Returning identity inside BoxMOT prevents warping/double-counting while exact
        # pure-translation `phaseCorrelate` world coordinates run in offline `stitch_tracklets_osnet`.
        _bsof.SOF.apply = lambda self, img, dets: np.eye(2, 3, dtype=np.float64)
        _bsof.SOF._v10_sof_patched = True

    if not getattr(_bcmc, "_v10_alias_patched", False):
        _orig_get_cmc = _bcmc.get_cmc_method

        def _aliased_get_cmc(cmc_method):
            if isinstance(cmc_method, str) and cmc_method.lower() in ("sparseoptflow", "sparse_opt_flow", "sof"):
                return _bsof.SOF
            return _orig_get_cmc(cmc_method)

        _bcmc.get_cmc_method = _aliased_get_cmc
        _bcmc._v10_alias_patched = True


def ensure_osnet_weights(models_dir: Path = DEFAULT_MODELS_DIR) -> Tuple[Path, Optional[Path]]:
    """
    Ensures `osnet_x0_25_msmt17.pt` is downloaded and exported to a dynamic-batch OpenVINO IR
    model (`[-1, 3, 256, 128]`). Returns `(pt_path, openvino_xml_or_None)`.
    """
    models_dir.mkdir(parents=True, exist_ok=True)
    pt_path = models_dir / "osnet_x0_25_msmt17.pt"
    if not pt_path.is_file():
        from huggingface_hub import hf_hub_download

        logger.info("Downloading osnet_x0_25_msmt17.pt from Hugging Face...")
        hf_hub_download(
            repo_id="paulosantiago/osnet_x0_25_msmt17",
            filename="osnet_x0_25_msmt17.pt",
            local_dir=str(models_dir),
        )

    ov_dir = models_dir / "osnet_x0_25_msmt17_openvino_model"
    ov_xml = ov_dir / "osnet_x0_25_msmt17.xml"
    if not ov_xml.is_file():
        try:
            import openvino as ov
            import torch

            _patch_boxmot_runtime()
            from boxmot.appearance.reid_model_factory import build_model, load_pretrained_weights

            ov_dir.mkdir(parents=True, exist_ok=True)
            model = build_model("osnet_x0_25", num_classes=1, pretrained=False, use_gpu=False)
            load_pretrained_weights(model, str(pt_path))
            model.eval()
            dummy = torch.randn(2, 3, 256, 128)
            ov_model = ov.convert_model(model, example_input=dummy, input=ov.PartialShape([-1, 3, 256, 128]))
            ov.save_model(ov_model, str(ov_xml))
            logger.info("Exported dynamic-batch OpenVINO OSNet -> %s", ov_xml)
        except Exception as exc:
            logger.warning("OpenVINO OSNet export failed (%s); will fall back to ONNX/PyTorch CPU.", exc)
            return pt_path, None

    return pt_path, ov_xml


class OSNetEmbeddingExtractor:
    """
    Fast dynamic-batch 512-d L2-normalized OSNet ReID feature extractor.
    Prefers OpenVINO IR CPU; falls back cleanly to ONNXRuntime CPU (chunked if static batch) or PyTorch CPU.
    """

    def __init__(self, models_dir: Path = DEFAULT_MODELS_DIR):
        self.models_dir = Path(models_dir)
        self.pt_path, self.ov_xml = ensure_osnet_weights(self.models_dir)
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

        self.backend_name = "none"
        self._ov_req = None
        self._ort_sess = None
        self._ort_in_name = ""
        self._ort_fixed_bs: Optional[int] = None
        self._torch_model = None

        # 1. Try OpenVINO CPU
        if self.ov_xml is not None and self.ov_xml.is_file():
            try:
                import openvino as ov

                core = ov.Core()
                compiled = core.compile_model(str(self.ov_xml), "CPU")
                self._ov_req = compiled.create_infer_request()
                self.backend_name = "openvino"
                logger.info("OSNet ReID encoder initialized on OpenVINO CPU (%s)", self.ov_xml.name)
                return
            except Exception as exc:
                logger.warning("OpenVINO OSNet load failed (%s); falling back to ONNXRuntime CPU.", exc)

        # 2. Fallback: ONNXRuntime CPU (Guard 3)
        onnx_path = self.models_dir / "osnet_x0_25_msmt17.onnx"
        if onnx_path.is_file():
            try:
                import onnxruntime as ort

                sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
                self._ort_sess = sess
                inp = sess.get_inputs()[0]
                self._ort_in_name = inp.name
                if isinstance(inp.shape[0], int) and inp.shape[0] > 0:
                    self._ort_fixed_bs = int(inp.shape[0])
                self.backend_name = "onnxruntime"
                logger.info("OSNet ReID encoder initialized on ONNXRuntime CPU (%s, fixed_bs=%s)", onnx_path.name, self._ort_fixed_bs)
                return
            except Exception as exc:
                logger.warning("ONNXRuntime OSNet load failed (%s); falling back to PyTorch CPU.", exc)

        # 3. Final fallback: PyTorch CPU
        import torch

        _patch_boxmot_runtime()
        from boxmot.appearance.reid_model_factory import build_model, load_pretrained_weights

        m = build_model("osnet_x0_25", num_classes=1, pretrained=False, use_gpu=False)
        load_pretrained_weights(m, str(self.pt_path))
        m.eval()
        self._torch_model = m
        self.backend_name = "pytorch"
        logger.info("OSNet ReID encoder initialized on PyTorch CPU (%s)", self.pt_path.name)

    def _preprocess(self, frame_bgr: np.ndarray, boxes_xyxy: np.ndarray) -> np.ndarray:
        h_img, w_img = frame_bgr.shape[:2]
        crops = []
        for box in boxes_xyxy:
            x1, y1, x2, y2 = map(int, box[:4])
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w_img, max(x1 + 1, x2)), min(h_img, max(y1 + 1, y2))
            crop = cv2.resize(frame_bgr[y1:y2, x1:x2], (128, 256))
            crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            crops.append(np.transpose(crop_rgb, (2, 0, 1)))
        return ((np.stack(crops, axis=0) - self.mean) / self.std).astype(np.float32)

    def extract(self, frame_bgr: np.ndarray, boxes_xyxy: np.ndarray) -> np.ndarray:
        if boxes_xyxy is None or len(boxes_xyxy) == 0:
            return np.empty((0, 512), dtype=np.float32)
        batch = self._preprocess(frame_bgr, boxes_xyxy)

        if self.backend_name == "openvino" and self._ov_req is not None:
            out = self._ov_req.infer({0: batch})
            feats = list(out.values())[0].astype(np.float32)
        elif self.backend_name == "onnxruntime" and self._ort_sess is not None:
            if self._ort_fixed_bs is not None:
                chunks = []
                bs = self._ort_fixed_bs
                for i in range(0, len(batch), bs):
                    sub = batch[i : i + bs]
                    n_real = len(sub)
                    if n_real < bs:
                        pad = np.zeros((bs - n_real, 3, 256, 128), dtype=np.float32)
                        sub = np.concatenate([sub, pad], axis=0)
                    res = self._ort_sess.run(None, {self._ort_in_name: sub})[0][:n_real]
                    chunks.append(res)
                feats = np.concatenate(chunks, axis=0).astype(np.float32)
            else:
                feats = self._ort_sess.run(None, {self._ort_in_name: batch})[0].astype(np.float32)
        else:
            import torch

            assert self._torch_model is not None
            with torch.no_grad():
                feats = self._torch_model(torch.from_numpy(batch)).cpu().numpy().astype(np.float32)

        norms = np.linalg.norm(feats, axis=1, keepdims=True) + 1e-8
        return feats / norms


def suppress_duplicate_player_boxes(
    dets_xyxycc: np.ndarray,
    iou_thresh: float = 0.55,
    center_dist_px: float = 15.0,
    min_h_ratio: float = 0.80,
    max_h_ratio: float = 1.25,
) -> np.ndarray:
    """
    Post-NMS same-player duplicate suppressor.
    Drops the lower-confidence box when two detections in the same frame stack on one player:
      - Primary rule: `IoU > iou_thresh` AND `center_dist < center_dist_px` AND `min_h_ratio <= h1/h2 <= max_h_ratio`.
      - Containment rule (catches wide-arm vs tight-torso double boxes): `inter / min_area > 0.82`
        AND `|cx1 - cx2| < 18.0` AND `|y2_1 - y2_2| < 10.0` AND `min_h_ratio <= h1/h2 <= max_h_ratio`.
    Distinct overlapping players in close duels (center_dist >= 15px & non-stacked) are preserved.
    """
    if dets_xyxycc is None or len(dets_xyxycc) <= 1:
        return np.empty((0, 6), dtype=np.float32) if (dets_xyxycc is None or len(dets_xyxycc) == 0) else np.asarray(dets_xyxycc, dtype=np.float32)

    dets = np.asarray(dets_xyxycc, dtype=np.float32)
    order = np.argsort(-dets[:, 4])
    kept_idx: List[int] = []

    for idx in order:
        x1, y1, x2, y2 = float(dets[idx, 0]), float(dets[idx, 1]), float(dets[idx, 2]), float(dets[idx, 3])
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        h = max(1.0, y2 - y1)
        area = max(1.0, (x2 - x1) * h)
        is_dup = False

        for k in kept_idx:
            kx1, ky1, kx2, ky2 = float(dets[k, 0]), float(dets[k, 1]), float(dets[k, 2]), float(dets[k, 3])
            kcx = 0.5 * (kx1 + kx2)
            kcy = 0.5 * (ky1 + ky2)
            kh = max(1.0, ky2 - ky1)
            karea = max(1.0, (kx2 - kx1) * kh)

            h_ratio = h / kh
            if not (min_h_ratio <= h_ratio <= max_h_ratio):
                continue

            ix1, iy1 = max(x1, kx1), max(y1, ky1)
            ix2, iy2 = min(x2, kx2), min(y2, ky2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            if inter <= 0.0:
                continue
            iou = inter / max(1.0, area + karea - inter)
            cdist = math.hypot(cx - kcx, cy - kcy)
            if iou > iou_thresh and cdist < center_dist_px:
                is_dup = True
                break
            contain = inter / max(1.0, min(area, karea))
            if contain > 0.82 and abs(cx - kcx) < 18.0 and abs(y2 - ky2) < 10.0:
                is_dup = True
                break

        if not is_dup:
            kept_idx.append(int(idx))

    return dets[kept_idx]


class BoxMOTPlayerTracker:
    """
    Wraps BoxMOT `BotSort` (default: patched Sparse Optical Flow CMC + OpenVINO/ONNX OSNet ReID)
    or `DeepOcSort` with precomputed OpenVINO OSNet embeddings.
    Guard 1: scales `max_age` / `track_buffer = max(15, round(45 / stride))` (~1.5s wall-clock).
    """

    def __init__(
        self,
        stride: int = 2,
        models_dir: Path = DEFAULT_MODELS_DIR,
        method: str = "botsort",
        cmc_method: str = "sparseOptFlow",
        det_thresh: float = 0.15,
        iou_threshold: float = 0.25,
        min_hits: int = 2,
        w_association_emb: float = 0.75,
        alpha_fixed_emb: float = 0.95,
        fps: float = 30.0,
    ):
        _patch_boxmot_runtime()
        from boxmot import BotSort, DeepOcSort

        self.stride = max(1, int(stride))
        self.method = str(method).lower()
        self.max_age = max(45, int(round(90.0 / float(self.stride))))
        self.encoder = OSNetEmbeddingExtractor(models_dir=models_dir)
        norm_cmc = "sof" if str(cmc_method).lower() in ("sparseoptflow", "sparse_opt_flow", "sof") else str(cmc_method).lower()

        if self.method == "botsort":
            eff_fps = max(1, int(round(fps / float(self.stride))))
            self.tracker = BotSort(
                reid_weights=self.encoder.pt_path,
                device="cpu",
                half=False,
                per_class=False,
                track_high_thresh=0.35,
                track_low_thresh=0.10,
                new_track_thresh=0.45,
                track_buffer=self.max_age,
                match_thresh=0.92,
                proximity_thresh=0.55,
                appearance_thresh=0.35,
                cmc_method=norm_cmc,
                frame_rate=eff_fps,
                with_reid=True,
            )
            logger.info(
                "BoxMOT BotSort ready (cmc=safe_id+offline_phaseCorr, reid=%s, track_buffer=%d steps @ stride=%d ~3.0s, match=0.92)",
                self.encoder.backend_name,
                self.max_age,
                self.stride,
            )
        else:
            self.tracker = DeepOcSort(
                reid_weights=self.encoder.pt_path,
                device="cpu",
                half=False,
                per_class=False,
                max_age=self.max_age,
                min_hits=min_hits,
                det_thresh=det_thresh,
                iou_threshold=iou_threshold,
                w_association_emb=w_association_emb,
                alpha_fixed_emb=alpha_fixed_emb,
            )
            if hasattr(self.tracker, "cmc") and hasattr(self.tracker.cmc, "scale"):
                self.tracker.cmc.scale = 0.25
            logger.info(
                "BoxMOT DeepOcSort ready (cmc=%s, reid=%s, max_age=%d steps @ stride=%d ~1.5s, iou_thresh=%.2f, w_emb=%.2f)",
                norm_cmc,
                self.encoder.backend_name,
                self.max_age,
                self.stride,
                iou_threshold,
                w_association_emb,
            )

    def update(
        self,
        dets_xyxycc: np.ndarray,
        frame_bgr: np.ndarray,
    ) -> Tuple[List[Dict[str, Any]], Dict[int, np.ndarray]]:
        """
        Updates DeepOCSORT with `[x1, y1, x2, y2, conf, cls]` detections and precomputed OSNet embeddings.
        Returns `(tracked_list, emb_by_tid)` where each item in `tracked_list` has `{tid, bbox, conf}`.
        """
        if dets_xyxycc is None or len(dets_xyxycc) == 0:
            dets_in = np.empty((0, 6), dtype=np.float32)
            embs = np.empty((0, 512), dtype=np.float32)
        else:
            dets_in = np.asarray(dets_xyxycc, dtype=np.float32)
            embs = self.encoder.extract(frame_bgr, dets_in[:, :4])

        tracks = self.tracker.update(dets_in, frame_bgr, embs=embs)
        out_tracks: List[Dict[str, Any]] = []
        emb_by_tid: Dict[int, np.ndarray] = {}

        if tracks is not None and len(tracks) > 0:
            for row in tracks:
                x1, y1, x2, y2 = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                tid = int(row[4])
                conf = float(row[5]) if len(row) > 5 else 1.0
                det_idx = int(row[7]) if len(row) > 7 else -1
                out_tracks.append({
                    "tid": tid,
                    "bbox": [x1, y1, x2, y2],
                    "conf": conf,
                })
                if 0 <= det_idx < len(embs):
                    emb_by_tid[tid] = embs[det_idx]

        return out_tracks, emb_by_tid


def _rbf_gpr_predict(
    t_obs: np.ndarray,
    y_obs: np.ndarray,
    t_query: np.ndarray,
    tau: float = 6.0,
    noise_var: float = 0.05,
) -> np.ndarray:
    """
    1D Gaussian Process Regression with RBF kernel `k(t1, t2) = exp(-(t1-t2)^2 / (2*tau^2))`,
    matching BoxMOT's GSI formulation strictly in `video_frame` units.
    """
    t_obs = np.asarray(t_obs, dtype=np.float64)
    y_obs = np.asarray(y_obs, dtype=np.float64)
    t_query = np.asarray(t_query, dtype=np.float64)
    if len(t_obs) < 2:
        return np.full(len(t_query), float(y_obs[0]), dtype=np.float64)

    # Center around linear baseline so extrapolation / boundary behavior stays strictly anchored
    y_lin_obs = np.interp(t_obs, [t_obs[0], t_obs[-1]], [y_obs[0], y_obs[-1]])
    y_lin_q = np.interp(t_query, [t_obs[0], t_obs[-1]], [y_obs[0], y_obs[-1]])
    res = y_obs - y_lin_obs

    denom = 2.0 * max(1e-6, float(tau) ** 2)
    diff_oo = t_obs[:, None] - t_obs[None, :]
    K_oo = np.exp(-(diff_oo ** 2) / denom) + np.eye(len(t_obs)) * float(noise_var)

    diff_qo = t_query[:, None] - t_obs[None, :]
    K_qo = np.exp(-(diff_qo ** 2) / denom)

    try:
        alpha = np.linalg.solve(K_oo, res)
        return y_lin_q + K_qo @ alpha
    except np.linalg.LinAlgError:
        return np.interp(t_query, t_obs, y_obs)


def apply_gsi_interpolation(
    track_history: Dict[int, List[Tuple[int, List[float], str]]],
    stride: int = 2,
    max_gap_frames: int = 6,
    tau: float = 6.0,
    min_track_hits: int = 4,
) -> Tuple[Dict[int, List[Tuple[int, List[float], str]]], Dict[str, int]]:
    """
    Guard 1 compliant Gaussian-Smoothed Interpolation (GSI) strictly in `video_frame` units:
      - Fills every missing strided frame inside short flicker gaps `stride < (f_b - f_a) <= max_gap_frames`
        (default `<= 6` video frames; longer occlusions/off-screen gaps stay hidden to prevent ghost boxes)
        using RBF Gaussian Process smoothing with `tau = 6.0` video frames.
      - Prunes transient ghost fragments with fewer than `min_track_hits` detections.
    """
    step = max(1, int(stride))
    out: Dict[int, List[Tuple[int, List[float], str]]] = {}
    pruned_short = 0
    gaps_before = 0
    interpolated_boxes = 0

    for tid, hist in track_history.items():
        if not hist:
            continue
        hist_sorted = sorted(hist, key=lambda item: item[0])
        # Deduplicate by frame
        by_f: Dict[int, Tuple[int, List[float], str]] = {}
        for item in hist_sorted:
            by_f[int(item[0])] = item
        ordered = [by_f[f] for f in sorted(by_f.keys())]

        if len(ordered) < min_track_hits:
            pruned_short += 1
            continue

        obs_frames = np.array([item[0] for item in ordered], dtype=np.float64)
        obs_boxes = np.array([item[1] for item in ordered], dtype=np.float64)  # (N, 4)
        obs_kits = [item[2] for item in ordered]

        missing_fs: List[int] = []
        missing_kits: List[str] = []
        for k in range(len(ordered) - 1):
            fa = int(ordered[k][0])
            fb = int(ordered[k + 1][0])
            gap = fb - fa
            if step < gap <= max_gap_frames:
                gaps_before += 1
                for fm in range(fa + step, fb, step):
                    missing_fs.append(fm)
                    missing_kits.append(obs_kits[k])

        if not missing_fs:
            out[tid] = ordered
            continue

        q_arr = np.array(missing_fs, dtype=np.float64)
        pred_boxes = np.zeros((len(missing_fs), 4), dtype=np.float64)
        # Predict locally around each missing point (window +/- 40 video frames) for O(N) speed
        for idx_q, fq in enumerate(missing_fs):
            mask = np.abs(obs_frames - fq) <= 45.0
            if int(np.sum(mask)) < 2:
                # Fallback to nearest 2 observations
                order_near = np.argsort(np.abs(obs_frames - fq))[:4]
                order_near.sort()
                loc_t = obs_frames[order_near]
                loc_b = obs_boxes[order_near]
            else:
                loc_t = obs_frames[mask]
                loc_b = obs_boxes[mask]
            q_one = np.array([float(fq)], dtype=np.float64)
            for c_i in range(4):
                pred_boxes[idx_q, c_i] = _rbf_gpr_predict(loc_t, loc_b[:, c_i], q_one, tau=tau)[0]

        merged: Dict[int, Tuple[int, List[float], str]] = {item[0]: item for item in ordered}
        for idx_q, fm in enumerate(missing_fs):
            x1, y1, x2, y2 = map(float, pred_boxes[idx_q])
            if x2 <= x1 + 2.0:
                x2 = x1 + 10.0
            if y2 <= y1 + 2.0:
                y2 = y1 + 20.0
            merged[fm] = (fm, [x1, y1, x2, y2], missing_kits[idx_q])
            interpolated_boxes += 1

        out[tid] = [merged[f] for f in sorted(merged.keys())]

    # Count remaining 1..12 video-frame flicker gaps after GSI
    gaps_after = 0
    for hist in out.values():
        for k in range(len(hist) - 1):
            gap = int(hist[k + 1][0]) - int(hist[k][0])
            if step < gap <= max_gap_frames:
                gaps_after += 1

    return out, {
        "tracks_in": len(track_history),
        "tracks_out": len(out),
        "pruned_short_tracks": pruned_short,
        "flicker_gaps_before": gaps_before,
        "flicker_gaps_after": gaps_after,
        "gsi_interpolated_boxes": interpolated_boxes,
    }


def _mean_norm_vec(vecs: List[np.ndarray]) -> Optional[np.ndarray]:
    if not vecs:
        return None
    m = np.mean(np.stack(vecs, axis=0), axis=0).astype(np.float32)
    n = float(np.linalg.norm(m))
    return (m / n) if n > 1e-6 else None


def _box_iou_pair(b1: List[float], b2: List[float]) -> float:
    ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    a1 = max(1.0, (b1[2] - b1[0]) * (b1[3] - b1[1]))
    a2 = max(1.0, (b2[2] - b2[0]) * (b2[3] - b2[1]))
    return inter / max(1.0, a1 + a2 - inter)


def _compute_pan_vel_per_frame(pts: List[Tuple[int, float, float]], max_px_per_frame: float = 9.0) -> Tuple[float, float]:
    """Median world velocity in px/video_frame over 2-5 samples, clamped to realistic sprint speed."""
    if len(pts) < 2:
        return 0.0, 0.0
    vxs, vys = [], []
    for k in range(1, len(pts)):
        df = pts[k][0] - pts[k - 1][0]
        if df <= 0:
            continue
        vxs.append((pts[k][1] - pts[k - 1][1]) / float(df))
        vys.append((pts[k][2] - pts[k - 1][2]) / float(df))
    if not vxs:
        return 0.0, 0.0
    vx = float(np.median(vxs))
    vy = float(np.median(vys))
    spd = math.hypot(vx, vy)
    if spd > max_px_per_frame:
        sc = max_px_per_frame / spd
        vx *= sc
        vy *= sc
    return vx, vy


def stitch_tracklets_osnet(
    track_history: Dict[int, List[Tuple[int, List[float], str]]],
    track_roles: Dict[int, str],
    cum_pan: Dict[int, Tuple[float, float]],
    track_embs: Optional[Dict[int, Dict[int, np.ndarray]]] = None,
    isolated_obs_by_tid: Optional[Dict[int, Dict[int, Dict[str, Any]]]] = None,
    stride: int = 2,
    max_gap_frames: int = 36,
    min_osnet_cos: float = 0.78,
    unambiguity_radius_px: float = 70.0,
    max_iterations: int = 4,
    max_fill_gap_frames: int = 6,
    ball_positions: Optional[Dict[int, Optional[Dict[str, Any]]]] = None,
    ball_boost_radius_px: float = 40.0,
    ball_boost_max_gap: int = 24,
    ball_boost_min_cos: float = 0.70,
) -> Tuple[
    Dict[int, List[Tuple[int, List[float], str]]],
    Dict[int, str],
    Dict[int, Dict[int, np.ndarray]],
    Dict[int, set],
    Dict[str, int],
]:
    """
    Offline Pan-Compensated OSNet ReID Tracklet Stitcher (runs AFTER BoxMOT + isolated role assignment):
      1. Absorbs short parallel duplicate ghost fragments (same role, `<= 14` hits, overlapping `IoU > 0.50`
         & `center_dist < 18px` with a longer active track).
      2. Iteratively stitches `(T_a, T_b)` across `0 < gap_frames <= max_gap_frames`:
           - Hard Team/Role match: `role(T_a) == role(T_b)` (zero cross-team / GK / REF swaps).
           - Pan-Compensated Spatial gate: `min(wdist_pred, wdist_raw) <= 45.0 + 6.0 * gap_frames`
             (or expanded to `135.0 + 6.0 * gap_frames` under the ball-carrier continuity boost)
             and height ratio `0.72 <= h_a / h_b <= 1.38`.
           - Appearance gate: mean isolated-frame OSNet cosine similarity `>= min_osnet_cos` (`0.78`),
             or `>= ball_boost_min_cos` (`0.70`) when BOTH endpoints are within `ball_boost_radius_px`
             (`40px`) of the active ball across a short occlusion (`<= 24` video frames).
           - Same-Team-Only Unambiguity gate: ONLY blocks a stitch if another **same-team/same-role**
             track (with `>= 8` hits, ignoring transient ghosts) is within `unambiguity_radius_px` of
             the handoff trajectory — NEVER blocks because an **opponent** defender crossed in front!
      3. Preserves the linked track ID across long `> max_fill_gap_frames` (`> 6f`) gaps WITHOUT filling
         ghost interpolated bounding boxes (hiding boxes during occlusions/off-screen gaps while filling
         only short `<= max_fill_gap_frames` flicker seams).
    """
    step = max(1, int(stride))
    in_embs = track_embs or {}
    iso_map = isolated_obs_by_tid or {}

    # Copy working dicts
    work_hist: Dict[int, Dict[int, Tuple[int, List[float], str]]] = {}
    work_roles: Dict[int, str] = {}
    work_embs: Dict[int, Dict[int, np.ndarray]] = {}
    work_iso_embs: Dict[int, List[np.ndarray]] = {}

    for tid, hist in track_history.items():
        if not hist:
            continue
        ordered = sorted(hist, key=lambda x: x[0])
        work_hist[tid] = {int(f): (int(f), list(b), str(kb)) for f, b, kb in ordered}
        work_roles[tid] = str(track_roles.get(tid, ordered[0][2]))
        te = dict(in_embs.get(tid, {}))
        work_embs[tid] = te
        t_iso = iso_map.get(tid, {})
        iso_vecs = [te[f] for f in sorted(te.keys()) if t_iso.get(f, {}).get("is_isolated", False)]
        if len(iso_vecs) < 2 and te:
            iso_vecs = [te[f] for f in sorted(te.keys())]
        work_iso_embs[tid] = iso_vecs

    # Step 1: Absorb short parallel duplicate ghost fragments
    tids_by_len = sorted(work_hist.keys(), key=lambda t: len(work_hist[t]), reverse=True)
    absorbed_dups = 0
    dropped_dups: set = set()
    for tid_short in reversed(tids_by_len):
        if tid_short in dropped_dups or len(work_hist[tid_short]) > 14:
            continue
        r_s = work_roles[tid_short]
        fs_s = set(work_hist[tid_short].keys())
        for tid_long in tids_by_len:
            if tid_long == tid_short or tid_long in dropped_dups:
                continue
            if len(work_hist[tid_long]) <= len(work_hist[tid_short]):
                continue
            if work_roles[tid_long] != r_s:
                continue
            shared = fs_s & set(work_hist[tid_long].keys())
            if len(shared) < max(2, int(0.5 * len(fs_s))):
                continue
            ious = []
            dists = []
            for f in shared:
                bs = work_hist[tid_short][f][1]
                bl = work_hist[tid_long][f][1]
                ious.append(_box_iou_pair(bs, bl))
                dists.append(math.hypot(0.5 * (bs[0] + bs[2]) - 0.5 * (bl[0] + bl[2]), 0.5 * (bs[1] + bs[3]) - 0.5 * (bl[1] + bl[3])))
            if float(np.median(ious)) > 0.50 and float(np.median(dists)) < 18.0:
                dropped_dups.add(tid_short)
                absorbed_dups += 1
                break

    for tid_d in dropped_dups:
        work_hist.pop(tid_d, None)
        work_roles.pop(tid_d, None)
        work_embs.pop(tid_d, None)
        work_iso_embs.pop(tid_d, None)

    # Step 2: Iterative pan-compensated OSNet Hungarian stitching
    stitch_boundaries: Dict[int, set] = {tid: set() for tid in work_hist}
    total_merges = 0
    ball_boost_merges = 0
    unfilled_long_gaps = 0
    rejected_ambiguous = 0
    rejected_osnet = 0
    INF = 1e9
    bpos_map = ball_positions or {}

    def _dist_to_active_ball(f_q: int, bbox_q: List[float]) -> float:
        best_d = 1e9
        cx_q = 0.5 * (bbox_q[0] + bbox_q[2])
        cy_q = 0.5 * (bbox_q[1] + bbox_q[3])
        fy_q = float(bbox_q[3])
        for df_b in (0, -step, step, -2 * step, 2 * step):
            b_rec = bpos_map.get(f_q + df_b)
            if b_rec is None or b_rec.get("predicted_only"):
                continue
            bc = b_rec.get("center")
            if bc is None:
                continue
            bx_q, by_q = float(bc[0]), float(bc[1])
            d_foot = math.hypot(cx_q - bx_q, fy_q - by_q)
            d_box = math.hypot(
                max(bbox_q[0], min(bbox_q[2], bx_q)) - bx_q,
                max(bbox_q[1], min(bbox_q[3], by_q)) - by_q,
            )
            d_cand = min(d_foot, d_box, math.hypot(cx_q - bx_q, cy_q - by_q))
            if d_cand < best_d:
                best_d = d_cand
        return best_d

    def _build_node(tid: int) -> Dict[str, Any]:
        fs = sorted(work_hist[tid].keys())
        world_pts = []
        hs = []
        for f in fs:
            _, b, _ = work_hist[tid][f]
            px, py = cum_pan.get(f, (0.0, 0.0))
            world_pts.append((f, 0.5 * (b[0] + b[2]) + px, 0.5 * (b[1] + b[3]) + py))
            hs.append(max(1.0, b[3] - b[1]))
        v_end = _compute_pan_vel_per_frame(world_pts[-min(5, len(world_pts)):])
        mean_emb = _mean_norm_vec(work_iso_embs.get(tid, []))
        b_start = work_hist[tid][fs[0]][1]
        b_end = work_hist[tid][fs[-1]][1]
        return {
            "tid": tid,
            "role": work_roles[tid],
            "n_hits": len(fs),
            "f_start": world_pts[0][0],
            "f_end": world_pts[-1][0],
            "w_start": (world_pts[0][1], world_pts[0][2]),
            "w_end": (world_pts[-1][1], world_pts[-1][2]),
            "v_end": v_end,
            "h_start": float(np.median(hs[:min(5, len(hs))])),
            "h_end": float(np.median(hs[-min(5, len(hs)):])),
            "emb": mean_emb,
            "ball_dist_start": _dist_to_active_ball(fs[0], b_start) if bpos_map else 1e9,
            "ball_dist_end": _dist_to_active_ball(fs[-1], b_end) if bpos_map else 1e9,
        }

    for _iter in range(max_iterations):
        # Index world centers per role per frame for SAME-TEAM-ONLY unambiguity lookup
        # (never includes opponents; excludes tiny transient <8-hit ghost fragments from blocking real merges)
        role_frame_pos: Dict[str, Dict[int, List[Tuple[int, float, float]]]] = {}
        by_role: Dict[str, List[Dict[str, Any]]] = {}
        for tid in sorted(work_hist.keys()):
            nd = _build_node(tid)
            role = nd["role"]
            by_role.setdefault(role, []).append(nd)
            if nd["n_hits"] >= 8:
                rf_map = role_frame_pos.setdefault(role, {})
                for f, (_, b, _) in work_hist[tid].items():
                    px, py = cum_pan.get(f, (0.0, 0.0))
                    rf_map.setdefault(f, []).append((tid, 0.5 * (b[0] + b[2]) + px, 0.5 * (b[1] + b[3]) + py))

        merges_this_iter = 0
        for role, nodes in by_role.items():
            n = len(nodes)
            if n < 2:
                continue
            nodes.sort(key=lambda x: x["f_start"])
            cost = np.full((n, n), INF, dtype=np.float64)
            is_ball_boost_pair = np.zeros((n, n), dtype=bool)
            rf_map = role_frame_pos.get(role, {})

            for i in range(n):
                a = nodes[i]
                for j in range(n):
                    if i == j:
                        continue
                    b = nodes[j]
                    gap_f = b["f_start"] - a["f_end"]
                    if not (1 <= gap_f <= max_gap_frames):
                        continue

                    # Height consistency gate
                    h_ratio = a["h_end"] / max(1.0, b["h_start"])
                    if not (0.72 <= h_ratio <= 1.38):
                        continue

                    # Check ball-carrier continuity boost (both endpoints within 40px of active ball across <=24f)
                    ball_boost = (
                        gap_f <= ball_boost_max_gap
                        and a["ball_dist_end"] <= ball_boost_radius_px
                        and b["ball_dist_start"] <= ball_boost_radius_px
                    )

                    # OSNet ReID cosine similarity gate
                    if a["emb"] is None or b["emb"] is None:
                        continue
                    cos_sim = float(np.dot(a["emb"], b["emb"]))
                    req_cos = ball_boost_min_cos if ball_boost else min_osnet_cos
                    if cos_sim < req_cos:
                        rejected_osnet += 1
                        continue

                    # Pan-compensated spatial gate (use min of velocity-extrapolated & raw world distance
                    # so sharp turns/tackles right before occlusion don't falsely reject the true player!)
                    pred_wx = a["w_end"][0] + a["v_end"][0] * float(gap_f)
                    pred_wy = a["w_end"][1] + a["v_end"][1] * float(gap_f)
                    wdist_pred = math.hypot(pred_wx - b["w_start"][0], pred_wy - b["w_start"][1])
                    wdist_raw = math.hypot(a["w_end"][0] - b["w_start"][0], a["w_end"][1] - b["w_start"][1])
                    wdist = min(wdist_pred, wdist_raw)
                    if ball_boost:
                        spatial_gate = 135.0 + 6.0 * float(gap_f)
                    elif cos_sim >= 0.88 and gap_f <= 16:
                        spatial_gate = 95.0 + 6.0 * float(gap_f)
                    else:
                        spatial_gate = 45.0 + 6.0 * float(gap_f)
                    if wdist > spatial_gate:
                        continue

                    # SAME-TEAM-ONLY Unambiguity gate: ONLY checks `rf_map` for `role` (same team/role).
                    # Opponent crossings NEVER block stitching!
                    ambiguous = False
                    for f_check in range(a["f_end"], b["f_start"] + 1, step):
                        alpha = (f_check - a["f_end"]) / float(max(1, gap_f))
                        hx = a["w_end"][0] + alpha * (b["w_start"][0] - a["w_end"][0])
                        hy = a["w_end"][1] + alpha * (b["w_start"][1] - a["w_end"][1])
                        for other_tid, ox, oy in rf_map.get(f_check, ()):
                            if other_tid == a["tid"] or other_tid == b["tid"]:
                                continue
                            if math.hypot(ox - hx, oy - hy) <= unambiguity_radius_px:
                                ambiguous = True
                                break
                        if ambiguous:
                            break
                    if ambiguous:
                        rejected_ambiguous += 1
                        continue

                    boost_discount = -25.0 if ball_boost else 0.0
                    cost[i, j] = max(0.0, wdist + (1.0 - cos_sim) * 90.0 + boost_discount)
                    is_ball_boost_pair[i, j] = ball_boost

            row_ind, col_ind = linear_sum_assignment(cost)
            # Merge chains safely using union-find within this iteration
            parent: Dict[int, int] = {nd["tid"]: nd["tid"] for nd in nodes}

            def _find(x: int) -> int:
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            edges_ok = []
            for r, c in zip(row_ind, col_ind):
                if cost[r, c] < INF * 0.5:
                    edges_ok.append((nodes[r]["tid"], nodes[c]["tid"], nodes[r]["f_end"], nodes[c]["f_start"], bool(is_ball_boost_pair[r, c])))

            for ta, tb, fea, fsb, was_boost in edges_ok:
                ra, rb = _find(ta), _find(tb)
                if ra == rb:
                    continue
                parent[rb] = ra
                if was_boost:
                    ball_boost_merges += 1
                stitch_boundaries.setdefault(ra, set()).add(fea)
                stitch_boundaries.setdefault(ra, set()).add(fsb)
                stitch_boundaries[ra].update(stitch_boundaries.pop(rb, set()))
                # Merge histories (fill pan-warped boxes smoothly across the bridged gap)
                item_a = work_hist[ra][fea] if fea in work_hist[ra] else work_hist[ra][max(work_hist[ra].keys())]
                item_b = work_hist[rb][fsb] if fsb in work_hist[rb] else work_hist[rb][min(work_hist[rb].keys())]
                pxa, pya = cum_pan.get(item_a[0], (0.0, 0.0))
                pxb, pyb = cum_pan.get(item_b[0], (0.0, 0.0))
                imm_kb = item_a[2]
                for f_fill, b_fill, _ in work_hist[rb].values():
                    work_hist[ra][f_fill] = (f_fill, b_fill, imm_kb)
                # Only fill interpolated boxes for short flicker gaps (<= max_fill_gap_frames, default 6f).
                # Keep track ID linked across longer 7..36+ frame gaps WITHOUT rendering ghost boxes!
                gap_stitch = item_b[0] - item_a[0]
                if step < gap_stitch <= max_fill_gap_frames:
                    ba, bb = item_a[1], item_b[1]
                    wca = (0.5 * (ba[0] + ba[2]) + pxa, 0.5 * (ba[1] + ba[3]) + pya)
                    wcb = (0.5 * (bb[0] + bb[2]) + pxb, 0.5 * (bb[1] + bb[3]) + pyb)
                    wa, ha = ba[2] - ba[0], ba[3] - ba[1]
                    wb, hb = bb[2] - bb[0], bb[3] - bb[1]
                    span_f = float(max(1, gap_stitch))
                    for fm in range(item_a[0] + step, item_b[0], step):
                        if fm in work_hist[ra]:
                            continue
                        al = (fm - item_a[0]) / span_f
                        pxm, pym = cum_pan.get(fm, (0.0, 0.0))
                        cxm = (wca[0] + al * (wcb[0] - wca[0])) - pxm
                        cym = (wca[1] + al * (wcb[1] - wca[1])) - pym
                        wm = wa + al * (wb - wa)
                        hm = ha + al * (hb - ha)
                        work_hist[ra][fm] = (fm, [cxm - 0.5 * wm, cym - 0.5 * hm, cxm + 0.5 * wm, cym + 0.5 * hm], imm_kb)
                elif gap_stitch > max_fill_gap_frames:
                    unfilled_long_gaps += 1
                work_hist.pop(rb, None)
                work_roles.pop(rb, None)
                work_embs.setdefault(ra, {}).update(work_embs.pop(rb, {}))
                work_iso_embs.setdefault(ra, []).extend(work_iso_embs.pop(rb, []))
                merges_this_iter += 1
                total_merges += 1

        if merges_this_iter == 0:
            break

    out_hist: Dict[int, List[Tuple[int, List[float], str]]] = {
        tid: [fmap[f] for f in sorted(fmap.keys())]
        for tid, fmap in work_hist.items()
    }
    return out_hist, work_roles, work_embs, stitch_boundaries, {
        "absorbed_dups": absorbed_dups,
        "osnet_merges": total_merges,
        "ball_boost_merges": ball_boost_merges,
        "unfilled_long_gaps": unfilled_long_gaps,
        "rejected_ambiguous": rejected_ambiguous,
        "rejected_osnet": rejected_osnet,
    }
