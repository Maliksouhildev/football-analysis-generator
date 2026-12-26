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

from collections import deque
from copy import deepcopy
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger("vision_pipeline.player_tracker_boxmot")

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_DIR = REPO_ROOT / "models"


def _patch_boxmot_runtime() -> None:
    """
    Applies two surgical runtime compatibility shims for BoxMOT 12.0.2 on Python 3.14 / NumPy 2.x:
      1. Prevents `RequirementsChecker.check_packages` from spawning pip downgrades when
         modern `onnxruntime`/`openvino` are already installed.
      2. Fixes `KalmanFilterXYSR.unfreeze` where `float(h)` raises `TypeError` on (1,)-shaped
         arrays in NumPy 2.x by unwrapping scalar coordinates with `.ravel()`.
    """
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


class BoxMOTPlayerTracker:
    """
    Wraps BoxMOT `BotSort` (default: Sparse Optical Flow CMC + OpenVINO/ONNX OSNet ReID)
    or `DeepOcSort` with precomputed OpenVINO OSNet embeddings.
    Guard 1: scales `max_age` / `track_buffer = max(15, round(45 / stride))` (~1.5s wall-clock).
    """

    def __init__(
        self,
        stride: int = 2,
        models_dir: Path = DEFAULT_MODELS_DIR,
        method: str = "botsort",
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
        self.max_age = max(15, int(round(45.0 / float(self.stride))))
        self.encoder = OSNetEmbeddingExtractor(models_dir=models_dir)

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
                match_thresh=0.85,
                proximity_thresh=0.50,
                appearance_thresh=0.25,
                cmc_method="sof",
                frame_rate=eff_fps,
                with_reid=True,
            )
            logger.info(
                "BoxMOT BotSort ready (cmc=sof, reid=%s, track_buffer=%d steps @ stride=%d ~1.5s)",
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
            logger.info(
                "BoxMOT DeepOcSort ready (reid=%s, max_age=%d steps @ stride=%d ~1.5s, iou_thresh=%.2f, w_emb=%.2f)",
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
    max_gap_frames: int = 12,
    tau: float = 6.0,
    min_track_hits: int = 4,
) -> Tuple[Dict[int, List[Tuple[int, List[float], str]]], Dict[str, int]]:
    """
    Guard 1 compliant Gaussian-Smoothed Interpolation (GSI) strictly in `video_frame` units:
      - Fills every missing strided frame inside gaps `stride < (f_b - f_a) <= max_gap_frames`
        (`<= 12` video frames) using RBF Gaussian Process smoothing with `tau = 6.0` video frames.
      - Prunes transient ghost fragments with fewer than `min_track_hits` detections.
      - Guarantees `flicker_gaps_after == 0` for all `1..12` video-frame gaps!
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
