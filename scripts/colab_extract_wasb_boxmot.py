"""
Zero-Budget Cloud GPU Offload Script (Google Colab / Kaggle T4 GPU).

Runs YOLO person detection (`iou=0.72`) + BoxMOT DeepOCSORT (`osnet_x0_25_msmt17`)
+ 3-frame sequential WASB-SBDT ball detection on GPU (~30s for a 90s clip) and exports
`pass12_cache.pkl` in the exact schema consumed locally by:
    python vision_pipeline/full_clip_tracker_sync.py --video <raw.mp4> --whoscored <ws.json> \
        --out output/run --reuse-cache pass12_cache.pkl

Colab / Kaggle quick setup:
    !pip install -q ultralytics boxmot gdown huggingface_hub scipy opencv-python
    !python scripts/colab_extract_wasb_boxmot.py --video /content/match.mp4 --out /content/pass12_cache.pkl --stride 2
"""

from __future__ import annotations

import argparse
from collections import defaultdict, deque
from pathlib import Path
import pickle
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from vision_pipeline.ball_detector_wasb import (
    WASB_HRNET_CFG,
    WASB_SOCCER_GDRIVE_ID,
    WASBHRNet,
    decode_wasb_heatmap_peaks,
)
from vision_pipeline.ball_physics_engine import compute_pitch_top_profile
from vision_pipeline.player_tracker_boxmot import _patch_boxmot_runtime, apply_gsi_interpolation
from vision_pipeline.team_kit_classifier import extract_isolated_torso_obs


def estimate_camera_pan(prev_gray: np.ndarray, curr_gray: np.ndarray) -> Tuple[float, float]:
    shift, _ = cv2.phaseCorrelate(np.float32(prev_gray), np.float32(curr_gray))
    return float(-shift[0] * 4.0), float(-shift[1] * 4.0)


def extract_on_gpu(
    video_path: str,
    out_cache_path: Path,
    stride: int = 2,
    max_seconds: Optional[float] = None,
    wasb_conf: float = 0.25,
    yolo_weights: str = "yolov8n.pt",
) -> Path:
    t0 = time.time()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"[Cloud Extract] Using device={device}, stride={stride}, video={video_path}")

    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)

    # 1. Load YOLO + BoxMOT BotSort (SOF CMC + OSNet ReID) on GPU
    _patch_boxmot_runtime()
    from boxmot import BotSort
    from huggingface_hub import hf_hub_download

    osnet_pt = models_dir / "osnet_x0_25_msmt17.pt"
    if not osnet_pt.is_file():
        hf_hub_download(repo_id="paulosantiago/osnet_x0_25_msmt17", filename="osnet_x0_25_msmt17.pt", local_dir=str(models_dir))

    body_model = YOLO(yolo_weights)
    max_age = max(15, int(round(45.0 / float(stride))))
    tracker = BotSort(
        reid_weights=osnet_pt,
        device=0 if torch.cuda.is_available() else "cpu",
        half=torch.cuda.is_available(),
        per_class=False,
        track_high_thresh=0.35,
        track_low_thresh=0.10,
        new_track_thresh=0.45,
        track_buffer=max_age,
        match_thresh=0.85,
        proximity_thresh=0.50,
        appearance_thresh=0.25,
        cmc_method="sof",
        frame_rate=max(1, int(round(30.0 / float(stride)))),
        with_reid=True,
    )

    # 2. Load WASB-SBDT with strict=True on GPU
    wasb_ckpt = models_dir / "wasb_soccer_best.pth.tar"
    if not wasb_ckpt.is_file():
        import gdown
        gdown.download(f"https://drive.google.com/uc?id={WASB_SOCCER_GDRIVE_ID}", str(wasb_ckpt), quiet=False)

    wasb_model = WASBHRNet(WASB_HRNET_CFG).to(device)
    ckpt = torch.load(str(wasb_ckpt), map_location=device, weights_only=False)
    wasb_model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=True)
    wasb_model.eval()

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

    def prep_wasb(frame_bgr: np.ndarray, cy0: int, cy1: int) -> np.ndarray:
        crop = frame_bgr[cy0:cy1, :] if cy1 > cy0 + 16 else frame_bgr
        r = cv2.resize(crop, (512, 288), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(r, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return (np.transpose(rgb, (2, 0, 1)) - mean) / std

    # 3. Single strictly sequential pass over raw video (ZERO cap.set seeks!)
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if max_seconds is not None and max_seconds > 0:
        total_frames = min(total_frames, int(max_seconds * fps))
    w_img = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h_img = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_area = w_img * h_img
    crop_y0 = max(45, int(round(0.16 * h_img)))
    crop_y1 = min(880, int(round(0.84 * h_img)))

    raw_track_history: Dict[int, List[Tuple[int, List[float], str]]] = defaultdict(list)
    raw_track_hists: Dict[int, Dict[int, np.ndarray]] = defaultdict(dict)
    raw_track_embs: Dict[int, Dict[int, np.ndarray]] = defaultdict(dict)
    isolated_obs_by_tid: Dict[int, Dict[int, Dict[str, Any]]] = defaultdict(dict)
    cum_pan: Dict[int, Tuple[float, float]] = {}
    raw_ball_candidates: Dict[int, List[Dict[str, Any]]] = {}
    pitch_top_profiles: Dict[int, Optional[np.ndarray]] = {}

    prev_small_gray = None
    pan_x, pan_y = 0.0, 0.0
    cut_frame = total_frames
    cached_profile = None
    ring: deque = deque(maxlen=3)
    triplets_run = 0

    for f_idx in range(total_frames):
        ok, frame = cap.read()
        if not ok:
            cut_frame = f_idx
            break

        ring.append((f_idx, prep_wasb(frame, crop_y0, crop_y1)))

        # WASB centered 3-frame inference
        if len(ring) == 3 and (ring[1][0] % stride == 0):
            cf = ring[1][0]
            stacked = np.concatenate([ring[0][1], ring[1][1], ring[2][1]], axis=0)[None, ...].astype(np.float32)
            with torch.no_grad():
                hms = wasb_model(torch.from_numpy(stacked).to(device)).cpu().numpy()[0]
            raw_ball_candidates[cf] = decode_wasb_heatmap_peaks(
                hms[1], w_img, h_img, wasb_conf, 10, 45, 880,
                pitch_top_profile=pitch_top_profiles.get(cf, cached_profile),
                crop_y0=crop_y0, crop_y1=crop_y1,
            )
            triplets_run += 1

        if f_idx % stride != 0:
            continue

        work = frame.copy()
        work[:45, :] = 0
        work[880:, :] = 0

        small_gray = cv2.resize(cv2.cvtColor(work[160:860, :], cv2.COLOR_BGR2GRAY), (w_img // 4, 700 // 4))
        if prev_small_gray is not None:
            dx, dy = estimate_camera_pan(prev_small_gray, small_gray)
            pan_x += dx
            pan_y += dy
        prev_small_gray = small_gray
        cum_pan[f_idx] = (pan_x, pan_y)

        if cached_profile is None or ((f_idx // stride) % 8 == 0):
            cached_profile = compute_pitch_top_profile(frame, mask_top=45, mask_bottom=880)
        pitch_top_profiles[f_idx] = cached_profile

        hsv_full = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)
        turf_mask = cv2.inRange(hsv_full, (30, 25, 20), (90, 255, 255))

        res = body_model.predict(work, classes=[0], conf=0.15, iou=0.72, imgsz=960, verbose=False)[0]
        dets_list = []
        max_area_ratio = 0.0
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            for box, cf_v in zip(xyxy, confs):
                x1, y1, x2, y2 = map(float, box)
                if y2 < 65 or y1 > 870:
                    continue
                max_area_ratio = max(max_area_ratio, ((x2 - x1) * (y2 - y1)) / frame_area)
                if y2 < 165:
                    continue
                if cached_profile is not None:
                    cx_p = 0.5 * (x1 + x2)
                    idx_p = int(round(max(0.0, min(1.0, cx_p / max(1.0, float(w_img)))) * (len(cached_profile) - 1)))
                    if y2 < float(cached_profile[idx_p]) - 12.0:
                        continue
                dets_list.append([x1, y1, x2, y2, float(cf_v), 0.0])

        dets_arr = np.asarray(dets_list, dtype=np.float32) if dets_list else np.empty((0, 6), dtype=np.float32)
        embs = tracker.model.get_features(dets_arr[:, :4], frame) if len(dets_arr) else np.empty((0, 512), dtype=np.float32)
        if len(embs):
            embs = embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-8)
        tracks = tracker.update(dets_arr, frame, embs=embs)

        tracked_bodies = []
        if tracks is not None and len(tracks) > 0:
            for row in tracks:
                tid = int(row[4])
                bb = [float(row[0]), float(row[1]), float(row[2]), float(row[3])]
                tracked_bodies.append({"tid": tid, "bbox": bb})
                det_idx = int(row[7]) if len(row) > 7 else -1
                if 0 <= det_idx < len(embs):
                    raw_track_embs[tid][f_idx] = embs[det_idx].astype(np.float32)

        obs_map = extract_isolated_torso_obs(frame, turf_mask, tracked_bodies, iou_thresh=0.10)
        for tb in tracked_bodies:
            tid = tb["tid"]
            o = obs_map[tid]
            raw_track_history[tid].append((f_idx, tb["bbox"], o["kit"]))
            isolated_obs_by_tid[tid][f_idx] = {"kit": o["kit"], "is_isolated": o["is_isolated"], "max_peer_iou": o["max_peer_iou"]}
            if o["hist"] is not None:
                raw_track_hists[tid][f_idx] = o["hist"]

        if max_area_ratio > 0.08:
            cut_frame = f_idx
            print(f"[Cloud Extract] Close-up cut @ frame {f_idx} ({f_idx/fps:.1f}s)")
            break

    cap.release()

    out_cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_cache_path, "wb") as fh:
        pickle.dump(
            {
                "fps": fps,
                "w_img": w_img,
                "h_img": h_img,
                "stride": stride,
                "cut_frame": cut_frame,
                "player_tracker": "boxmot_gpu",
                "raw_track_history": dict(raw_track_history),
                "raw_track_hists": {k: dict(v) for k, v in raw_track_hists.items()},
                "raw_track_embs": {k: dict(v) for k, v in raw_track_embs.items()},
                "isolated_obs_by_tid": {k: dict(v) for k, v in isolated_obs_by_tid.items()},
                "cum_pan": cum_pan,
                "raw_ball_candidates": raw_ball_candidates,
                "pitch_top_profiles": pitch_top_profiles,
                "ext_stats": {"wasb_triplets": triplets_run, "w_img": w_img, "h_img": h_img, "backend": f"wasb_{device}"},
            },
            fh,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    print(f"[Cloud Extract] Saved portable cache -> {out_cache_path} in {time.time()-t0:.1f}s ({len(raw_track_history)} tracks, {triplets_run} WASB triplets)")
    return out_cache_path


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--video", required=True)
    p.add_argument("--out", default="pass12_cache.pkl")
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--max-seconds", type=float, default=None)
    p.add_argument("--wasb-conf", type=float, default=0.12)
    args = p.parse_args()
    extract_on_gpu(args.video, Path(args.out), args.stride, args.max_seconds, args.wasb_conf)
