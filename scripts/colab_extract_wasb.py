"""
Self-Contained Free Google Colab / Kaggle T4 GPU Extractor for WASB-SBDT (3-Frame Temporal Soccer Ball).

Runs `nttcom/WASB-SBDT` (`wasb_soccer_best.pth.tar`, strict=True verified) in FP16 on a T4 GPU
(~30s for an 83.5s 1080p clip) and exports `wasb_ball.json` in the exact schema expected by:
    python vision_pipeline/full_clip_tracker_sync.py --ball-json wasb_ball.json

Usage on Google Colab / Kaggle (T4 GPU runtime):
    !pip -q install gdown opencv-python-headless scipy
    !python colab_extract_wasb.py --video /content/match_clip.mp4 --out /content/wasb_ball.json --stride 1
"""

from __future__ import annotations

import argparse
from collections import deque
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Dict, List, Optional

import cv2
import numpy as np

WASB_SOCCER_GDRIVE_ID = "1pg0MpMtKZ6ziYEr4oyfKYPOO3hjLw94l"
BN_MOMENTUM = 0.1


def _ensure_deps() -> None:
    for pkg, imp in [("gdown", "gdown"), ("scipy", "scipy")]:
        try:
            __import__(imp)
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])


def _decode_peaks(
    heatmap: np.ndarray,
    orig_w: int,
    orig_h: int,
    crop_y0: int,
    crop_y1: int,
    conf_thresh: float = 0.15,
    max_peaks: int = 5,
    x_offset_px: float = 0.0,
    tile_w_px: Optional[float] = None,
) -> List[Dict[str, float]]:
    from scipy.ndimage import maximum_filter

    hm = np.asarray(heatmap, dtype=np.float32)
    if hm.max() > 1.0 + 1e-4 or hm.min() < -1e-4:
        hm = 1.0 / (1.0 + np.exp(-np.clip(hm, -20.0, 20.0)))
    hm_h, hm_w = hm.shape[:2]
    local_max = maximum_filter(hm, size=7)
    ys, xs = np.where((hm == local_max) & (hm >= conf_thresh))
    span_w = float(tile_w_px) if tile_w_px is not None else float(orig_w)
    span_h = float(max(1, crop_y1 - crop_y0))
    peaks: List[Dict[str, float]] = []
    for y_i, x_i in zip(ys, xs):
        px = float(x_offset_px) + (float(x_i) + 0.5) * (span_w / float(hm_w))
        py = float(crop_y0) + (float(y_i) + 0.5) * (span_h / float(hm_h))
        peaks.append({"x": round(px, 2), "y": round(py, 2), "conf": round(float(hm[y_i, x_i]), 4)})
    peaks.sort(key=lambda d: d["conf"], reverse=True)
    return peaks[:max_peaks]


def _dedupe_peaks(peaks: List[Dict[str, float]], dist_px: float = 14.0, max_peaks: int = 6) -> List[Dict[str, float]]:
    peaks_sorted = sorted(peaks, key=lambda d: d["conf"], reverse=True)
    kept: List[Dict[str, float]] = []
    for p in peaks_sorted:
        if any(((p["x"] - k["x"]) ** 2 + (p["y"] - k["y"]) ** 2) ** 0.5 < dist_px for k in kept):
            continue
        kept.append(p)
        if len(kept) >= max_peaks:
            break
    return kept


def _build_wasb_model():
    """Imports WASBHRNet from repo if present, else clones official nttcom/WASB-SBDT HRNet definition."""
    try:
        from vision_pipeline.ball_detector_wasb import WASB_HRNET_CFG, WASBHRNet

        return WASBHRNet(WASB_HRNET_CFG)
    except ImportError:
        repo_dir = Path("WASB-SBDT")
        if not repo_dir.is_dir():
            subprocess.check_call(["git", "clone", "--depth", "1", "https://github.com/nttcom/WASB-SBDT.git", str(repo_dir)])
        sys.path.insert(0, str(repo_dir / "src"))
        from models.hrnet import HRNet  # type: ignore

        cfg = {
            "frames_in": 3,
            "frames_out": 3,
            "out_scales": [0],
            "MODEL": {
                "EXTRA": {
                    "FINAL_CONV_KERNEL": 1,
                    "PRETRAINED_LAYERS": ["*"],
                    "STEM": {"INPLANES": 64, "STRIDES": [1, 1]},
                    "STAGE1": {"NUM_MODULES": 1, "NUM_BRANCHES": 1, "BLOCK": "BOTTLENECK", "NUM_BLOCKS": [1], "NUM_CHANNELS": [32], "FUSE_METHOD": "SUM"},
                    "STAGE2": {"NUM_MODULES": 1, "NUM_BRANCHES": 2, "BLOCK": "BASIC", "NUM_BLOCKS": [2, 2], "NUM_CHANNELS": [16, 32], "FUSE_METHOD": "SUM"},
                    "STAGE3": {"NUM_MODULES": 1, "NUM_BRANCHES": 3, "BLOCK": "BASIC", "NUM_BLOCKS": [2, 2, 2], "NUM_CHANNELS": [16, 32, 64], "FUSE_METHOD": "SUM"},
                    "STAGE4": {"NUM_MODULES": 1, "NUM_BRANCHES": 4, "BLOCK": "BASIC", "NUM_BLOCKS": [2, 2, 2, 2], "NUM_CHANNELS": [16, 32, 64, 128], "FUSE_METHOD": "SUM"},
                    "DECONV": {"NUM_DECONVS": 0, "KERNEL_SIZES": [], "NUM_BASIC_BLOCKS": 2},
                }
            },
        }
        return HRNet(cfg)


def extract_wasb_json(
    video_path: str,
    out_json_path: Path,
    stride: int = 1,
    conf_thresh: float = 0.15,
    two_tile_wide: bool = True,
    max_seconds: Optional[float] = None,
) -> Path:
    import gdown
    import torch

    _ensure_deps()
    t0 = time.time()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    use_fp16 = device.startswith("cuda")

    weights_dir = Path("models")
    weights_dir.mkdir(exist_ok=True)
    ckpt_path = weights_dir / "wasb_soccer_best.pth.tar"
    if not ckpt_path.is_file():
        print("[WASB Colab] Downloading wasb_soccer_best.pth.tar...")
        gdown.download(f"https://drive.google.com/uc?id={WASB_SOCCER_GDRIVE_ID}", str(ckpt_path), quiet=False)

    model = _build_wasb_model().to(device)
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    sd = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
    model.load_state_dict(sd, strict=True)
    model.eval()
    print(f"[WASB Colab] Loaded strict=True weights on {device} (fp16={use_fp16})")

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

    def prep_crop(img_bgr: np.ndarray) -> np.ndarray:
        r = cv2.resize(img_bgr, (512, 288), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(r, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return (np.transpose(rgb, (2, 0, 1)) - mean) / std

    cap = cv2.VideoCapture(video_path)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if max_seconds is not None and max_seconds > 0:
        total_frames = min(total_frames, int(max_seconds * fps))
    w_img = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
    h_img = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080
    # Crop dynamic pitch band [12%, 88%] to exclude scorebugs/crowd/media bar
    crop_y0 = int(round(0.12 * h_img))
    crop_y1 = int(round(0.88 * h_img))
    # 2 overlapping horizontal tiles preserve far-side 10px ball resolution on 1080p wide shots
    tile_w = int(round(0.58 * w_img))
    tile_x1 = max(0, w_img - tile_w)

    ring_full: deque = deque(maxlen=3)
    ring_l: deque = deque(maxlen=3)
    ring_r: deque = deque(maxlen=3)
    frames_out: Dict[str, List[Dict[str, float]]] = {}
    inferred = 0

    def run_stack(r_buf: deque) -> np.ndarray:
        arr = np.concatenate([r_buf[0][1], r_buf[1][1], r_buf[2][1]], axis=0)[None, ...].astype(np.float32)
        t_in = torch.from_numpy(arr).to(device)
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_fp16):
            hm = model(t_in)
            if isinstance(hm, (list, tuple)):
                hm = hm[0]
            return hm.float().cpu().numpy()[0, 1]

    for f_idx in range(total_frames):
        ok, frame = cap.read()
        if not ok:
            break
        band = frame[crop_y0:crop_y1, :]
        ring_full.append((f_idx, prep_crop(band)))
        if two_tile_wide:
            ring_l.append((f_idx, prep_crop(band[:, :tile_w])))
            ring_r.append((f_idx, prep_crop(band[:, tile_x1:])))

        if len(ring_full) == 3:
            cf = int(ring_full[1][0])
            if cf % max(1, stride) == 0:
                p_all = _decode_peaks(run_stack(ring_full), w_img, h_img, crop_y0, crop_y1, conf_thresh, 5)
                if two_tile_wide:
                    p_all.extend(_decode_peaks(run_stack(ring_l), w_img, h_img, crop_y0, crop_y1, conf_thresh, 4, 0.0, float(tile_w)))
                    p_all.extend(_decode_peaks(run_stack(ring_r), w_img, h_img, crop_y0, crop_y1, conf_thresh, 4, float(tile_x1), float(w_img - tile_x1)))
                frames_out[str(cf)] = _dedupe_peaks(p_all, dist_px=14.0, max_peaks=6)
                inferred += 1

    cap.release()
    payload = {"video_fps": round(fps, 3), "frames": frames_out}
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    out_json_path.write_text(json.dumps(payload), encoding="utf-8")
    hit_frames = sum(1 for v in frames_out.values() if v)
    print(f"[WASB Colab] Done in {time.time() - t0:.1f}s -> {out_json_path} ({hit_frames}/{inferred} frames w/ >=1 peak)")
    print(
        "\n[WASB Colab] Next step — download the JSON and run locally:\n"
        f"  python vision_pipeline/full_clip_tracker_sync.py "
        f"--video <raw_clip.mp4> --whoscored <whoscored_raw.json> "
        f"--start-sec <clip_start_sec> --stride 2 "
        f"--ball-json {out_json_path.name} --out output/run_wasb"
    )
    return out_json_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default="wasb_ball.json")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--conf", type=float, default=0.15)
    ap.add_argument("--no-tiles", action="store_true", help="Disable 2-tile horizontal high-res pass")
    ap.add_argument("--max-seconds", type=float, default=None)
    args = ap.parse_args()
    extract_wasb_json(args.video, Path(args.out), args.stride, args.conf, not args.no_tiles, args.max_seconds)
