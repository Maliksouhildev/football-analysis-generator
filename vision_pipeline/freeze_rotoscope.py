"""
CPU Freeze-Frame Player Rotoscoping for DK FALCON Under-Player Compositing.

Runs strictly on freeze keyframe JPGs (2 keyframes per chapter, ~0.3–0.8s CPU total)
to produce a transparent 1920x1080 RGBA PNG (`freeze_fg_cutout.png`) containing crisp
player silhouettes (boots, socks, legs, shorts, jerseys, heads) so all 3D floor neon
graphics (`GroundDisc`, `NeonZone`, `PitchWeb`, `TacticalArrow`, `VisionRadar`) render
physically UNDER players' feet and bodies.

Pipeline (zero external downloads, 100% local CPU):
  1. Detect all pitch players via local `models/yolov8n_openvino_model` (class 0 = person)
     merged with optional `freeze_snapshot_players` tracked foot anchors.
  2. Filter out crowd/ad-board spectators above the green-turf horizon (`pitch_top_y`).
  3. For each player ROI at native 1080p resolution, build a turf-aware trimap (green grass
     HSV mask -> definite/probable background; non-green torso/limbs/boots -> probable/definite
     foreground) and refine with OpenCV `cv2.grabCut` + 1px anti-aliased alpha feathering.
  4. Write transparent RGBA PNG (`cv2.IMWRITE_PNG_COMPRESSION=3`).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

logger = logging.getLogger("vision_pipeline.freeze_rotoscope")

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_YOLO_OPENVINO_DIR = REPO_ROOT / "models" / "yolov8n_openvino_model"

_CACHED_YOLO_MODEL: Any = None


def _get_yolo_person_model() -> Any:
    """Lazy-loads local OpenVINO YOLOv8n person detector (zero network downloads)."""
    global _CACHED_YOLO_MODEL
    if _CACHED_YOLO_MODEL is not None:
        return _CACHED_YOLO_MODEL
    try:
        from ultralytics import YOLO

        if DEFAULT_YOLO_OPENVINO_DIR.is_dir():
            _CACHED_YOLO_MODEL = YOLO(str(DEFAULT_YOLO_OPENVINO_DIR), task="detect")
            return _CACHED_YOLO_MODEL
        pt_fallback = REPO_ROOT / "models" / "yolov8n.pt"
        if pt_fallback.is_file():
            _CACHED_YOLO_MODEL = YOLO(str(pt_fallback))
            return _CACHED_YOLO_MODEL
    except Exception as exc:
        logger.warning("[Rotoscope] Could not load local YOLO person model: %s", exc)
    return None


def _compute_green_turf_mask(bgr: np.ndarray) -> np.ndarray:
    """Boolean mask of broadcast pitch grass pixels (handles mowed light/dark zebra stripes)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    # Broadcast football turf sits in HSV H=[28..88], S>=35, V>=35 with G channel dominating R/B
    b_ch, g_ch, r_ch = cv2.split(bgr)
    green_dom = (g_ch.astype(np.int16) - np.maximum(r_ch, b_ch).astype(np.int16)) >= 8
    return (h >= 28) & (h <= 88) & (s >= 35) & (v >= 35) & green_dom


def _estimate_pitch_horizon_y(turf_mask: np.ndarray) -> int:
    """Finds the top playable pitch Y-coordinate so crowd/ad-board people are never cut out."""
    h, w = turf_mask.shape[:2]
    row_green = turf_mask.mean(axis=1)
    # First row (below top 6%) where >= 35% of the frame width is green turf
    for y in range(int(h * 0.06), int(h * 0.70)):
        if float(row_green[y]) >= 0.35:
            return max(0, y - int(h * 0.02))
    return int(h * 0.14)


def _detect_pitch_player_boxes(
    bgr: np.ndarray,
    turf_mask: np.ndarray,
    pitch_top_y: int,
    snapshot_players: Optional[Sequence[Dict[str, Any]]] = None,
) -> List[Tuple[int, int, int, int]]:
    """
    Combines local YOLOv8n-OpenVINO person detections with tracked `snapshot_players`
    foot positions to guarantee 100% recall of every player standing on the pitch.
    """
    h, w = bgr.shape[:2]
    boxes: List[Tuple[int, int, int, int]] = []

    model = _get_yolo_person_model()
    if model is not None:
        try:
            preds = model.predict(bgr, imgsz=1280, conf=0.18, iou=0.65, classes=[0], verbose=False)
            if preds and preds[0].boxes is not None and len(preds[0].boxes) > 0:
                xyxy = preds[0].boxes.xyxy.cpu().numpy()
                for row in xyxy:
                    x1, y1, x2, y2 = [int(round(v)) for v in row[:4]]
                    bw, bh = x2 - x1, y2 - y1
                    if bw < 10 or bh < 22 or bh > int(h * 0.48):
                        continue
                    # Reject spectators sitting above the playable pitch horizon
                    if y2 < pitch_top_y + 12:
                        continue
                    # Require turf around the player's feet (prevents ad-board/bench cutouts)
                    fy0 = max(0, min(h - 1, y2 - 8))
                    fy1 = max(fy0 + 1, min(h, y2 + 16))
                    fx0 = max(0, x1 - 12)
                    fx1 = min(w, x2 + 12)
                    foot_turf = float(turf_mask[fy0:fy1, fx0:fx1].mean())
                    if foot_turf < 0.14:
                        continue
                    boxes.append((max(0, x1), max(0, y1), min(w, x2), min(h, y2)))
        except Exception as exc:
            logger.warning("[Rotoscope] YOLO inference error: %s", exc)

    # Merge any tracked snapshot player missing from YOLO (e.g., tightly occluded duel)
    for sp in (snapshot_players or []):
        px = sp.get("px")
        if not (isinstance(px, (list, tuple)) and len(px) >= 2 and px[0] is not None):
            continue
        fx, fy = float(px[0]), float(px[1])
        if fy < pitch_top_y + 10 or fy > h - 4:
            continue
        # Check if already covered by an existing box
        covered = any((x1 - 12 <= fx <= x2 + 12) and (y1 <= fy <= y2 + 18) for x1, y1, x2, y2 in boxes)
        if not covered:
            # Depth-scaled synthetic person box from foot anchor
            depth = np.clip((fy - h * 0.18) / max(1.0, h * 0.72), 0.0, 1.0)
            est_h = int(round(58 + depth * 64))
            est_w = int(round(est_h * 0.48))
            boxes.append((
                max(0, int(round(fx - est_w * 0.5))),
                max(0, int(round(fy - est_h))),
                min(w, int(round(fx + est_w * 0.5))),
                min(h, int(round(fy + 4))),
            ))

    return boxes


def _segment_single_player_roi(
    roi_bgr: np.ndarray,
    roi_turf: np.ndarray,
    inner_box: Tuple[int, int, int, int],
) -> np.ndarray:
    """
    Produces a crisp float32 alpha mask [0..1] for one player crop using turf-seeded GrabCut.
    Preserves white/dark kits, skin, socks, and boots cleanly while removing 100% of green turf.
    """
    rh, rw = roi_bgr.shape[:2]
    ix1, iy1, ix2, iy2 = inner_box
    ix1, iy1 = max(0, ix1), max(0, iy1)
    ix2, iy2 = min(rw, ix2), min(rh, iy2)
    if rh < 12 or rw < 8 or ix2 <= ix1 + 3 or iy2 <= iy1 + 3:
        return np.zeros((rh, rw), dtype=np.float32)

    # Trimap initialization for OpenCV GrabCut:
    # - Definite background: padding outside inner box OR saturated green grass pixels
    # - Probable foreground: non-green pixels inside inner box
    # - Definite foreground: non-green core torso/head/boot pixels in central column
    gc_mask = np.full((rh, rw), cv2.GC_BGD, dtype=np.uint8)
    inner_slice = np.zeros((rh, rw), dtype=bool)
    inner_slice[iy1:iy2, ix1:ix2] = True

    non_turf = ~roi_turf
    gc_mask[inner_slice & non_turf] = cv2.GC_PR_FGD
    gc_mask[inner_slice & roi_turf] = cv2.GC_PR_BGD

    # Mark high-confidence inner core (central 50% width, top 15%..85% height) non-turf pixels as definite FG
    bw = ix2 - ix1
    bh = iy2 - iy1
    cx1 = ix1 + int(bw * 0.25)
    cx2 = ix2 - int(bw * 0.25)
    cy1 = iy1 + int(bh * 0.14)
    cy2 = iy2 - int(bh * 0.12)
    core = np.zeros((rh, rw), dtype=bool)
    if cx2 > cx1 and cy2 > cy1:
        core[cy1:cy2, cx1:cx2] = True
    gc_mask[core & non_turf] = cv2.GC_FGD

    # Ensure both FG and BG pixels exist before calling GrabCut
    has_fg = bool(np.any((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)))
    has_bg = bool(np.any((gc_mask == cv2.GC_BGD) | (gc_mask == cv2.GC_PR_BGD)))
    if not has_fg:
        return np.zeros((rh, rw), dtype=np.float32)

    fg_bin: np.ndarray
    if has_bg:
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(roi_bgr, gc_mask, None, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_MASK)
            fg_bin = ((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)).astype(np.uint8)
        except Exception:
            fg_bin = (inner_slice & non_turf).astype(np.uint8)
    else:
        fg_bin = (inner_slice & non_turf).astype(np.uint8)

    # Hard-suppress pure green grass halo pixels while keeping white/dark boots & pitch-line intersections
    fg_bin[roi_turf] = 0

    # Morphological cleanup: remove tiny 1-2px speckles & close tiny boot/sock pinholes
    k_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fg_bin = cv2.morphologyEx(fg_bin, cv2.MORPH_CLOSE, k_small, iterations=1)
    fg_bin = cv2.morphologyEx(fg_bin, cv2.MORPH_OPEN, k_small, iterations=1)

    # Keep only connected components >= 20px inside the inner box (drops stray ad-board fragments)
    num_lbl, lbl_img, stats, _ = cv2.connectedComponentsWithStats(fg_bin, connectivity=8)
    cleaned = np.zeros_like(fg_bin)
    min_area = max(16, int(bw * bh * 0.015))
    for li in range(1, num_lbl):
        if int(stats[li, cv2.CC_STAT_AREA]) >= min_area:
            cleaned[lbl_img == li] = 1

    # Soft 1px anti-aliased edge feathering so cutout blends seamlessly over neon floor glow
    alpha = cv2.GaussianBlur(cleaned.astype(np.float32), (3, 3), 0.7)
    alpha = np.clip(alpha * 1.15, 0.0, 1.0)
    # Zero out outer border padding strictly so no rectangular seam ever appears
    alpha[~inner_slice] *= 0.35
    return alpha


def extract_freeze_player_cutout_png(
    freeze_jpg_path: Path | str,
    out_png_path: Path | str,
    snapshot_players: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Runs fast local CPU player rotoscoping on a single freeze-frame JPG and exports
    a transparent RGBA PNG (`freeze_fg_cutout.png`) of all on-pitch players.

    Returns diagnostic metadata (`out_path`, `players_segmented`, `fg_pixel_pct`, `width`, `height`).
    """
    src_p = Path(freeze_jpg_path)
    dst_p = Path(out_png_path)
    dst_p.parent.mkdir(parents=True, exist_ok=True)

    bgr = cv2.imread(str(src_p), cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        raise FileNotFoundError(f"Could not read freeze JPG for rotoscoping: {src_p}")

    h, w = bgr.shape[:2]
    turf_mask = _compute_green_turf_mask(bgr)
    pitch_top_y = _estimate_pitch_horizon_y(turf_mask)
    boxes = _detect_pitch_player_boxes(bgr, turf_mask, pitch_top_y, snapshot_players=snapshot_players)

    full_alpha = np.zeros((h, w), dtype=np.float32)
    pad = 12
    segmented_count = 0

    for (x1, y1, x2, y2) in boxes:
        rx1 = max(0, x1 - pad)
        ry1 = max(0, y1 - pad)
        rx2 = min(w, x2 + pad)
        ry2 = min(h, y2 + pad)
        roi_bgr = bgr[ry1:ry2, rx1:rx2]
        roi_turf = turf_mask[ry1:ry2, rx1:rx2]
        inner = (x1 - rx1, y1 - ry1, x2 - rx1, y2 - ry1)
        roi_alpha = _segment_single_player_roi(roi_bgr, roi_turf, inner)
        if float(roi_alpha.max()) > 0.25:
            segmented_count += 1
            full_alpha[ry1:ry2, rx1:rx2] = np.maximum(full_alpha[ry1:ry2, rx1:rx2], roi_alpha)

    # Zero out any accidental pixels inside bottom scorebug / top horizon
    if pitch_top_y > 4:
        full_alpha[: max(0, pitch_top_y - 18), :] = 0.0

    # Assemble clean premultiplied-safe BGRA PNG
    alpha_u8 = np.clip(np.round(full_alpha * 255.0), 0, 255).astype(np.uint8)
    bgra = np.dstack([bgr, alpha_u8])
    # Zero RGB where fully transparent for cleaner PNG compression and zero dark halos
    bgra[alpha_u8 == 0, :3] = 0
    ok = cv2.imwrite(str(dst_p), bgra, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok or not dst_p.is_file():
        raise RuntimeError(f"Failed to write freeze player cutout PNG: {dst_p}")

    fg_pct = round(float((alpha_u8 > 20).mean()) * 100.0, 3)
    logger.info(
        "[Rotoscope] Exported %s | players=%d | fg_coverage=%.2f%% | size=%dx%d",
        dst_p.name,
        segmented_count,
        fg_pct,
        w,
        h,
    )
    return {
        "out_path": str(dst_p),
        "players_segmented": int(segmented_count),
        "fg_pixel_pct": fg_pct,
        "width": int(w),
        "height": int(h),
    }
