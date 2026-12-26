"""
Isolated-Frame Team / Goalkeeper / Referee Classifier + Cross-Team Flip Splitter.

Eliminates per-track team flashing and cross-team identity swaps (e.g., REA track jumping onto
a crossing BAR player):
  1. Computes pairwise IoU across all detections in each frame and samples jersey color
     ONLY on isolated frames (`max_peer_iou < 0.10`), strictly inside the center torso crop
     (`x: 25%..75%, y: 20%..55%`) with green grass pixels masked out via `turf_mask`.
  2. Detects mid-track cross-team kit flips (3-frame sliding confirmation over isolated frames)
     and splits the track immediately at the highest-overlap crossing frame between them.
  3. Assigns ONE immutable track-level kit/role (`BAR`, `REA`, `GK_BAR`, `GK_REA`, `REF`) per
     resulting track via majority vote over isolated frames, guaranteeing 0 per-track team flashes
     and separating GKs cleanly from outfield players.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


def compute_bbox_iou(b1: List[float], b2: List[float]) -> float:
    ix1 = max(b1[0], b2[0])
    iy1 = max(b1[1], b2[1])
    ix2 = min(b1[2], b2[2])
    iy2 = min(b1[3], b2[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    a1 = max(1.0, (b1[2] - b1[0]) * (b1[3] - b1[1]))
    a2 = max(1.0, (b2[2] - b2[0]) * (b2[3] - b2[1]))
    return inter / max(1.0, a1 + a2 - inter)


def classify_torso_center_crop(
    frame: np.ndarray,
    turf_mask: np.ndarray,
    bbox: List[float],
    pitch_top_profile: Optional[np.ndarray] = None,
) -> Tuple[str, Optional[np.ndarray], Tuple[float, float, float]]:
    """
    Samples strictly the center torso crop (`x: 25%..75%, y: 20%..55%` of bbox), masking out
    green pitch pixels via `turf_mask` before computing median Lab, HSV, BGR, and 16x8 HSV hist.
    Returns `(kit_bucket, norm_hsv_hist_128, median_lab)`.
    """
    h_img, w_img = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)

    tx1 = max(0, int(x1 + 0.25 * bw))
    tx2 = min(w_img, int(x2 - 0.25 * bw))
    ty1 = max(0, int(y1 + 0.20 * bh))
    ty2 = min(h_img, int(y1 + 0.55 * bh))
    if tx2 <= tx1 + 1 or ty2 <= ty1 + 1:
        return "DARK", None, (50.0, 128.0, 128.0)

    patch = frame[ty1:ty2, tx1:tx2]
    if patch.size == 0:
        return "DARK", None, (50.0, 128.0, 128.0)

    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB)

    # Exclude background green turf pixels inside thin player boxes
    turf_crop = turf_mask[ty1:ty2, tx1:tx2]
    fg_mask = (turf_crop == 0)
    if int(np.count_nonzero(fg_mask)) >= 12:
        bgr_px = patch[fg_mask]
        hsv_px = hsv[fg_mask]
        lab_px = lab[fg_mask]
        hist_mask = fg_mask.astype(np.uint8) * 255
    else:
        bgr_px = patch.reshape(-1, 3)
        hsv_px = hsv.reshape(-1, 3)
        lab_px = lab.reshape(-1, 3)
        hist_mask = None

    med_b = float(np.median(bgr_px[:, 0]))
    med_g = float(np.median(bgr_px[:, 1]))
    med_r = float(np.median(bgr_px[:, 2]))
    med_h = float(np.median(hsv_px[:, 0]))
    med_s = float(np.median(hsv_px[:, 1]))
    med_v = float(np.median(hsv_px[:, 2]))
    med_lab = (
        float(np.median(lab_px[:, 0])),
        float(np.median(lab_px[:, 1])),
        float(np.median(lab_px[:, 2])),
    )

    hist = cv2.calcHist([hsv], [0, 1], hist_mask, [16, 8], [0, 180, 0, 256]).flatten().astype(np.float32)
    h_norm = float(np.linalg.norm(hist))
    norm_hist = (hist / h_norm) if h_norm > 1e-6 else None

    # 1. White / light outfield kit (high luminance, low saturation)
    if med_v > 148 and med_s < 68 and med_lab[0] > 145:
        return "LIGHT", norm_hist, med_lab

    # 2. Referee / Assistant Referee (cyan/sky-blue or bright referee yellow, or linesman above top touchline)
    if (
        (med_b - med_r > 28 and med_g > 120 and med_b > 135)
        or (82 <= med_h <= 104 and med_s > 85 and med_v > 130)
        or (20 <= med_h <= 38 and med_s > 120 and med_v > 150)
    ):
        return "REF", norm_hist, med_lab

    # 3. Goalkeeper distinct high-brightness / high-saturation non-outfield kit (neon-green, orange, hot-pink)
    # Note: because turf_mask was excluded, true neon-green GK shirts remain bright (V > 145, G > 145)!
    if (
        (med_g - med_r > 22 and med_g - med_b > 14 and med_g > 145 and med_v > 145)
        or (40 <= med_h <= 80 and med_s > 80 and med_v > 145)
        or (6 <= med_h <= 18 and med_s > 140 and med_v > 160)
        or (142 <= med_h <= 168 and med_s > 115 and med_v > 145)
    ):
        return "GK", norm_hist, med_lab

    # Linesman / assistant referee standing along top touchline apron (hugging pitch_top_profile)
    fy = min(h_img - 1, int(y2))
    fx = min(w_img - 1, max(0, int((x1 + x2) / 2.0)))
    if pitch_top_profile is not None and len(pitch_top_profile) > 0:
        idx_p = int(round(max(0.0, min(1.0, fx / max(1.0, float(w_img)))) * (len(pitch_top_profile) - 1)))
        top_y_p = float(pitch_top_profile[idx_p])
        # Sideline official's feet hug [-18, +16]px of the top playable grass line
        if (top_y_p - 18.0) <= y2 <= (top_y_p + 16.0) and y1 < (top_y_p - 12.0):
            return "REF", norm_hist, med_lab
    turf_above = int(np.sum(turf_mask[max(0, int(y1)):fy, max(0, fx - 10):min(w_img, fx + 10)] > 0))
    if y1 < 175 and turf_above < 60:
        return "REF", norm_hist, med_lab

    return "DARK", norm_hist, med_lab


def extract_isolated_torso_obs(
    frame: np.ndarray,
    turf_mask: np.ndarray,
    tracked_bodies: List[Dict[str, Any]],
    iou_thresh: float = 0.10,
    pitch_top_profile: Optional[np.ndarray] = None,
) -> Dict[int, Dict[str, Any]]:
    """
    Extracts torso kit bucket, histogram, Lab color, and isolation flag (`max_peer_iou < 0.10`)
    for every tracked body in `tracked_bodies` (`[{tid, bbox}]`).
    """
    n = len(tracked_bodies)
    out: Dict[int, Dict[str, Any]] = {}
    for i in range(n):
        tid = int(tracked_bodies[i]["tid"])
        bi = tracked_bodies[i]["bbox"]
        max_iou = 0.0
        for j in range(n):
            if i == j:
                continue
            iou = compute_bbox_iou(bi, tracked_bodies[j]["bbox"])
            if iou > max_iou:
                max_iou = iou
        is_iso = max_iou < iou_thresh
        kb, hist, lab = classify_torso_center_crop(frame, turf_mask, bi, pitch_top_profile=pitch_top_profile)
        out[tid] = {
            "kit": kb,
            "hist": hist,
            "lab": lab,
            "is_isolated": is_iso,
            "max_peer_iou": float(max_iou),
        }
    return out


def split_cross_team_flips_and_assign_roles(
    track_history: Dict[int, List[Tuple[int, List[float], str]]],
    isolated_obs_by_tid: Dict[int, Dict[int, Dict[str, Any]]],
    track_hists: Optional[Dict[int, Dict[int, np.ndarray]]] = None,
    track_embs: Optional[Dict[int, Dict[int, np.ndarray]]] = None,
    confirm_window: int = 3,
    min_overlap_iou: float = 0.08,
    reid_drop_thresh: float = 0.70,
) -> Tuple[
    Dict[int, List[Tuple[int, List[float], str]]],
    Dict[int, Dict[int, np.ndarray]],
    Dict[int, Dict[int, np.ndarray]],
    Dict[int, str],
    int,
]:
    """
    Scans every track's isolated-frame kit observations (`is_isolated == True`):
      - If a track's confirmed isolated kit flips across teams/roles (`LIGHT` <-> `DARK` or
        `OUTFIELD` <-> `GK`/`REF`) for >= `confirm_window` consecutive isolated frames AND
        either a real peer overlap (`max_peer_iou >= min_overlap_iou`) occurred during the
        transition OR OSNet ReID cosine similarity dropped below `reid_drop_thresh`,
        splits the track immediately at the highest-peer-IoU crossing frame into distinct IDs.
        (Zero-overlap lighting/shadow jitter on an isolated player is ignored!)
      - Assigns ONE immutable track-level kit bucket (`LIGHT`, `DARK`, `GK`, `REF`) per resulting
        track by majority vote over its isolated frames, guaranteeing 0 per-track team flashes!
    """
    in_hists = track_hists or {}
    in_embs = track_embs or {}

    new_history: Dict[int, List[Tuple[int, List[float], str]]] = {}
    new_hists: Dict[int, Dict[int, np.ndarray]] = defaultdict(dict)
    new_embs: Dict[int, Dict[int, np.ndarray]] = defaultdict(dict)
    track_kit_bucket: Dict[int, str] = {}
    flip_splits = 0

    next_tid = (max(track_history.keys()) + 5000) if track_history else 50000

    for orig_tid, hist in track_history.items():
        if not hist:
            continue
        hist_sorted = sorted(hist, key=lambda x: x[0])
        obs_map = isolated_obs_by_tid.get(orig_tid, {})
        emb_map = in_embs.get(orig_tid, {})

        # Collect chronologically ordered isolated observations
        iso_seq: List[Tuple[int, str]] = [
            (f, obs_map[f]["kit"])
            for f, _, _ in hist_sorted
            if f in obs_map and obs_map[f].get("is_isolated", False)
        ]

        # Detect confirmed kit regime flips over isolated frames
        split_frames: List[int] = []
        if len(iso_seq) >= confirm_window * 2:
            cur_kit = Counter(k for _, k in iso_seq[:confirm_window]).most_common(1)[0][0]
            last_old_f = iso_seq[confirm_window - 1][0]
            streak_kit: Optional[str] = None
            streak_cnt = 0
            streak_start_f = -1

            for f_obs, k_obs in iso_seq[confirm_window:]:
                if k_obs == cur_kit:
                    last_old_f = f_obs
                    streak_kit = None
                    streak_cnt = 0
                else:
                    if k_obs == streak_kit:
                        streak_cnt += 1
                    else:
                        streak_kit = k_obs
                        streak_cnt = 1
                        streak_start_f = f_obs

                    if streak_cnt >= confirm_window:
                        # Find highest peer IoU in [last_old_f - 4, streak_start_f + 4]
                        best_split_f = (last_old_f + streak_start_f) // 2
                        best_iou = 0.0
                        for f_cand, _, _ in hist_sorted:
                            if (last_old_f - 4) <= f_cand <= (streak_start_f + 4):
                                p_iou = float(obs_map.get(f_cand, {}).get("max_peer_iou", 0.0))
                                if p_iou > best_iou:
                                    best_iou = p_iou
                                    best_split_f = f_cand

                        # Verify real cross-team swap: require peer overlap OR OSNet ReID drop
                        reid_dropped = False
                        if emb_map:
                            pre_e = [emb_map[f] for f, k in iso_seq if f <= last_old_f and k == cur_kit and f in emb_map][-4:]
                            post_e = [emb_map[f] for f, k in iso_seq if f >= streak_start_f and k == k_obs and f in emb_map][:4]
                            if pre_e and post_e:
                                m_pre = np.mean(np.stack(pre_e, axis=0), axis=0)
                                m_post = np.mean(np.stack(post_e, axis=0), axis=0)
                                n_pre = float(np.linalg.norm(m_pre))
                                n_post = float(np.linalg.norm(m_post))
                                if n_pre > 1e-6 and n_post > 1e-6:
                                    cos_e = float(np.dot(m_pre / n_pre, m_post / n_post))
                                    reid_dropped = cos_e < reid_drop_thresh

                        if best_iou >= min_overlap_iou or reid_dropped:
                            split_frames.append(best_split_f)
                            flip_splits += 1
                            cur_kit = k_obs
                            last_old_f = f_obs
                        streak_kit = None
                        streak_cnt = 0

        boundaries = [-1] + split_frames + [10**9]
        for seg_idx in range(len(boundaries) - 1):
            lo, hi = boundaries[seg_idx], boundaries[seg_idx + 1]
            seg_items = [item for item in hist_sorted if lo < item[0] <= hi]
            if not seg_items:
                continue

            seg_tid = orig_tid if seg_idx == 0 else next_tid
            if seg_idx > 0:
                next_tid += 1

            # Immutable majority vote strictly over isolated frames of this segment
            seg_iso_kits = [
                obs_map[f]["kit"]
                for f, _, _ in seg_items
                if f in obs_map and obs_map[f].get("is_isolated", False)
            ]
            if seg_iso_kits:
                imm_kit = Counter(seg_iso_kits).most_common(1)[0][0]
            else:
                seg_all_kits = [obs_map[f]["kit"] if f in obs_map else kb for f, _, kb in seg_items]
                imm_kit = Counter(seg_all_kits).most_common(1)[0][0]

            # Stamp the single immutable kit onto every frame of this segment -> 0 team flashing!
            new_history[seg_tid] = [(f, bbox, imm_kit) for f, bbox, _ in seg_items]
            track_kit_bucket[seg_tid] = imm_kit

            src_h = in_hists.get(orig_tid, {})
            src_e = in_embs.get(orig_tid, {})
            for f, _, _ in seg_items:
                if f in src_h:
                    new_hists[seg_tid][f] = src_h[f]
                if f in src_e:
                    new_embs[seg_tid][f] = src_e[f]

    return new_history, dict(new_hists), dict(new_embs), track_kit_bucket, flip_splits


def assign_gk_team_roles(
    stitched_kit: Dict[int, str],
    stitched_history: Dict[int, List[Tuple[int, List[float], str]]],
    kit_to_team: Dict[str, str],
    home_short: str,
    away_short: str,
    home_attack_sign: int,
    w_img: int = 1920,
) -> Dict[int, str]:
    """
    Maps every track ID to one immutable role:
      - Outfield LIGHT/DARK -> `home_short` or `away_short`
      - Referee -> `REF`
      - Goalkeeper -> `GK_<home_short>` or `GK_<away_short>` (by defending half & attack_sign),
        NEVER merged into outfield `BAR`/`REA`!
    """
    tid_role: Dict[int, str] = {}
    for stid, kb in stitched_kit.items():
        if kb == "GK":
            hist = stitched_history.get(stid, [])
            if hist and home_attack_sign != 0:
                med_cx = float(np.median([(b[0] + b[2]) / 2.0 for _, b, _ in hist]))
                # If home attacks right (+1), home defends left (x < w/2) and away defends right (x >= w/2)
                if home_attack_sign > 0:
                    gk_team = home_short if med_cx < (0.5 * w_img) else away_short
                else:
                    gk_team = away_short if med_cx < (0.5 * w_img) else home_short
                tid_role[stid] = f"GK_{gk_team}"
            else:
                tid_role[stid] = "GK"
        else:
            tid_role[stid] = kit_to_team.get(kb, kb)
    return tid_role
