"""
Physics-First Offline Ball Trajectory Solver for Broadcast Football.

ALL kinematic units are strictly standardized to `video_frame`:
  - Positions: full-res pixels (screen) or pan-compensated world pixels `world = screen + cum_pan`
  - Velocities `(vx, vy)`: world pixels per `video_frame`
  - Gravity / acceleration `g`: world pixels per `video_frame^2`
  - Frame gaps `df`: exact difference in `video_frame` indices (`f_b - f_a`)

Pipeline stages:
  1. `compute_pitch_top_profile`: finds per-column top boundary of saturated green playable pitch
     (separating the sideline apron & spare-ball cones from the playing field).
  2. `suppress_static_world_objects`: hard-rejects detections above the playable pitch mask unless
     inside a throw-in player's upper-body crop, and suppresses world-stationary objects via median
     consecutive frame-to-frame world speed (< 1.5 px/video_frame).
  3. `build_physics_tracklets`: links detections under strict prediction gates + Newton's 1st Law
     open-turf continuity, tagging `foot_locked` cleat tracklets (never blindly killing real dribbles).
  4. `fit_ballistic_parabola`: fits 2D gravity parabola with g in [0.12, 0.70] px/video_frame^2.
  5. `solve_global_ball_dag`: offline Viterbi/DAG solver with 4 legal transition types
     (`GROUND_ROLL`, `AERIAL_PARABOLA` <= 45f, `PLAYER_MEDIATED` with <35 deg launch-angle check,
     and `BALL_CHANGE` dead-ball resets), pruning only isolated `foot_locked` tracklets.
  6. `reconstruct_physics_trajectory`: fills only physically valid gaps, breaks `segment_id` cleanly
     on `BALL_CHANGE` / long punts (>45f), and optionally emits visual `PREDICTED_OFFCAMERA` arcs.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np


def compute_pitch_top_profile(
    frame: np.ndarray,
    mask_top: int = 45,
    mask_bottom: int = 880,
    num_bins: int = 32,
) -> Optional[np.ndarray]:
    """
    Estimates the topmost y-coordinate (in full-res pixels) of the saturated green playable pitch
    across `num_bins` horizontal columns. Cleanly separates the muted apron / ad-board zone
    (where spare balls sit on cones) from the actual playing grass.
    """
    h_img, w_img = frame.shape[:2]
    y_lo = max(0, int(mask_top))
    y_hi = min(h_img, int(mask_bottom))
    roi = frame[y_lo:y_hi, :]
    if roi.size == 0:
        return None

    sw = max(32, w_img // 4)
    sh = max(16, (y_hi - y_lo) // 4)
    small = cv2.resize(roi, (sw, sh))
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)

    # Vibrant playing-field grass (excludes muted olive/gray outer apron S < 68 and blue/cyan ad boards)
    mask = cv2.inRange(hsv, (30, 70, 45), (88, 255, 255))
    if float(np.count_nonzero(mask)) < 0.05 * sw * sh:
        mask = cv2.inRange(hsv, (28, 42, 35), (90, 255, 255))

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))

    bin_w = max(1, sw // num_bins)
    raw_top = np.full(num_bins, np.nan, dtype=np.float32)
    min_run = max(4, sh // 16)  # require solid vertical turf block (not isolated green pixels)

    for b in range(num_bins):
        x0 = b * bin_w
        x1 = sw if b == num_bins - 1 else min(sw, (b + 1) * bin_w)
        col_frac = np.mean(mask[:, x0:x1] > 0, axis=1)
        # Find earliest row where next `min_run` rows have >= 55% green turf
        for r in range(0, sh - min_run):
            if col_frac[r] >= 0.45 and float(np.mean(col_frac[r : r + min_run])) >= 0.55:
                raw_top[b] = float(y_lo) + float(r) * 4.0
                break

    valid = np.where(~np.isnan(raw_top))[0]
    if len(valid) == 0:
        return None
    if len(valid) < num_bins:
        all_x = np.arange(num_bins, dtype=np.float32)
        raw_top = np.interp(all_x, valid.astype(np.float32), raw_top[valid]).astype(np.float32)

    # 1D median smoothing (width 5) to suppress local player/ref occlusions at the touchline
    smoothed = np.empty_like(raw_top)
    for b in range(num_bins):
        lo = max(0, b - 2)
        hi = min(num_bins, b + 3)
        smoothed[b] = float(np.median(raw_top[lo:hi]))
    return smoothed


def pitch_top_y_at(profile: Optional[np.ndarray], cx: float, w_img: int) -> float:
    if profile is None or len(profile) == 0 or w_img <= 0:
        return 0.0
    pos = max(0.0, min(1.0, float(cx) / float(w_img))) * (len(profile) - 1)
    idx = int(round(pos))
    return float(profile[max(0, min(len(profile) - 1, idx))])


def _angle_deg(vx1: float, vy1: float, vx2: float, vy2: float) -> float:
    n1 = math.hypot(vx1, vy1)
    n2 = math.hypot(vx2, vy2)
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos_v = max(-1.0, min(1.0, (vx1 * vx2 + vy1 * vy2) / (n1 * n2)))
    return math.degrees(math.acos(cos_v))


def _normalize_players(player_info: Any) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for idx, item in enumerate(player_info or []):
        if isinstance(item, dict):
            out.append(item)
        else:
            out.append({"bbox": list(item), "kit_bucket": "PLAYER", "tid": idx})
    return out


def _in_upper_body(cx: float, cy: float, bbox: List[float], top_ratio: float = 0.70) -> bool:
    x1, y1, x2, y2 = bbox
    bh = max(1.0, y2 - y1)
    return (x1 - 4.0) <= cx <= (x2 + 4.0) and (y1 - 4.0) <= cy <= (y1 + top_ratio * bh)


def _in_throw_in_hands_crop(
    cx: float,
    cy: float,
    bbox: List[float],
    top_y: float,
    is_throw_in_frame: bool,
) -> bool:
    x1, y1, x2, y2 = bbox
    bh = max(1.0, y2 - y1)
    # Throw-in taker stands ON/OUTSIDE the touchline (torso top strictly above green grass top_y - 12px)
    at_touchline = (y1 <= top_y - 12.0)
    if not (at_touchline and is_throw_in_frame):
        return False
    return (x1 - 14.0) <= cx <= (x2 + 14.0) and (y1 - 45.0) <= cy <= (y1 + 0.55 * bh)


def _player_foot_zone_match(
    cx: float,
    cy: float,
    players: List[Dict[str, Any]],
    bottom_ratio: float = 0.35,
) -> Optional[Tuple[int, float, float]]:
    for idx, p in enumerate(players):
        x1, y1, x2, y2 = p["bbox"]
        bh = max(1.0, y2 - y1)
        if (x1 - 8.0) <= cx <= (x2 + 8.0) and (y2 - bottom_ratio * bh) <= cy <= (y2 + 8.0):
            return int(p.get("tid", idx)), (x1 + x2) / 2.0, y2
    return None


def _is_open_turf(cx: float, cy: float, players: List[Dict[str, Any]], margin: float = 20.0) -> bool:
    for p in players:
        x1, y1, x2, y2 = p["bbox"]
        if (x1 - margin) <= cx <= (x2 + margin) and (y1 - margin) <= cy <= (y2 + margin):
            return False
    return True


def suppress_static_world_objects(
    frame_order: List[int],
    raw_candidates: Dict[int, List[Dict[str, Any]]],
    player_data_by_frame: Dict[int, Any],
    cum_pan: Dict[int, Tuple[float, float]],
    pitch_top_profiles: Optional[Dict[int, Optional[np.ndarray]]] = None,
    w_img: int = 1920,
    h_img: int = 1040,
    throw_in_frames: Optional[Set[int]] = None,
    static_speed_thresh: float = 1.5,
    min_static_hits: int = 6,
    source: str = "yolo",
) -> Tuple[Dict[int, List[Dict[str, Any]]], Dict[str, int]]:
    """
    Amendment #2 + v10/v11 static world-object & apron suppressor:
      1. Always rejects top 70% of REF boxes.
      2. In `source="yolo"` mode: hard-rejects top/bottom 12% UI overlay bands OR above
         `pitch_top_y(cx) + 4` unless in throw-in hands.
         In `source="wasb"` mode: relies on green `pitch_top_profile` (`cy < top_y - 10`) instead of
         a blunt 12% top crop so far top-touchline play is never clipped, while still filtering crowd /
         ad-board false peaks and bottom media chrome (`cy > 0.91 * h_img`).
      3. Links consecutive detections with small frame-to-frame world speed and suppresses any
         persistent static chain whose median consecutive world speed is `< 1.5 px/video_frame`
         (preserving balls held at a player's feet on playable pitch in `source="wasb"` mode).
    """
    profiles = pitch_top_profiles or {}
    ti_frames = throw_in_frames or set()
    is_wasb = str(source).lower() == "wasb"
    ui_top_y = 0.12 * float(h_img)
    ui_bot_y = 0.88 * float(h_img)
    ref_rejects = 0
    apron_rejects = 0
    spare_ball_rejects = 0

    stage1: Dict[int, List[Dict[str, Any]]] = {}
    for f_idx in frame_order:
        cands = raw_candidates.get(f_idx, [])
        players = _normalize_players(player_data_by_frame.get(f_idx, []))
        prof = profiles.get(f_idx)
        px, py = cum_pan.get(f_idx, (0.0, 0.0))
        is_ti_f = f_idx in ti_frames
        kept: List[Dict[str, Any]] = []

        for c in cands:
            cx, cy = float(c["cx"]), float(c["cy"])
            top_y = pitch_top_y_at(prof, cx, w_img) if prof is not None else 0.0

            in_ref = False
            in_throw_hands = False
            in_player_upper = False
            min_pdist = 1e9
            for p in players:
                px1, py1, px2, py2 = p["bbox"]
                pcx_d = max(px1, min(px2, cx))
                pcy_d = max(py1, min(py2, cy))
                pd = math.hypot(cx - pcx_d, cy - pcy_d)
                if pd < min_pdist:
                    min_pdist = pd
                is_ref = (p.get("kit_bucket") == "REF") or (p.get("team") == "REF")
                if is_ref:
                    if _in_upper_body(cx, cy, p["bbox"], top_ratio=0.70):
                        in_ref = True
                        break
                    continue
                if _in_throw_in_hands_crop(cx, cy, p["bbox"], top_y, is_ti_f):
                    in_throw_hands = True
                if _in_upper_body(cx, cy, p["bbox"], top_ratio=0.70):
                    in_player_upper = True

            if in_ref:
                ref_rejects += 1
                continue

            if is_wasb:
                # WASB mode:
                # - Top edge: use green pitch_top_profile (`cy >= top_y`) instead of a blunt 12% top crop
                #   so far top-touchline play is never clipped while ad-board/crowd peaks stay blocked.
                # - Bottom edge: strictly enforce bottom 12% UI bar mask (`cy >= 0.88 * h_img`), plus
                #   suppress low-conf (`< 0.35`) WASB bottom-edge bleed (`cy >= 0.865 * h_img`, kills 00:04 UI blip).
                c_conf = float(c.get("conf", 0.5))
                in_bottom_ui = (cy >= ui_bot_y) or (cy >= 0.865 * float(h_img) and c_conf < 0.35)
                if in_bottom_ui and not in_throw_hands:
                    apron_rejects += 1
                    continue
                if prof is not None:
                    if cy < top_y and not in_throw_hands:
                        apron_rejects += 1
                        continue
                else:
                    if cy < 0.08 * float(h_img) and not in_throw_hands:
                        apron_rejects += 1
                        continue
            else:
                # Hard-reject top 12% / bottom 12% UI overlay zones unless on playable green pitch or throw-in hands
                in_ui_band = (cy < ui_top_y) or (cy > ui_bot_y)
                on_playable_pitch = (prof is not None) and (cy >= top_y + 4.0) and (cy <= 0.90 * float(h_img))
                if in_ui_band and (not on_playable_pitch) and (not in_throw_hands):
                    apron_rejects += 1
                    continue

                # Hard-reject above playable green-pitch mask (including muted sideline apron up to touchline)
                # unless directly inside a touchline throw-in player's upper-body/hand crop
                if prof is not None and cy < (top_y + 4.0) and not in_throw_hands:
                    apron_rejects += 1
                    continue

            c_copy = dict(c)
            c_copy["wx"] = cx + px
            c_copy["wy"] = cy + py
            c_copy["in_throw_hands"] = in_throw_hands
            c_copy["in_upper_body"] = in_player_upper
            c_copy["open_turf"] = _is_open_turf(cx, cy, players, margin=20.0)
            c_copy["dist_nearest_player"] = float(min_pdist) if min_pdist < 1e8 else 999.0
            c_copy["above_pitch"] = bool(prof is not None and cy < (top_y - 4.0))
            kept.append(c_copy)

        stage1[f_idx] = kept

    # Build consecutive low-speed world chains (pan-drift immune: uses frame-to-frame speed only!)
    # Each chain stores list of (f_idx, cand_idx, wx, wy, step_speed_or_None, in_throw_hands)
    active_chains: List[List[Tuple[int, int, float, float, Optional[float], bool]]] = []
    finished_chains: List[List[Tuple[int, int, float, float, Optional[float], bool]]] = []

    for f_idx in frame_order:
        cands = stage1.get(f_idx, [])
        # Retire stale chains (> 8 video frames since last hit)
        still_active = []
        for ch in active_chains:
            if f_idx - ch[-1][0] > 8:
                finished_chains.append(ch)
            else:
                still_active.append(ch)
        active_chains = still_active

        used_chains: Set[int] = set()
        for ci, c in enumerate(cands):
            wx, wy = c["wx"], c["wy"]
            best_k = None
            best_spd = 2.6  # linking gate in px/video_frame
            for k, ch in enumerate(active_chains):
                if k in used_chains:
                    continue
                df = f_idx - ch[-1][0]
                if df <= 0 or df > 8:
                    continue
                dist = math.hypot(wx - ch[-1][2], wy - ch[-1][3])
                spd = dist / float(df)
                if spd < best_spd and dist <= 16.0:
                    best_spd = spd
                    best_k = k
            if best_k is not None:
                active_chains[best_k].append((f_idx, ci, wx, wy, best_spd, bool(c["in_throw_hands"])))
                used_chains.add(best_k)
            else:
                active_chains.append([(f_idx, ci, wx, wy, None, bool(c["in_throw_hands"]))])

    finished_chains.extend(active_chains)

    # Identify static world-object chains: median consecutive speed < static_speed_thresh (1.5 px/video_frame)
    suppressed_keys: Set[Tuple[int, int]] = set()
    static_zones: List[Tuple[int, int, float, float]] = []

    for ch in finished_chains:
        if len(ch) < min_static_hits:
            continue
        # Don't suppress a throw-in ball actively held in a player's hands
        if sum(1 for item in ch if item[5]) >= len(ch) * 0.4:
            continue
        step_speeds = [item[4] for item in ch if item[4] is not None]
        if not step_speeds:
            continue
        med_spd = float(np.median(step_speeds))
        if med_spd >= static_speed_thresh:
            continue

        # Check whether a player was standing right on top of the chain's end (possible dead-ball free kick)
        end_f, _, end_wx, end_wy, _, _ = ch[-1]
        px_e, py_e = cum_pan.get(end_f, (0.0, 0.0))
        end_cx, end_cy = end_wx - px_e, end_wy - py_e
        players_end = _normalize_players(player_data_by_frame.get(end_f, []))
        player_kicking_away = False
        for p in players_end:
            x1, y1, x2, y2 = p["bbox"]
            foot_x, foot_y = (x1 + x2) / 2.0, y2
            if math.hypot(foot_x - end_cx, foot_y - end_cy) <= 45.0:
                # Check if a moving detection appears nearby within next 6 frames (ball actually got kicked!)
                for f_aft in range(end_f + 1, end_f + 7):
                    for ca in stage1.get(f_aft, []):
                        df_a = f_aft - end_f
                        d_a = math.hypot(ca["wx"] - end_wx, ca["wy"] - end_wy)
                        if 5.0 * df_a <= d_a <= 50.0 * df_a:
                            player_kicking_away = True
                            break
                    if player_kicking_away:
                        break
            if player_kicking_away:
                break

        if player_kicking_away:
            continue

        # In WASB mode, preserve a live ball held stationary at an outfield player's feet well inside
        # playable turf (spare balls sit on the sideline apron away from players).
        if is_wasb:
            near_feet_on_pitch = 0
            for f_c, ci_c, _, _, _, _ in ch:
                cand_c = stage1[f_c][ci_c]
                prof_c = profiles.get(f_c)
                ty_c = pitch_top_y_at(prof_c, cand_c["cx"], w_img) if prof_c is not None else 0.0
                if cand_c.get("dist_nearest_player", 999.0) <= 38.0 and (prof_c is None or cand_c["cy"] >= ty_c + 14.0):
                    near_feet_on_pitch += 1
            if near_feet_on_pitch >= 0.5 * len(ch):
                continue

        for item in ch:
            suppressed_keys.add((item[0], item[1]))
        static_zones.append((ch[0][0] - 20, ch[-1][0] + 20, float(np.median([x[2] for x in ch])), float(np.median([x[3] for x in ch]))))

    filtered: Dict[int, List[Dict[str, Any]]] = {}
    stray_outlier_rejects = 0
    for f_idx in frame_order:
        kept: List[Dict[str, Any]] = []
        for ci, c in enumerate(stage1.get(f_idx, [])):
            if (f_idx, ci) in suppressed_keys:
                spare_ball_rejects += 1
                continue
            # Also drop isolated flickers sitting right on a confirmed static spare-ball zone
            if not c["in_throw_hands"] and any(
                f0 <= f_idx <= f1 and math.hypot(c["wx"] - zwx, c["wy"] - zwy) <= 16.0
                for f0, f1, zwx, zwy in static_zones
            ):
                spare_ball_rejects += 1
                continue
            kept.append(c)
        filtered[f_idx] = kept

    # v12 WASB 1-frame stray-outlier suppressor:
    # Reject isolated 1-frame detections jumping > 120px off the local trajectory with no confirming
    # detection within <= 4 video frames (allowing realistic <= 150px fast-shot displacement over 4f,
    # while eliminating empty-grass stray dots like 00:49).
    if is_wasb:
        cleaned_wasb: Dict[int, List[Dict[str, Any]]] = {}
        for f_idx in frame_order:
            cands_f = filtered.get(f_idx, [])
            if not cands_f:
                cleaned_wasb[f_idx] = []
                continue
            kept_w: List[Dict[str, Any]] = []
            for c in cands_f:
                if c.get("in_throw_hands"):
                    kept_w.append(c)
                    continue
                wx_c, wy_c = float(c["wx"]), float(c["wy"])
                has_confirm = False
                for df_n in range(-4, 5):
                    if df_n == 0:
                        continue
                    gate_n = 120.0 if abs(df_n) <= 2 else 155.0
                    for nc in filtered.get(f_idx + df_n, []):
                        if math.hypot(float(nc["wx"]) - wx_c, float(nc["wy"]) - wy_c) <= gate_n:
                            has_confirm = True
                            break
                    if has_confirm:
                        break
                if has_confirm:
                    kept_w.append(c)
                else:
                    stray_outlier_rejects += 1
            cleaned_wasb[f_idx] = kept_w
        filtered = cleaned_wasb

    return filtered, {
        "ref_rejects": ref_rejects,
        "apron_rejects": apron_rejects,
        "spare_ball_rejects": spare_ball_rejects,
        "stray_outlier_rejects": stray_outlier_rejects,
    }


@dataclass
class BallTracklet:
    tid: int
    points: List[Dict[str, Any]] = field(default_factory=list)
    f_start: int = 0
    f_end: int = 0
    w_start: Tuple[float, float] = (0.0, 0.0)
    w_end: Tuple[float, float] = (0.0, 0.0)
    v_start: Tuple[float, float] = (0.0, 0.0)
    v_end: Tuple[float, float] = (0.0, 0.0)
    median_speed: float = 0.0
    max_speed: float = 0.0
    open_turf_ratio: float = 0.0
    in_throw_hands_ratio: float = 0.0
    foot_locked: bool = False
    foot_lock_player_tid: Optional[int] = None
    foot_ratio: float = 0.0
    mean_conf: float = 0.0


def _compute_endpoint_vel(pts: List[Dict[str, Any]], from_start: bool) -> Tuple[float, float]:
    if len(pts) < 2:
        return 0.0, 0.0
    sl = pts[: min(4, len(pts))] if from_start else pts[-min(4, len(pts)) :]
    vxs, vys = [], []
    for k in range(1, len(sl)):
        df = sl[k]["frame"] - sl[k - 1]["frame"]
        if df <= 0:
            continue
        vxs.append((sl[k]["wx"] - sl[k - 1]["wx"]) / float(df))
        vys.append((sl[k]["wy"] - sl[k - 1]["wy"]) / float(df))
    if not vxs:
        return 0.0, 0.0
    return float(np.median(vxs)), float(np.median(vys))


def build_physics_tracklets(
    frame_order: List[int],
    filtered_candidates: Dict[int, List[Dict[str, Any]]],
    player_data_by_frame: Dict[int, Any],
    cum_pan: Dict[int, Tuple[float, float]],
    max_intra_gap: int = 8,
    min_open_turf_single_conf: float = 0.35,
    source: str = "yolo",
) -> Tuple[List[BallTracklet], Dict[str, int]]:
    """
    Stage A/B: Links filtered candidates into physics-strict ball tracklets under Newton's 1st Law
    (all velocities strictly in world_px / video_frame) and tags `foot_locked` cleat candidates
    for downstream isolated-pruning + negative DAG prior (Amendment #3).
    """
    # Pre-index player feet in world coords for foot-lock velocity checks & open-turf proximity
    player_world_feet: Dict[int, Dict[int, Tuple[float, float]]] = defaultdict(dict)
    for f_idx in frame_order:
        px, py = cum_pan.get(f_idx, (0.0, 0.0))
        for p in _normalize_players(player_data_by_frame.get(f_idx, [])):
            x1, y1, x2, y2 = p["bbox"]
            player_world_feet[int(p.get("tid", -1))][f_idx] = ((x1 + x2) / 2.0 + px, y2 + py)

    def near_any_player(f_idx: int, cx: float, cy: float, radius: float = 60.0) -> bool:
        for p in _normalize_players(player_data_by_frame.get(f_idx, [])):
            x1, y1, x2, y2 = p["bbox"]
            if (x1 - radius) <= cx <= (x2 + radius) and (y1 - radius) <= cy <= (y2 + radius):
                return True
        return False

    raw_active: List[List[Dict[str, Any]]] = []
    raw_finished: List[List[Dict[str, Any]]] = []
    newton_rejects = 0

    for f_idx in frame_order:
        cands = filtered_candidates.get(f_idx, [])
        still = []
        for tr in raw_active:
            if f_idx - tr[-1]["frame"] > max_intra_gap:
                raw_finished.append(tr)
            else:
                still.append(tr)
        raw_active = still

        if not cands:
            continue

        # Score all physically valid (tracklet, cand) pairs
        pairs: List[Tuple[float, int, int]] = []
        for ti, tr in enumerate(raw_active):
            last = tr[-1]
            df = f_idx - last["frame"]
            if df <= 0 or df > max_intra_gap:
                continue

            if len(tr) >= 2:
                prev_vx, prev_vy = _compute_endpoint_vel(tr[-min(3, len(tr)) :], from_start=False)
            else:
                prev_vx, prev_vy = 0.0, 0.0
            prev_spd = math.hypot(prev_vx, prev_vy)
            pred_wx = last["wx"] + prev_vx * float(df) * (0.985 ** df)
            pred_wy = last["wy"] + prev_vy * float(df) * (0.985 ** df)
            gate = 26.0 + 12.0 * float(df)

            for ci, c in enumerate(cands):
                dist_pred = math.hypot(c["wx"] - pred_wx, c["wy"] - pred_wy)
                step_spd = math.hypot(c["wx"] - last["wx"], c["wy"] - last["wy"]) / float(df)
                if dist_pred > gate or step_spd > 58.0:
                    continue

                # Newton's 1st Law in open turf: forbid spontaneous sharp turns / wild speed jumps away from players
                if len(tr) >= 2 and prev_spd >= 4.5:
                    nvx = (c["wx"] - last["wx"]) / float(df)
                    nvy = (c["wy"] - last["wy"]) / float(df)
                    new_spd = math.hypot(nvx, nvy)
                    open_both = (not near_any_player(last["frame"], last["cx"], last["cy"], 58.0)) and (
                        not near_any_player(f_idx, c["cx"], c["cy"], 58.0)
                    )
                    if open_both:
                        is_bounce = (prev_vy > 2.5 and nvy < -1.0 and (prev_vx * nvx >= -4.0))
                        ang = _angle_deg(prev_vx, prev_vy, nvx, nvy)
                        if (not is_bounce) and (ang > 35.0 or abs(new_spd - prev_spd) > 10.0 + 1.5 * df):
                            newton_rejects += 1
                            continue

                cost = dist_pred - float(c["conf"]) * 12.0
                pairs.append((cost, ti, ci))

        pairs.sort(key=lambda x: x[0])
        matched_t: Set[int] = set()
        matched_c: Set[int] = set()
        for _, ti, ci in pairs:
            if ti in matched_t or ci in matched_c:
                continue
            matched_t.add(ti)
            matched_c.add(ci)
            pt = dict(cands[ci])
            pt["frame"] = f_idx
            raw_active[ti].append(pt)

        for ci, c in enumerate(cands):
            if ci in matched_c:
                continue
            pt = dict(c)
            pt["frame"] = f_idx
            raw_active.append([pt])

    raw_finished.extend(raw_active)

    tracklets: List[BallTracklet] = []
    static_tracklets_killed = 0
    foot_locked_tagged = 0
    next_id = 1

    for pts in raw_finished:
        # Preserve valid open-turf 1-frame detections (dist_to_nearest_player > 45px, conf >= 0.35)
        # or throw-in hand hits so sparse open-grass passes aren't wiped out before DAG solving.
        if len(pts) == 1:
            p0 = pts[0]
            far_open = bool(p0.get("open_turf") and float(p0.get("dist_nearest_player", 999.0)) > 45.0)
            if not (p0.get("in_throw_hands") or (far_open and float(p0.get("conf", 0.0)) >= min_open_turf_single_conf)):
                continue

        speeds: List[float] = []
        for k in range(1, len(pts)):
            df = pts[k]["frame"] - pts[k - 1]["frame"]
            if df > 0:
                speeds.append(math.hypot(pts[k]["wx"] - pts[k - 1]["wx"], pts[k]["wy"] - pts[k - 1]["wy"]) / float(df))

        med_spd = float(np.median(speeds)) if speeds else 0.0
        max_spd = float(max(speeds)) if speeds else 0.0
        open_ratio = sum(1 for p in pts if p.get("open_turf")) / float(len(pts))
        ti_ratio = sum(1 for p in pts if p.get("in_throw_hands")) / float(len(pts))
        mean_conf = float(np.mean([float(p.get("conf", 0.0)) for p in pts]))

        # Kill residual static tracklets (not held in throw-in hands)
        if len(pts) >= 4 and med_spd < 1.5 and max_spd < 4.0 and ti_ratio < 0.35:
            # Keep only if a player is right next to its last frame (ball waiting to be kicked)
            last_p = pts[-1]
            if not near_any_player(last_p["frame"], last_p["cx"], last_p["cy"], 45.0):
                static_tracklets_killed += 1
                continue

        # Check foot-locked cleat signature (Amendment #3: tag rather than blind hard-delete!)
        foot_hits_by_pid: Dict[int, int] = defaultdict(int)
        foot_hit_frames = 0
        rel_speeds: List[float] = []
        for k, pt in enumerate(pts):
            players_f = _normalize_players(player_data_by_frame.get(pt["frame"], []))
            m_foot = _player_foot_zone_match(pt["cx"], pt["cy"], players_f, bottom_ratio=0.35)
            if m_foot is not None:
                foot_hit_frames += 1
                pid_hit = m_foot[0]
                foot_hits_by_pid[pid_hit] += 1
                if k > 0:
                    f_prev = pts[k - 1]["frame"]
                    f_cur = pt["frame"]
                    df = f_cur - f_prev
                    if df > 0 and f_prev in player_world_feet.get(pid_hit, {}) and f_cur in player_world_feet.get(pid_hit, {}):
                        pf0 = player_world_feet[pid_hit][f_prev]
                        pf1 = player_world_feet[pid_hit][f_cur]
                        bvx = (pt["wx"] - pts[k - 1]["wx"]) / float(df)
                        bvy = (pt["wy"] - pts[k - 1]["wy"]) / float(df)
                        fvx = (pf1[0] - pf0[0]) / float(df)
                        fvy = (pf1[1] - pf0[1]) / float(df)
                        rel_speeds.append(math.hypot(bvx - fvx, bvy - fvy))

        foot_locked = False
        foot_lock_pid: Optional[int] = None
        if str(source).lower() != "wasb" and foot_hits_by_pid and len(pts) >= 2:
            top_pid, top_cnt = max(foot_hits_by_pid.items(), key=lambda kv: kv[1])
            foot_frac = top_cnt / float(len(pts))
            med_rel_spd = float(np.median(rel_speeds)) if rel_speeds else 0.0
            if foot_frac >= 0.70 and open_ratio < 0.25 and med_rel_spd < 5.5 and ti_ratio < 0.3:
                foot_locked = True
                foot_lock_pid = top_pid
                foot_locked_tagged += 1

        foot_ratio = foot_hit_frames / float(len(pts))
        v_start = _compute_endpoint_vel(pts, from_start=True)
        v_end = _compute_endpoint_vel(pts, from_start=False)

        tracklets.append(
            BallTracklet(
                tid=next_id,
                points=pts,
                f_start=int(pts[0]["frame"]),
                f_end=int(pts[-1]["frame"]),
                w_start=(float(pts[0]["wx"]), float(pts[0]["wy"])),
                w_end=(float(pts[-1]["wx"]), float(pts[-1]["wy"])),
                v_start=v_start,
                v_end=v_end,
                median_speed=med_spd,
                max_speed=max_spd,
                open_turf_ratio=open_ratio,
                in_throw_hands_ratio=ti_ratio,
                foot_locked=foot_locked,
                foot_lock_player_tid=foot_lock_pid,
                foot_ratio=foot_ratio,
                mean_conf=mean_conf,
            )
        )
        next_id += 1

    tracklets.sort(key=lambda t: (t.f_start, t.f_end))
    return tracklets, {
        "newton_rejects": newton_rejects,
        "static_tracklets_killed": static_tracklets_killed,
        "foot_locked_tagged": foot_locked_tagged,
    }


def fit_ballistic_parabola(
    w_end: Tuple[float, float],
    v_end: Tuple[float, float],
    w_start: Tuple[float, float],
    v_start: Tuple[float, float],
    df: int,
    has_v_end: bool = True,
    has_v_start: bool = True,
    g_min: float = 0.12,
    g_max: float = 0.70,
) -> Tuple[bool, float, float, float, float]:
    """
    Amendment #4 compliant 2D ballistic parabola fit strictly in `video_frame` units:
      wx(t) = wx1 + vx * t
      wy(t) = wy1 + vy0 * t + 0.5 * g * t^2
    Requires `g in [0.12, 0.70] px/video_frame^2` and consistent horizontal world velocity.
    Returns `(valid, g, vx, vy0, residual_px)`.
    """
    if df <= 0 or df > 45:
        return False, 0.0, 0.0, 0.0, 1e9

    dt = float(df)
    vx_fit = (w_start[0] - w_end[0]) / dt
    if abs(vx_fit) > 55.0:
        return False, 0.0, 0.0, 0.0, 1e9

    if has_v_end and math.hypot(v_end[0], v_end[1]) >= 2.5 and abs(vx_fit - v_end[0]) > 14.0:
        return False, 0.0, 0.0, 0.0, 1e9
    if has_v_start and math.hypot(v_start[0], v_start[1]) >= 2.5 and abs(vx_fit - v_start[0]) > 14.0:
        return False, 0.0, 0.0, 0.0, 1e9

    # Fit g and vy0 from endpoints + velocities
    if has_v_end and has_v_start:
        g_vel = (v_start[1] - v_end[1]) / dt
        g_pos = 2.0 * (w_start[1] - w_end[1] - v_end[1] * dt) / (dt * dt)
        # Blend or test g_pos clamped to [g_min, g_max]
        g = 0.5 * g_vel + 0.5 * g_pos
        if not (g_min <= g <= g_max):
            if g_min <= g_pos <= g_max:
                g = g_pos
            elif g_min <= g_vel <= g_max:
                g = g_vel
            else:
                return False, 0.0, 0.0, 0.0, 1e9
        vy0 = (w_start[1] - w_end[1] - 0.5 * g * dt * dt) / dt
        vy_arr = vy0 + g * dt
        v_err = abs(vy0 - v_end[1]) + abs(vy_arr - v_start[1])
        if v_err > 18.0:
            return False, 0.0, 0.0, 0.0, 1e9
        return True, float(g), float(vx_fit), float(vy0), float(v_err)

    if has_v_end:
        g = 2.0 * (w_start[1] - w_end[1] - v_end[1] * dt) / (dt * dt)
        if not (g_min <= g <= g_max):
            return False, 0.0, 0.0, 0.0, 1e9
        return True, float(g), float(vx_fit), float(v_end[1]), 4.0

    if has_v_start:
        g = 2.0 * (v_start[1] * dt - (w_start[1] - w_end[1])) / (dt * dt)
        if not (g_min <= g <= g_max):
            return False, 0.0, 0.0, 0.0, 1e9
        vy0 = v_start[1] - g * dt
        return True, float(g), float(vx_fit), float(vy0), 4.0

    return False, 0.0, 0.0, 0.0, 1e9


def compute_tracklet_reward(
    t: BallTracklet,
    throw_in_frames: Optional[Set[int]] = None,
) -> float:
    """Computes the offline DAG node reward for a physics ball tracklet."""
    ti_frames = throw_in_frames or set()
    n_pts = len(t.points)
    r = 14.0 * n_pts
    r += 16.0 * t.open_turf_ratio * min(n_pts, 12)
    r += 8.0 * t.mean_conf * min(n_pts, 10)
    if t.median_speed >= 2.5:
        r += 12.0
    # Throw-in bonus when held in hands inside a throw-in window
    if t.in_throw_hands_ratio >= 0.35 and any(p["frame"] in ti_frames for p in t.points):
        r += 35.0
    # Amendment #3: negative DAG node prior on connected foot_locked tracklets
    if t.foot_locked:
        r -= 48.0
    return float(r)


def compute_reacquire_cost(df: int) -> float:
    """Segment-breaking re-acquisition edge cost (`BALL_CHANGE` on df >= 8): always exceeds 1-frame noise reward (<= 38)."""
    return 58.0 + 0.15 * float(min(max(0, df), 60))


def _edge_breaks_segment(a: BallTracklet, b: BallTracklet, edge: Dict[str, Any]) -> bool:
    etype = edge.get("type")
    if etype == "BALL_CHANGE":
        return True
    if etype == "PLAYER_MEDIATED":
        gap = b.f_start - a.f_end
        dist_w = math.hypot(b.w_start[0] - a.w_end[0], b.w_start[1] - a.w_end[1])
        avg_spd = dist_w / float(max(1, gap))
        max_gap_fill = 16 if edge.get("subtype") == "carry" else 26
        if not (gap <= max_gap_fill and avg_spd <= 48.0 and dist_w <= 540.0):
            return True
    return False


def filter_boomerang_segments(
    selected_tracklets: List[BallTracklet],
    edges: List[Dict[str, Any]],
    eval_edge_fn: Optional[Any] = None,
    max_seg_frames: int = 5,
    min_jump_px: float = 350.0,
    max_gap_frames: int = 30,
) -> Tuple[List[BallTracklet], List[Dict[str, Any]], int]:
    """
    Post-DAG boomerang filter:
    Drops any isolated segment with `< max_seg_frames` (`< 5`) detections sitting `> min_jump_px`
    (`> 350px` world distance) away from BOTH its preceding and following segments within
    `<= max_gap_frames` (`<= 30` video frames), then cleanly re-links the flanking segments.
    """
    if len(selected_tracklets) < 3 or len(edges) != len(selected_tracklets) - 1:
        return list(selected_tracklets), list(edges), 0

    segs: List[Dict[str, Any]] = [{"tracklets": [selected_tracklets[0]], "inner_edges": []}]
    between_edges: List[Dict[str, Any]] = []
    for k, e in enumerate(edges):
        nxt_t = selected_tracklets[k + 1]
        if _edge_breaks_segment(selected_tracklets[k], nxt_t, e):
            between_edges.append(e)
            segs.append({"tracklets": [nxt_t], "inner_edges": []})
        else:
            segs[-1]["inner_edges"].append(e)
            segs[-1]["tracklets"].append(nxt_t)

    dropped = 0
    changed = True
    while changed and len(segs) >= 3:
        changed = False
        for k in range(1, len(segs) - 1):
            seg = segs[k]
            n_frames = sum(len(t.points) for t in seg["tracklets"])
            if n_frames >= max_seg_frames:
                continue
            prev_last = segs[k - 1]["tracklets"][-1]
            cur_first = seg["tracklets"][0]
            cur_last = seg["tracklets"][-1]
            next_first = segs[k + 1]["tracklets"][0]

            gap_prev = cur_first.f_start - prev_last.f_end
            gap_next = next_first.f_start - cur_last.f_end
            if not (0 < gap_prev <= max_gap_frames and 0 < gap_next <= max_gap_frames):
                continue

            dist_prev = math.hypot(cur_first.w_start[0] - prev_last.w_end[0], cur_first.w_start[1] - prev_last.w_end[1])
            dist_next = math.hypot(next_first.w_start[0] - cur_last.w_end[0], next_first.w_start[1] - cur_last.w_end[1])
            if dist_prev > min_jump_px and dist_next > min_jump_px:
                df_new = next_first.f_start - prev_last.f_end
                new_edge = eval_edge_fn(prev_last, next_first) if eval_edge_fn is not None else None
                if new_edge is None:
                    new_edge = {"type": "BALL_CHANGE", "cost": compute_reacquire_cost(df_new), "df": df_new}
                segs.pop(k)
                between_edges[k - 1 : k + 1] = [new_edge]
                # If the healed bridge is now continuous, merge flanking segments cleanly
                if not _edge_breaks_segment(prev_last, next_first, new_edge):
                    segs[k - 1]["inner_edges"].append(new_edge)
                    segs[k - 1]["inner_edges"].extend(segs[k]["inner_edges"])
                    segs[k - 1]["tracklets"].extend(segs[k]["tracklets"])
                    segs.pop(k)
                    between_edges.pop(k - 1)
                dropped += 1
                changed = True
                break

    out_selected: List[BallTracklet] = []
    out_edges: List[Dict[str, Any]] = []
    for idx_s, seg in enumerate(segs):
        if idx_s > 0:
            out_edges.append(between_edges[idx_s - 1])
        out_selected.extend(seg["tracklets"])
        out_edges.extend(seg["inner_edges"])
    return out_selected, out_edges, dropped


def solve_global_ball_dag(
    tracklets: List[BallTracklet],
    player_data_by_frame: Dict[int, Any],
    cum_pan: Dict[int, Tuple[float, float]],
    pitch_top_profiles: Optional[Dict[int, Optional[np.ndarray]]] = None,
    w_img: int = 1920,
    h_img: int = 1040,
    restart_frames: Optional[List[int]] = None,
    throw_in_frames: Optional[Set[int]] = None,
    source: str = "yolo",
) -> Tuple[List[BallTracklet], List[Dict[str, Any]], Dict[str, int]]:
    """
    Global offline Viterbi / DAG solver over physics tracklets with 4 legal transition types:
      1. GROUND_ROLL (df <= 24f, damped constant-velocity)
      2. AERIAL_PARABOLA (Amendment #4: df <= 45f, g in [0.12, 0.70] px/video_frame^2)
      3. PLAYER_MEDIATED (Amendment #5: carry OR launch with angle(T_j.start - player_pos, v_start) < 35 deg)
      4. BALL_CHANGE (dead-ball reset on boundary exit, restart window, or >45f off-camera punt)
    Amendment #3: Deletes ONLY isolated `foot_locked` tracklets and applies negative prior to connected ones.
    """
    if not tracklets:
        return [], [], {"cleat_tracklets_killed": 0, "parabola_links": 0, "ball_change_resets": 0}

    profiles = pitch_top_profiles or {}
    r_frames = restart_frames or []
    ti_frames = throw_in_frames or set()
    is_wasb = str(source).lower() == "wasb"

    def _players_near_world(f_idx: int, wx: float, wy: float, radius: float = 60.0) -> List[Tuple[int, float, float, float]]:
        px, py = cum_pan.get(f_idx, (0.0, 0.0))
        cx, cy = wx - px, wy - py
        hits = []
        for p in _normalize_players(player_data_by_frame.get(f_idx, [])):
            if p.get("kit_bucket") == "REF" or p.get("team") == "REF":
                continue
            x1, y1, x2, y2 = p["bbox"]
            pcx, pcy_foot, pcy_head = (x1 + x2) / 2.0, y2, y1 + 0.15 * max(1.0, y2 - y1)
            d = min(
                math.hypot(pcx - cx, pcy_foot - cy),
                math.hypot(pcx - cx, pcy_head - cy),
                math.hypot(pcx - cx, (y1 + y2) / 2.0 - cy),
            )
            if d <= radius:
                hits.append((int(p.get("tid", -1)), pcx + px, pcy_foot + py, d))
        hits.sort(key=lambda item: item[3])
        return hits

    def _near_boundary(t: BallTracklet) -> bool:
        last_pt = t.points[-1]
        cx, cy = float(last_pt["cx"]), float(last_pt["cy"])
        prof = profiles.get(t.f_end)
        top_y = pitch_top_y_at(prof, cx, w_img) if prof is not None else 60.0
        if cx < 75.0 or cx > (w_img - 75.0) or cy < (top_y + 30.0) or cy > (h_img - 170.0):
            return True
        return False

    def _eval_edge(a: BallTracklet, b: BallTracklet) -> Optional[Dict[str, Any]]:
        df = b.f_start - a.f_end
        if df < 0:
            return None
        # Allow a 0-frame boundary handoff (a.f_end == b.f_start) when a sharp kick/turn split two tracklets
        # on the exact same frame within 65px (e.g., Diomande dribble -> shot at f=2178).
        if df == 0:
            if len(a.points) >= 2 and len(b.points) >= 2:
                d0 = math.hypot(b.w_start[0] - a.w_end[0], b.w_start[1] - a.w_end[1])
                if d0 <= 65.0:
                    return {"type": "GROUND_ROLL", "cost": float(4.0 + 0.35 * d0), "df": 0}
            return None

        dx = b.w_start[0] - a.w_end[0]
        dy = b.w_start[1] - a.w_end[1]
        dist = math.hypot(dx, dy)
        avg_spd = dist / float(df)

        has_va = len(a.points) >= 2
        has_vb = len(b.points) >= 2
        va_spd = math.hypot(a.v_end[0], a.v_end[1]) if has_va else 0.0
        vb_spd = math.hypot(b.v_start[0], b.v_start[1]) if has_vb else 0.0

        best_edge: Optional[Dict[str, Any]] = None

        def consider(etype: str, cost: float, extra: Optional[Dict[str, Any]] = None):
            nonlocal best_edge
            if best_edge is None or cost < best_edge["cost"]:
                best_edge = {"type": etype, "cost": float(cost), "df": df, **(extra or {})}

        # 1. GROUND_ROLL (df <= 24f, damped constant-velocity)
        if df <= 24 and avg_spd <= 55.0:
            if has_va and va_spd >= 1.5:
                drag_factor = (1.0 - (0.985 ** df)) / 0.015
                pred_x = a.w_end[0] + a.v_end[0] * drag_factor
                pred_y = a.w_end[1] + a.v_end[1] * drag_factor
                pred_err = math.hypot(b.w_start[0] - pred_x, b.w_start[1] - pred_y)
                gate = 32.0 + 8.0 * float(df)
                ang_ok = True
                if has_vb and vb_spd >= 4.0 and va_spd >= 4.0:
                    if _angle_deg(a.v_end[0], a.v_end[1], b.v_start[0], b.v_start[1]) > 42.0:
                        ang_ok = False
                    if dist >= 30.0 and _angle_deg(dx, dy, b.v_start[0], b.v_start[1]) > 42.0:
                        ang_ok = False
                if pred_err <= gate and ang_ok:
                    consider("GROUND_ROLL", 4.0 + 0.55 * pred_err + 0.5 * df)
            elif df <= 8 and dist <= 40.0 + 12.0 * df:
                consider("GROUND_ROLL", 12.0 + 0.65 * dist)
            # v12 WASB short dribble/possession occlusion bridge:
            # - <= 12 video frames (<= 185px, <= 24 px/f): smoothly bridges short dribble/pass occlusions
            # - 13..24 video frames (<= 150px, <= 12 px/f): bridges tight low-speed possession occlusions
            if is_wasb and 1 <= df <= 12 and dist <= 185.0 and avg_spd <= 24.0:
                consider("GROUND_ROLL", 10.0 + 0.22 * dist + 0.35 * df, {"damped_occ": True})
            elif is_wasb and 13 <= df <= 24 and dist <= 150.0 and avg_spd <= 12.0:
                consider("GROUND_ROLL", 14.0 + 0.22 * dist + 0.35 * df, {"damped_occ": True})
        elif is_wasb and 25 <= df <= 36 and dist <= 120.0 and avg_spd <= 4.5:
            # Stationary/slow-shielding player occlusion (<= 9px per strided step -> zero teleports!)
            consider("GROUND_ROLL", 16.0 + 0.22 * dist + 0.35 * df, {"damped_occ": True})

        # 2. AERIAL_PARABOLA (Amendment #4: strictly df <= 45 video frames, g in [0.12, 0.70])
        if 4 <= df <= 45:
            rising_or_falling = (has_va and a.v_end[1] < -1.8) or (has_vb and b.v_start[1] > 1.8)
            if rising_or_falling:
                ok_p, g_fit, vx_fit, vy0_fit, res_p = fit_ballistic_parabola(
                    a.w_end, a.v_end, b.w_start, b.v_start, df, has_va, has_vb, g_min=0.12, g_max=0.70
                )
                if ok_p:
                    consider(
                        "AERIAL_PARABOLA",
                        10.0 + 1.8 * res_p + 0.4 * df,
                        {"g": g_fit, "vx": vx_fit, "vy0": vy0_fit},
                    )

        # 3. PLAYER_MEDIATED (Amendment #5: carry OR launch with angle < 35 deg!)
        if df <= 36:
            near_end = _players_near_world(a.f_end, a.w_end[0], a.w_end[1], radius=62.0)
            if near_end:
                near_start = _players_near_world(b.f_start, b.w_start[0], b.w_start[1], radius=62.0)
                end_tids = {h[0] for h in near_end}
                shared_tids = [h for h in near_start if h[0] in end_tids]
                # 3a. Same-player carry / occlusion (allow stride-width foot-to-foot shift on short df!)
                if shared_tids and (avg_spd <= 16.0 or (df <= 6 and dist <= 65.0)):
                    consider("PLAYER_MEDIATED", 8.0 + 0.35 * dist + 0.6 * df, {"subtype": "carry", "player_tid": shared_tids[0][0]})
                # 3b. Player kick / throw launch into T_j
                elif avg_spd <= 52.0:
                    # Pick closest player to T_i.end as the launcher
                    p_tid, p_wx, p_wy, p_d = near_end[0]
                    lx = b.w_start[0] - p_wx
                    ly = b.w_start[1] - p_wy
                    ldist = math.hypot(lx, ly)
                    # Amendment #5: strict directional launch check < 35 deg
                    dir_ok = True
                    if ldist >= 35.0:
                        if has_vb and vb_spd >= 2.5:
                            if _angle_deg(lx, ly, b.v_start[0], b.v_start[1]) >= 35.0:
                                dir_ok = False
                        elif b.foot_locked and ldist > 180.0:
                            # Never allow blind launch from a player to a distant foot-locked cleat!
                            dir_ok = False
                    # Prevent distant launches to foot_locked targets unless tight close pass (<= 180px, df <= 12)
                    if b.foot_locked and (ldist > 180.0 or df > 12):
                        dir_ok = False
                    if dir_ok:
                        consider(
                            "PLAYER_MEDIATED",
                            14.0 + 0.14 * ldist + 0.25 * p_d + 0.55 * df,
                            {"subtype": "launch", "player_tid": p_tid},
                        )

        # 4. BALL_CHANGE / Segment-Breaking Re-acquisition (Zero cross-pitch teleport lines!)
        # NEVER allow a dead-ball reset / re-acquisition to land on a foot_locked cleat or 1-frame noise blip!
        if not b.foot_locked:
            has_restart = any((a.f_end - 45) <= rf <= (b.f_start + 45) for rf in r_frames)
            is_throw_hands = b.in_throw_hands_ratio >= 0.35
            is_long_break = df > 45
            boundary_exit = _near_boundary(a) and df >= 12
            is_reacquire_midgap = (
                df >= 8
                and (len(b.points) >= 3 or (len(b.points) >= 2 and b.open_turf_ratio >= 0.50 and b.mean_conf >= 0.45 and b.median_speed >= 2.5))
                and (b.open_turf_ratio >= 0.25 or len(b.points) >= 3)
            )
            # Tighten non-restart BALL_CHANGE re-acquisition edges (df >= 8):
            # short (< 6 detections) or (in YOLO mode) foot-heavy (foot_ratio > 0.5) tracklets
            # can NEVER be entered via > 300px world jump! (In WASB mode, 3-frame temporal model
            # already distinguishes moving balls from cleats, so do NOT block real dribbles on foot_ratio.)
            noisy_target = (len(b.points) < 6) if is_wasb else (len(b.points) < 6 or b.foot_ratio > 0.5)
            block_far_noisy_reacquire = (
                (not has_restart)
                and (not is_throw_hands)
                and df >= 8
                and dist > 300.0
                and noisy_target
            )
            if (not block_far_noisy_reacquire) and (
                has_restart or boundary_exit or is_throw_hands or is_long_break or is_reacquire_midgap
            ):
                if has_restart or is_throw_hands:
                    reset_cost = 42.0
                else:
                    reset_cost = compute_reacquire_cost(df)
                consider("BALL_CHANGE", reset_cost)

        return best_edge

    # First build adjacency among all tracklets to identify ISOLATED foot_locked cleat tracklets (Amendment #3)
    n_all = len(tracklets)
    has_open_in = [False] * n_all
    has_open_out = [False] * n_all

    for i in range(n_all):
        for j in range(i + 1, n_all):
            if tracklets[j].f_start < tracklets[i].f_end:
                continue
            edge = _eval_edge(tracklets[i], tracklets[j])
            if edge is None or edge["type"] == "BALL_CHANGE":
                continue
            if not tracklets[i].foot_locked:
                has_open_in[j] = True
            if not tracklets[j].foot_locked:
                has_open_out[i] = True

    surviving: List[BallTracklet] = []
    cleat_tracklets_killed = 0
    for idx_t, t in enumerate(tracklets):
        # Amendment #3: delete ONLY isolated foot_locked tracklets in YOLO mode (disabled in WASB mode!)
        if (not is_wasb) and t.foot_locked and (not has_open_in[idx_t]) and (not has_open_out[idx_t]):
            cleat_tracklets_killed += 1
            continue
        surviving.append(t)

    if not surviving:
        return [], [], {"cleat_tracklets_killed": cleat_tracklets_killed, "parabola_links": 0, "ball_change_resets": 0}

    # Global Offline Viterbi / Longest-Path DP over surviving tracklets
    m = len(surviving)
    rewards = np.array([compute_tracklet_reward(t, ti_frames) for t in surviving], dtype=np.float64)

    dp = rewards.copy()
    parent: List[Optional[int]] = [None] * m
    parent_edge: List[Optional[Dict[str, Any]]] = [None] * m

    for j in range(m):
        for i in range(j):
            if surviving[j].f_start < surviving[i].f_end:
                continue
            edge = _eval_edge(surviving[i], surviving[j])
            if edge is None:
                continue
            cand_score = dp[i] - edge["cost"] + rewards[j]
            if cand_score > dp[j]:
                dp[j] = cand_score
                parent[j] = i
                parent_edge[j] = edge

    best_end = int(np.argmax(dp))
    chain_idx: List[int] = []
    cur: Optional[int] = best_end
    while cur is not None:
        chain_idx.append(cur)
        cur = parent[cur]
    chain_idx.reverse()

    selected = [surviving[i] for i in chain_idx]
    edges: List[Dict[str, Any]] = []
    for k in range(1, len(chain_idx)):
        e = parent_edge[chain_idx[k]]
        assert e is not None
        edges.append(e)

    selected, edges, boomerang_dropped = filter_boomerang_segments(
        selected,
        edges,
        eval_edge_fn=_eval_edge,
        max_seg_frames=5,
        min_jump_px=350.0,
        max_gap_frames=30,
    )

    parabola_links = sum(1 for e in edges if e["type"] == "AERIAL_PARABOLA")
    ball_change_resets = sum(1 for e in edges if e["type"] == "BALL_CHANGE")

    return selected, edges, {
        "cleat_tracklets_killed": cleat_tracklets_killed,
        "parabola_links": parabola_links,
        "ball_change_resets": ball_change_resets,
        "boomerang_segments_dropped": boomerang_dropped,
    }


def reconstruct_physics_trajectory(
    frame_order: List[int],
    selected_tracklets: List[BallTracklet],
    edges: List[Dict[str, Any]],
    cum_pan: Dict[int, Tuple[float, float]],
    w_img: int = 1920,
    h_img: int = 1040,
    player_data_by_frame: Optional[Dict[int, Any]] = None,
    pitch_top_profiles: Optional[Dict[int, Optional[np.ndarray]]] = None,
    throw_in_frames: Optional[Set[int]] = None,
) -> Tuple[Dict[int, Optional[Dict[str, Any]]], Dict[str, int]]:
    """
    Reconstructs frame-by-frame trajectory with strict `segment_id` tagging:
      - Fills only physically valid short gaps (`GROUND_ROLL`, `AERIAL_PARABOLA` <= 45f, short `PLAYER_MEDIATED`).
      - Breaks `segment_id` cleanly on `BALL_CHANGE` / long gaps (ZERO cross-pitch teleport lines!).
      - For rising off-camera exits (>45f punt), emits visual `PREDICTED_OFFCAMERA` cyan arc entries
        marked `predicted_only=True` so downstream Pass 2B anchoring ignores them.
      - Recomputes clean world velocities `(vx, vy)` strictly in `px/video_frame` per segment.
    """
    tracked: Dict[int, Optional[Dict[str, Any]]] = {f: None for f in frame_order}
    frame_set = set(frame_order)
    interpolated_frames = 0
    offcamera_arc_frames = 0
    raw_detected = 0

    seg_id = 0
    ti_frames_set = throw_in_frames or set()
    p_data = player_data_by_frame or {}
    profiles = pitch_top_profiles or {}

    for m_idx, tr in enumerate(selected_tracklets):
        # Throw-in backward hand-origin reconstruction:
        # If a tracklet starts mid-flight inside a ThrowIn window (e.g., ball just left Cancelo's hands
        # against a white ad-board), back-project -v_start by 2..12 video frames to check if it originated
        # directly from a touchline player's hands, and reconstruct the launch frames cleanly.
        if (
            m_idx == 0 or (m_idx > 0 and edges[m_idx - 1]["type"] == "BALL_CHANGE")
        ) and tr.f_start in ti_frames_set and len(tr.points) >= 3:
            v0x, v0y = tr.v_start
            v0_spd = math.hypot(v0x, v0y)
            if v0_spd >= 3.0:
                p0 = tr.points[0]
                best_origin = None
                for back_df in range(2, 27, 2):
                    f_orig = tr.f_start - back_df
                    if f_orig not in frame_set or tracked.get(f_orig) is not None:
                        continue
                    pxo, pyo = cum_pan.get(f_orig, (0.0, 0.0))
                    # Account for small downward gravity when back-projecting throw arc
                    exp_wx = p0["wx"] - v0x * float(back_df)
                    exp_wy = p0["wy"] - v0y * float(back_df) + 0.5 * 0.20 * float(back_df * back_df)
                    exp_cx, exp_cy = exp_wx - pxo, exp_wy - pyo
                    prof_o = profiles.get(f_orig)
                    for pl in _normalize_players(p_data.get(f_orig, [])):
                        if pl.get("kit_bucket") == "REF" or pl.get("team") == "REF":
                            continue
                        x1, y1, x2, y2 = pl["bbox"]
                        pcx = (x1 + x2) / 2.0
                        top_y = pitch_top_y_at(prof_o, pcx, w_img) if prof_o is not None else 270.0
                        # Thrower must stand ON/OUTSIDE the touchline (head/shoulders strictly above top_y - 12px)
                        if y1 > top_y - 12.0:
                            continue
                        d_h = math.hypot(pcx - exp_cx, y1 - exp_cy)
                        if d_h <= 85.0:
                            if best_origin is None or d_h < best_origin[0]:
                                best_origin = (d_h, f_orig, pcx + pxo, y1 + pyo)
                if best_origin is not None:
                    _, f_orig, owx, owy = best_origin
                    span_t = max(1, tr.f_start - f_orig)
                    for fm in range(f_orig, tr.f_start):
                        if fm not in frame_set or tracked.get(fm) is not None:
                            continue
                        alpha = (fm - f_orig) / float(span_t)
                        pxm, pym = cum_pan.get(fm, (0.0, 0.0))
                        mx = (owx + alpha * (p0["wx"] - owx)) - pxm
                        my = (owy + alpha * (p0["wy"] - owy)) - pym
                        tracked[fm] = {
                            "center": [float(mx), float(my)],
                            "conf": 0.45,
                            "bbox": [mx - 6.0, my - 6.0, mx + 6.0, my + 6.0],
                            "vx": 0.0,
                            "vy": 0.0,
                            "interpolated": True,
                            "predicted_only": False,
                            "state": "HELD_HANDS" if fm == f_orig else "INTERP_THROW",
                            "segment_id": seg_id,
                        }
                        interpolated_frames += 1

        # Emit detected points of tracklet `tr`
        for pt in tr.points:
            f = int(pt["frame"])
            tracked[f] = {
                "center": [float(pt["cx"]), float(pt["cy"])],
                "conf": float(pt.get("conf", 0.5)),
                "bbox": list(pt["bbox"]),
                "vx": 0.0,
                "vy": 0.0,
                "interpolated": False,
                "predicted_only": False,
                "state": "HELD_HANDS" if pt.get("in_throw_hands") else "DETECTED",
                "segment_id": seg_id,
            }
            raw_detected += 1

        # Fill intra-tracklet micro-gaps (<= 6 video frames)
        for k in range(len(tr.points) - 1):
            pa, pb = tr.points[k], tr.points[k + 1]
            fa, fb = int(pa["frame"]), int(pb["frame"])
            gap = fb - fa
            if gap <= 1:
                continue
            bw = ((pa["bbox"][2] - pa["bbox"][0]) + (pb["bbox"][2] - pb["bbox"][0])) * 0.5
            bh = ((pa["bbox"][3] - pa["bbox"][1]) + (pb["bbox"][3] - pb["bbox"][1])) * 0.5
            for fm in range(fa + 1, fb):
                if fm not in frame_set or tracked[fm] is not None:
                    continue
                alpha = (fm - fa) / float(gap)
                pxm, pym = cum_pan.get(fm, (0.0, 0.0))
                mx = (pa["wx"] + alpha * (pb["wx"] - pa["wx"])) - pxm
                my = (pa["wy"] + alpha * (pb["wy"] - pa["wy"])) - pym
                tracked[fm] = {
                    "center": [float(mx), float(my)],
                    "conf": float(min(pa.get("conf", 0.4), pb.get("conf", 0.4)) * 0.85),
                    "bbox": [mx - bw / 2.0, my - bh / 2.0, mx + bw / 2.0, my + bh / 2.0],
                    "vx": 0.0,
                    "vy": 0.0,
                    "interpolated": True,
                    "predicted_only": False,
                    "state": "INTERP_ROLL",
                    "segment_id": seg_id,
                }
                interpolated_frames += 1

        # Handle transition edge to next tracklet
        if m_idx >= len(edges):
            continue
        edge = edges[m_idx]
        nxt = selected_tracklets[m_idx + 1]
        fa, fb = tr.f_end, nxt.f_start
        gap = fb - fa
        etype = edge["type"]
        pa = tr.points[-1]
        pb = nxt.points[0]
        bw = ((pa["bbox"][2] - pa["bbox"][0]) + (pb["bbox"][2] - pb["bbox"][0])) * 0.5
        bh = ((pa["bbox"][3] - pa["bbox"][1]) + (pb["bbox"][3] - pb["bbox"][1])) * 0.5

        if etype == "GROUND_ROLL" and (gap <= 24 or (bool(edge.get("damped_occ")) and gap <= 36)):
            # Smooth damped Hermite blend for short <=10f dribble occlusions, linear drag for longer rolls
            use_damped = bool(edge.get("damped_occ")) or (gap <= 10 and len(tr.points) >= 2 and len(nxt.points) >= 2)
            for fm in range(fa + 1, fb):
                if fm not in frame_set or tracked[fm] is not None:
                    continue
                alpha = (fm - fa) / float(gap)
                pxm, pym = cum_pan.get(fm, (0.0, 0.0))
                if use_damped:
                    # Cubic Hermite with 0.5x damped endpoint tangents -> smooth curve, zero overshoot!
                    h00 = 2.0 * alpha**3 - 3.0 * alpha**2 + 1.0
                    h10 = alpha**3 - 2.0 * alpha**2 + alpha
                    h01 = -2.0 * alpha**3 + 3.0 * alpha**2
                    h11 = alpha**3 - alpha**2
                    m0x, m0y = tr.v_end[0] * gap * 0.5, tr.v_end[1] * gap * 0.5
                    m1x, m1y = nxt.v_start[0] * gap * 0.5, nxt.v_start[1] * gap * 0.5
                    wx_m = h00 * pa["wx"] + h10 * m0x + h01 * pb["wx"] + h11 * m1x
                    wy_m = h00 * pa["wy"] + h10 * m0y + h01 * pb["wy"] + h11 * m1y
                    mx, my = wx_m - pxm, wy_m - pym
                else:
                    mx = (pa["wx"] + alpha * (pb["wx"] - pa["wx"])) - pxm
                    my = (pa["wy"] + alpha * (pb["wy"] - pa["wy"])) - pym
                tracked[fm] = {
                    "center": [float(mx), float(my)],
                    "conf": float(min(pa.get("conf", 0.4), pb.get("conf", 0.4)) * 0.75),
                    "bbox": [mx - bw / 2.0, my - bh / 2.0, mx + bw / 2.0, my + bh / 2.0],
                    "vx": 0.0,
                    "vy": 0.0,
                    "interpolated": True,
                    "predicted_only": False,
                    "state": "INTERP_ROLL",
                    "segment_id": seg_id,
                }
                interpolated_frames += 1

        elif etype == "AERIAL_PARABOLA" and gap <= 45:
            g_fit = float(edge["g"])
            vx_fit = float(edge["vx"])
            vy0_fit = float(edge["vy0"])
            for fm in range(fa + 1, fb):
                if fm not in frame_set or tracked[fm] is not None:
                    continue
                t = float(fm - fa)
                pxm, pym = cum_pan.get(fm, (0.0, 0.0))
                mx = (pa["wx"] + vx_fit * t) - pxm
                my = (pa["wy"] + vy0_fit * t + 0.5 * g_fit * t * t) - pym
                tracked[fm] = {
                    "center": [float(mx), float(my)],
                    "conf": float(min(pa.get("conf", 0.4), pb.get("conf", 0.4)) * 0.75),
                    "bbox": [mx - bw / 2.0, my - bh / 2.0, mx + bw / 2.0, my + bh / 2.0],
                    "vx": vx_fit,
                    "vy": vy0_fit + g_fit * t,
                    "interpolated": True,
                    "predicted_only": False,
                    "state": "INTERP_PARABOLA",
                    "segment_id": seg_id,
                }
                interpolated_frames += 1

        elif etype == "PLAYER_MEDIATED":
            dist_w = math.hypot(pb["wx"] - pa["wx"], pb["wy"] - pa["wy"])
            # Verified <35 deg launch or short carry: preserve continuous segment across brief motion-blur kick
            # (strictly <= 26f AND avg speed <= 48 px/video_frame -> max step <= 96px @ stride=2, zero teleports!)
            avg_step_spd = dist_w / float(max(1, gap))
            max_gap_fill = (36 if dist_w <= 120.0 else 16) if edge.get("subtype") == "carry" else 26
            if gap <= max_gap_fill and avg_step_spd <= 48.0 and dist_w <= 540.0:
                st_label = "CARRIER_OCCLUDED" if edge.get("subtype") == "carry" else "INTERP_LAUNCH"
                for fm in range(fa + 1, fb):
                    if fm not in frame_set or tracked[fm] is not None:
                        continue
                    alpha = (fm - fa) / float(gap)
                    pxm, pym = cum_pan.get(fm, (0.0, 0.0))
                    mx = (pa["wx"] + alpha * (pb["wx"] - pa["wx"])) - pxm
                    my = (pa["wy"] + alpha * (pb["wy"] - pa["wy"])) - pym
                    tracked[fm] = {
                        "center": [float(mx), float(my)],
                        "conf": float(min(pa.get("conf", 0.4), pb.get("conf", 0.4)) * 0.75),
                        "bbox": [mx - bw / 2.0, my - bh / 2.0, mx + bw / 2.0, my + bh / 2.0],
                        "vx": 0.0,
                        "vy": 0.0,
                        "interpolated": True,
                        "predicted_only": False,
                        "state": st_label,
                        "segment_id": seg_id,
                    }
                    interpolated_frames += 1
            else:
                seg_id += 1

        else:
            # BALL_CHANGE / long off-camera punt (>45f per Amendment #4): ALWAYS break segment_id!
            # If the tracklet exited upward like a high aerial punt, emit visual cyan dashed arc only
            if len(tr.points) >= 2 and tr.v_end[1] < -4.0 and gap > 20:
                g_vis = 0.32
                vx_v, vy_v = tr.v_end
                max_vis_f = min(fb - 1, fa + 26)
                for fm in range(fa + 1, max_vis_f + 1):
                    if fm not in frame_set or tracked[fm] is not None:
                        continue
                    t = float(fm - fa)
                    pxm, pym = cum_pan.get(fm, (0.0, 0.0))
                    mx = (pa["wx"] + vx_v * t) - pxm
                    my = (pa["wy"] + vy_v * t + 0.5 * g_vis * t * t) - pym
                    if -60.0 <= mx <= (w_img + 60.0) and -60.0 <= my <= (h_img - 60.0):
                        tracked[fm] = {
                            "center": [float(mx), float(my)],
                            "conf": 0.25,
                            "bbox": [mx - 6.0, my - 6.0, mx + 6.0, my + 6.0],
                            "vx": vx_v,
                            "vy": vy_v + g_vis * t,
                            "interpolated": True,
                            "predicted_only": True,
                            "state": "PREDICTED_OFFCAMERA",
                            "segment_id": seg_id,
                        }
                        offcamera_arc_frames += 1
            seg_id += 1

    # Recompute clean pan-compensated world velocities (strictly px/video_frame) within each segment_id
    valid_fs = [f for f in frame_order if tracked[f] is not None and not tracked[f].get("predicted_only")]
    for idx_v, f_cur in enumerate(valid_fs):
        b_cur = tracked[f_cur]
        assert b_cur is not None
        s_cur = b_cur["segment_id"]
        pxc, pyc = cum_pan.get(f_cur, (0.0, 0.0))
        wcx, wcy = b_cur["center"][0] + pxc, b_cur["center"][1] + pyc

        f_prev = valid_fs[idx_v - 1] if idx_v > 0 else None
        f_next = valid_fs[idx_v + 1] if (idx_v + 1) < len(valid_fs) else None
        use_p = (
            f_prev is not None
            and (f_cur - f_prev) <= 6
            and tracked[f_prev] is not None
            and tracked[f_prev]["segment_id"] == s_cur
        )
        use_n = (
            f_next is not None
            and (f_next - f_cur) <= 6
            and tracked[f_next] is not None
            and tracked[f_next]["segment_id"] == s_cur
        )

        if use_p and use_n:
            assert f_prev is not None and f_next is not None
            bp, bn = tracked[f_prev], tracked[f_next]
            assert bp is not None and bn is not None
            pxp, pyp = cum_pan.get(f_prev, (0.0, 0.0))
            pxn, pyn = cum_pan.get(f_next, (0.0, 0.0))
            df = float(f_next - f_prev)
            b_cur["vx"] = float(((bn["center"][0] + pxn) - (bp["center"][0] + pxp)) / df)
            b_cur["vy"] = float(((bn["center"][1] + pyn) - (bp["center"][1] + pyp)) / df)
        elif use_n:
            assert f_next is not None
            bn = tracked[f_next]
            assert bn is not None
            pxn, pyn = cum_pan.get(f_next, (0.0, 0.0))
            df = float(f_next - f_cur)
            b_cur["vx"] = float(((bn["center"][0] + pxn) - wcx) / df)
            b_cur["vy"] = float(((bn["center"][1] + pyn) - wcy) / df)
        elif use_p:
            assert f_prev is not None
            bp = tracked[f_prev]
            assert bp is not None
            pxp, pyp = cum_pan.get(f_prev, (0.0, 0.0))
            df = float(f_cur - f_prev)
            b_cur["vx"] = float((wcx - (bp["center"][0] + pxp)) / df)
            b_cur["vy"] = float((wcy - (bp["center"][1] + pyp)) / df)

    # Measure max single-step world jump inside any continuous non-predicted segment (sanity diagnostic)
    max_step_jump_px = 0.0
    for idx_v in range(1, len(valid_fs)):
        fa, fb = valid_fs[idx_v - 1], valid_fs[idx_v]
        ba, bb = tracked[fa], tracked[fb]
        assert ba is not None and bb is not None
        if ba["segment_id"] != bb["segment_id"]:
            continue
        pxa, pya = cum_pan.get(fa, (0.0, 0.0))
        pxb, pyb = cum_pan.get(fb, (0.0, 0.0))
        d = math.hypot((bb["center"][0] + pxb) - (ba["center"][0] + pxa), (bb["center"][1] + pyb) - (ba["center"][1] + pya))
        if d > max_step_jump_px:
            max_step_jump_px = d

    return tracked, {
        "detected_frames": raw_detected,
        "interpolated_frames": interpolated_frames,
        "offcamera_arc_frames": offcamera_arc_frames,
        "segments_count": seg_id + 1 if selected_tracklets else 0,
        "max_step_world_jump_px": round(max_step_jump_px, 1),
    }


def solve_ball_trajectory(
    frame_order: List[int],
    raw_candidates: Dict[int, List[Dict[str, Any]]],
    player_data_by_frame: Dict[int, Any],
    cum_pan: Dict[int, Tuple[float, float]],
    pitch_top_profiles: Optional[Dict[int, Optional[np.ndarray]]] = None,
    w_img: int = 1920,
    h_img: int = 1040,
    restart_frames: Optional[List[int]] = None,
    throw_in_frames: Optional[Set[int]] = None,
    source: str = "yolo",
) -> Tuple[Dict[int, Optional[Dict[str, Any]]], Dict[str, Any]]:
    """Top-level entry point running all 4 offline physics stages."""
    if not frame_order:
        return {}, {
            "total_frames": 0,
            "detected_frames": 0,
            "interpolated_frames": 0,
            "coverage_pct": 0.0,
            "spare_ball_rejects": 0,
            "apron_rejects": 0,
            "ref_rejects": 0,
            "cleat_tracklets_killed": 0,
            "max_step_world_jump_px": 0.0,
            "ball_physics_source": source,
        }

    filtered, sup_stats = suppress_static_world_objects(
        frame_order=frame_order,
        raw_candidates=raw_candidates,
        player_data_by_frame=player_data_by_frame,
        cum_pan=cum_pan,
        pitch_top_profiles=pitch_top_profiles,
        w_img=w_img,
        h_img=h_img,
        throw_in_frames=throw_in_frames,
        source=source,
    )

    tracklets, tr_stats = build_physics_tracklets(
        frame_order=frame_order,
        filtered_candidates=filtered,
        player_data_by_frame=player_data_by_frame,
        cum_pan=cum_pan,
        source=source,
    )

    selected, edges, dag_stats = solve_global_ball_dag(
        tracklets=tracklets,
        player_data_by_frame=player_data_by_frame,
        cum_pan=cum_pan,
        pitch_top_profiles=pitch_top_profiles,
        w_img=w_img,
        h_img=h_img,
        restart_frames=restart_frames,
        throw_in_frames=throw_in_frames,
        source=source,
    )

    tracked, rec_stats = reconstruct_physics_trajectory(
        frame_order=frame_order,
        selected_tracklets=selected,
        edges=edges,
        cum_pan=cum_pan,
        w_img=w_img,
        h_img=h_img,
        player_data_by_frame=player_data_by_frame,
        pitch_top_profiles=pitch_top_profiles,
        throw_in_frames=throw_in_frames,
    )

    covered = sum(1 for f in frame_order if tracked[f] is not None and not tracked[f].get("predicted_only"))
    raw_covered = sum(1 for f in frame_order if raw_candidates.get(f))
    cov_pct = round(100.0 * covered / max(1, len(frame_order)), 1)
    raw_cov_pct = round(100.0 * raw_covered / max(1, len(frame_order)), 1)
    stats: Dict[str, Any] = {
        "total_frames": len(frame_order),
        "coverage_pct": cov_pct,
        "ball_detected_frame_pct": cov_pct,
        "raw_ball_detected_frame_pct": raw_cov_pct,
        "tracklets_total": len(tracklets),
        "dag_selected_tracklets": len(selected),
        # Compatibility keys expected by existing logs/reports
        "rejected_teleports": tr_stats["newton_rejects"],
        "spike_rejects": tr_stats["static_tracklets_killed"],
        "sock_rejects": dag_stats["cleat_tracklets_killed"],
        **sup_stats,
        **tr_stats,
        **dag_stats,
        **rec_stats,
    }
    return tracked, stats
