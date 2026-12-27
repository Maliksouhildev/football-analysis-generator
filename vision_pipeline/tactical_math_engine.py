"""
Mathematical Tactical Brain — Pressing, TacticAI Passing-Lane % & Counterfactual Ghost (Milestone B3).

Pure NumPy geometric engine (`0` API tokens, `< 1s` CPU) operating directly on `tactical_timeline.json`:
  1. `analyze_pressing_events`: classifies 4.0s post-trigger defender dynamics into
     `COUNTER_PRESS` (>=3 defenders closing at >2.5 m/s within 12m), `HIGH_TRAP`, or
     `MID_BLOCK_DROP_OFF`, and flags pressing laggards + per-defender cover shadows.
  2. `compute_passing_network`: TacticAI-style `0-99%` passing-lane openness score for a
     ball carrier's top-3 teammates using pass distance, receiver separation velocity,
     and closest opponent perpendicular interception distance to the pass segment.
  3. `simulate_counterfactual_ghost`: identifies the nearest late defender on an open
     passing lane, computes the optimal `3.0-4.5m` shift `(start_xy -> ghost_xy)` into
     the lane, and recomputes exact `lane_prob_before` vs `lane_prob_after` (e.g., 84% -> 17%).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import logging
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("vision_pipeline.tactical_math_engine")

# Calibrated visible broadcast TV pitch span (meters across normalized [0, 1]^2 frame)
DEFAULT_PITCH_X_M = 58.0
DEFAULT_PITCH_Y_M = 42.0


def _norm_to_meters(norm_xy: Any, pitch_x_m: float = DEFAULT_PITCH_X_M, pitch_y_m: float = DEFAULT_PITCH_Y_M) -> np.ndarray:
    return np.array([float(norm_xy[0]) * float(pitch_x_m), float(norm_xy[1]) * float(pitch_y_m)], dtype=np.float64)


def _meters_to_norm(m_xy: np.ndarray, pitch_x_m: float = DEFAULT_PITCH_X_M, pitch_y_m: float = DEFAULT_PITCH_Y_M) -> Tuple[float, float]:
    nx = max(0.01, min(0.99, float(m_xy[0]) / max(1e-6, float(pitch_x_m))))
    ny = max(0.01, min(0.99, float(m_xy[1]) / max(1e-6, float(pitch_y_m))))
    return round(nx, 4), round(ny, 4)


def _norm_to_screen(norm_xy: Tuple[float, float], w_img: int = 1920, h_img: int = 1040) -> List[float]:
    return [
        round(max(0.0, min(float(w_img), float(norm_xy[0]) * float(w_img))), 1),
        round(max(0.0, min(float(h_img), float(norm_xy[1]) * float(h_img))), 1),
    ]


def _point_to_segment_projection(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> Tuple[float, float, np.ndarray]:
    """
    Returns `(perp_dist, t_param, closest_point)` for point `p` relative to segment `[a, b]`.
    `t_param` is unclamped projection fraction along `b - a`; `closest_point` is clamped to `[0, 1]`.
    """
    ab = b - a
    len_sq = float(np.dot(ab, ab))
    if len_sq < 1e-9:
        return float(np.linalg.norm(p - a)), 0.0, a.copy()
    t_raw = float(np.dot(p - a, ab)) / len_sq
    t_clamped = max(0.0, min(1.0, t_raw))
    proj = a + t_clamped * ab
    return float(np.linalg.norm(p - proj)), t_raw, proj


def _estimate_velocities_at_index(
    keyframes: List[Dict[str, Any]],
    kf_idx: int,
    pitch_x_m: float = DEFAULT_PITCH_X_M,
    pitch_y_m: float = DEFAULT_PITCH_Y_M,
) -> Dict[int, np.ndarray]:
    """Estimates per-track 2D velocity vector `(vx, vy)` in m/s around `keyframes[kf_idx]`."""
    n = len(keyframes)
    if n == 0 or kf_idx < 0 or kf_idx >= n:
        return {}
    cur_kf = keyframes[kf_idx]
    cur_t = float(cur_kf.get("abs_sec", cur_kf.get("sec", kf_idx)))
    cur_pos = {int(p["track_id"]): _norm_to_meters(p["norm_xy"], pitch_x_m, pitch_y_m) for p in cur_kf.get("players", [])}

    prev_kf = keyframes[kf_idx - 1] if kf_idx > 0 else None
    next_kf = keyframes[kf_idx + 1] if kf_idx + 1 < n else None
    prev_pos = {int(p["track_id"]): _norm_to_meters(p["norm_xy"], pitch_x_m, pitch_y_m) for p in prev_kf.get("players", [])} if prev_kf else {}
    next_pos = {int(p["track_id"]): _norm_to_meters(p["norm_xy"], pitch_x_m, pitch_y_m) for p in next_kf.get("players", [])} if next_kf else {}
    prev_t = float(prev_kf.get("abs_sec", prev_kf.get("sec", kf_idx - 1))) if prev_kf else cur_t
    next_t = float(next_kf.get("abs_sec", next_kf.get("sec", kf_idx + 1))) if next_kf else cur_t

    vels: Dict[int, np.ndarray] = {}
    for tid, pos_c in cur_pos.items():
        if tid in prev_pos and tid in next_pos and (next_t - prev_t) > 1e-3:
            v = (next_pos[tid] - prev_pos[tid]) / (next_t - prev_t)
        elif tid in next_pos and (next_t - cur_t) > 1e-3:
            v = (next_pos[tid] - pos_c) / (next_t - cur_t)
        elif tid in prev_pos and (cur_t - prev_t) > 1e-3:
            v = (pos_c - prev_pos[tid]) / (cur_t - prev_t)
        else:
            v = np.zeros(2, dtype=np.float64)
        # Clamp physically unrealistic camera-pan glitches to max human sprint (10.5 m/s)
        spd = float(np.linalg.norm(v))
        if spd > 10.5:
            v = v * (10.5 / spd)
        vels[tid] = v
    return vels


def _is_ref(player: Dict[str, Any]) -> bool:
    if player.get("is_hsv_ref_outlier"):
        return True
    t = str(player.get("team", "")).strip().upper()
    r = str(player.get("role", "")).strip().upper()
    return t in ("REF", "REFEREE", "OFFICIAL", "") or r in ("REF", "REFEREE", "OFFICIAL")


def sample_torso_kit_stats(
    frame_bgr: np.ndarray,
    bbox: Any,
) -> Optional[Dict[str, Any]]:
    """
    Samples turf-masked torso median HSV/RGB + cyan referee jersey fraction from a raw BGR
    broadcast frame crop (`x: 25%..75%, y: 20%..55%`).
    """
    if frame_bgr is None or not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    try:
        import cv2
    except Exception:
        return None
    h_img, w_img = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [int(round(float(v))) for v in bbox]
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    tx1 = max(0, x1 + int(0.25 * bw))
    tx2 = min(w_img, x1 + int(0.75 * bw))
    ty1 = max(0, y1 + int(0.20 * bh))
    ty2 = min(h_img, y1 + int(0.55 * bh))
    crop = frame_bgr[ty1:ty2, tx1:tx2]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    non_turf = ~((hsv[:, :, 0] >= 32) & (hsv[:, :, 0] <= 86) & (hsv[:, :, 1] >= 45))
    hsv_px = hsv[non_turf] if np.any(non_turf) else hsv.reshape(-1, 3)
    bgr_px = crop[non_turf] if np.any(non_turf) else crop.reshape(-1, 3)
    hsv_med = np.median(hsv_px, axis=0)
    bgr_med = np.median(bgr_px, axis=0)
    cyan_frac = float(np.mean((hsv_px[:, 0] >= 82) & (hsv_px[:, 0] <= 112) & (hsv_px[:, 1] >= 65) & (hsv_px[:, 2] >= 80)))
    neon_frac = float(np.mean((hsv_px[:, 0] >= 24) & (hsv_px[:, 0] <= 52) & (hsv_px[:, 1] >= 110) & (hsv_px[:, 2] >= 150)))
    return {
        "torso_hsv": [round(float(hsv_med[0]), 1), round(float(hsv_med[1]), 1), round(float(hsv_med[2]), 1)],
        "torso_rgb": [round(float(bgr_med[2]), 1), round(float(bgr_med[1]), 1), round(float(bgr_med[0]), 1)],
        "cyan_frac": round(cyan_frac, 3),
        "neon_frac": round(neon_frac, 3),
    }


def classify_hsv_kit_outlier_referees(
    players: List[Dict[str, Any]],
    frame_bgr: Optional[np.ndarray] = None,
    rgb_outlier_dist: float = 85.0,
) -> List[Dict[str, Any]]:
    """
    Milestone F1 HSV Kit-Outlier Referee Guard:
    Filters out not only explicit `REF`/`REFEREE`/`OFFICIAL` tracks, but also any player
    whose torso jersey HSV/RGB median is a visual outlier from both teams' median kit colors
    (catching cyan/light-blue or neon referee shirts mislabeled as `REA`/`BAR`/`UNKNOWN`).
    Returns a clean copy of `players` tagged with `is_hsv_ref_outlier`.
    """
    enriched: List[Dict[str, Any]] = []
    rgb_by_team: Dict[str, List[np.ndarray]] = defaultdict(list)
    hsv_by_team: Dict[str, List[np.ndarray]] = defaultdict(list)

    for p in players:
        cp = dict(p)
        if frame_bgr is not None and cp.get("torso_rgb") is None and cp.get("bbox") is not None:
            stats = sample_torso_kit_stats(frame_bgr, cp["bbox"])
            if stats:
                cp.update(stats)
        tm = str(cp.get("team", "")).strip().upper()
        if tm not in ("REF", "REFEREE", "OFFICIAL", "") and not cp.get("is_gk"):
            if cp.get("torso_rgb") is not None:
                rgb_by_team[tm].append(np.asarray(cp["torso_rgb"], dtype=np.float64))
            if cp.get("torso_hsv") is not None:
                hsv_by_team[tm].append(np.asarray(cp["torso_hsv"], dtype=np.float64))
        enriched.append(cp)

    team_medians_rgb: Dict[str, np.ndarray] = {
        tm: np.median(np.stack(vals, axis=0), axis=0)
        for tm, vals in rgb_by_team.items()
        if len(vals) >= 3
    }
    team_medians_hsv: Dict[str, np.ndarray] = {
        tm: np.median(np.stack(vals, axis=0), axis=0)
        for tm, vals in hsv_by_team.items()
        if len(vals) >= 3
    }

    # If either team itself wears cyan/neon kits, don't false-flag that whole team!
    team_is_cyan = any(
        (82.0 <= float(hv[0]) <= 112.0 and float(hv[1]) >= 65.0 and float(hv[2]) >= 80.0)
        for hv in team_medians_hsv.values()
    )
    team_is_neon = any(
        (24.0 <= float(hv[0]) <= 52.0 and float(hv[1]) >= 110.0 and float(hv[2]) >= 150.0)
        for hv in team_medians_hsv.values()
    )

    out: List[Dict[str, Any]] = []
    for cp in enriched:
        if cp.get("is_gk"):
            cp["is_hsv_ref_outlier"] = False
            out.append(cp)
            continue
        is_outlier = False
        cyan_f = float(cp.get("cyan_frac", 0.0) or 0.0)
        neon_f = float(cp.get("neon_frac", 0.0) or 0.0)
        t_hsv = cp.get("torso_hsv")
        t_rgb = cp.get("torso_rgb")

        # 1) Explicit cyan/light-blue referee jersey check
        if not team_is_cyan and cyan_f >= 0.30:
            is_outlier = True
        elif not team_is_cyan and t_hsv is not None:
            hh, ss, vv = float(t_hsv[0]), float(t_hsv[1]), float(t_hsv[2])
            if 82.0 <= hh <= 112.0 and ss >= 65.0 and vv >= 90.0:
                is_outlier = True

        # 2) Explicit neon-yellow/lime referee jersey check
        if not is_outlier and not team_is_neon and neon_f >= 0.35:
            is_outlier = True
        elif not is_outlier and not team_is_neon and t_hsv is not None:
            hh, ss, vv = float(t_hsv[0]), float(t_hsv[1]), float(t_hsv[2])
            if 24.0 <= hh <= 52.0 and ss >= 110.0 and vv >= 150.0:
                is_outlier = True

        # 3) RGB distance outlier from BOTH teams' median kits
        if not is_outlier and len(team_medians_rgb) >= 2 and t_rgb is not None and t_hsv is not None:
            sat = float(t_hsv[1])
            rgb_v = np.asarray(t_rgb, dtype=np.float64)
            dists = [float(np.linalg.norm(rgb_v - med_r)) for med_r in team_medians_rgb.values()]
            if sat >= 55.0 and min(dists) >= float(rgb_outlier_dist):
                is_outlier = True

        cp["is_hsv_ref_outlier"] = bool(is_outlier)
        out.append(cp)
    return out


def _player_label(player: Dict[str, Any]) -> str:
    if player.get("name"):
        return str(player["name"])
    return str(player.get("tts_label") or f"Track {player.get('track_id')}")


def infer_attacking_directions(timeline: Dict[str, Any]) -> Dict[str, int]:
    """
    Dynamically infers each team's attacking X-direction (`+1` attacking right,
    `-1` attacking left) from goalkeeper and defensive-line X-positions across
    `keyframes_1hz` (zero hardcoded teams).
    """
    keyframes = list(timeline.get("keyframes_1hz") or [])
    gk_xs: Dict[str, List[float]] = defaultdict(list)
    outfield_xs: Dict[str, List[float]] = defaultdict(list)

    for kf in keyframes:
        for p in kf.get("players", []) or []:
            if _is_ref(p) or p.get("norm_xy") is None:
                continue
            team = str(p.get("team", "")).strip()
            if not team:
                continue
            x = float(p["norm_xy"][0])
            role_u = str(p.get("role", "")).upper()
            if p.get("is_gk") or role_u.startswith("GK"):
                gk_xs[team].append(x)
            else:
                outfield_xs[team].append(x)

    teams = sorted(set(gk_xs.keys()) | set(outfield_xs.keys()))
    if not teams:
        return {}
    if len(teams) == 1:
        t0 = teams[0]
        if gk_xs.get(t0):
            return {t0: 1 if float(np.median(gk_xs[t0])) < 0.50 else -1}
        return {t0: 1 if float(np.median(outfield_xs[t0])) < 0.50 else -1}

    teams.sort(key=lambda t: -(len(outfield_xs.get(t, [])) + len(gk_xs.get(t, [])) * 5))
    t_a, t_b = teams[0], teams[1]

    # 1) Primary signal: goalkeeper X-position (defends left x<0.48 -> attacks right +1)
    has_gk_a = len(gk_xs.get(t_a, [])) > 0
    has_gk_b = len(gk_xs.get(t_b, [])) > 0
    if has_gk_a and has_gk_b:
        med_a = float(np.median(gk_xs[t_a]))
        med_b = float(np.median(gk_xs[t_b]))
        return {t_a: 1, t_b: -1} if med_a < med_b else {t_a: -1, t_b: 1}
    if has_gk_a:
        med_a = float(np.median(gk_xs[t_a]))
        if med_a < 0.48:
            return {t_a: 1, t_b: -1}
        if med_a > 0.52:
            return {t_a: -1, t_b: 1}
    if has_gk_b:
        med_b = float(np.median(gk_xs[t_b]))
        if med_b < 0.48:
            return {t_b: 1, t_a: -1}
        if med_b > 0.52:
            return {t_b: -1, t_a: 1}

    # 2) Fallback: defensive-line X-position (deepest 15th percentile + median outfield X)
    def _def_line_x(xs: List[float]) -> float:
        if not xs:
            return 0.5
        arr = np.sort(np.asarray(xs, dtype=np.float64))
        p15 = float(arr[min(len(arr) - 1, int(0.15 * len(arr)))])
        med = float(np.median(arr))
        return 0.6 * p15 + 0.4 * med

    da = _def_line_x(outfield_xs.get(t_a, []))
    db = _def_line_x(outfield_xs.get(t_b, []))
    if abs(da - db) > 0.015:
        return {t_a: 1, t_b: -1} if da < db else {t_a: -1, t_b: 1}

    # 3) Tiebreaker from timeline metadata if present
    meta = timeline.get("metadata") or {}
    h_short = str((meta.get("home_team") or {}).get("short", ""))
    h_sign = int(meta.get("home_attack_sign", 1) or 1)
    if h_short in (t_a, t_b):
        other = t_b if h_short == t_a else t_a
        return {h_short: (1 if h_sign >= 0 else -1), other: (-1 if h_sign >= 0 else 1)}
    return {t_a: 1, t_b: -1}


def detect_actual_next_pass(
    keyframes: List[Dict[str, Any]],
    kf_idx: int,
    carrier_tid: int,
    carrier_team: str,
    possession_chain: Optional[List[Dict[str, Any]]] = None,
    lookahead_sec: float = 2.0,
) -> Dict[str, Any]:
    """
    Inspects actual ball motion over `[F+1 .. F+60]` (`lookahead_sec = 2.0s`) and
    `possession_chain` to ground the real next pass direction, receiver, and whether
    a long ball actually occurred.
    """
    kf = keyframes[kf_idx]
    t0 = float(kf.get("abs_sec", kf.get("sec", kf_idx)))
    chain = list(possession_chain or [])

    actual_receiver_tid: Optional[int] = None
    has_long_ball_evidence = False
    for ev in chain:
        es = float(ev.get("start_sec", -999.0))
        if not (t0 - 0.8 <= es <= t0 + float(lookahead_sec) + 0.6):
            continue
        p_tid = (ev.get("passer") or {}).get("track_id")
        r_tid = (ev.get("receiver") or {}).get("track_id")
        quals = {str(q).lower() for q in (ev.get("whoscored_qualifiers") or [])}
        if "longball" in quals:
            has_long_ball_evidence = True
        if p_tid is not None and int(p_tid) == int(carrier_tid) and r_tid is not None:
            actual_receiver_tid = int(r_tid)
            break
        if actual_receiver_tid is None and str(ev.get("team", "")) == str(carrier_team) and r_tid is not None and int(r_tid) != int(carrier_tid):
            actual_receiver_tid = int(r_tid)

    b0 = kf.get("ball_norm_xy")
    ball_vec: Optional[Tuple[float, float]] = None
    if b0 is not None:
        best_disp = 0.0
        for nxt in keyframes[kf_idx + 1:]:
            tn = float(nxt.get("abs_sec", nxt.get("sec", 0)))
            if tn - t0 > float(lookahead_sec) + 0.25:
                break
            bn = nxt.get("ball_norm_xy")
            if bn is None:
                continue
            dx = float(bn[0]) - float(b0[0])
            dy = float(bn[1]) - float(b0[1])
            d = math.hypot(dx, dy)
            if d > best_disp:
                best_disp = d
                ball_vec = (round(dx, 4), round(dy, 4))
    return {
        "actual_receiver_tid": actual_receiver_tid,
        "actual_ball_vec": ball_vec,
        "has_long_ball_evidence": has_long_ball_evidence,
    }


def compute_passing_network(
    players: List[Dict[str, Any]],
    carrier_tid: int,
    velocities_by_tid: Optional[Dict[int, np.ndarray]] = None,
    top_k: int = 3,
    pitch_x_m: float = DEFAULT_PITCH_X_M,
    pitch_y_m: float = DEFAULT_PITCH_Y_M,
    w_img: int = 1920,
    h_img: int = 1040,
    attack_dir: int = 1,
    actual_receiver_tid: Optional[int] = None,
    actual_ball_vec: Optional[Tuple[float, float]] = None,
) -> Dict[str, Any]:
    """
    TacticAI-style `0-99%` Passing-Lane Openness Score for the ball carrier's teammates,
    grounded by attacking direction (`forward_gain = (target.x - carrier.x) * attack_dir`)
    and actual next-pass trajectory so backwards safety passes are NEVER chosen as the
    primary highlighted lane.
    """
    valid_players = [p for p in players if not _is_ref(p) and p.get("norm_xy") is not None]
    carrier = next((p for p in valid_players if int(p["track_id"]) == int(carrier_tid)), None)
    if carrier is None:
        return {
            "carrier_track_id": int(carrier_tid),
            "carrier_label": None,
            "attack_dir": int(attack_dir),
            "has_progressive_option": False,
            "top_options": [],
            "progressive_options": [],
            "all_options": [],
        }

    c_team = str(carrier["team"])
    c_nx, c_ny = float(carrier["norm_xy"][0]), float(carrier["norm_xy"][1])
    c_pos = _norm_to_meters(carrier["norm_xy"], pitch_x_m, pitch_y_m)
    teammates = [p for p in valid_players if int(p["track_id"]) != int(carrier_tid) and str(p["team"]) == c_team]
    opponents = [p for p in valid_players if str(p["team"]) != c_team]

    opp_coords = (
        np.stack([_norm_to_meters(o["norm_xy"], pitch_x_m, pitch_y_m) for o in opponents], axis=0)
        if opponents else np.empty((0, 2), dtype=np.float64)
    )
    opp_tids = [int(o["track_id"]) for o in opponents]
    vels = velocities_by_tid or {}
    atk = 1 if int(attack_dir) >= 0 else -1
    b_norm_len = math.hypot(actual_ball_vec[0], actual_ball_vec[1]) if actual_ball_vec else 0.0

    options: List[Dict[str, Any]] = []
    for tm in teammates:
        tm_tid = int(tm["track_id"])
        r_nx, r_ny = float(tm["norm_xy"][0]), float(tm["norm_xy"][1])
        r_pos = _norm_to_meters(tm["norm_xy"], pitch_x_m, pitch_y_m)
        pass_vec = r_pos - c_pos
        pass_len_m = float(np.linalg.norm(pass_vec))
        if pass_len_m < 1.2:
            continue

        forward_gain = round((r_nx - c_nx) * float(atk), 4)
        forward_gain_m = round(forward_gain * float(pitch_x_m), 2)
        lateral_span_m = round(abs(r_ny - c_ny) * float(pitch_y_m), 2)
        is_progressive = forward_gain > 0.0

        ball_align_cos = 0.0
        if actual_ball_vec is not None and b_norm_len >= 0.04:
            dx_n, dy_n = r_nx - c_nx, r_ny - c_ny
            dn = math.hypot(dx_n, dy_n)
            if dn > 1e-4:
                ball_align_cos = round((dx_n * actual_ball_vec[0] + dy_n * actual_ball_vec[1]) / (dn * b_norm_len), 3)

        is_actual_pass = bool(
            (actual_receiver_tid is not None and tm_tid == int(actual_receiver_tid))
            or (actual_receiver_tid is None and ball_align_cos >= 0.80)
        )

        if not is_progressive:
            pass_type_label = "backward_safety"
        elif lateral_span_m >= 11.0:
            pass_type_label = "diagonal_switch"
        elif forward_gain_m >= 5.0:
            pass_type_label = "vertical_half_space"
        else:
            pass_type_label = "forward_progression"

        # Vectorized opponent perpendicular distances to interior pass segment [c_pos, r_pos]
        min_perp_m = 25.0
        blocker_tid: Optional[int] = None
        min_rec_marker_m = 25.0
        nearest_marker_idx: Optional[int] = None

        if len(opp_coords) > 0:
            ab = pass_vec
            len_sq = float(np.dot(ab, ab))
            t_raws = np.dot(opp_coords - c_pos, ab) / max(1e-9, len_sq)
            t_clamped = np.clip(t_raws, 0.0, 1.0)
            projs = c_pos + np.outer(t_clamped, ab)
            dists_to_seg = np.linalg.norm(opp_coords - projs, axis=1)

            # Interior lane blockers: opponents projecting between carrier and receiver (0.04..0.98)
            in_corridor = (t_raws >= 0.04) & (t_raws <= 0.98)
            if np.any(in_corridor):
                corr_dists = np.where(in_corridor, dists_to_seg, 999.0)
                best_i = int(np.argmin(corr_dists))
                min_perp_m = float(corr_dists[best_i])
                blocker_tid = opp_tids[best_i]

            rec_dists = np.linalg.norm(opp_coords - r_pos, axis=1)
            m_idx = int(np.argmin(rec_dists))
            min_rec_marker_m = float(rec_dists[m_idx])
            nearest_marker_idx = m_idx
            # Also fold close marker into effective corridor threat if sitting right at receiver
            if min_rec_marker_m < min_perp_m:
                min_perp_m = min(min_perp_m, min_rec_marker_m + 0.35)

        # Receiver separation velocity relative to nearest marker
        v_rec_sep = 0.0
        if nearest_marker_idx is not None and tm_tid in vels:
            v_r = np.asarray(vels[tm_tid], dtype=np.float64)
            v_o = np.asarray(vels.get(opp_tids[nearest_marker_idx], np.zeros(2)), dtype=np.float64)
            rel_dir = r_pos - opp_coords[nearest_marker_idx]
            rn = float(np.linalg.norm(rel_dir))
            if rn > 1e-4:
                v_rec_sep = float(np.dot(v_r - v_o, rel_dir / rn))

        # Calibrated probabilistic openness formula (0..99%)
        # d_perp=0.4m -> p_lane=0.02; d_perp=1.2m -> 0.19; d_perp=3.0m -> 0.74; d_perp=5.0m -> 0.97
        p_lane = 1.0 - math.exp(-((min_perp_m / 2.6) ** 2))
        p_dist = math.exp(-max(0.0, pass_len_m - 12.0) / 42.0)
        p_mark = 1.0 - 0.55 * math.exp(-((min_rec_marker_m / 2.2) ** 2))
        v_bonus = max(-0.05, min(0.08, 0.02 * v_rec_sep))

        raw_prob = max(0.0, min(0.99, p_lane * p_dist * p_mark + v_bonus))
        openness_pct = int(round(raw_prob * 100.0))
        openness_pct = max(0, min(99, openness_pct))

        # Tactical threat ranking: progressive & actual passes strictly outrank backwards safety passes
        threat_score = (
            (1000.0 if is_progressive else 0.0)
            + (220.0 if (is_actual_pass and is_progressive) else 0.0)
            + float(openness_pct)
            + min(25.0, max(0.0, forward_gain_m) * 1.5)
            + (12.0 if ball_align_cos >= 0.70 and is_progressive else 0.0)
        )

        # Classify ground pass (`straight`) vs lofted/diagonal switch (`curved`)
        is_lofted_switch = bool(
            pass_type_label == "diagonal_switch"
            or (pass_len_m >= 18.0 and lateral_span_m >= 11.0)
            or (pass_len_m >= 22.0)
        )
        pass_trajectory_style = "curved" if is_lofted_switch else "straight"

        options.append({
            "receiver_track_id": tm_tid,
            "receiver_name": tm.get("name"),
            "receiver_label": _player_label(tm),
            "receiver_shirt_no": tm.get("shirt_no"),
            "receiver_tier": tm.get("tier", "UNKNOWN"),
            "openness_pct": openness_pct,
            "forward_gain": forward_gain,
            "forward_gain_m": forward_gain_m,
            "lateral_span_m": lateral_span_m,
            "is_progressive": is_progressive,
            "is_actual_pass": is_actual_pass,
            "ball_align_cos": ball_align_cos,
            "pass_type_label": pass_type_label,
            "pass_trajectory_style": pass_trajectory_style,
            "threat_score": round(threat_score, 2),
            "pass_distance_m": round(pass_len_m, 2),
            "min_opp_perp_dist_m": round(min_perp_m, 2),
            "nearest_marker_dist_m": round(min_rec_marker_m, 2),
            "receiver_sep_speed_mps": round(v_rec_sep, 2),
            "blocking_defender_tid": blocker_tid,
            "from_norm_xy": [round(c_nx, 4), round(c_ny, 4)],
            "to_norm_xy": [round(r_nx, 4), round(r_ny, 4)],
            "from_screen_xy": _norm_to_screen((c_nx, c_ny), w_img, h_img),
            "to_screen_xy": _norm_to_screen((r_nx, r_ny), w_img, h_img),
        })

    options.sort(key=lambda o: (-o["threat_score"], -o["openness_pct"], o["pass_distance_m"]))
    progressive_options = [o for o in options if o["is_progressive"]]
    top_out = progressive_options[: max(1, int(top_k))]
    if len(top_out) < max(1, int(top_k)):
        seen_ids = {o["receiver_track_id"] for o in top_out}
        for o in options:
            if o["receiver_track_id"] not in seen_ids:
                top_out.append(o)
                if len(top_out) >= max(1, int(top_k)):
                    break

    return {
        "carrier_track_id": int(carrier_tid),
        "carrier_name": carrier.get("name"),
        "carrier_label": _player_label(carrier),
        "carrier_team": c_team,
        "attack_dir": atk,
        "has_progressive_option": len(progressive_options) > 0,
        "top_options": top_out,
        "progressive_options": progressive_options[: max(1, int(top_k))],
        "all_options": options,
    }


def simulate_counterfactual_ghost(
    players: List[Dict[str, Any]],
    carrier_tid: int,
    target_tid: int,
    velocities_by_tid: Optional[Dict[int, np.ndarray]] = None,
    min_shift_m: float = 3.0,
    max_shift_m: float = 4.5,
    pitch_x_m: float = DEFAULT_PITCH_X_M,
    pitch_y_m: float = DEFAULT_PITCH_Y_M,
    w_img: int = 1920,
    h_img: int = 1040,
    attack_dir: int = 1,
    has_long_ball_evidence: bool = False,
) -> Optional[Dict[str, Any]]:
    """
    Counterfactual Ghost Defender Simulator:
      - Identifies the nearest late opposing defender to the open pass lane `(carrier -> target)`.
      - Computes the optimal `3.0-4.5m` shift `(start_xy -> ghost_xy)` directly into the lane.
      - Recomputes exact `lane_prob_before` vs `lane_prob_after` via `compute_passing_network`.
    """
    valid_players = [p for p in players if not _is_ref(p) and p.get("norm_xy") is not None]
    carrier = next((p for p in valid_players if int(p["track_id"]) == int(carrier_tid)), None)
    target = next((p for p in valid_players if int(p["track_id"]) == int(target_tid)), None)
    if carrier is None or target is None:
        return None

    c_team = str(carrier["team"])
    net_before = compute_passing_network(
        valid_players, carrier_tid, velocities_by_tid=velocities_by_tid, top_k=20,
        pitch_x_m=pitch_x_m, pitch_y_m=pitch_y_m, w_img=w_img, h_img=h_img,
    )
    opt_before = next((o for o in net_before["all_options"] if int(o["receiver_track_id"]) == int(target_tid)), None)
    if opt_before is None:
        return None
    prob_before = int(opt_before["openness_pct"])

    c_pos = _norm_to_meters(carrier["norm_xy"], pitch_x_m, pitch_y_m)
    r_pos = _norm_to_meters(target["norm_xy"], pitch_x_m, pitch_y_m)
    ab = r_pos - c_pos
    ab_len = float(np.linalg.norm(ab))
    if ab_len < 1.5:
        return None

    opponents = [p for p in valid_players if str(p["team"]) != c_team and not p.get("is_gk")]
    if not opponents:
        return None

    # Evaluate every opposing outfield defender to find the optimal 3.0-4.5m lane-closing ghost
    best_cand: Optional[Dict[str, Any]] = None
    for opp in opponents:
        opp_tid = int(opp["track_id"])
        o_pos = _norm_to_meters(opp["norm_xy"], pitch_x_m, pitch_y_m)
        dist_seg, t_raw, proj = _point_to_segment_projection(o_pos, c_pos, r_pos)
        # Clamp target projection cleanly inside the interior passing corridor [0.18, 0.86]
        t_int = max(0.18, min(0.86, t_raw))
        lane_pt = c_pos + t_int * ab
        vec_to_lane = lane_pt - o_pos
        d_to_lane = float(np.linalg.norm(vec_to_lane))
        if d_to_lane < 0.3:
            continue

        # Shift length strictly within [min_shift_m, max_shift_m] toward lane_pt
        # (if defender is slightly closer than min_shift_m, shift along lane toward carrier to stay 3.0-4.5m!)
        if d_to_lane >= float(min_shift_m):
            shift_m = min(float(max_shift_m), d_to_lane)
            ghost_m = o_pos + (vec_to_lane / d_to_lane) * shift_m
        else:
            # Reach lane_pt then step along corridor toward ball carrier so total shift = min_shift_m
            rem = math.sqrt(max(0.0, float(min_shift_m) ** 2 - d_to_lane ** 2))
            u_ab = ab / ab_len
            cand_g = lane_pt - u_ab * min(rem, max(0.0, (t_int - 0.12) * ab_len))
            ghost_m = cand_g
            shift_m = float(np.linalg.norm(ghost_m - o_pos))

        ghost_norm = _meters_to_norm(ghost_m, pitch_x_m, pitch_y_m)
        mod_players = [
            ({**p, "norm_xy": [ghost_norm[0], ghost_norm[1]]} if int(p["track_id"]) == opp_tid else p)
            for p in valid_players
        ]
        net_after = compute_passing_network(
            mod_players, carrier_tid, velocities_by_tid=velocities_by_tid, top_k=20,
            pitch_x_m=pitch_x_m, pitch_y_m=pitch_y_m, w_img=w_img, h_img=h_img,
        )
        opt_after = next((o for o in net_after["all_options"] if int(o["receiver_track_id"]) == int(target_tid)), None)
        if opt_after is None:
            continue
        prob_after = int(opt_after["openness_pct"])
        drop = prob_before - prob_after

        # Score candidate by biggest probability drop while preferring realistic proximity to the lane
        score = float(drop) - 1.8 * max(0.0, d_to_lane - float(max_shift_m))
        if best_cand is None or score > best_cand["_score"]:
            start_norm = (round(float(opp["norm_xy"][0]), 4), round(float(opp["norm_xy"][1]), 4))
            best_cand = {
                "_score": score,
                "defender_track_id": opp_tid,
                "defender_name": opp.get("name"),
                "defender_label": _player_label(opp),
                "defender_team": str(opp["team"]),
                "defender_shirt_no": opp.get("shirt_no"),
                "carrier_track_id": int(carrier_tid),
                "carrier_label": _player_label(carrier),
                "target_track_id": int(target_tid),
                "target_label": _player_label(target),
                "shift_distance_m": round(float(shift_m), 2),
                "initial_dist_to_lane_m": round(float(d_to_lane), 2),
                "lane_prob_before": prob_before,
                "lane_prob_after": prob_after,
                "prob_drop_pct": int(drop),
                "start_norm_xy": [start_norm[0], start_norm[1]],
                "ghost_norm_xy": [ghost_norm[0], ghost_norm[1]],
                "start_screen_xy": _norm_to_screen(start_norm, w_img, h_img),
                "ghost_screen_xy": _norm_to_screen(ghost_norm, w_img, h_img),
                "start_pct_xy": [round(start_norm[0] * 100.0, 2), round(start_norm[1] * 100.0, 2)],
                "ghost_pct_xy": [round(ghost_norm[0] * 100.0, 2), round(ghost_norm[1] * 100.0, 2)],
                "forward_gain": round((float(target["norm_xy"][0]) - float(carrier["norm_xy"][0])) * float(1 if int(attack_dir) >= 0 else -1), 4),
                "has_long_ball_evidence": bool(has_long_ball_evidence),
                "tactical_takeaway": (
                    f"If {_player_label(opp)} shifts {shift_m:.1f}m inside, {_player_label(carrier)}'s lane to "
                    f"{_player_label(target)} drops from {prob_before}% to {prob_after}%, "
                    + ("forcing a direct long ball." if has_long_ball_evidence else "shutting down the forward progression.")
                ),
            }

    if best_cand is not None:
        best_cand.pop("_score", None)
    return best_cand


def _compute_cover_shadows(
    defender: Dict[str, Any],
    carrier: Dict[str, Any],
    teammates: List[Dict[str, Any]],
    pitch_x_m: float = DEFAULT_PITCH_X_M,
    pitch_y_m: float = DEFAULT_PITCH_Y_M,
    shadow_half_width_m: float = 2.0,
) -> Dict[str, Any]:
    """Determines which passing lanes from `carrier` fall inside `defender`'s cover shadow."""
    c_pos = _norm_to_meters(carrier["norm_xy"], pitch_x_m, pitch_y_m)
    d_pos = _norm_to_meters(defender["norm_xy"], pitch_x_m, pitch_y_m)
    blocked: List[int] = []
    open_lanes: List[int] = []

    for tm in teammates:
        tm_tid = int(tm["track_id"])
        r_pos = _norm_to_meters(tm["norm_xy"], pitch_x_m, pitch_y_m)
        perp_d, t_raw, _ = _point_to_segment_projection(d_pos, c_pos, r_pos)
        if 0.05 <= t_raw <= 0.95 and perp_d <= float(shadow_half_width_m):
            blocked.append(tm_tid)
        else:
            open_lanes.append(tm_tid)
    return {
        "defender_track_id": int(defender["track_id"]),
        "defender_label": _player_label(defender),
        "blocked_receiver_tids": blocked,
        "open_receiver_tids": open_lanes,
    }


def analyze_pressing_events(
    timeline: Dict[str, Any],
    window_sec: float = 4.0,
    counter_press_min_defs: int = 3,
    counter_press_speed_mps: float = 2.5,
    counter_press_radius_m: float = 12.0,
    pitch_x_m: float = DEFAULT_PITCH_X_M,
    pitch_y_m: float = DEFAULT_PITCH_Y_M,
) -> List[Dict[str, Any]]:
    """
    Classifies pressing triggers across `tactical_timeline.json` over the following `4.0s`
    into `COUNTER_PRESS`, `HIGH_TRAP`, or `MID_BLOCK_DROP_OFF`, and detects pressing
    laggards and per-defender cover shadows.
    """
    keyframes = list(timeline.get("keyframes_1hz") or [])
    if not keyframes:
        return []
    chain = list(timeline.get("possession_chain") or [])
    cues = list(timeline.get("telestration_cues") or [])
    attack_dirs = infer_attacking_directions(timeline)

    # Build trigger list from high_press cues + possession turnovers
    triggers: List[Dict[str, Any]] = []
    for c in cues:
        if c.get("cue_type") == "high_press":
            t0 = float((c.get("time_range_sec") or [0.0])[0])
            triggers.append({
                "trigger_source": "high_press_cue",
                "t_sec": t0,
                "clock": c.get("clock", ""),
                "carrier_team": c.get("carrier_team"),
                "carrier_track_id": c.get("carrier_track_id", c.get("primary_track_id")),
                "pressing_team": c.get("pressing_team", c.get("team")),
            })
    for idx in range(1, len(chain)):
        prev_e, cur_e = chain[idx - 1], chain[idx]
        if str(prev_e.get("team")) != str(cur_e.get("team")):
            t0 = float(cur_e.get("start_sec", 0.0))
            if not any(abs(t0 - tr["t_sec"]) < 3.0 for tr in triggers):
                triggers.append({
                    "trigger_source": "possession_turnover",
                    "t_sec": t0,
                    "clock": cur_e.get("clock", ""),
                    "carrier_team": str(cur_e.get("team")),
                    "carrier_track_id": (cur_e.get("passer") or {}).get("track_id"),
                    "pressing_team": str(prev_e.get("team")),
                })

    results: List[Dict[str, Any]] = []
    for tr in sorted(triggers, key=lambda x: x["t_sec"]):
        t0 = float(tr["t_sec"])
        # Snap to nearest keyframe at t0 and gather keyframes across [t0, t0 + window_sec]
        idx0 = min(range(len(keyframes)), key=lambda i: abs(float(keyframes[i].get("abs_sec", keyframes[i].get("sec", i))) - t0))
        kf0 = keyframes[idx0]
        t_kf0 = float(kf0.get("abs_sec", kf0.get("sec", idx0)))
        win_kfs = [
            kf for kf in keyframes[idx0:]
            if float(kf.get("abs_sec", kf.get("sec", 0))) <= t_kf0 + float(window_sec) + 0.25
        ]
        if not win_kfs:
            continue

        players0 = [p for p in kf0.get("players", []) if not _is_ref(p) and p.get("norm_xy") is not None]
        if not players0:
            continue

        ball_norm0 = kf0.get("ball_norm_xy")
        carrier_tid = tr.get("carrier_track_id")
        carrier_p = next((p for p in players0 if carrier_tid is not None and int(p["track_id"]) == int(carrier_tid)), None)
        if carrier_p is None and ball_norm0 is not None:
            b_m0 = _norm_to_meters(ball_norm0, pitch_x_m, pitch_y_m)
            carrier_p = min(players0, key=lambda p: float(np.linalg.norm(_norm_to_meters(p["norm_xy"], pitch_x_m, pitch_y_m) - b_m0)))
        if carrier_p is None:
            continue

        carrier_tid = int(carrier_p["track_id"])
        carrier_team = str(carrier_p["team"])
        ball_m0 = _norm_to_meters(ball_norm0, pitch_x_m, pitch_y_m) if ball_norm0 is not None else _norm_to_meters(carrier_p["norm_xy"], pitch_x_m, pitch_y_m)

        # Measure closing speed toward ball for every opposing non-GK defender over the next 4.0s
        opp_defs0 = [p for p in players0 if str(p["team"]) != carrier_team and not p.get("is_gk")]
        if not opp_defs0:
            continue
        pressing_team = str(opp_defs0[0]["team"])
        teammates0 = [p for p in players0 if str(p["team"]) == carrier_team and int(p["track_id"]) != carrier_tid]

        def_metrics: List[Dict[str, Any]] = []
        for d0 in opp_defs0:
            dtid = int(d0["track_id"])
            p0_m = _norm_to_meters(d0["norm_xy"], pitch_x_m, pitch_y_m)
            dist0 = float(np.linalg.norm(p0_m - ball_m0))

            # Track distance-to-ball samples across win_kfs
            close_speeds: List[float] = []
            prev_dist = dist0
            prev_t = t_kf0
            for kf_k in win_kfs[1:]:
                tk = float(kf_k.get("abs_sec", kf_k.get("sec", 0)))
                dt = tk - prev_t
                if dt <= 1e-3:
                    continue
                dk = next((p for p in kf_k.get("players", []) if int(p["track_id"]) == dtid), None)
                if dk is None or dk.get("norm_xy") is None:
                    continue
                bk_norm = kf_k.get("ball_norm_xy")
                bk_m = _norm_to_meters(bk_norm, pitch_x_m, pitch_y_m) if bk_norm is not None else ball_m0
                dist_k = float(np.linalg.norm(_norm_to_meters(dk["norm_xy"], pitch_x_m, pitch_y_m) - bk_m))
                v_close = (prev_dist - dist_k) / dt  # > 0 means closing toward ball!
                close_speeds.append(max(-10.0, min(10.0, v_close)))
                prev_dist = dist_k
                prev_t = tk

            peak_close = float(max(close_speeds)) if close_speeds else 0.0
            mean_close = float(np.mean(close_speeds)) if close_speeds else 0.0
            def_metrics.append({
                "track_id": dtid,
                "label": _player_label(d0),
                "team": pressing_team,
                "dist0_m": round(dist0, 2),
                "peak_closing_mps": round(peak_close, 2),
                "mean_closing_mps": round(mean_close, 2),
                "player_obj": d0,
            })

        # Classification thresholds per Milestone B3 spec
        n_counter_pressers = sum(
            1 for m in def_metrics
            if m["dist0_m"] <= float(counter_press_radius_m) and m["peak_closing_mps"] > float(counter_press_speed_mps)
        )
        n_trap_pressers = sum(
            1 for m in def_metrics
            if m["dist0_m"] <= float(counter_press_radius_m) and m["peak_closing_mps"] >= 1.0
        )
        n_within_12m = sum(1 for m in def_metrics if m["dist0_m"] <= float(counter_press_radius_m))
        avg_closing_top3 = float(np.mean([m["mean_closing_mps"] for m in sorted(def_metrics, key=lambda x: x["dist0_m"])[:3]]))

        if n_counter_pressers >= int(counter_press_min_defs):
            press_class = "COUNTER_PRESS"
            press_label = "Counter-Press / Gegenpress"
        elif n_trap_pressers >= 2 or (n_within_12m >= 3 and avg_closing_top3 >= 0.4):
            press_class = "HIGH_TRAP"
            press_label = "High Press Trap"
        else:
            press_class = "MID_BLOCK_DROP_OFF"
            press_label = "Mid-Block Drop-Off"

        # Identify pressing laggards (within 4..24m, slow reaction / dropping off while teammates press)
        max_team_close = max((m["peak_closing_mps"] for m in def_metrics), default=0.0)
        laggards = [
            {
                "track_id": m["track_id"],
                "label": m["label"],
                "dist0_m": m["dist0_m"],
                "mean_closing_mps": m["mean_closing_mps"],
                "reason": "dropped_off" if m["mean_closing_mps"] < 0.0 else "late_reaction",
            }
            for m in def_metrics
            if 4.0 <= m["dist0_m"] <= 24.0
            and (m["mean_closing_mps"] < 0.5 and (max_team_close >= 1.5 or m["mean_closing_mps"] < -0.3))
        ]
        laggards.sort(key=lambda x: x["mean_closing_mps"])

        # Cover shadows for top-4 closest pressing defenders
        closest_defs = sorted(def_metrics, key=lambda x: x["dist0_m"])[:4]
        cover_shadows = [
            _compute_cover_shadows(m["player_obj"], carrier_p, teammates0, pitch_x_m, pitch_y_m)
            for m in closest_defs
        ]

        # Milestone L1: Pressing Outcome Verdict over [F+1 .. F+120] (next 4.0s)
        # Verify whether the press SUCCEEDED (turnover/clearance) or was BROKEN (carrier escaped/progressed)
        c_atk_dir = int(attack_dirs.get(carrier_team, 1))
        turnover_won = False
        clearance_forced = False
        escape_passes = 0
        for ev in chain:
            es = float(ev.get("start_sec", -999.0))
            if not (t_kf0 + 0.2 <= es <= t_kf0 + float(window_sec) + 0.5):
                continue
            ev_team = str(ev.get("team", ""))
            quals_l = {str(q).lower() for q in (ev.get("whoscored_qualifiers") or [])}
            ev_type_l = str(ev.get("event_type", "")).lower()
            if ev_team == pressing_team:
                turnover_won = True
                break
            if ev_team == carrier_team:
                if "clearance" in ev_type_l or "longball" in quals_l:
                    clearance_forced = True
                else:
                    escape_passes += 1

        ball_prog_m = 0.0
        for kf_k in win_kfs[1:]:
            bk_n = kf_k.get("ball_norm_xy")
            if bk_n is not None and ball_norm0 is not None:
                dx_m = (float(bk_n[0]) - float(ball_norm0[0])) * float(pitch_x_m) * float(c_atk_dir)
                if abs(dx_m) > abs(ball_prog_m):
                    ball_prog_m = dx_m

        if turnover_won:
            press_outcome = "SUCCEEDED"
            press_outcome_reason = "pressing_team_won_possession"
        elif clearance_forced and ball_prog_m < 6.0:
            press_outcome = "SUCCEEDED"
            press_outcome_reason = "forced_clearance_or_long_dump"
        elif ball_prog_m >= 4.0 or escape_passes >= 1:
            press_outcome = "BROKEN"
            press_outcome_reason = "carrier_progressed_or_escaped_press"
        elif ball_prog_m <= -4.0:
            press_outcome = "SUCCEEDED"
            press_outcome_reason = "forced_backward_retreat"
        else:
            press_outcome = "BROKEN" if avg_closing_top3 < 0.8 else "SUCCEEDED"
            press_outcome_reason = "carrier_retained_control" if press_outcome == "BROKEN" else "contained_carrier"

        # Milestone R2: Ground passive/at-fault defender strictly on the REAL post-trigger
        # executed pass lane or carrier/ball escape trajectory over [F .. F+45] (~1.5-2.0s).
        # A defender can ONLY be blamed if they sit within [2.5m, 11.0m] of that real action
        # AND failed to close space (mean < 1.5 m/s, peak < 2.2 m/s). Otherwise -> None (team structural gap).
        action_kfs = [
            kf_k for kf_k in win_kfs
            if float(kf_k.get("abs_sec", kf_k.get("sec", 0))) <= t_kf0 + 2.05
        ] or win_kfs[:2]

        escape_pts_m: List[np.ndarray] = [ball_m0, _norm_to_meters(carrier_p["norm_xy"], pitch_x_m, pitch_y_m)]
        escape_segments_m: List[Tuple[np.ndarray, np.ndarray]] = []
        prev_ball_m = ball_m0
        prev_car_m = _norm_to_meters(carrier_p["norm_xy"], pitch_x_m, pitch_y_m)
        for kf_k in action_kfs[1:]:
            bk_n = kf_k.get("ball_norm_xy")
            if bk_n is not None:
                bm_k = _norm_to_meters(bk_n, pitch_x_m, pitch_y_m)
                escape_pts_m.append(bm_k)
                escape_segments_m.append((prev_ball_m, bm_k))
                prev_ball_m = bm_k
            ck_p = next((p for p in kf_k.get("players", []) if int(p["track_id"]) == carrier_tid and p.get("norm_xy")), None)
            if ck_p is not None:
                cm_k = _norm_to_meters(ck_p["norm_xy"], pitch_x_m, pitch_y_m)
                escape_pts_m.append(cm_k)
                escape_segments_m.append((prev_car_m, cm_k))
                prev_car_m = cm_k

        # Add executed pass lane segment (carrier -> actual receiver) if a pass occurs in [t_kf0 .. t_kf0 + 2.2s]
        actual_pass_info = detect_actual_next_pass(keyframes, idx0, carrier_tid, carrier_team, possession_chain=chain, lookahead_sec=2.2)
        exec_rec_tid = actual_pass_info.get("actual_receiver_tid")
        if exec_rec_tid is None:
            for ev in chain:
                es = float(ev.get("start_sec", -999.0))
                if t_kf0 - 0.3 <= es <= t_kf0 + 2.2 and str(ev.get("team", "")) == carrier_team:
                    rt = (ev.get("receiver") or {}).get("track_id")
                    if rt is not None:
                        exec_rec_tid = int(rt)
                        break
        exec_rec_obj = next((tm for tm in teammates0 if exec_rec_tid is not None and int(tm["track_id"]) == int(exec_rec_tid)), None)
        if exec_rec_obj is not None:
            c_m0 = _norm_to_meters(carrier_p["norm_xy"], pitch_x_m, pitch_y_m)
            r_m0 = _norm_to_meters(exec_rec_obj["norm_xy"], pitch_x_m, pitch_y_m)
            escape_segments_m.append((c_m0, r_m0))
            escape_pts_m.append(r_m0)

        def _min_dist_to_real_action_m(pt_m: np.ndarray) -> float:
            best = min(float(np.linalg.norm(pt_m - ep)) for ep in escape_pts_m)
            for s0, s1 in escape_segments_m:
                d_seg, _t, _proj = _point_to_segment_projection(pt_m, s0, s1)
                if d_seg < best:
                    best = d_seg
            return best

        passive_candidates: List[Dict[str, Any]] = []
        for m in def_metrics:
            if m["mean_closing_mps"] >= 1.5 or m["peak_closing_mps"] >= 2.2:
                continue
            d0_obj = m["player_obj"]
            d_m0 = _norm_to_meters(d0_obj["norm_xy"], pitch_x_m, pitch_y_m)
            dist_to_action_m = _min_dist_to_real_action_m(d_m0)

            # HARD R2 ANTI-HALLUCINATION GATE: Strictly [2.5m, 11.0m] of real executed pass lane or escape trajectory!
            if not (2.5 <= dist_to_action_m <= 11.0):
                continue

            tracked_tm_label = _player_label(exec_rec_obj) if exec_rec_obj is not None else None
            gap_growth_m = 0.0
            if exec_rec_obj is not None and len(action_kfs) >= 2:
                last_kf = action_kfs[-1]
                dk_last = next((p for p in last_kf.get("players", []) if int(p["track_id"]) == m["track_id"] and p.get("norm_xy")), None)
                tk_last = next((p for p in last_kf.get("players", []) if int(p["track_id"]) == int(exec_rec_obj["track_id"]) and p.get("norm_xy")), None)
                if dk_last is not None and tk_last is not None:
                    end_gap = float(np.linalg.norm(
                        _norm_to_meters(tk_last["norm_xy"], pitch_x_m, pitch_y_m)
                        - _norm_to_meters(dk_last["norm_xy"], pitch_x_m, pitch_y_m)
                    ))
                    init_rec_gap = float(np.linalg.norm(_norm_to_meters(exec_rec_obj["norm_xy"], pitch_x_m, pitch_y_m) - d_m0))
                    gap_growth_m = end_gap - init_rec_gap

            passive_candidates.append({
                "track_id": m["track_id"],
                "name": d0_obj.get("name"),
                "label": m["label"],
                "team": pressing_team,
                "shirt_no": d0_obj.get("shirt_no"),
                "gap_m": round(dist_to_action_m, 2),
                "dist_to_action_m": round(dist_to_action_m, 2),
                "gap_growth_m": round(gap_growth_m, 2),
                "mean_closing_mps": m["mean_closing_mps"],
                "untracked_runner_label": tracked_tm_label,
                "reason": "failed_to_track_escape_lane" if gap_growth_m >= 1.2 else "passive_within_escape_corridor",
                "_score": (1.8 if gap_growth_m >= 1.2 else 0.0) + max(0.0, 1.5 - m["mean_closing_mps"]) * 2.0 + max(0.0, 11.0 - dist_to_action_m) * 0.35,
            })
        passive_candidates.sort(key=lambda c: -c["_score"])
        passive_defender = None
        if passive_candidates:
            passive_defender = {k: v for k, v in passive_candidates[0].items() if k != "_score"}

        results.append({
            "trigger_source": tr["trigger_source"],
            "t_sec": round(t_kf0, 2),
            "clock": tr["clock"] or kf0.get("clock", ""),
            "carrier_team": carrier_team,
            "carrier_track_id": carrier_tid,
            "carrier_label": _player_label(carrier_p),
            "pressing_team": pressing_team,
            "press_class": press_class,
            "press_label": press_label,
            "press_outcome": press_outcome,
            "press_outcome_reason": press_outcome_reason,
            "post_trigger_ball_progress_m": round(ball_prog_m, 2),
            "passive_defender": passive_defender,
            "structural_gap_fallback": passive_defender is None,
            "defenders_within_12m": n_within_12m,
            "counter_press_closers": n_counter_pressers,
            "avg_closing_mps_top3": round(avg_closing_top3, 2),
            "defender_dynamics": [{k: v for k, v in m.items() if k != "player_obj"} for m in closest_defs],
            "laggards": laggards[:3],
            "cover_shadows": cover_shadows,
        })

    return results


def compute_formation_and_subunit_geometry(
    players: List[Dict[str, Any]],
    attack_dirs: Dict[str, int],
    ball_norm_xy: Optional[List[float]] = None,
    pressing_team: Optional[str] = None,
    pitch_x_m: float = DEFAULT_PITCH_X_M,
    pitch_y_m: float = DEFAULT_PITCH_Y_M,
    w_img: int = 1920,
    h_img: int = 1040,
    frame_bgr: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Milestone L1/F1 Lens: Computes per-freeze team line connectors (back line, midfield line),
    pressing cage polygon (4-6 defenders around ball), and secondary sub-unit pairs
    (flank duo vs. central midfield pivot) for LiveTag Pro geometry rendering.
    Applies HSV kit-outlier referee filtering whenever torso stats or `frame_bgr` are present.
    """
    kit_checked = classify_hsv_kit_outlier_referees(players, frame_bgr=frame_bgr)
    valid = [p for p in kit_checked if not _is_ref(p) and p.get("norm_xy") is not None and not p.get("is_gk")]
    by_team: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for p in valid:
        by_team[str(p["team"])].append(p)

    def _pack_line(plist: List[Dict[str, Any]]) -> Dict[str, Any]:
        # Strictly exclude REF / REFEREE / OFFICIAL from all formation geometry actors
        clean_list = [p for p in plist if not _is_ref(p)]
        # Sort top-to-bottom along pitch width (y)
        ordered = sorted(clean_list, key=lambda p: float(p["norm_xy"][1]))
        return {
            "track_ids": [int(p["track_id"]) for p in ordered],
            "labels": [_player_label(p) for p in ordered],
            "teams": [str(p.get("team", "")).strip().upper() for p in ordered],
            "norm_points": [[round(float(p["norm_xy"][0]), 4), round(float(p["norm_xy"][1]), 4)] for p in ordered],
            "screen_points": [_norm_to_screen((float(p["norm_xy"][0]), float(p["norm_xy"][1])), w_img, h_img) for p in ordered],
            "mean_x_norm": round(float(np.mean([float(p["norm_xy"][0]) for p in ordered])), 4) if ordered else 0.5,
        }

    team_lines: Dict[str, Any] = {}
    sub_units: Dict[str, List[Dict[str, Any]]] = {}

    for team, plist in by_team.items():
        atk = int(attack_dirs.get(team, 1))
        # Sort deepest (own goal) -> highest (opponent goal)
        depth_sorted = sorted(plist, key=lambda p: float(p["norm_xy"][0]) * float(atk))
        n = len(depth_sorted)
        if n >= 6:
            n_back = min(4, max(3, n // 3))
            n_mid = min(4, max(2, n - n_back - 1))
            back_p = depth_sorted[:n_back]
            mid_p = depth_sorted[n_back:n_back + n_mid]
        elif n >= 4:
            back_p = depth_sorted[:2]
            mid_p = depth_sorted[2:]
        else:
            back_p = depth_sorted
            mid_p = []

        team_lines[team] = {
            "attack_dir": atk,
            "back_line": _pack_line(back_p),
            "midfield_line": _pack_line(mid_p),
        }

        # Secondary sub-unit pairs: central midfield pivot vs wide flank duo
        t_units: List[Dict[str, Any]] = []
        central = [p for p in plist if 0.30 <= float(p["norm_xy"][1]) <= 0.70]
        if len(central) >= 2:
            # Closest central pair = midfield pivot
            best_pair = None
            best_d = 1e9
            for i in range(len(central)):
                for j in range(i + 1, len(central)):
                    d = float(np.linalg.norm(
                        _norm_to_meters(central[i]["norm_xy"], pitch_x_m, pitch_y_m)
                        - _norm_to_meters(central[j]["norm_xy"], pitch_x_m, pitch_y_m)
                    ))
                    if 2.0 <= d < best_d:
                        best_d = d
                        best_pair = (central[i], central[j])
            if best_pair is not None:
                t_units.append({
                    "subunit_type": "central_midfield_pivot",
                    "role_style": "secondary_amber",
                    "distance_m": round(best_d, 2),
                    **_pack_line(list(best_pair)),
                })

        for flank_name, cond in (
            ("top_flank_duo", lambda y: y < 0.36),
            ("bottom_flank_duo", lambda y: y > 0.64),
        ):
            flank_p = [p for p in plist if cond(float(p["norm_xy"][1]))]
            if len(flank_p) >= 2:
                flank_p.sort(key=lambda p: float(p["norm_xy"][0]) * float(atk), reverse=True)
                pair = flank_p[:2]
                d = float(np.linalg.norm(
                    _norm_to_meters(pair[0]["norm_xy"], pitch_x_m, pitch_y_m)
                    - _norm_to_meters(pair[1]["norm_xy"], pitch_x_m, pitch_y_m)
                ))
                t_units.append({
                    "subunit_type": flank_name,
                    "role_style": "secondary_amber",
                    "distance_m": round(d, 2),
                    **_pack_line(pair),
                })
        sub_units[team] = t_units

    # Pressing cage polygon: 4-6 closest defending players around ball_norm_xy sorted angularly
    cage_polygon: Optional[Dict[str, Any]] = None
    cage_team = pressing_team if pressing_team in by_team else (next(iter(by_team.keys()), None))
    if cage_team and len(by_team[cage_team]) >= 4:
        b_m = _norm_to_meters(ball_norm_xy, pitch_x_m, pitch_y_m) if ball_norm_xy is not None else np.array([pitch_x_m * 0.5, pitch_y_m * 0.5])
        cand = sorted(
            by_team[cage_team],
            key=lambda p: float(np.linalg.norm(_norm_to_meters(p["norm_xy"], pitch_x_m, pitch_y_m) - b_m)),
        )[: min(6, len(by_team[cage_team]))]
        pts_m = np.stack([_norm_to_meters(p["norm_xy"], pitch_x_m, pitch_y_m) for p in cand], axis=0)
        cx, cy = float(np.mean(pts_m[:, 0])), float(np.mean(pts_m[:, 1]))
        angles = [math.atan2(float(pt[1]) - cy, float(pt[0]) - cx) for pt in pts_m]
        order = sorted(range(len(cand)), key=lambda i: angles[i])
        ordered = [cand[i] for i in order]
        cage_polygon = {
            "team": cage_team,
            "player_count": len(ordered),
            "track_ids": [int(p["track_id"]) for p in ordered],
            "labels": [_player_label(p) for p in ordered],
            "norm_points": [[round(float(p["norm_xy"][0]), 4), round(float(p["norm_xy"][1]), 4)] for p in ordered],
            "screen_points": [_norm_to_screen((float(p["norm_xy"][0]), float(p["norm_xy"][1])), w_img, h_img) for p in ordered],
        }

    return {
        "team_lines": team_lines,
        "sub_units": sub_units,
        "pressing_cage_polygon": cage_polygon,
    }


def _box_intersects_action(
    qx0: float,
    qy0: float,
    qx1: float,
    qy1: float,
    traj_pts: List[Tuple[float, float]],
    prog_lane: Optional[Tuple[Tuple[float, float], Tuple[float, float]]],
    pad: float = 0.02,
) -> bool:
    """Returns True iff any post-freeze carrier/ball point or progressive pass segment enters `[qx0..qx1, qy0..qy1]`."""
    bx0, bx1 = qx0 - pad, qx1 + pad
    by0, by1 = qy0 - pad, qy1 + pad
    for px, py in traj_pts:
        if bx0 <= px <= bx1 and by0 <= py <= by1:
            return True
    # Also sample segments along traj_pts and prog_lane densely so fast passes through the pocket register cleanly
    segs: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
    for i in range(len(traj_pts) - 1):
        segs.append((traj_pts[i], traj_pts[i + 1]))
    if prog_lane is not None:
        segs.append(prog_lane)
    for (x0, y0), (x1, y1) in segs:
        for k in range(13):
            t = k / 12.0
            sx = x0 + (x1 - x0) * t
            sy = y0 + (y1 - y0) * t
            if bx0 <= sx <= bx1 and by0 <= sy <= by1:
                return True
    return False


def detect_exploitable_zones(
    players: List[Dict[str, Any]],
    attack_dirs: Dict[str, int],
    ball_norm_xy: Optional[List[float]] = None,
    possession_team: Optional[str] = None,
    pitch_x_m: float = DEFAULT_PITCH_X_M,
    pitch_y_m: float = DEFAULT_PITCH_Y_M,
    w_img: int = 1920,
    h_img: int = 1040,
    post_freeze_trajectory_norm: Optional[List[Tuple[float, float]]] = None,
    progressive_lane_norm: Optional[Tuple[Tuple[float, float], Tuple[float, float]]] = None,
    ref_positions_norm: Optional[List[Tuple[float, float]]] = None,
    max_centroid_y_norm: float = 0.72,
) -> Dict[str, Any]:
    """
    Milestone L1 + R2 Lens: Detects action-grounded exploitable spatial zones on any freeze frame:
      (a) `hatched_pockets`: open quadrilateral voids between a team's defensive & midfield
          lines (`width_m > 12.0m`, `depth_m >= 4.0m`, zero interior defenders).
          R2 Anti-Hallucination Guards:
            - When `post_freeze_trajectory_norm` or `progressive_lane_norm` is supplied, ONLY
              emits a pocket if the actual carrier/ball trajectory `[F+1..F+60]` or verified
              progressive pass lane intersects that zone!
            - Rejects/avoids any pocket whose centroid covers a referee (`dist < 0.06` norm).
            - Clamps pocket centroid strictly to `y <= max_centroid_y_norm` (`0.72`, i.e., `yPct <= 72%`)
              so it never collides with bottom captions.
      (b) `weak_side_isolations`: ball-side overload (`>= 3v2`) leaving a wide attacking
          receiver isolated `1v1` / `1v0` on the far flank.
    """
    valid = [p for p in players if not _is_ref(p) and p.get("norm_xy") is not None and not p.get("is_gk")]
    all_refs: List[Tuple[float, float]] = [
        (float(p["norm_xy"][0]), float(p["norm_xy"][1]))
        for p in players
        if _is_ref(p) and p.get("norm_xy") is not None
    ]
    if ref_positions_norm:
        all_refs.extend((float(r[0]), float(r[1])) for r in ref_positions_norm)

    traj_pts = [(float(pt[0]), float(pt[1])) for pt in (post_freeze_trajectory_norm or [])]
    has_action_constraint = bool(traj_pts or progressive_lane_norm is not None)

    geom = compute_formation_and_subunit_geometry(
        valid, attack_dirs, ball_norm_xy=ball_norm_xy, pitch_x_m=pitch_x_m, pitch_y_m=pitch_y_m, w_img=w_img, h_img=h_img
    )

    def _ref_hits_centroid(cx_n: float, cy_n: float) -> bool:
        return any(math.hypot(cx_n - rx, cy_n - ry) < 0.065 for rx, ry in all_refs)

    hatched_pockets: List[Dict[str, Any]] = []
    for def_team, lines in geom["team_lines"].items():
        if possession_team and def_team == possession_team and has_action_constraint:
            continue  # Exploitable open pocket belongs to the defending team!
        back_pts = lines["back_line"]["norm_points"]
        mid_pts = lines["midfield_line"]["norm_points"]
        if len(back_pts) < 2 or len(mid_pts) < 2:
            continue
        x_back = float(lines["back_line"]["mean_x_norm"])
        x_mid = float(lines["midfield_line"]["mean_x_norm"])
        x_lo, x_hi = min(x_back, x_mid), max(x_back, x_mid)
        depth_m = (x_hi - x_lo) * float(pitch_x_m)
        if depth_m < 4.0:
            continue

        # Enumerate ALL defender-free vertical corridors between the lines (also splitting around REF positions!)
        def_ys = sorted([
            float(p["norm_xy"][1])
            for p in valid
            if str(p["team"]) == def_team and (x_lo + 0.015) < float(p["norm_xy"][0]) < (x_hi - 0.015)
        ] + [
            ry for rx, ry in all_refs
            if (x_lo - 0.03) <= rx <= (x_hi + 0.03)
        ])
        y_top_lim = 0.14
        y_bot_lim = min(0.84, float(max_centroid_y_norm) + 0.10)
        y_bounds = [y_top_lim] + [y for y in def_ys if y_top_lim < y < y_bot_lim] + [y_bot_lim]

        best_cand: Optional[Dict[str, Any]] = None
        for i in range(len(y_bounds) - 1):
            y0, y1 = y_bounds[i], y_bounds[i + 1]
            # Trim bottom so centroid stays strictly <= max_centroid_y_norm (yPct <= 72%)
            if 0.5 * (y0 + y1) > float(max_centroid_y_norm):
                y1 = min(y1, 2.0 * float(max_centroid_y_norm) - y0)
            if y1 <= y0:
                continue
            span_m = (y1 - y0) * float(pitch_y_m)
            if span_m <= 12.0:
                continue

            pad_x = min(0.015, (x_hi - x_lo) * 0.12)
            pad_y = min(0.03, (y1 - y0) * 0.08)
            qx0, qx1 = round(x_lo + pad_x, 4), round(x_hi - pad_x, 4)
            qy0, qy1 = round(y0 + pad_y, 4), round(y1 - pad_y, 4)
            cx_n = round(0.5 * (qx0 + qx1), 4)
            cy_n = round(0.5 * (qy0 + qy1), 4)

            if cy_n > float(max_centroid_y_norm) + 1e-4:
                continue
            if _ref_hits_centroid(cx_n, cy_n):
                continue

            intersects = True
            if has_action_constraint:
                intersects = _box_intersects_action(qx0, qy0, qx1, qy1, traj_pts, progressive_lane_norm)
                if not intersects:
                    continue

            quad_norm = [[qx0, qy0], [qx1, qy0], [qx1, qy1], [qx0, qy1]]
            cand = {
                "defending_team": def_team,
                "width_m": round(span_m, 2),
                "depth_m": round(depth_m, 2),
                "area_m2": round(span_m * depth_m, 1),
                "centroid_norm_xy": [cx_n, cy_n],
                "centroid_y_pct": round(cy_n * 100.0, 2),
                "action_grounded": bool(intersects),
                "ref_safe": True,
                "polygon_norm_xy": quad_norm,
                "polygon_screen_xy": [_norm_to_screen((pt[0], pt[1]), w_img, h_img) for pt in quad_norm],
            }
            if best_cand is None or cand["width_m"] > best_cand["width_m"]:
                best_cand = cand

        if best_cand is not None:
            hatched_pockets.append(best_cand)

    # Weak-side 1v1 isolation detection
    weak_side_isolations: List[Dict[str, Any]] = []
    teams_present = sorted({str(p["team"]) for p in valid})
    if ball_norm_xy is not None and len(teams_present) >= 2:
        by_n = float(ball_norm_xy[1])
        ball_on_top = by_n < 0.50
        atk_teams = [possession_team] if (possession_team in teams_present) else teams_present
        for atk_t in atk_teams:
            def_t = next((t for t in teams_present if t != atk_t), None)
            if def_t is None:
                continue
            atk_p = [p for p in valid if str(p["team"]) == atk_t]
            def_p = [p for p in valid if str(p["team"]) == def_t]
            ball_side_atk = [p for p in atk_p if (float(p["norm_xy"][1]) < 0.58 if ball_on_top else float(p["norm_xy"][1]) > 0.42)]
            ball_side_def = [p for p in def_p if (float(p["norm_xy"][1]) < 0.58 if ball_on_top else float(p["norm_xy"][1]) > 0.42)]
            if len(ball_side_atk) >= 3 and len(ball_side_def) >= 2:
                # Look for wide receiver isolated on the opposite (weak) flank
                weak_cands = [
                    p for p in atk_p
                    if (float(p["norm_xy"][1]) >= 0.68 if ball_on_top else float(p["norm_xy"][1]) <= 0.32)
                ]
                for wc in weak_cands:
                    w_m = _norm_to_meters(wc["norm_xy"], pitch_x_m, pitch_y_m)
                    def_dists = sorted([float(np.linalg.norm(_norm_to_meters(d["norm_xy"], pitch_x_m, pitch_y_m) - w_m)) for d in def_p])
                    defs_within_10m = sum(1 for d in def_dists if d <= 10.0)
                    nearest_d = def_dists[0] if def_dists else 25.0
                    if defs_within_10m <= 1 and nearest_d >= 3.5:
                        wx, wy = round(float(wc["norm_xy"][0]), 4), round(float(wc["norm_xy"][1]), 4)
                        weak_side_isolations.append({
                            "attacking_team": atk_t,
                            "defending_team": def_t,
                            "receiver_track_id": int(wc["track_id"]),
                            "receiver_label": _player_label(wc),
                            "receiver_shirt_no": wc.get("shirt_no"),
                            "weak_flank": "bottom" if ball_on_top else "top",
                            "ball_side_overload": f"{len(ball_side_atk)}v{len(ball_side_def)}",
                            "defenders_within_10m": defs_within_10m,
                            "nearest_defender_dist_m": round(nearest_d, 2),
                            "isolation_radius_m": round(min(9.0, max(4.5, nearest_d * 0.75)), 2),
                            "zone_center_norm_xy": [wx, wy],
                            "zone_center_screen_xy": _norm_to_screen((wx, wy), w_img, h_img),
                        })

    return {
        "hatched_pockets": hatched_pockets,
        "weak_side_isolations": weak_side_isolations,
    }


def enforce_non_overlapping_clip_windows(
    clip_windows: List[Dict[str, Any]],
    min_frame: int = 0,
    max_frame: Optional[int] = None,
    min_window_frames: int = 30,
) -> List[Dict[str, Any]]:
    """
    Milestone L1 Invariant: Enforces strictly monotonic non-overlapping chronological
    clip windows (`clip[i+1].start_frame > clip[i].end_frame`) across all narrative beats
    so duplicate corner-flag replays (`12:19-12:22` overlap) are mathematically impossible.
    """
    if not clip_windows:
        return []
    ordered = sorted(
        [dict(w) for w in clip_windows],
        key=lambda w: (int(w.get("start_frame", 0)), int(w.get("end_frame", 0))),
    )
    out: List[Dict[str, Any]] = []
    cursor = int(min_frame)
    hi_cap = int(max_frame) if max_frame is not None else 10**9

    for idx, w in enumerate(ordered):
        s_raw = int(w.get("start_frame", cursor))
        e_raw = int(w.get("end_frame", s_raw + min_window_frames))
        span = max(int(min_window_frames), e_raw - s_raw)

        # Strictly greater than previous end_frame (`start_frame >= prev_end + 1`)
        s_new = max(cursor, s_raw)
        # Reserve enough room if max_frame is bounded
        rem_beats = len(ordered) - idx - 1
        max_s_allowed = hi_cap - (rem_beats + 1) * int(min_window_frames) - rem_beats
        if max_frame is not None and s_new > max_s_allowed:
            s_new = max(cursor, max_s_allowed)
        e_new = min(hi_cap - rem_beats * (int(min_window_frames) + 1), s_new + span)
        if e_new < s_new + 1:
            e_new = min(hi_cap, s_new + max(1, min_window_frames))

        item = dict(w)
        item["start_frame"] = int(s_new)
        item["end_frame"] = int(e_new)
        out.append(item)
        cursor = int(e_new) + 1

    return out


def enrich_tactical_timeline(
    timeline_path: Path | str,
    out_path: Optional[Path | str] = None,
    pitch_x_m: float = DEFAULT_PITCH_X_M,
    pitch_y_m: float = DEFAULT_PITCH_Y_M,
) -> Dict[str, Any]:
    """
    Runs all 3 pure-NumPy math modules on `tactical_timeline.json` (`0` API tokens, `< 1s`)
    and writes `tactical_analysis_enriched.json`.
    """
    t0 = time.time()
    tl_path = Path(timeline_path)
    timeline = json.loads(tl_path.read_text(encoding="utf-8"))
    meta = timeline.get("metadata", {})
    w_img = int(meta.get("resolution", {}).get("width", 1920))
    h_img = int(meta.get("resolution", {}).get("height", 1040))
    keyframes = list(timeline.get("keyframes_1hz") or [])
    cues = list(timeline.get("telestration_cues") or [])
    chain = list(timeline.get("possession_chain") or [])

    # 0. Dynamic attacking directions (+1 right, -1 left) from GK & defensive-line geometry
    attack_dirs = infer_attacking_directions(timeline)

    # 1. Pressing classifier + laggards + cover shadows
    pressing_analysis = analyze_pressing_events(timeline, pitch_x_m=pitch_x_m, pitch_y_m=pitch_y_m)

    # 2. Passing networks + Counterfactual Ghost simulation + 8-Lens Spatial Geometry
    passing_networks: List[Dict[str, Any]] = []
    counterfactual_ghosts: List[Dict[str, Any]] = []
    spatial_geometry_snapshots: List[Dict[str, Any]] = []
    raw_clip_windows: List[Dict[str, Any]] = []
    fps = float(meta.get("fps", 30.0))
    clip_start_abs = float((meta.get("match_clock_range") or {}).get("start_sec", 0.0))
    clip_end_abs = float((meta.get("match_clock_range") or {}).get("end_sec", clip_start_abs + 90.0))
    max_clip_f = max(120, int(round((clip_end_abs - clip_start_abs) * fps)))

    sample_moments: List[Tuple[int, Optional[int], str, str]] = []
    for cue in cues:
        t_c = float((cue.get("time_range_sec") or [0.0])[0])
        if keyframes:
            k_i = min(range(len(keyframes)), key=lambda i: abs(float(keyframes[i].get("abs_sec", keyframes[i].get("sec", i))) - t_c))
            sample_moments.append((k_i, cue.get("carrier_track_id", cue.get("primary_track_id")), str(cue.get("cue_type")), str(cue.get("clock", ""))))

    for k_i in range(0, len(keyframes), 10):
        if not any(abs(k_i - m[0]) <= 2 for m in sample_moments):
            sample_moments.append((k_i, None, "periodic_snapshot", str(keyframes[k_i].get("clock", ""))))

    for k_i, explicit_cid, m_type, m_clk in sorted(sample_moments, key=lambda x: x[0]):
        kf = keyframes[k_i]
        players = [p for p in kf.get("players", []) if not _is_ref(p) and p.get("norm_xy") is not None]
        if len(players) < 4:
            continue
        cid = explicit_cid
        if cid is None or not any(int(p["track_id"]) == int(cid) for p in players):
            bn = kf.get("ball_norm_xy")
            if bn is None:
                continue
            bm = _norm_to_meters(bn, pitch_x_m, pitch_y_m)
            near_p = min(players, key=lambda p: float(np.linalg.norm(_norm_to_meters(p["norm_xy"], pitch_x_m, pitch_y_m) - bm)))
            cid = int(near_p["track_id"])

        carrier_obj = next((p for p in players if int(p["track_id"]) == int(cid)), None)
        if carrier_obj is None:
            continue
        c_team = str(carrier_obj.get("team", ""))
        atk_dir = int(attack_dirs.get(c_team, 1))
        actual_info = detect_actual_next_pass(keyframes, k_i, int(cid), c_team, possession_chain=chain, lookahead_sec=2.0)

        vels = _estimate_velocities_at_index(keyframes, k_i, pitch_x_m, pitch_y_m)
        net = compute_passing_network(
            players,
            int(cid),
            velocities_by_tid=vels,
            top_k=3,
            pitch_x_m=pitch_x_m,
            pitch_y_m=pitch_y_m,
            w_img=w_img,
            h_img=h_img,
            attack_dir=atk_dir,
            actual_receiver_tid=actual_info["actual_receiver_tid"],
            actual_ball_vec=actual_info["actual_ball_vec"],
        )
        # Never pick a snapshot whose primary option is a backwards safety pass (forward_gain <= 0)
        if not net["progressive_options"]:
            continue
        net_entry = {
            "keyframe_sec": int(kf.get("sec", k_i)),
            "abs_sec": float(kf.get("abs_sec", k_i)),
            "clock": m_clk or kf.get("clock", ""),
            "moment_type": m_type,
            "actual_receiver_tid": actual_info["actual_receiver_tid"],
            "actual_ball_vec": list(actual_info["actual_ball_vec"]) if actual_info["actual_ball_vec"] else None,
            "has_long_ball_evidence": bool(actual_info["has_long_ball_evidence"]),
            **{k: v for k, v in net.items() if k not in ("all_options", "progressive_options")},
        }
        passing_networks.append(net_entry)

        # Milestone L1: Formation/sub-unit geometry + hatched pockets & weak-side isolations at this moment
        opp_team = next((t for t in attack_dirs.keys() if t != c_team), None)
        form_geom = compute_formation_and_subunit_geometry(
            players,
            attack_dirs,
            ball_norm_xy=kf.get("ball_norm_xy"),
            pressing_team=opp_team,
            pitch_x_m=pitch_x_m,
            pitch_y_m=pitch_y_m,
            w_img=w_img,
            h_img=h_img,
        )
        # Milestone R2: Ground hatched pockets strictly on real post-freeze play [F+1..F+60] or progressive lane
        t_cur = float(kf.get("abs_sec", k_i))
        post_traj_norm: List[Tuple[float, float]] = []
        for kf_f in keyframes[k_i:]:
            tf = float(kf_f.get("abs_sec", 0.0))
            if tf > t_cur + 2.1:
                break
            if kf_f.get("ball_norm_xy") is not None:
                bn_f = kf_f["ball_norm_xy"]
                post_traj_norm.append((float(bn_f[0]), float(bn_f[1])))
            cf_p = next((p for p in kf_f.get("players", []) if int(p["track_id"]) == int(cid) and p.get("norm_xy")), None)
            if cf_p is not None:
                post_traj_norm.append((float(cf_p["norm_xy"][0]), float(cf_p["norm_xy"][1])))
        top_prog_opt = net["progressive_options"][0]
        prog_lane_norm = (
            (float(top_prog_opt["from_norm_xy"][0]), float(top_prog_opt["from_norm_xy"][1])),
            (float(top_prog_opt["to_norm_xy"][0]), float(top_prog_opt["to_norm_xy"][1])),
        )
        ref_pts_norm = [
            (float(p["norm_xy"][0]), float(p["norm_xy"][1]))
            for p in kf.get("players", [])
            if _is_ref(p) and p.get("norm_xy") is not None
        ]

        zones = detect_exploitable_zones(
            players,
            attack_dirs,
            ball_norm_xy=kf.get("ball_norm_xy"),
            possession_team=c_team,
            pitch_x_m=pitch_x_m,
            pitch_y_m=pitch_y_m,
            w_img=w_img,
            h_img=h_img,
            post_freeze_trajectory_norm=post_traj_norm,
            progressive_lane_norm=prog_lane_norm,
            ref_positions_norm=ref_pts_norm,
            max_centroid_y_norm=0.72,
        )
        spatial_geometry_snapshots.append({
            "keyframe_sec": int(kf.get("sec", k_i)),
            "abs_sec": float(kf.get("abs_sec", k_i)),
            "clock": m_clk or kf.get("clock", ""),
            "moment_type": m_type,
            "possession_team": c_team,
            **form_geom,
            **zones,
        })
        loc_f = int(round((float(kf.get("abs_sec", k_i)) - clip_start_abs) * fps))
        raw_clip_windows.append({
            "moment_type": m_type,
            "clock": m_clk or kf.get("clock", ""),
            "start_frame": max(0, loc_f - int(round(3.0 * fps))),
            "end_frame": min(max_clip_f, loc_f + int(round(5.0 * fps))),
        })

        # Ground GhostCounterfactualOverlay strictly on a real progressive/dangerous lane (forward_gain > 0)
        top_opt = net["progressive_options"][0]
        if top_opt["openness_pct"] >= 50 and float(top_opt["forward_gain"]) > 0.0:
            ghost = simulate_counterfactual_ghost(
                players=players,
                carrier_tid=int(cid),
                target_tid=int(top_opt["receiver_track_id"]),
                velocities_by_tid=vels,
                min_shift_m=3.0,
                max_shift_m=4.5,
                pitch_x_m=pitch_x_m,
                pitch_y_m=pitch_y_m,
                w_img=w_img,
                h_img=h_img,
                attack_dir=atk_dir,
                has_long_ball_evidence=bool(actual_info["has_long_ball_evidence"]),
            )
            if ghost is not None and ghost["prob_drop_pct"] >= 20 and float(ghost.get("forward_gain", 0.0)) > 0.0:
                counterfactual_ghosts.append({
                    "keyframe_sec": int(kf.get("sec", k_i)),
                    "abs_sec": float(kf.get("abs_sec", k_i)),
                    "clock": m_clk or kf.get("clock", ""),
                    "moment_type": m_type,
                    "is_actual_pass": bool(top_opt.get("is_actual_pass")),
                    "pass_type_label": str(top_opt.get("pass_type_label", "forward_progression")),
                    **ghost,
                })

    counterfactual_ghosts.sort(key=lambda g: (0 if g.get("is_actual_pass") else 1, -g["prob_drop_pct"]))
    chronological_clip_windows = enforce_non_overlapping_clip_windows(raw_clip_windows, min_frame=0, max_frame=max_clip_f)
    elapsed_ms = round((time.time() - t0) * 1000.0, 1)

    total_pockets = sum(len(s.get("hatched_pockets") or []) for s in spatial_geometry_snapshots)
    total_isolations = sum(len(s.get("weak_side_isolations") or []) for s in spatial_geometry_snapshots)
    press_outcomes = {
        k: sum(1 for r in pressing_analysis if r.get("press_outcome") == k)
        for k in ("SUCCEEDED", "BROKEN")
    }

    enriched = {
        "metadata": meta,
        "attacking_directions": attack_dirs,
        "math_summary": {
            "elapsed_ms": elapsed_ms,
            "api_tokens_used": 0,
            "pressing_events_analyzed": len(pressing_analysis),
            "pressing_class_counts": {
                cls: sum(1 for r in pressing_analysis if r["press_class"] == cls)
                for cls in ("COUNTER_PRESS", "HIGH_TRAP", "MID_BLOCK_DROP_OFF")
            },
            "pressing_outcome_counts": press_outcomes,
            "passing_networks_computed": len(passing_networks),
            "counterfactual_ghosts_found": len(counterfactual_ghosts),
            "best_ghost_drop_pct": counterfactual_ghosts[0]["prob_drop_pct"] if counterfactual_ghosts else 0,
            "spatial_snapshots_computed": len(spatial_geometry_snapshots),
            "hatched_pockets_found": total_pockets,
            "weak_side_isolations_found": total_isolations,
        },
        "pressing_analysis": pressing_analysis,
        "passing_networks": passing_networks,
        "counterfactual_ghosts": counterfactual_ghosts,
        "spatial_geometry": spatial_geometry_snapshots,
        "chronological_clip_windows": chronological_clip_windows,
        "telestration_cues": cues,
        "possession_chain": timeline.get("possession_chain", []),
    }

    target_out = Path(out_path) if out_path is not None else (tl_path.parent / "tactical_analysis_enriched.json")
    target_out.write_text(json.dumps(enriched, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(
        "[Tactical Math Engine] Saved %s in %.1f ms (0 API tokens) | pressing=%d | pass_nets=%d | ghosts=%d (best drop=%d%%)",
        target_out,
        elapsed_ms,
        len(pressing_analysis),
        len(passing_networks),
        len(counterfactual_ghosts),
        enriched["math_summary"]["best_ghost_drop_pct"],
    )
    return enriched


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Pure-NumPy Tactical Math Engine (Milestone B3)")
    ap.add_argument("--timeline", default="output/screen_rec_171709_v13_prod/tactical_timeline.json")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    enrich_tactical_timeline(Path(args.timeline), Path(args.out) if args.out else None)
