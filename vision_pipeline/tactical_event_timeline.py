"""
Milestone A1: Deterministic Tactical Event Timeline & Kinematic Role Classifier
(`vision_pipeline/tactical_event_timeline.py`).

Fuses WhoScored ground-truth match events with 2D player/ball tracking trajectories
into a dense, chronological play-by-play timeline (`tactical_event_timeline.json`)
using pure NumPy geometry (`0` API tokens, `< 0.5s` CPU).

Core modules:
  1. Velocity-Based Tactical Role Classifier (`classify_defender_tactical_role`,
     `classify_defenders_around_carrier`):
     Distinguishes `ACTIVE_PRESSER` (closing speed >= 2.0 m/s AND angle < 45 deg,
     not retreating toward own goal), `CHASING_FROM_BEHIND`, and `RETREATING_SCREENING`
     (moving back toward own goal `vx * opp_attack_dir > 0.4 m/s` or screening forward lanes).
     Retreating/screening defenders are NEVER counted as active pressers.
  2. Marking & Structural State Detector (`detect_marking_and_structural_state`):
     Detects `MAN_MARKING` (<= 3.5m velocity-matched), `ZONAL_BLOCK` (compact horizontal
     line holding shape), and `MARKING_BREAKDOWN` (runner sprinting past stationary defender).
  3. Chronological Event Log & Hard 6.0s Outcome Truth (`compute_verified_outcome`,
     `build_tactical_event_timeline`, `export_tactical_event_timeline`):
     Emits sequences with mandatory `verified_outcome` in
     `{PROGRESSION_SUCCESS, TURNOVER_LOST, SHOT_CREATED, RESET_BACKWARD, FOUL_STOPPAGE}`.
     Hard rule: if possession flips to the opponent within `6.0s`, `verified_outcome`
     MUST be `TURNOVER_LOST`.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import logging
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from vision_pipeline.tactical_math_engine import (
    DEFAULT_PITCH_X_M,
    DEFAULT_PITCH_Y_M,
    _is_ref,
    _norm_to_meters,
    _point_to_segment_projection,
    infer_attacking_directions,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("vision_pipeline.tactical_event_timeline")

VALID_DEFENDER_ROLES = ("ACTIVE_PRESSER", "CHASING_FROM_BEHIND", "RETREATING_SCREENING")
VALID_MARKING_STATES = ("MAN_MARKING", "ZONAL_BLOCK", "MARKING_BREAKDOWN", "TRANSITIONAL_SHAPE")
VALID_VERIFIED_OUTCOMES = (
    "PROGRESSION_SUCCESS",
    "TURNOVER_LOST",
    "SHOT_CREATED",
    "RESET_BACKWARD",
    "FOUL_STOPPAGE",
)

_SHOT_EVENT_TYPES = {"goal", "savedshot", "missedshots", "shotonpost", "shot"}
_FOUL_EVENT_TYPES = {"foul", "card", "offsideprovoked", "offsidepass", "offsidegiven"}
_POSSESSION_GAIN_TYPES = {
    "pass",
    "ballrecovery",
    "interception",
    "tackle",
    "takeon",
    "clearance",
    "balltouch",
    "savedshot",
    "missedshots",
    "shotonpost",
    "goal",
    "carry",
    "dribble",
    "shot",
}
_DISRUPTIVE_DEFENSIVE_TYPES = {"tackle", "interception", "ballrecovery", "clearance"}


def _format_clock(t_sec: float) -> str:
    sec_i = max(0, int(round(float(t_sec))))
    return f"{sec_i // 60:02d}:{sec_i % 60:02d}"


def format_safe_actor_label(
    entity: Optional[Dict[str, Any]],
    team_short: str = "",
    norm_xy: Optional[Sequence[float]] = None,
    attack_dir: int = 1,
) -> Tuple[str, str]:
    """
    Names a player ONLY when `tier` is `CERTAIN` or `PROBABLE` and `name` is present.
    Otherwise emits a neutral positional role (e.g., `'REA right winger'`, `'BAR central midfielder'`)
    with ZERO hallucinated names and ZERO `ST<id>`/`TRACK` debug jargon.
    Returns `(label, tier)`.
    """
    e = entity or {}
    tier = str(e.get("tier") or ("CERTAIN" if e.get("name") else "UNKNOWN")).upper()
    name = str(e.get("name") or "").strip()
    if tier in ("CERTAIN", "PROBABLE") and name:
        return name, tier

    t_code = str(e.get("team") or team_short or "team").strip().upper()
    if bool(e.get("is_gk")):
        return f"{t_code} goalkeeper", "UNKNOWN"

    # Infer neutral zone role from (x, y) & attacking direction
    nx = float(norm_xy[0]) if (norm_xy and len(norm_xy) >= 2) else 0.5
    ny = float(norm_xy[1]) if (norm_xy and len(norm_xy) >= 2) else 0.5
    atk = 1 if int(attack_dir) >= 0 else -1
    # Progress along team's attacking axis: 0 = own goal, 1 = opponent goal
    prog = nx if atk > 0 else (1.0 - nx)
    # Lateral side relative to team's attacking direction
    # When attacking right (+1), top (y<0.30) is left flank, bottom (y>0.70) is right flank
    if ny < 0.30:
        side = "left" if atk > 0 else "right"
    elif ny > 0.70:
        side = "right" if atk > 0 else "left"
    else:
        side = "central"

    if prog < 0.35:
        role = f"{side} fullback" if side != "central" else "center back"
    elif prog > 0.66:
        role = f"{side} winger" if side != "central" else "forward"
    else:
        role = f"{side} midfielder"
    return f"{t_code} {role}".strip(), "UNKNOWN"


def _build_track_series_from_keyframes(
    keyframes: List[Dict[str, Any]],
    pitch_x_m: float = DEFAULT_PITCH_X_M,
    pitch_y_m: float = DEFAULT_PITCH_Y_M,
) -> Dict[int, List[Tuple[float, np.ndarray]]]:
    """Indexes per-track `(t_sec, pos_m)` samples sorted chronologically for fast `±0.4s` velocity math."""
    series: Dict[int, List[Tuple[float, np.ndarray]]] = defaultdict(list)
    for kf in keyframes:
        t = float(kf.get("abs_sec", kf.get("sec", 0.0)))
        for p in kf.get("players", []) or []:
            if _is_ref(p) or p.get("norm_xy") is None:
                continue
            tid = int(p["track_id"])
            series[tid].append((t, _norm_to_meters(p["norm_xy"], pitch_x_m, pitch_y_m)))
    for tid in series:
        series[tid].sort(key=lambda r: r[0])
    return dict(series)


def _interp_pos_at_time(
    rows: List[Tuple[float, np.ndarray]],
    t_query: float,
    max_gap_sec: float = 2.0,
) -> Optional[np.ndarray]:
    if not rows:
        return None
    if t_query <= rows[0][0]:
        return rows[0][1] if (rows[0][0] - t_query) <= max_gap_sec else None
    if t_query >= rows[-1][0]:
        return rows[-1][1] if (t_query - rows[-1][0]) <= max_gap_sec else None
    lo, hi = 0, len(rows) - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if rows[mid][0] <= t_query:
            lo = mid
        else:
            hi = mid
    t0, p0 = rows[lo]
    t1, p1 = rows[hi]
    dt = t1 - t0
    if dt <= 1e-6 or dt > max_gap_sec:
        return p0 if abs(t_query - t0) <= abs(t1 - t_query) else p1
    alpha = (t_query - t0) / dt
    return p0 + alpha * (p1 - p0)


def compute_velocity_pm_window(
    track_series: Dict[int, List[Tuple[float, np.ndarray]]],
    t_sec: float,
    half_window_sec: float = 0.4,
    max_speed_mps: float = 10.5,
) -> Dict[int, np.ndarray]:
    """
    Computes each track's 2D velocity vector `(vx, vy)` in m/s over `[t_sec - 0.4s, t_sec + 0.4s]`.
    Works seamlessly on both high-rate (15-30Hz) tracks and 1Hz keyframes.
    """
    hw = max(0.05, float(half_window_sec))
    t_lo = float(t_sec) - hw
    t_hi = float(t_sec) + hw
    vels: Dict[int, np.ndarray] = {}

    for tid, rows in track_series.items():
        if len(rows) < 2:
            vels[tid] = np.zeros(2, dtype=np.float64)
            continue
        # Clamp query window to the track's own observed span if within 1.2s of t_sec
        t_start = max(t_lo, rows[0][0])
        t_end = min(t_hi, rows[-1][0])
        if t_end - t_start < 0.08:
            # Try a fallback symmetric local difference around nearest sample
            p_c = _interp_pos_at_time(rows, t_sec, max_gap_sec=1.5)
            if p_c is None:
                continue
            vels[tid] = np.zeros(2, dtype=np.float64)
            continue
        p0 = _interp_pos_at_time(rows, t_start, max_gap_sec=2.0)
        p1 = _interp_pos_at_time(rows, t_end, max_gap_sec=2.0)
        if p0 is None or p1 is None:
            continue
        v = (p1 - p0) / (t_end - t_start)
        spd = float(np.linalg.norm(v))
        if spd > float(max_speed_mps):
            v = v * (float(max_speed_mps) / spd)
        vels[tid] = v
    return vels


def classify_defender_tactical_role(
    defender_pos_m: Sequence[float],
    defender_vel_mps: Sequence[float],
    carrier_pos_m: Sequence[float],
    opp_attack_dir: int,
    forward_teammates_m: Optional[List[Sequence[float]]] = None,
    active_presser_min_closing_mps: float = 2.0,
    active_presser_max_angle_deg: float = 45.0,
    retreat_min_vx_mps: float = 0.4,
) -> Dict[str, Any]:
    """
    Velocity-based defender tactical role classifier (kills the '3 retreating defenders = 3 pressers' lie):
      - `ACTIVE_PRESSER`: Closing speed toward carrier `>= 2.0 m/s` AND angle to carrier `< 45°`
        AND NOT retreating toward own goal AND NOT trailing from behind the carrier.
      - `CHASING_FROM_BEHIND`: Trailing behind the carrier along `opp_attack_dir` while closing
        toward the carrier (`closing_speed >= 1.2 m/s`, `angle < 60°`).
      - `RETREATING_SCREENING`: Moving back toward own goal (`vx * opp_attack_dir > 0.4 m/s`)
        OR holding/screening position between the carrier and forward attacking teammates.
        NEVER counted as `ACTIVE_PRESSER`.
    """
    d_pos = np.asarray(defender_pos_m, dtype=np.float64)
    d_vel = np.asarray(defender_vel_mps, dtype=np.float64)
    c_pos = np.asarray(carrier_pos_m, dtype=np.float64)
    atk = 1 if int(opp_attack_dir) >= 0 else -1

    to_carrier = c_pos - d_pos
    dist_m = float(np.linalg.norm(to_carrier))
    speed_mps = float(np.linalg.norm(d_vel))

    if dist_m > 1e-6:
        u_tc = to_carrier / dist_m
        closing_speed_mps = float(np.dot(d_vel, u_tc))
        if speed_mps > 1e-5:
            cos_a = max(-1.0, min(1.0, closing_speed_mps / speed_mps))
            angle_deg = float(math.degrees(math.acos(cos_a)))
        else:
            angle_deg = 180.0
    else:
        closing_speed_mps = 0.0
        angle_deg = 0.0

    # Positive along `opp_attack_dir` means moving toward the defending team's own goal (retreating!)
    retreat_vx_mps = float(d_vel[0]) * float(atk)
    # Positive means the carrier is AHEAD of the defender toward the defender's own goal (defender is behind!)
    behind_carrier_m = float(c_pos[0] - d_pos[0]) * float(atk)
    is_behind_carrier = behind_carrier_m > 1.0

    # Check whether defender sits in a screening corridor between carrier and a forward attacking teammate
    is_screening_lane = False
    for tm in (forward_teammates_m or []):
        tm_m = np.asarray(tm, dtype=np.float64)
        # Only count teammates at least level or forward of carrier along `opp_attack_dir`
        if (tm_m[0] - c_pos[0]) * float(atk) < -1.0:
            continue
        perp_d, t_raw, _proj = _point_to_segment_projection(d_pos, c_pos, tm_m)
        if 0.08 <= t_raw <= 0.92 and perp_d <= 3.5:
            is_screening_lane = True
            break

    # Priority decision tree:
    # 1) Trailing behind carrier's attacking vector while closing -> CHASING_FROM_BEHIND
    if is_behind_carrier and closing_speed_mps >= 1.2 and angle_deg < 60.0:
        role = "CHASING_FROM_BEHIND"
        reason = "closing_from_behind_carrier_vector"
    # 2) Moving back toward own goal (`vx * opp_attack_dir > 0.4 m/s`) -> RETREATING_SCREENING (NEVER presser!)
    elif retreat_vx_mps > float(retreat_min_vx_mps):
        role = "RETREATING_SCREENING"
        reason = "retreating_toward_own_goal"
    # 3) Aggressively closing head-on/angled (`closing >= 2.0 m/s` AND `angle < 45°`) -> ACTIVE_PRESSER
    elif closing_speed_mps >= float(active_presser_min_closing_mps) and angle_deg < float(active_presser_max_angle_deg):
        role = "ACTIVE_PRESSER"
        reason = "high_velocity_direct_press"
    # 4) Holding position / jockeying / screening forward lanes -> RETREATING_SCREENING
    else:
        role = "RETREATING_SCREENING"
        reason = "screening_forward_passing_lane" if is_screening_lane else "holding_defensive_shape"

    return {
        "role": role,
        "reason": reason,
        "dist_to_carrier_m": round(dist_m, 2),
        "speed_mps": round(speed_mps, 2),
        "vx_mps": round(float(d_vel[0]), 2),
        "vy_mps": round(float(d_vel[1]), 2),
        "closing_speed_mps": round(closing_speed_mps, 2),
        "angle_to_carrier_deg": round(angle_deg, 1),
        "retreat_vx_mps": round(retreat_vx_mps, 2),
        "is_screening_lane": bool(is_screening_lane),
    }


def classify_defenders_around_carrier(
    players: List[Dict[str, Any]],
    velocities_by_tid: Dict[int, np.ndarray],
    carrier: Dict[str, Any],
    attack_dirs: Dict[str, int],
    radius_m: float = 14.0,
    pitch_x_m: float = DEFAULT_PITCH_X_M,
    pitch_y_m: float = DEFAULT_PITCH_Y_M,
) -> Dict[str, Any]:
    """
    Classifies every opposing outfield defender within `radius_m` (`< 14.0m`) of `carrier`
    into `ACTIVE_PRESSER`, `CHASING_FROM_BEHIND`, or `RETREATING_SCREENING`.
    """
    c_tid = int(carrier["track_id"])
    c_team = str(carrier.get("team", ""))
    c_atk = int(attack_dirs.get(c_team, 1))
    c_pos = _norm_to_meters(carrier["norm_xy"], pitch_x_m, pitch_y_m)

    fwd_teammates = [
        _norm_to_meters(p["norm_xy"], pitch_x_m, pitch_y_m)
        for p in players
        if not _is_ref(p)
        and str(p.get("team", "")) == c_team
        and int(p["track_id"]) != c_tid
        and p.get("norm_xy") is not None
    ]

    active_pressers: List[Dict[str, Any]] = []
    chasing_from_behind: List[Dict[str, Any]] = []
    retreating_screeners: List[Dict[str, Any]] = []
    all_roles: List[Dict[str, Any]] = []

    for p in players:
        if _is_ref(p) or p.get("is_gk") or p.get("norm_xy") is None:
            continue
        p_team = str(p.get("team", ""))
        if not p_team or p_team == c_team:
            continue
        d_pos = _norm_to_meters(p["norm_xy"], pitch_x_m, pitch_y_m)
        dist = float(np.linalg.norm(d_pos - c_pos))
        if dist >= float(radius_m):
            continue
        tid = int(p["track_id"])
        d_vel = velocities_by_tid.get(tid, np.zeros(2, dtype=np.float64))
        cls = classify_defender_tactical_role(
            defender_pos_m=d_pos,
            defender_vel_mps=d_vel,
            carrier_pos_m=c_pos,
            opp_attack_dir=c_atk,
            forward_teammates_m=fwd_teammates,
        )
        d_atk = int(attack_dirs.get(p_team, -c_atk))
        safe_lbl, safe_tier = format_safe_actor_label(p, team_short=p_team, norm_xy=p["norm_xy"], attack_dir=d_atk)
        entry = {
            "track_id": tid,
            "label": safe_lbl,
            "tier": safe_tier,
            "team": p_team,
            **cls,
        }
        all_roles.append(entry)
        if cls["role"] == "ACTIVE_PRESSER":
            active_pressers.append(entry)
        elif cls["role"] == "CHASING_FROM_BEHIND":
            chasing_from_behind.append(entry)
        else:
            retreating_screeners.append(entry)

    active_pressers.sort(key=lambda x: -x["closing_speed_mps"])
    chasing_from_behind.sort(key=lambda x: x["dist_to_carrier_m"])
    retreating_screeners.sort(key=lambda x: x["dist_to_carrier_m"])
    all_roles.sort(key=lambda x: x["dist_to_carrier_m"])

    return {
        "active_pressers": active_pressers,
        "chasing_from_behind": chasing_from_behind,
        "retreating_screeners": retreating_screeners,
        "defender_roles": all_roles,
    }


def detect_marking_and_structural_state(
    players: List[Dict[str, Any]],
    velocities_by_tid: Dict[int, np.ndarray],
    attacking_team: str,
    attack_dirs: Dict[str, int],
    pitch_x_m: float = DEFAULT_PITCH_X_M,
    pitch_y_m: float = DEFAULT_PITCH_Y_M,
) -> Dict[str, Any]:
    """
    Detects defending team's marking & structural state at a given timestamp:
      - `MAN_MARKING`: defender within `3.5m` of an attacker matching velocity.
      - `MARKING_BREAKDOWN`: attacker sprinting (`>= 2.8 m/s`) past/away from a nearby
        stationary/slow defender (`<= 1.2 m/s`, `dist <= 6.5m`).
      - `ZONAL_BLOCK`: compact horizontal defending line (`>= 3` defenders with `std_x <= 3.5m`)
        holding shape without tight man-marking.
    """
    valid = [p for p in players if not _is_ref(p) and not p.get("is_gk") and p.get("norm_xy") is not None]
    attackers = [p for p in valid if str(p.get("team", "")) == attacking_team]
    defenders = [p for p in valid if str(p.get("team", "")) != attacking_team]
    atk_dir = int(attack_dirs.get(attacking_team, 1))

    man_marked_pairs: List[Dict[str, Any]] = []
    marking_breakdowns: List[Dict[str, Any]] = []

    for d in defenders:
        dtid = int(d["track_id"])
        d_pos = _norm_to_meters(d["norm_xy"], pitch_x_m, pitch_y_m)
        d_vel = velocities_by_tid.get(dtid, np.zeros(2, dtype=np.float64))
        d_spd = float(np.linalg.norm(d_vel))
        d_team = str(d.get("team", ""))
        d_lbl, _ = format_safe_actor_label(d, team_short=d_team, norm_xy=d["norm_xy"], attack_dir=int(attack_dirs.get(d_team, -atk_dir)))

        nearest_att = None
        nearest_dist = 1e9
        for a in attackers:
            a_pos = _norm_to_meters(a["norm_xy"], pitch_x_m, pitch_y_m)
            dist = float(np.linalg.norm(a_pos - d_pos))
            if dist < nearest_dist:
                nearest_dist = dist
                nearest_att = a
        if nearest_att is None:
            continue

        atid = int(nearest_att["track_id"])
        a_pos = _norm_to_meters(nearest_att["norm_xy"], pitch_x_m, pitch_y_m)
        a_vel = velocities_by_tid.get(atid, np.zeros(2, dtype=np.float64))
        a_spd = float(np.linalg.norm(a_vel))
        a_lbl, _ = format_safe_actor_label(nearest_att, team_short=attacking_team, norm_xy=nearest_att["norm_xy"], attack_dir=atk_dir)

        vel_diff = float(np.linalg.norm(a_vel - d_vel))
        # Check MARKING_BREAKDOWN first: runner sprints past/away from a stationary/flat-footed defender
        sep_vec = a_pos - d_pos
        rel_vel = a_vel - d_vel
        separating = float(np.dot(rel_vel, sep_vec)) > 0.0 or (float(a_vel[0]) * float(atk_dir) >= 2.2)
        if nearest_dist <= 6.5 and a_spd >= 2.8 and d_spd <= 1.2 and separating:
            marking_breakdowns.append({
                "defender_track_id": dtid,
                "defender_label": d_lbl,
                "runner_track_id": atid,
                "runner_label": a_lbl,
                "dist_m": round(nearest_dist, 2),
                "runner_speed_mps": round(a_spd, 2),
                "defender_speed_mps": round(d_spd, 2),
            })
        elif nearest_dist <= 3.5:
            # Velocity-matched tight man-marking: both slow OR velocity difference <= 2.2 m/s with positive alignment
            vel_aligned = (a_spd < 1.0 and d_spd < 1.2) or (
                vel_diff <= 2.2 and (float(np.dot(a_vel, d_vel)) >= 0.0 or a_spd < 1.5)
            )
            if vel_aligned:
                man_marked_pairs.append({
                    "defender_track_id": dtid,
                    "defender_label": d_lbl,
                    "attacker_track_id": atid,
                    "attacker_label": a_lbl,
                    "dist_m": round(nearest_dist, 2),
                    "vel_diff_mps": round(vel_diff, 2),
                })

    # Detect ZONAL_BLOCK: >= 3 defenders forming a compact horizontal line (small X-std, holding shape)
    zonal_compact_std_m: Optional[float] = None
    is_zonal_block = False
    if len(defenders) >= 3:
        def_xs = sorted(_norm_to_meters(d["norm_xy"], pitch_x_m, pitch_y_m)[0] for d in defenders)
        # Check every contiguous 3- or 4-player depth window for a compact line
        best_std = 1e9
        for win_k in (4, 3):
            if len(def_xs) < win_k:
                continue
            for i in range(len(def_xs) - win_k + 1):
                sub_std = float(np.std(def_xs[i : i + win_k]))
                if sub_std < best_std:
                    best_std = sub_std
        if best_std < 1e8:
            zonal_compact_std_m = round(best_std, 2)
            # Holding shape: average speed of defenders <= 3.2 m/s and tight horizontal band <= 3.5m
            mean_def_spd = float(np.mean([
                float(np.linalg.norm(velocities_by_tid.get(int(d["track_id"]), np.zeros(2))))
                for d in defenders
            ]))
            if best_std <= 3.5 and mean_def_spd <= 3.5:
                is_zonal_block = True

    if marking_breakdowns:
        state = "MARKING_BREAKDOWN"
    elif len(man_marked_pairs) >= 2 or (len(man_marked_pairs) >= 1 and not is_zonal_block):
        state = "MAN_MARKING"
    elif is_zonal_block:
        state = "ZONAL_BLOCK"
    else:
        state = "TRANSITIONAL_SHAPE"

    return {
        "marking_state": state,
        "man_marked_count": len(man_marked_pairs),
        "man_marked_pairs": man_marked_pairs[:4],
        "marking_breakdown_count": len(marking_breakdowns),
        "marking_breakdowns": marking_breakdowns[:3],
        "is_zonal_block": bool(is_zonal_block),
        "zonal_line_x_std_m": zonal_compact_std_m,
    }


def compute_verified_outcome(
    seq_team: str,
    t_eval: float,
    t_start: float,
    all_events: List[Dict[str, Any]],
    start_x_ws: Optional[float] = None,
    end_x_ws: Optional[float] = None,
    start_x_norm: Optional[float] = None,
    end_x_norm: Optional[float] = None,
    attack_dir: int = 1,
    lookahead_sec: float = 6.0,
    last_event_unsuccessful: bool = False,
    eval_order: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Computes mandatory ground-truth `verified_outcome` strictly from WhoScored + ball
    ownership over `[t_eval .. t_eval + 6.0s]`.

    HARD RULE: If possession flips to the opposing team within `6.0s` (inclusive),
    `verified_outcome` MUST be `TURNOVER_LOST` (so downstream narration can NEVER
    praise a sequence as a clean press-break when the ball was immediately lost!).
    """
    t0 = float(t_eval)
    t_hi = t0 + float(lookahead_sec) + 1e-6
    seq_t = str(seq_team).upper()

    # Scan chronological events strictly within [t0 .. t0 + 6.0s] (and strictly after eval_order at same timestamp)
    future_evs = [
        ev for ev in all_events
        if t0 - 1e-6 <= float(ev.get("t", -999.0)) <= t_hi
        and (
            eval_order is None
            or float(ev.get("t", -999.0)) > t0 + 1e-6
            or int(ev.get("_order", 0)) > int(eval_order)
        )
    ]
    future_evs.sort(key=lambda e: (float(e.get("t", 0.0)), int(e.get("_order", 0))))

    shot_hit: Optional[Dict[str, Any]] = None
    foul_hit: Optional[Dict[str, Any]] = None
    turnover_hit: Optional[Dict[str, Any]] = None
    best_same_x_ws = end_x_ws if end_x_ws is not None else start_x_ws

    for ev in future_evs:
        et = float(ev.get("t", 0.0))
        ev_team = str(ev.get("team", "")).upper()
        ev_type = str(ev.get("whoscored_type") or ev.get("action") or "").lower().replace(" ", "")
        ev_out = str(ev.get("whoscored_outcome") or "Successful").lower()

        if ev_team == seq_t:
            if ev_type in _SHOT_EVENT_TYPES and et >= t0:
                shot_hit = ev
                break
            if ev_type in _FOUL_EVENT_TYPES and et >= t0:
                foul_hit = ev
                break
            # Track furthest WhoScored X progress while still in possession
            cand_x = ev.get("ws_end_x") if ev.get("ws_end_x") is not None else ev.get("ws_x")
            if cand_x is not None and ev_out == "successful":
                if best_same_x_ws is None or float(cand_x) > float(best_same_x_ws):
                    best_same_x_ws = float(cand_x)
        elif ev_team and ev_team != seq_t:
            if ev_type in _FOUL_EVENT_TYPES and et >= t0:
                foul_hit = ev
                break
            # Opposing team gained on-ball possession / completed tackle / interception / recovery!
            # Exclude failed opposing actions (unsuccessful tackle/aerial/takeon/dispossessed)
            if ev_type in _POSSESSION_GAIN_TYPES:
                if ev_out == "unsuccessful" and ev_type in ("tackle", "aerial", "takeon"):
                    continue
                if et > t0 - 1e-6:
                    turnover_hit = ev
                    break

    # Priority: SHOT_CREATED (before turnover) > TURNOVER_LOST (hard 6.0s rule!) > FOUL_STOPPAGE > PROGRESSION / RESET
    if shot_hit is not None:
        return {
            "verified_outcome": "SHOT_CREATED",
            "outcome_reason": f"shot_created_at_{_format_clock(shot_hit['t'])}",
            "outcome_t_sec": round(float(shot_hit["t"]), 2),
        }
    if turnover_hit is not None or last_event_unsuccessful:
        t_flip = float(turnover_hit["t"]) if turnover_hit is not None else t0
        reason = (
            f"possession_flipped_to_{turnover_hit['team']}_within_{max(0.0, t_flip - t0):.1f}s"
            if turnover_hit is not None
            else "unsuccessful_action_turnover"
        )
        return {
            "verified_outcome": "TURNOVER_LOST",
            "outcome_reason": reason,
            "outcome_t_sec": round(t_flip, 2),
        }
    if foul_hit is not None:
        return {
            "verified_outcome": "FOUL_STOPPAGE",
            "outcome_reason": f"foul_or_stoppage_at_{_format_clock(foul_hit['t'])}",
            "outcome_t_sec": round(float(foul_hit["t"]), 2),
        }

    # Retained possession cleanly over next 6.0s -> check forward progression vs backward/sideways reset
    prog_ws = (
        (float(best_same_x_ws) - float(start_x_ws))
        if (best_same_x_ws is not None and start_x_ws is not None)
        else None
    )
    prog_m = (
        (float(end_x_norm) - float(start_x_norm)) * float(DEFAULT_PITCH_X_M) * float(1 if int(attack_dir) >= 0 else -1)
        if (end_x_norm is not None and start_x_norm is not None)
        else None
    )
    if (prog_ws is not None and prog_ws >= 7.0) or (prog_m is not None and prog_m >= 5.0):
        return {
            "verified_outcome": "PROGRESSION_SUCCESS",
            "outcome_reason": f"retained_and_progressed_ws={prog_ws:.1f}" if prog_ws is not None else f"retained_and_progressed_m={prog_m:.1f}",
            "outcome_t_sec": round(t0, 2),
        }
    return {
        "verified_outcome": "RESET_BACKWARD",
        "outcome_reason": "retained_possession_recycled_or_reset",
        "outcome_t_sec": round(t0, 2),
    }


def _load_whoscored_clip_events(
    whoscored_path: Optional[Path],
    home_short: str,
    away_short: str,
    clip_start_sec: float,
    clip_end_sec: float,
) -> List[Dict[str, Any]]:
    """Loads ground-truth WhoScored events inside `[clip_start_sec, clip_end_sec + 6.5s]`."""
    if whoscored_path is None or not Path(whoscored_path).is_file():
        return []
    ws = json.loads(Path(whoscored_path).read_text(encoding="utf-8"))
    home_id = int((ws.get("home") or {}).get("teamId", -1))
    away_id = int((ws.get("away") or {}).get("teamId", -1))
    player_names: Dict[int, str] = {}
    player_shirts: Dict[int, Optional[int]] = {}
    for side in ("home", "away"):
        for p in (ws.get(side) or {}).get("players", []) or []:
            pid = int(p["playerId"])
            player_names[pid] = str(p.get("name", ""))
            player_shirts[pid] = p.get("shirtNo")

    out: List[Dict[str, Any]] = []
    for idx, ev in enumerate(ws.get("events", []) or []):
        # Only period 1/2 regular clock matching clip range (expanded +6.5s for 6.0s outcome lookahead!)
        t_ev = float(ev.get("minute", 0)) * 60.0 + float(ev.get("second", 0))
        if not (float(clip_start_sec) - 0.5 <= t_ev <= float(clip_end_sec) + 6.5):
            continue
        tid_ws = int(ev.get("teamId", -1))
        if tid_ws == home_id:
            t_short = home_short
        elif tid_ws == away_id:
            t_short = away_short
        else:
            continue
        pid = ev.get("playerId")
        pid_i = int(pid) if pid is not None else None
        ev_type = str((ev.get("type") or {}).get("displayName") or "Event")
        ev_out = str((ev.get("outcomeType") or {}).get("displayName") or "Successful")
        quals = [
            str((q.get("type") or {}).get("displayName") or "")
            for q in (ev.get("qualifiers") or [])
            if (q.get("type") or {}).get("displayName")
        ]
        out.append({
            "_order": idx,
            "t": round(t_ev, 3),
            "clock": _format_clock(t_ev),
            "team": t_short,
            "player_id": pid_i,
            "player_name": player_names.get(pid_i) if pid_i is not None else None,
            "shirt_no": player_shirts.get(pid_i) if pid_i is not None else None,
            "whoscored_type": ev_type,
            "whoscored_outcome": ev_out,
            "qualifiers": quals,
            "ws_x": float(ev["x"]) if ev.get("x") is not None else None,
            "ws_y": float(ev["y"]) if ev.get("y") is not None else None,
            "ws_end_x": float(ev["endX"]) if ev.get("endX") is not None else None,
            "ws_end_y": float(ev["endY"]) if ev.get("endY") is not None else None,
        })
    out.sort(key=lambda r: (r["t"], r["_order"]))
    return out


def _auto_discover_whoscored_json(timeline_path: Optional[Path]) -> Optional[Path]:
    if timeline_path is None:
        return None
    for base in (timeline_path.parent, timeline_path.parent.parent):
        if not base.is_dir():
            continue
        cands = sorted(base.rglob("whoscored_raw_*.json"))
        if cands:
            return cands[0]
    return None


def build_tactical_event_timeline(
    timeline: Dict[str, Any],
    whoscored_path: Optional[Path | str] = None,
    pitch_x_m: float = DEFAULT_PITCH_X_M,
    pitch_y_m: float = DEFAULT_PITCH_Y_M,
    half_window_sec: float = 0.4,
    presser_radius_m: float = 14.0,
    outcome_lookahead_sec: float = 6.0,
    custom_track_series: Optional[Dict[int, List[Tuple[float, np.ndarray]]]] = None,
) -> Dict[str, Any]:
    """
    Core deterministic builder fusing `tactical_timeline.json` (+ optional WhoScored raw JSON)
    into a dense chronological play-by-play `tactical_event_timeline` structure (`0` API tokens).
    """
    t0_wall = time.perf_counter()
    meta = timeline.get("metadata") or {}
    home_meta = meta.get("home_team") or {"short": "HOM", "name": "Home"}
    away_meta = meta.get("away_team") or {"short": "AWY", "name": "Away"}
    home_short = str(home_meta.get("short", "HOM"))
    away_short = str(away_meta.get("short", "AWY"))
    team_names = {
        home_short: str(home_meta.get("name", home_short)),
        away_short: str(away_meta.get("name", away_short)),
    }
    clk_rng = meta.get("match_clock_range") or {}
    keyframes = list(timeline.get("keyframes_1hz") or [])
    chain = list(timeline.get("possession_chain") or [])

    if keyframes:
        clip_start_sec = float(clk_rng.get("start_sec", keyframes[0].get("abs_sec", 0.0)))
        clip_end_sec = float(clk_rng.get("end_sec", keyframes[-1].get("abs_sec", clip_start_sec + len(keyframes))))
    else:
        clip_start_sec = float(clk_rng.get("start_sec", 0.0))
        clip_end_sec = float(clk_rng.get("end_sec", clip_start_sec + 60.0))

    attack_dirs = infer_attacking_directions(timeline)
    if home_short not in attack_dirs:
        h_sign = int(meta.get("home_attack_sign", 1) or 1)
        attack_dirs[home_short] = h_sign
        attack_dirs[away_short] = -h_sign

    track_series = (
        custom_track_series
        if custom_track_series is not None
        else _build_track_series_from_keyframes(keyframes, pitch_x_m=pitch_x_m, pitch_y_m=pitch_y_m)
    )

    # Load ground-truth WhoScored events when available; fuse with possession_chain
    ws_events = _load_whoscored_clip_events(
        Path(whoscored_path) if whoscored_path else None,
        home_short=home_short,
        away_short=away_short,
        clip_start_sec=clip_start_sec,
        clip_end_sec=clip_end_sec,
    )

    # Build unified chronological raw event list (prefer WhoScored ground-truth when present, enriched with tracked track_ids)
    unified_raw: List[Dict[str, Any]] = []
    if ws_events:
        for w_ev in ws_events:
            # Match nearest possession_chain item within 1.8s for same team/player to inherit tracked `track_id` & `tier`
            matched_chain = None
            best_dt = 1.8
            for c_ev in chain:
                if str(c_ev.get("team", "")) != w_ev["team"]:
                    continue
                dt = abs(float(c_ev.get("start_sec", -999.0)) - float(w_ev["t"]))
                c_name = str((c_ev.get("passer") or {}).get("name") or "").lower()
                w_name = str(w_ev.get("player_name") or "").lower()
                bonus = -0.5 if (c_name and w_name and c_name == w_name) else 0.0
                if dt + bonus < best_dt:
                    best_dt = dt + bonus
                    matched_chain = c_ev
            passer_info = (matched_chain.get("passer") or {}) if matched_chain else {}
            # Ground-truth WhoScored actor is CERTAIN by definition if matched to a known player; else respect tracker tier
            actor_entity = {
                "name": w_ev.get("player_name") or passer_info.get("name"),
                "tier": "CERTAIN" if w_ev.get("player_name") else str(passer_info.get("tier") or "UNKNOWN"),
                "team": w_ev["team"],
                "track_id": passer_info.get("track_id"),
                "shirt_no": w_ev.get("shirt_no") or passer_info.get("shirt_no"),
            }
            unified_raw.append({
                "_order": w_ev["_order"],
                "t": w_ev["t"],
                "clock": w_ev["clock"],
                "team": w_ev["team"],
                "action": w_ev["whoscored_type"],
                "whoscored_type": w_ev["whoscored_type"],
                "whoscored_outcome": w_ev["whoscored_outcome"],
                "qualifiers": w_ev["qualifiers"],
                "actor_entity": actor_entity,
                "ws_x": w_ev["ws_x"],
                "ws_y": w_ev["ws_y"],
                "ws_end_x": w_ev["ws_end_x"],
                "ws_end_y": w_ev["ws_end_y"],
                "source": "whoscored_fused",
            })
    else:
        for idx, c_ev in enumerate(chain):
            p_ent = dict(c_ev.get("passer") or {})
            p_ent.setdefault("team", str(c_ev.get("team", "")))
            unified_raw.append({
                "_order": idx,
                "t": round(float(c_ev.get("start_sec", clip_start_sec)), 3),
                "clock": str(c_ev.get("clock") or _format_clock(float(c_ev.get("start_sec", clip_start_sec)))),
                "team": str(c_ev.get("team", "")),
                "action": str(c_ev.get("whoscored_type") or c_ev.get("event_type") or "Pass"),
                "whoscored_type": str(c_ev.get("whoscored_type") or c_ev.get("event_type") or "Pass"),
                "whoscored_outcome": str(c_ev.get("whoscored_outcome") or "Successful"),
                "qualifiers": list(c_ev.get("whoscored_qualifiers") or []),
                "actor_entity": p_ent,
                "ws_x": c_ev.get("ws_x"),
                "ws_y": c_ev.get("ws_y"),
                "ws_end_x": c_ev.get("ws_end_x"),
                "ws_end_y": c_ev.get("ws_end_y"),
                "source": "possession_chain",
            })

    # Keep primary events inside the video clip window (while keeping +6.5s tail in `unified_raw` for 6.0s outcome lookahead!)
    clip_events_raw = [
        ev for ev in unified_raw
        if float(clip_start_sec) - 0.5 <= float(ev["t"]) <= float(clip_end_sec) + 0.5
    ]

    def _nearest_kf(t_q: float) -> Optional[Dict[str, Any]]:
        if not keyframes:
            return None
        return min(keyframes, key=lambda k: abs(float(k.get("abs_sec", k.get("sec", 0.0))) - float(t_q)))

    # Enrich each chronological event with exact velocity-based defender roles, marking state, and 6.0s outcome truth
    enriched_events: List[Dict[str, Any]] = []
    for ev in clip_events_raw:
        t_ev = float(ev["t"])
        team = str(ev["team"])
        atk_dir = int(attack_dirs.get(team, 1))
        kf = _nearest_kf(t_ev)
        players_k = [p for p in (kf.get("players", []) if kf else []) if not _is_ref(p) and p.get("norm_xy") is not None]
        vels = compute_velocity_pm_window(track_series, t_ev, half_window_sec=half_window_sec)

        # Locate carrier on frame: by track_id -> by actor name -> nearest same-team player to ball
        ent = ev["actor_entity"]
        carrier_p = None
        if ent.get("track_id") is not None:
            carrier_p = next((p for p in players_k if int(p["track_id"]) == int(ent["track_id"])), None)
        if carrier_p is None and ent.get("name"):
            nm_low = str(ent["name"]).strip().lower()
            carrier_p = next((p for p in players_k if nm_low == str(p.get("name") or "").strip().lower()), None)
        if carrier_p is None and kf and kf.get("ball_norm_xy") is not None:
            bm = _norm_to_meters(kf["ball_norm_xy"], pitch_x_m, pitch_y_m)
            same_t = [p for p in players_k if str(p.get("team", "")) == team]
            if same_t:
                carrier_p = min(same_t, key=lambda p: float(np.linalg.norm(_norm_to_meters(p["norm_xy"], pitch_x_m, pitch_y_m) - bm)))

        norm_xy = carrier_p["norm_xy"] if carrier_p is not None else (kf.get("ball_norm_xy") if kf else None)
        actor_label, actor_tier = format_safe_actor_label(
            ent if ent.get("name") else carrier_p,
            team_short=team,
            norm_xy=norm_xy,
            attack_dir=atk_dir,
        )

        if carrier_p is not None:
            def_cls = classify_defenders_around_carrier(
                players=players_k,
                velocities_by_tid=vels,
                carrier=carrier_p,
                attack_dirs=attack_dirs,
                radius_m=presser_radius_m,
                pitch_x_m=pitch_x_m,
                pitch_y_m=pitch_y_m,
            )
        else:
            def_cls = {
                "active_pressers": [],
                "chasing_from_behind": [],
                "retreating_screeners": [],
                "defender_roles": [],
            }

        marking = detect_marking_and_structural_state(
            players=players_k,
            velocities_by_tid=vels,
            attacking_team=team,
            attack_dirs=attack_dirs,
            pitch_x_m=pitch_x_m,
            pitch_y_m=pitch_y_m,
        )

        # Event-level 6.0s verified outcome truth
        ev_outcome = compute_verified_outcome(
            seq_team=team,
            t_eval=t_ev,
            t_start=t_ev,
            all_events=unified_raw,
            start_x_ws=ev.get("ws_x"),
            end_x_ws=ev.get("ws_end_x"),
            start_x_norm=float(norm_xy[0]) if norm_xy else None,
            end_x_norm=float(norm_xy[0]) if norm_xy else None,
            attack_dir=atk_dir,
            lookahead_sec=outcome_lookahead_sec,
            last_event_unsuccessful=(str(ev.get("whoscored_outcome", "")).lower() == "unsuccessful"),
            eval_order=ev.get("_order"),
        )

        enriched_events.append({
            "t": round(t_ev, 3),
            "clock": ev["clock"],
            "team": team,
            "actor": actor_label,
            "actor_tier": actor_tier,
            "track_id": int(carrier_p["track_id"]) if carrier_p is not None else ent.get("track_id"),
            "action": ev["action"],
            "whoscored_outcome": ev["whoscored_outcome"],
            "qualifiers": ev["qualifiers"],
            "norm_xy": [round(float(norm_xy[0]), 4), round(float(norm_xy[1]), 4)] if norm_xy else None,
            "ws_x": ev.get("ws_x"),
            "ws_end_x": ev.get("ws_end_x"),
            "active_pressers": def_cls["active_pressers"],
            "active_presser_count": len(def_cls["active_pressers"]),
            "chasing_from_behind": def_cls["chasing_from_behind"],
            "retreating_screeners": def_cls["retreating_screeners"],
            "retreating_screener_count": len(def_cls["retreating_screeners"]),
            "marking_state": marking["marking_state"],
            "marking_details": marking,
            "verified_outcome_6s": ev_outcome["verified_outcome"],
            "outcome_reason": ev_outcome["outcome_reason"],
            "_order": ev["_order"],
        })

    # Segment chronological events into continuous team-possession sequences (`t_start -> t_end`)
    sequences: List[Dict[str, Any]] = []
    cur_seq: List[Dict[str, Any]] = []
    cur_team: Optional[str] = None

    def _flush_seq(ev_list: List[Dict[str, Any]], sq_team: str) -> None:
        if not ev_list:
            return
        t_s = float(ev_list[0]["t"])
        t_e = float(ev_list[-1]["t"])
        atk = int(attack_dirs.get(sq_team, 1))
        first_ws_x = next((e["ws_x"] for e in ev_list if e.get("ws_x") is not None), None)
        last_ws_x = next((e["ws_end_x"] for e in reversed(ev_list) if e.get("ws_end_x") is not None), None)
        if last_ws_x is None:
            last_ws_x = next((e["ws_x"] for e in reversed(ev_list) if e.get("ws_x") is not None), None)
        first_nx = next((e["norm_xy"][0] for e in ev_list if e.get("norm_xy")), None)
        last_nx = next((e["norm_xy"][0] for e in reversed(ev_list) if e.get("norm_xy")), None)
        last_unsuc = str(ev_list[-1].get("whoscored_outcome", "")).lower() == "unsuccessful"

        out_info = compute_verified_outcome(
            seq_team=sq_team,
            t_eval=t_e,
            t_start=t_s,
            all_events=unified_raw,
            start_x_ws=first_ws_x,
            end_x_ws=last_ws_x,
            start_x_norm=first_nx,
            end_x_norm=last_nx,
            attack_dir=atk,
            lookahead_sec=outcome_lookahead_sec,
            last_event_unsuccessful=last_unsuc,
            eval_order=ev_list[-1].get("_order"),
        )
        max_ap = max((int(e["active_presser_count"]) for e in ev_list), default=0)
        max_rs = max((int(e["retreating_screener_count"]) for e in ev_list), default=0)
        clean_evs = [{k: v for k, v in e.items() if k != "_order"} for e in ev_list]
        sequences.append({
            "sequence_id": f"seq_{len(sequences) + 1:02d}",
            "team": sq_team,
            "team_name": team_names.get(sq_team, sq_team),
            "t_start": round(t_s, 3),
            "t_end": round(t_e, 3),
            "start_clock": _format_clock(t_s),
            "end_clock": _format_clock(t_e),
            "event_count": len(clean_evs),
            "peak_active_pressers": max_ap,
            "peak_retreating_screeners": max_rs,
            "verified_outcome": out_info["verified_outcome"],
            "outcome_reason": out_info["outcome_reason"],
            "outcome_t_sec": out_info["outcome_t_sec"],
            "events": clean_evs,
        })

    for ev in enriched_events:
        ev_team = str(ev["team"])
        ev_type_l = str(ev["action"]).lower().replace(" ", "")
        ev_out_l = str(ev["whoscored_outcome"]).lower()
        # Failed defensive tackle/aerial by opponent does not break possession sequence
        if cur_team is not None and ev_team != cur_team and ev_type_l in ("tackle", "aerial") and ev_out_l == "unsuccessful":
            continue
        if cur_team is None:
            cur_team = ev_team
            cur_seq = [ev]
        elif ev_team == cur_team and (float(ev["t"]) - float(cur_seq[-1]["t"])) <= 12.0:
            cur_seq.append(ev)
        else:
            _flush_seq(cur_seq, cur_team)
            cur_team = ev_team
            cur_seq = [ev]
    if cur_seq and cur_team is not None:
        _flush_seq(cur_seq, cur_team)

    elapsed_ms = round((time.perf_counter() - t0_wall) * 1000.0, 2)
    outcome_counts = {
        k: sum(1 for s in sequences if s["verified_outcome"] == k)
        for k in VALID_VERIFIED_OUTCOMES
    }
    total_ap = sum(e["active_presser_count"] for e in enriched_events)
    total_rs = sum(e["retreating_screener_count"] for e in enriched_events)

    return {
        "schema_version": "1.0_a1",
        "metadata": {
            "home_team": home_meta,
            "away_team": away_meta,
            "match_clock_range": {
                "start_sec": round(clip_start_sec, 2),
                "end_sec": round(clip_end_sec, 2),
                "start_clock": _format_clock(clip_start_sec),
                "end_clock": _format_clock(clip_end_sec),
            },
            "attacking_directions": attack_dirs,
            "whoscored_fused": bool(ws_events),
            "elapsed_ms": elapsed_ms,
            "api_tokens_used": 0,
            "sequences_count": len(sequences),
            "events_count": len(enriched_events),
            "outcome_counts": outcome_counts,
            "total_active_presser_observations": total_ap,
            "total_retreating_screener_observations": total_rs,
        },
        "sequences": sequences,
        "events": [{k: v for k, v in e.items() if k != "_order"} for e in enriched_events],
    }


def export_tactical_event_timeline(
    timeline_path: Path | str,
    whoscored_path: Optional[Path | str] = None,
    out_path: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Loads `tactical_timeline.json` (+ optional WhoScored raw JSON) and writes `tactical_event_timeline.json`."""
    tl_p = Path(timeline_path)
    timeline = json.loads(tl_p.read_text(encoding="utf-8"))
    ws_p = Path(whoscored_path) if whoscored_path else _auto_discover_whoscored_json(tl_p)

    result = build_tactical_event_timeline(timeline, whoscored_path=ws_p)
    target = Path(out_path) if out_path is not None else (tl_p.parent / "tactical_event_timeline.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    meta = result["metadata"]
    logger.info(
        "[A1 Event Timeline] Saved %s in %.1f ms (0 tokens) | seqs=%d | events=%d | outcomes=%s | active_pressers=%d | retreating=%d",
        target,
        meta["elapsed_ms"],
        meta["sequences_count"],
        meta["events_count"],
        meta["outcome_counts"],
        meta["total_active_presser_observations"],
        meta["total_retreating_screener_observations"],
    )
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Deterministic Tactical Event Timeline & Kinematic Role Classifier (Milestone A1)")
    ap.add_argument("--timeline", default="output/screen_rec_171709_v13_prod/tactical_timeline.json")
    ap.add_argument("--whoscored", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    export_tactical_event_timeline(args.timeline, whoscored_path=args.whoscored, out_path=args.out)
