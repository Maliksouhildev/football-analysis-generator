#!/usr/bin/env python3
"""
Deterministic "Golden Plate" Tactical Archetype Engine (`vision_pipeline/tactical_archetypes.py`).

Pure Python / NumPy — ZERO LLM guessing, ZERO hardcoded teams/players/matches.
Runs all 28 computable football tactical archetypes over temporally smoothed 105m x 68m
tracks (attacking team ALWAYS toward `+X`, `x=105m`) with strict HSV kit-outlier referee
exclusion (`filter_referees_strict`), outputting ranked `golden_plate.json` per slice:
  - `archetype_id`, `category`, `sub_tag`, `t_start_s`, `t_end_s`, `peak_t_s`,
    `confidence (0-100)`, `involved_players` (track IDs + names + pixel & meter coords),
    `metrics` (exact meters, speeds, counts), and `overlay_spec` (exact Remotion primitive).
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from vision_pipeline.pitch_homography import (
    PITCH_LENGTH_M,
    PITCH_WIDTH_M,
    classify_pitch_lane,
    is_in_attacking_box,
    is_in_attacking_halfspace,
    is_in_zone14,
    project_timeline_to_pitch_meters,
)
from vision_pipeline.tactical_detectors import filter_referees_strict

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("vision_pipeline.tactical_archetypes")

ALL_ARCHETYPE_IDS: Tuple[str, ...] = (
    # Defensive Blocks & Pressing (11)
    "LOW_BLOCK",
    "MID_BLOCK",
    "HIGH_PRESS",
    "GEGENPRESS",
    "PRESSING_TRIGGER",
    "COVER_SHADOW",
    "BROKEN_PRESS_LINK",
    "OFFSIDE_TRAP",
    "MAN_VS_ZONAL",
    "REST_DEFENSE",
    "COMPACTNESS_SCORE",
    # Attacking Runs & Movement (7)
    "RUN_IN_BEHIND",
    "VACATED_SPACE_DUMMY",
    "OVERLAP_UNDERLAP",
    "THIRD_MAN_RUN",
    "FALSE_9_DROP",
    "PINNING",
    "RAUMDEUTER_ARRIVAL",
    # Space, Passing & Transitions (7)
    "BETWEEN_THE_LINES",
    "ZONE14_OR_HALFSPACE",
    "LINE_BREAKING_PASS",
    "OVERLOAD_TO_ISOLATE",
    "CUT_BACK",
    "COUNTERATTACK",
    "DIRECT_SECOND_BALL",
    # Macro Systems (3)
    "INVERTED_FB_BOX_MID",
    "POSITIONAL_GRID_SUPERIORITY",
    "TIKI_TAKA_PROBE",
)


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(v)))


def _dist(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _player_ref(p: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "track_id": int(p.get("track_id", -1)),
        "name": p.get("name"),
        "shirt_no": p.get("shirt_no"),
        "team": str(p.get("team") or ""),
        "px": list(p.get("px") or [round(float(p["x_m"]) * 18.0, 1), round(float(p["y_m"]) * 15.0, 1)]),
        "x_m": round(float(p["x_m"]), 2),
        "y_m": round(float(p["y_m"]), 2),
    }


def _make_detection(
    archetype_id: str,
    category: str,
    t_start_s: float,
    t_end_s: float,
    peak_t_s: float,
    confidence: float,
    involved_players: List[Dict[str, Any]],
    metrics: Dict[str, Any],
    overlay_spec: Dict[str, Any],
    sub_tag: Optional[str] = None,
) -> Dict[str, Any]:
    return {
        "archetype_id": archetype_id,
        "category": category,
        "sub_tag": sub_tag,
        "t_start_s": round(float(t_start_s), 2),
        "t_end_s": round(float(t_end_s), 2),
        "peak_t_s": round(float(peak_t_s), 2),
        "confidence": int(round(_clamp(confidence, 0.0, 100.0))),
        "involved_players": involved_players,
        "metrics": metrics,
        "overlay_spec": overlay_spec,
    }


def _closing_speed_toward(
    mover: Dict[str, Any],
    target_xy: Tuple[float, float],
) -> float:
    dx = target_xy[0] - float(mover["x_m"])
    dy = target_xy[1] - float(mover["y_m"])
    d = math.hypot(dx, dy)
    if d < 1e-6:
        return 0.0
    vx = float(mover.get("vx_mps", 0.0))
    vy = float(mover.get("vy_mps", 0.0))
    return (vx * dx + vy * dy) / d


def _point_to_segment_projection(
    p: Tuple[float, float],
    a: Tuple[float, float],
    b: Tuple[float, float],
) -> Tuple[float, float]:
    """Returns `(perp_dist_m, t_proj in R)` of point `p` onto segment `a -> b`."""
    abx, aby = b[0] - a[0], b[1] - a[1]
    ab2 = abx * abx + aby * aby
    if ab2 < 1e-6:
        return (_dist(p, a), 0.0)
    t = ((p[0] - a[0]) * abx + (p[1] - a[1]) * aby) / ab2
    proj = (a[0] + t * abx, a[1] + t * aby)
    return (_dist(p, proj), t)


def _cluster_defensive_lines_1d(xs: Sequence[float], gap_thresh_m: float = 5.5) -> List[List[float]]:
    """Splits sorted defender X-positions into distinct horizontal lines (back line, midfield, forwards)."""
    if not xs:
        return []
    s = sorted(float(x) for x in xs)
    clusters: List[List[float]] = [[s[0]]]
    for x in s[1:]:
        if x - clusters[-1][-1] >= gap_thresh_m:
            clusters.append([x])
        else:
            clusters[-1].append(x)
    return clusters


def _convex_hull_area_m2(pts: Sequence[Tuple[float, float]]) -> float:
    """Computes 2D convex hull area in square meters using Andrew's monotone chain."""
    uniq = sorted(set((float(x), float(y)) for x, y in pts))
    if len(uniq) < 3:
        return 0.0

    def _cross(o: Tuple[float, float], a: Tuple[float, float], b: Tuple[float, float]) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: List[Tuple[float, float]] = []
    for p in uniq:
        while len(lower) >= 2 and _cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: List[Tuple[float, float]] = []
    for p in reversed(uniq):
        while len(upper) >= 2 and _cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]
    if len(hull) < 3:
        return 0.0
    area = 0.0
    for i in range(len(hull)):
        x1, y1 = hull[i]
        x2, y2 = hull[(i + 1) % len(hull)]
        area += x1 * y2 - x2 * y1
    return abs(area) * 0.5


def _infer_frame_carrier(
    players: Sequence[Dict[str, Any]],
    ball: Optional[Dict[str, Any]],
    max_dist_m: float = 4.5,
) -> Optional[Dict[str, Any]]:
    if not ball or not players:
        return None
    bxy = (float(ball["x_m"]), float(ball["y_m"]))
    best = min(players, key=lambda p: _dist((float(p["x_m"]), float(p["y_m"])), bxy))
    if _dist((float(best["x_m"]), float(best["y_m"])), bxy) <= max_dist_m:
        return best
    return None


def _extract_pass_events_from_frames(
    frames: Sequence[Dict[str, Any]],
    attack_team: str,
) -> List[Dict[str, Any]]:
    """
    Deterministically extracts possession passes `(passer -> receiver)` from tracked
    carrier transitions across frames (zero external JSON required).
    """
    events: List[Dict[str, Any]] = []
    last_carrier: Optional[Tuple[int, float, Dict[str, Any]]] = None  # (frame_idx, t_s, player)
    for fi, fr in enumerate(frames):
        t_s = float(fr["sec"])
        c = _infer_frame_carrier(fr["players"], fr.get("ball"), max_dist_m=4.5)
        if c is None:
            continue
        if last_carrier is not None:
            prev_fi, prev_t, prev_p = last_carrier
            if int(c["track_id"]) != int(prev_p["track_id"]) and 0.15 <= (t_s - prev_t) <= 4.5:
                p0 = (float(prev_p["x_m"]), float(prev_p["y_m"]))
                p1 = (float(c["x_m"]), float(c["y_m"]))
                dist_m = _dist(p0, p1)
                if dist_m >= 3.5:
                    events.append({
                        "start_frame_idx": prev_fi,
                        "end_frame_idx": fi,
                        "t_start_s": prev_t,
                        "t_end_s": t_s,
                        "passer": prev_p,
                        "receiver": c,
                        "same_team": str(prev_p["team"]) == str(c["team"]),
                        "is_attack_pass": str(prev_p["team"]) == attack_team and str(c["team"]) == attack_team,
                        "dx_m": round(p1[0] - p0[0], 2),
                        "dy_m": round(p1[1] - p0[1], 2),
                        "dist_m": round(dist_m, 2),
                    })
        last_carrier = (fi, t_s, c)
    return events


def _sanitize_frames_and_filter_referees(
    pitch_data: Dict[str, Any],
    video_path: Optional[Path | str] = None,
) -> Tuple[List[Dict[str, Any]], str, str, int]:
    """
    Applies strict HSV kit-outlier referee exclusion (`filter_referees_strict`) across
    every frame and ensures `(vx_mps, vy_mps, speed_mps)` are populated cleanly even
    for synthetic 105m x 68m test fixtures.
    """
    raw_frames = list(pitch_data.get("frames") or [])
    attack_team = str(pitch_data.get("attack_team") or "")
    defend_team = str(pitch_data.get("defend_team") or "")

    # Auto-infer attack/defend teams if omitted in synthetic input
    if not attack_team or not defend_team:
        teams_seen: List[str] = []
        for fr in raw_frames:
            for p in fr.get("players") or []:
                tm = str(p.get("team") or "")
                if tm and tm.upper() not in ("REF", "REFEREE", "OFFICIAL", "UNKNOWN") and tm not in teams_seen:
                    teams_seen.append(tm)
        if not attack_team and teams_seen:
            attack_team = teams_seen[0]
        if not defend_team and len(teams_seen) >= 2:
            defend_team = next((t for t in teams_seen if t != attack_team), "DEF")

    cap = cv2.VideoCapture(str(video_path)) if (video_path is not None and Path(video_path).is_file()) else None
    tot_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) if (cap is not None and cap.isOpened()) else 0

    clean_frames: List[Dict[str, Any]] = []
    ref_excluded_total = 0
    prev_xy: Dict[int, Tuple[float, float, float]] = {}

    for idx, fr in enumerate(raw_frames):
        t_s = float(fr.get("sec", idx))
        f_idx = int(fr.get("frame", idx))
        frame_bgr = None
        if cap is not None and cap.isOpened() and tot_f > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, min(tot_f - 1, f_idx)))
            ok, img = cap.read()
            if ok and img is not None:
                frame_bgr = img

        players_in = list(fr.get("players") or [])
        clean_ps, dropped_refs = filter_referees_strict(
            players_in,
            frame_bgr=frame_bgr,
            hue_outlier_deg=25.0,
            cyan_frac_thresh=0.25,
            min_ref_proximity_px=55.0,
        )
        ref_excluded_total += len(dropped_refs)

        norm_ps: List[Dict[str, Any]] = []
        for p in clean_ps:
            tid = int(p.get("track_id", -1))
            xm = _clamp(float(p["x_m"]), 0.0, PITCH_LENGTH_M)
            ym = _clamp(float(p["y_m"]), 0.0, PITCH_WIDTH_M)
            vx = p.get("vx_mps")
            vy = p.get("vy_mps")
            if vx is None or vy is None:
                if tid in prev_xy:
                    pt, pxm, pym = prev_xy[tid]
                    dt = max(0.05, t_s - pt)
                    vx = _clamp((xm - pxm) / dt, -11.5, 11.5) if dt <= 2.5 else 0.0
                    vy = _clamp((ym - pym) / dt, -11.5, 11.5) if dt <= 2.5 else 0.0
                else:
                    vx, vy = 0.0, 0.0
            prev_xy[tid] = (t_s, xm, ym)
            spd = float(p.get("speed_mps")) if p.get("speed_mps") is not None else math.hypot(float(vx), float(vy))
            norm_ps.append({
                **p,
                "track_id": tid,
                "team": str(p.get("team") or ""),
                "is_gk": bool(p.get("is_gk", False)),
                "x_m": xm,
                "y_m": ym,
                "vx_mps": float(vx),
                "vy_mps": float(vy),
                "speed_mps": float(spd),
                "lane": p.get("lane") or classify_pitch_lane(ym),
                "in_zone14": is_in_zone14(xm, ym),
                "in_attacking_box": is_in_attacking_box(xm, ym),
            })

        ball = fr.get("ball")
        if isinstance(ball, dict) and ball.get("x_m") is not None and ball.get("y_m") is not None:
            bx = _clamp(float(ball["x_m"]), 0.0, PITCH_LENGTH_M)
            by = _clamp(float(ball["y_m"]), 0.0, PITCH_WIDTH_M)
            ball_clean: Optional[Dict[str, Any]] = {
                **ball,
                "x_m": bx,
                "y_m": by,
                "lane": classify_pitch_lane(by),
                "in_zone14": is_in_zone14(bx, by),
                "in_attacking_box": is_in_attacking_box(bx, by),
            }
        else:
            ball_clean = None

        clean_frames.append({
            "sec": t_s,
            "abs_sec": fr.get("abs_sec"),
            "frame": f_idx,
            "clock": fr.get("clock"),
            "players": norm_ps,
            "ball": ball_clean,
        })

    if cap is not None:
        cap.release()
    return clean_frames, attack_team, defend_team, ref_excluded_total


# ---------------------------------------------------------------------------
# CATEGORY 1: DEFENSIVE BLOCKS & PRESSING (11 ARCHETYPES)
# ---------------------------------------------------------------------------

def _detect_defensive_blocks_and_pressing(
    frames: Sequence[Dict[str, Any]],
    passes: Sequence[Dict[str, Any]],
    attack_team: str,
    defend_team: str,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if not frames:
        return out

    # Track per-frame defensive block metrics
    low_hits: List[Tuple[float, float, float, List[Dict[str, Any]]]] = []
    mid_hits: List[Tuple[float, float, float, List[Dict[str, Any]]]] = []
    high_hits: List[Tuple[float, int, float, List[Dict[str, Any]]]] = []
    compact_samples: List[Tuple[float, float, float, float, float, List[Dict[str, Any]]]] = []
    rest_samples: List[Tuple[float, int, int, List[Dict[str, Any]]]] = []
    offside_hits: List[Tuple[float, float, float, List[Dict[str, Any]]]] = []
    shadow_hits: List[Tuple[float, float, Dict[str, Any], Dict[str, Any], Dict[str, Any]]] = []
    broken_hits: List[Tuple[float, float, Dict[str, Any], Dict[str, Any], Dict[str, Any]]] = []
    trigger_hits: List[Tuple[float, float, int, List[Dict[str, Any]], Tuple[float, float]]] = []

    # Pairwise nearest-attacker persistence for MAN_VS_ZONAL
    pair_close_counts: Dict[Tuple[int, int], int] = {}
    pair_disps: Dict[Tuple[int, int], List[Tuple[float, float]]] = {}
    def_total_frames: Dict[int, int] = {}

    prev_closing_by_def: Dict[int, float] = {}
    gegenpress_best: Optional[Dict[str, Any]] = None
    last_poss_team: Optional[str] = None
    turnover_time: Optional[float] = None
    turnover_new_team: Optional[str] = None

    for fi, fr in enumerate(frames):
        t_s = float(fr["sec"])
        ps = fr["players"]
        atts = [p for p in ps if p["team"] == attack_team and not p["is_gk"]]
        defs = [p for p in ps if p["team"] == defend_team and not p["is_gk"]]
        ball = fr.get("ball")
        carrier = _infer_frame_carrier(ps, ball)

        if carrier is not None:
            ctm = str(carrier["team"])
            if last_poss_team is not None and ctm != last_poss_team:
                turnover_time = t_s
                turnover_new_team = ctm
            last_poss_team = ctm

        # 1-2 & 11: LOW_BLOCK, MID_BLOCK, COMPACTNESS_SCORE
        if len(defs) >= 5:
            d_xs = sorted(float(p["x_m"]) for p in defs)
            d_ys = [float(p["y_m"]) for p in defs]
            # Attacking team attacks +X (105m), so defending team's own goal is at x=105m!
            # Defending line of engagement (highest defender stepping toward x=0) = min(d_xs);
            # Defensive depth = max(d_xs) - min(d_xs).
            loe_att_x = float(np.percentile(d_xs, 15))
            dist_from_own_goal = PITCH_LENGTH_M - loe_att_x  # low block <= 38m from own goal (x >= 67m)!
            depth_m = max(d_xs) - min(d_xs)
            width_m = max(d_ys) - min(d_ys)
            hull_m2 = _convex_hull_area_m2([(float(p["x_m"]), float(p["y_m"])) for p in defs])
            in_def_third = sum(1 for x in d_xs if x >= 68.0)

            comp_score = _clamp(100.0 - max(0.0, depth_m - 18.0) * 1.8 - max(0.0, width_m - 30.0) * 1.2, 10.0, 100.0)
            compact_samples.append((t_s, depth_m, width_m, hull_m2, comp_score, defs))

            if dist_from_own_goal <= 38.0 and depth_m <= 30.0 and in_def_third >= max(4, int(len(defs) * 0.65)):
                low_hits.append((t_s, dist_from_own_goal, depth_m, defs))
            elif 38.0 < dist_from_own_goal <= 65.0 and depth_m <= 36.0:
                mid_hits.append((t_s, dist_from_own_goal, depth_m, defs))

        # 3: HIGH_PRESS (defenders pushing aggressively into attacking team's build-up third x <= 44m)
        if ball is not None and defs:
            bxy = (float(ball["x_m"]), float(ball["y_m"]))
            high_pressers = [
                d for d in defs
                if float(d["x_m"]) <= 48.0
                and _dist((float(d["x_m"]), float(d["y_m"])), bxy) <= 18.0
                and _closing_speed_toward(d, bxy) >= 1.6
            ]
            if len(high_pressers) >= 2 and bxy[0] <= 46.0:
                mean_cs = float(np.mean([_closing_speed_toward(d, bxy) for d in high_pressers]))
                high_hits.append((t_s, len(high_pressers), mean_cs, high_pressers))

        # 4: GEGENPRESS (immediate counter-press within <= 4.0s of turnover)
        if turnover_time is not None and 0.0 <= (t_s - turnover_time) <= 4.0 and ball is not None:
            bxy = (float(ball["x_m"]), float(ball["y_m"]))
            pressing_pool = defs if turnover_new_team == attack_team else atts
            closers = [
                p for p in pressing_pool
                if _dist((float(p["x_m"]), float(p["y_m"])), bxy) <= 15.0
                and _closing_speed_toward(p, bxy) >= 2.1
            ]
            if len(closers) >= 2:
                mcs = float(np.mean([_closing_speed_toward(p, bxy) for p in closers]))
                conf = _clamp(68.0 + len(closers) * 7.0 + mcs * 3.0, 65.0, 96.0)
                if gegenpress_best is None or conf > gegenpress_best["confidence"]:
                    gegenpress_best = _make_detection(
                        "GEGENPRESS",
                        "defensive_pressing",
                        turnover_time,
                        t_s,
                        t_s,
                        conf,
                        [_player_ref(p) for p in closers[:4]],
                        {"closers_count": len(closers), "mean_closing_mps": round(mcs, 2), "time_since_turnover_s": round(t_s - turnover_time, 2)},
                        {"primitive": "pressing_cage", "coords_m": [[p["x_m"], p["y_m"]] for p in closers[:4]], "label": f"GEGENPRESS ({len(closers)} CLOSERS)", "color": "#EF4444"},
                    )

        # 5: PRESSING_TRIGGER (sharp closing-speed jump on touchline / back-pass cue)
        if ball is not None and defs:
            bxy = (float(ball["x_m"]), float(ball["y_m"]))
            jumped: List[Dict[str, Any]] = []
            for d in defs:
                cs = _closing_speed_toward(d, bxy)
                prev_cs = prev_closing_by_def.get(int(d["track_id"]), 0.0)
                if (cs - prev_cs) >= 1.5 and cs >= 2.0 and _dist((float(d["x_m"]), float(d["y_m"])), bxy) <= 16.0:
                    jumped.append(d)
                prev_closing_by_def[int(d["track_id"])] = cs
            on_touchline = (bxy[1] <= 12.0 or bxy[1] >= PITCH_WIDTH_M - 12.0)
            if len(jumped) >= 2 or (len(jumped) >= 1 and on_touchline):
                mean_j = float(np.mean([_closing_speed_toward(d, bxy) for d in jumped]))
                trigger_hits.append((t_s, mean_j, len(jumped), jumped, bxy))

        # 6: COVER_SHADOW & 7: BROKEN_PRESS_LINK
        if carrier is not None and str(carrier["team"]) == attack_team and defs:
            cxy = (float(carrier["x_m"]), float(carrier["y_m"]))
            forward_opts = [
                a for a in atts
                if int(a["track_id"]) != int(carrier["track_id"])
                and float(a["x_m"]) > cxy[0] + 4.0
                and 6.0 <= _dist(cxy, (float(a["x_m"]), float(a["y_m"]))) <= 36.0
            ]
            # Cover shadow: presser lies inside the lane vector carrier -> forward option
            for d in defs:
                dxy = (float(d["x_m"]), float(d["y_m"]))
                dc = _dist(dxy, cxy)
                if not (2.0 <= dc <= 13.0):
                    continue
                for opt in forward_opts:
                    oxy = (float(opt["x_m"]), float(opt["y_m"]))
                    perp, t_proj = _point_to_segment_projection(dxy, cxy, oxy)
                    if 0.10 <= t_proj <= 0.85 and perp <= 2.3:
                        shadow_hits.append((t_s, perp, d, carrier, opt))

            # Broken press link: 1 active presser jumps onto carrier while nearest support defender stays >= 10m away / passive
            active_pressers = [
                d for d in defs
                if _dist((float(d["x_m"]), float(d["y_m"])), cxy) <= 10.0
                and _closing_speed_toward(d, cxy) >= 1.8
            ]
            if active_pressers and len(defs) >= 2:
                lead = min(active_pressers, key=lambda d: _dist((float(d["x_m"]), float(d["y_m"])), cxy))
                others = [d for d in defs if int(d["track_id"]) != int(lead["track_id"])]
                nearest_sup = min(others, key=lambda d: _dist((float(d["x_m"]), float(d["y_m"])), (float(lead["x_m"]), float(lead["y_m"]))))
                gap_m = _dist((float(lead["x_m"]), float(lead["y_m"])), (float(nearest_sup["x_m"]), float(nearest_sup["y_m"])))
                sup_cs = _closing_speed_toward(nearest_sup, cxy)
                if gap_m >= 10.0 and sup_cs < 0.9:
                    broken_hits.append((t_s, gap_m, lead, nearest_sup, carrier))

        # 8: OFFSIDE_TRAP (back line >= 3 defenders flat & stepping up toward x=0 synchronously)
        if len(defs) >= 3:
            back_line = sorted(defs, key=lambda d: -float(d["x_m"]))[: min(4, len(defs))]
            bx_std = float(np.std([float(d["x_m"]) for d in back_line]))
            # Stepping UP away from own goal (x=105) means negative vx_mps!
            mean_step_up = float(np.mean([-float(d["vx_mps"]) for d in back_line]))
            line_x = float(np.mean([float(d["x_m"]) for d in back_line]))
            near_att = any(abs(float(a["x_m"]) - line_x) <= 5.5 for a in atts)
            if bx_std <= 2.4 and mean_step_up >= 1.5 and near_att:
                offside_hits.append((t_s, mean_step_up, line_x, back_line))

        # 9: MAN_VS_ZONAL tracking
        if defs and atts:
            for d in defs:
                did = int(d["track_id"])
                def_total_frames[did] = def_total_frames.get(did, 0) + 1
                dxy = (float(d["x_m"]), float(d["y_m"]))
                nearest_a = min(atts, key=lambda a: _dist(dxy, (float(a["x_m"]), float(a["y_m"]))))
                if _dist(dxy, (float(nearest_a["x_m"]), float(nearest_a["y_m"]))) <= 4.0:
                    key = (did, int(nearest_a["track_id"]))
                    pair_close_counts[key] = pair_close_counts.get(key, 0) + 1
                    pair_disps.setdefault(key, []).append(dxy)

        # 10: REST_DEFENSE (ONLY during a settled attacking phase: x_ball > 55m OR attacking x_def_line > 42m)
        # Counts ONLY attacking-team defenders strictly behind x_ball - 5m vs <= 4 opponent counter-outlets behind x_ball.
        # Never flags a crowded midfield buildup (>= 5 defenders behind ball, e.g., 7v7) OR an opponent transition
        # (>= 5 opponents caught behind the ball, e.g., 4v9) as EXPOSED rest defense.
        if ball is not None and atts:
            bx = float(ball["x_m"])
            att_xs_sorted = sorted(float(a["x_m"]) for a in atts)
            x_def_line = att_xs_sorted[min(1, len(att_xs_sorted) - 1)]
            if bx > 55.0 or x_def_line > 42.0:
                rest_defs = [a for a in atts if float(a["x_m"]) < bx - 5.0]
                opp_outlets = [d for d in defs if float(d["x_m"]) < bx]
                if rest_defs and len(rest_defs) <= 4 and len(opp_outlets) <= 4:
                    rest_samples.append((t_s, len(rest_defs), len(opp_outlets), rest_defs))

    # Emit consolidated detections
    if low_hits:
        best = min(low_hits, key=lambda x: x[1])
        out.append(_make_detection(
            "LOW_BLOCK", "defensive_blocks",
            low_hits[0][0], low_hits[-1][0], best[0],
            _clamp(72.0 + len(low_hits) * 4.0 + max(0.0, 36.0 - best[1]) * 0.6, 70.0, 96.0),
            [_player_ref(p) for p in best[3][:6]],
            {"line_of_engagement_from_goal_m": round(best[1], 2), "block_depth_m": round(best[2], 2), "frames_sustained": len(low_hits)},
            {"primitive": "formation_line", "coords_m": [[p["x_m"], p["y_m"]] for p in best[3][:6]], "label": f"LOW BLOCK ({best[1]:.0f}m)", "color": "#38BDF8"},
        ))
    if mid_hits:
        best = min(mid_hits, key=lambda x: x[2])
        out.append(_make_detection(
            "MID_BLOCK", "defensive_blocks",
            mid_hits[0][0], mid_hits[-1][0], best[0],
            _clamp(66.0 + len(mid_hits) * 3.5, 65.0, 92.0),
            [_player_ref(p) for p in best[3][:6]],
            {"line_of_engagement_from_goal_m": round(best[1], 2), "block_depth_m": round(best[2], 2), "frames_sustained": len(mid_hits)},
            {"primitive": "formation_line", "coords_m": [[p["x_m"], p["y_m"]] for p in best[3][:6]], "label": f"MID BLOCK ({best[1]:.0f}m)", "color": "#60A5FA"},
        ))
    if high_hits:
        best = max(high_hits, key=lambda x: (x[1], x[2]))
        out.append(_make_detection(
            "HIGH_PRESS", "defensive_pressing",
            high_hits[0][0], high_hits[-1][0], best[0],
            _clamp(72.0 + best[1] * 6.0 + best[2] * 3.0, 70.0, 96.0),
            [_player_ref(p) for p in best[3][:5]],
            {"pressers_count": best[1], "mean_closing_mps": round(best[2], 2), "frames_sustained": len(high_hits)},
            {"primitive": "pressing_cage", "coords_m": [[p["x_m"], p["y_m"]] for p in best[3][:5]], "label": f"HIGH PRESS ({best[1]} PRESSERS)", "color": "#EF4444"},
        ))
    if gegenpress_best is not None:
        out.append(gegenpress_best)
    if trigger_hits:
        best = max(trigger_hits, key=lambda x: (x[2], x[1]))
        out.append(_make_detection(
            "PRESSING_TRIGGER", "defensive_pressing",
            trigger_hits[0][0], trigger_hits[-1][0], best[0],
            _clamp(70.0 + best[2] * 7.0 + best[1] * 2.5, 68.0, 94.0),
            [_player_ref(p) for p in best[3][:4]],
            {"triggered_defenders": best[2], "peak_closing_mps": round(best[1], 2), "trigger_xy_m": [round(best[4][0], 2), round(best[4][1], 2)]},
            {"primitive": "pressing_trigger_ring", "coords_m": [[best[4][0], best[4][1]]], "label": "PRESSING TRIGGER", "color": "#F59E0B"},
        ))
    if shadow_hits:
        best = min(shadow_hits, key=lambda x: x[1])
        t_pk, perp, d, carr, opt = best
        out.append(_make_detection(
            "COVER_SHADOW", "defensive_pressing",
            shadow_hits[0][0], shadow_hits[-1][0], t_pk,
            _clamp(92.0 - perp * 8.0 + min(8.0, len(shadow_hits) * 1.5), 72.0, 96.0),
            [_player_ref(d), _player_ref(carr), _player_ref(opt)],
            {"lane_block_perp_dist_m": round(perp, 2), "events_count": len(shadow_hits)},
            {"primitive": "cover_shadow_cone", "coords_m": [[carr["x_m"], carr["y_m"]], [d["x_m"], d["y_m"]], [opt["x_m"], opt["y_m"]]], "label": "COVER SHADOW", "color": "#FACC15"},
        ))
    if broken_hits:
        best = max(broken_hits, key=lambda x: x[1])
        t_pk, gap_m, lead, sup, carr = best
        out.append(_make_detection(
            "BROKEN_PRESS_LINK", "defensive_pressing",
            broken_hits[0][0], broken_hits[-1][0], t_pk,
            _clamp(70.0 + min(24.0, (gap_m - 8.0) * 2.2), 70.0, 96.0),
            [_player_ref(lead), _player_ref(sup), _player_ref(carr)],
            {"press_split_gap_m": round(gap_m, 2), "support_closing_mps": round(_closing_speed_toward(sup, (carr["x_m"], carr["y_m"])), 2)},
            {"primitive": "hatched_zone", "coords_m": [[lead["x_m"], lead["y_m"]], [sup["x_m"], sup["y_m"]]], "label": f"BROKEN PRESS ({gap_m:.1f}m GAP)", "color": "#EF4444"},
        ))
    if offside_hits:
        best = max(offside_hits, key=lambda x: x[1])
        out.append(_make_detection(
            "OFFSIDE_TRAP", "defensive_blocks",
            offside_hits[0][0], offside_hits[-1][0], best[0],
            _clamp(72.0 + best[1] * 6.0, 70.0, 94.0),
            [_player_ref(p) for p in best[3]],
            {"step_up_speed_mps": round(best[1], 2), "offside_line_x_m": round(best[2], 2)},
            {"primitive": "offside_line", "coords_m": [[best[2], 4.0], [best[2], PITCH_WIDTH_M - 4.0]], "label": "OFFSIDE TRAP STEP-UP", "color": "#22D3EE"},
        ))

    # 9: MAN_VS_ZONAL
    man_pairs: List[Tuple[int, int, float, float]] = []
    for (did, aid), cnt in pair_close_counts.items():
        tot = max(1, def_total_frames.get(did, 1))
        frac = cnt / float(tot)
        pts = pair_disps.get((did, aid)) or []
        disp = _dist(pts[0], pts[-1]) if len(pts) >= 2 else 0.0
        if cnt >= 2 and frac >= 0.50 and disp >= 4.0:
            man_pairs.append((did, aid, frac, disp))
    if def_total_frames:
        scheme = "MAN_ORIENTED" if len(man_pairs) >= 2 else "ZONAL_BLOCK"
        t0, t1 = float(frames[0]["sec"]), float(frames[-1]["sec"])
        sample_defs = [p for p in frames[len(frames) // 2]["players"] if p["team"] == defend_team and not p["is_gk"]][:5]
        out.append(_make_detection(
            "MAN_VS_ZONAL", "defensive_blocks",
            t0, t1, 0.5 * (t0 + t1),
            84.0 if scheme == "MAN_ORIENTED" else 76.0,
            [_player_ref(p) for p in sample_defs],
            {"scheme": scheme, "man_marking_pairs": len(man_pairs), "tracked_defenders": len(def_total_frames)},
            {"primitive": "formation_line", "coords_m": [[p["x_m"], p["y_m"]] for p in sample_defs], "label": scheme.replace("_", " "), "color": "#A855F7"},
            sub_tag=scheme,
        ))

    # 10: REST_DEFENSE (only emitted when attacking phase has genuine <= 4 rest defenders)
    if rest_samples:
        best = min(rest_samples, key=lambda x: (x[1] - x[2], -x[1]))
        t_pk, n_rest, n_out, rps = best
        balance = n_rest - n_out
        sub = "EXPOSED" if (n_rest <= 4 and n_out >= 1 and balance <= 0) else "SECURE"
        out.append(_make_detection(
            "REST_DEFENSE", "defensive_blocks",
            rest_samples[0][0], rest_samples[-1][0], t_pk,
            _clamp(74.0 + abs(balance) * 6.0, 72.0, 92.0),
            [_player_ref(p) for p in rps[:4]],
            {"rest_defenders": n_rest, "opponent_outlets": n_out, "numerical_balance": balance},
            {"primitive": "formation_line", "coords_m": [[p["x_m"], p["y_m"]] for p in rps[:4]], "label": f"REST DEFENSE ({n_rest}v{n_out})", "color": "#F59E0B" if sub == "EXPOSED" else "#10B981"},
            sub_tag=sub,
        ))

    # 11: COMPACTNESS_SCORE
    if compact_samples:
        mid_s = compact_samples[len(compact_samples) // 2]
        mean_depth = float(np.mean([c[1] for c in compact_samples]))
        mean_width = float(np.mean([c[2] for c in compact_samples]))
        mean_hull = float(np.mean([c[3] for c in compact_samples]))
        mean_score = float(np.mean([c[4] for c in compact_samples]))
        out.append(_make_detection(
            "COMPACTNESS_SCORE", "defensive_blocks",
            compact_samples[0][0], compact_samples[-1][0], mid_s[0],
            _clamp(65.0 + mean_score * 0.28, 65.0, 94.0),
            [_player_ref(p) for p in mid_s[5][:6]],
            {"compactness_0_100": round(mean_score, 1), "mean_vertical_depth_m": round(mean_depth, 2), "mean_horizontal_width_m": round(mean_width, 2), "mean_hull_area_m2": round(mean_hull, 1)},
            {"primitive": "pressing_cage", "coords_m": [[p["x_m"], p["y_m"]] for p in mid_s[5][:6]], "label": f"COMPACTNESS {mean_score:.0f}/100", "color": "#38BDF8"},
        ))

    return out


# ---------------------------------------------------------------------------
# CATEGORY 2: ATTACKING RUNS & MOVEMENT (7 ARCHETYPES)
# ---------------------------------------------------------------------------

def _detect_attacking_runs_and_movement(
    frames: Sequence[Dict[str, Any]],
    passes: Sequence[Dict[str, Any]],
    attack_team: str,
    defend_team: str,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if not frames:
        return out

    # Index per-track trajectory in meters
    tracks: Dict[int, List[Tuple[float, Dict[str, Any]]]] = {}
    for fr in frames:
        t_s = float(fr["sec"])
        for p in fr["players"]:
            tracks.setdefault(int(p["track_id"]), []).append((t_s, p))

    # 12: RUN_IN_BEHIND (TRACKED vs UNTRACKED)
    rib_best: Optional[Dict[str, Any]] = None
    # 14: OVERLAP_UNDERLAP
    ov_best: Optional[Dict[str, Any]] = None
    # 17: PINNING
    pin_hits: List[Tuple[float, float, Dict[str, Any], Dict[str, Any], Dict[str, Any]]] = []
    # 18: RAUMDEUTER_ARRIVAL
    raum_best: Optional[Dict[str, Any]] = None

    for fr in frames:
        t_s = float(fr["sec"])
        ps = fr["players"]
        atts = [p for p in ps if p["team"] == attack_team and not p["is_gk"]]
        defs = [p for p in ps if p["team"] == defend_team and not p["is_gk"]]
        ball = fr.get("ball")
        carrier = _infer_frame_carrier(ps, ball)

        if defs and atts:
            last_def_x = max(float(d["x_m"]) for d in defs)
            for a in atts:
                if float(a["vx_mps"]) >= 3.8 and float(a["speed_mps"]) >= 4.8 and float(a["x_m"]) >= last_def_x - 4.0:
                    axy = (float(a["x_m"]), float(a["y_m"]))
                    nearest_d = min(defs, key=lambda d: _dist(axy, (float(d["x_m"]), float(d["y_m"]))))
                    sep = _dist(axy, (float(nearest_d["x_m"]), float(nearest_d["y_m"])))
                    is_tracked = (sep <= 3.5 and float(nearest_d["vx_mps"]) >= 3.2)
                    sub = "TRACKED" if is_tracked else "UNTRACKED"
                    conf = _clamp(74.0 + float(a["vx_mps"]) * 2.5 + (6.0 if sub == "UNTRACKED" else 0.0), 74.0, 96.0)
                    if rib_best is None or conf > rib_best["confidence"]:
                        rib_best = _make_detection(
                            "RUN_IN_BEHIND", "attacking_movement",
                            max(float(frames[0]["sec"]), t_s - 1.5), t_s, t_s, conf,
                            [_player_ref(a), _player_ref(nearest_d)],
                            {"runner_vx_mps": round(float(a["vx_mps"]), 2), "runner_speed_mps": round(float(a["speed_mps"]), 2), "last_defender_x_m": round(last_def_x, 2), "defender_gap_m": round(sep, 2), "tracking_status": sub},
                            {"primitive": "curved_arrow", "coords_m": [[max(0.0, a["x_m"] - 6.0), a["y_m"]], [min(PITCH_LENGTH_M, a["x_m"] + 6.0), a["y_m"]]], "label": f"RUN IN BEHIND ({sub})", "color": "#22C55E" if sub == "UNTRACKED" else "#F59E0B"},
                            sub_tag=sub,
                        )

            # 17: PINNING (attacker holds defender <= 4.0m while teammate is free >= 6.0m away)
            for a in atts:
                axy = (float(a["x_m"]), float(a["y_m"]))
                nearest_d = min(defs, key=lambda d: _dist(axy, (float(d["x_m"]), float(d["y_m"]))))
                d_sep = _dist(axy, (float(nearest_d["x_m"]), float(nearest_d["y_m"])))
                if d_sep <= 4.0 and float(a["x_m"]) >= 55.0:
                    free_mates = [
                        m for m in atts
                        if int(m["track_id"]) != int(a["track_id"])
                        and _dist(axy, (float(m["x_m"]), float(m["y_m"]))) >= 6.5
                        and min(_dist((float(m["x_m"]), float(m["y_m"])), (float(dd["x_m"]), float(dd["y_m"]))) for dd in defs) >= 4.5
                    ]
                    if free_mates:
                        pin_hits.append((t_s, d_sep, a, nearest_d, free_mates[0]))

            # 18: RAUMDEUTER_ARRIVAL (late arrival into unguarded box pocket x >= 88.5m, nearest def >= 3.8m)
            if ball is not None and float(ball["x_m"]) >= 68.0:
                for a in atts:
                    if is_in_attacking_box(float(a["x_m"]), float(a["y_m"])) and float(a["vx_mps"]) >= 2.0:
                        hist = tracks.get(int(a["track_id"])) or []
                        started_outside = any(t_h < t_s - 0.5 and float(p_h["x_m"]) < 85.0 for t_h, p_h in hist)
                        sep = min(_dist((float(a["x_m"]), float(a["y_m"])), (float(d["x_m"]), float(d["y_m"]))) for d in defs)
                        if started_outside and sep >= 3.8:
                            conf = _clamp(76.0 + sep * 3.0, 76.0, 95.0)
                            if raum_best is None or conf > raum_best["confidence"]:
                                raum_best = _make_detection(
                                    "RAUMDEUTER_ARRIVAL", "attacking_movement",
                                    max(float(frames[0]["sec"]), t_s - 2.0), t_s, t_s, conf,
                                    [_player_ref(a)],
                                    {"box_arrival_x_m": round(float(a["x_m"]), 2), "nearest_defender_m": round(sep, 2), "arrival_vx_mps": round(float(a["vx_mps"]), 2)},
                                    {"primitive": "spotlight_ring", "coords_m": [[a["x_m"], a["y_m"]]], "label": f"LATE BOX ARRIVAL ({sep:.1f}m FREE)", "color": "#FACC15"},
                                )

        # 14: OVERLAP_UNDERLAP
        if carrier is not None and str(carrier["team"]) == attack_team:
            cy = float(carrier["y_m"])
            cx = float(carrier["x_m"])
            is_left = cy < 24.8
            is_right = cy > 43.2
            if is_left or is_right:
                for m in atts:
                    if int(m["track_id"]) == int(carrier["track_id"]):
                        continue
                    mx, my = float(m["x_m"]), float(m["y_m"])
                    if mx >= cx + 1.5 and float(m["vx_mps"]) >= 3.2 and _dist((cx, cy), (mx, my)) <= 18.0:
                        outside = (is_left and my < cy - 1.5) or (is_right and my > cy + 1.5)
                        sub = "OVERLAP" if outside else "UNDERLAP"
                        conf = _clamp(74.0 + float(m["vx_mps"]) * 3.0, 74.0, 94.0)
                        if ov_best is None or conf > ov_best["confidence"]:
                            ov_best = _make_detection(
                                "OVERLAP_UNDERLAP", "attacking_movement",
                                max(float(frames[0]["sec"]), t_s - 1.5), t_s, t_s, conf,
                                [_player_ref(carrier), _player_ref(m)],
                                {"run_type": sub, "runner_vx_mps": round(float(m["vx_mps"]), 2), "lateral_offset_m": round(abs(my - cy), 2)},
                                {"primitive": "curved_arrow", "coords_m": [[cx, cy], [mx, my]], "label": f"{sub} RUN", "color": "#38BDF8"},
                                sub_tag=sub,
                            )

    if rib_best is not None:
        out.append(rib_best)
    if ov_best is not None:
        out.append(ov_best)
    if len(pin_hits) >= 2:
        best = min(pin_hits, key=lambda x: x[1])
        out.append(_make_detection(
            "PINNING", "attacking_movement",
            pin_hits[0][0], pin_hits[-1][0], best[0],
            _clamp(72.0 + min(20.0, len(pin_hits) * 3.0), 72.0, 94.0),
            [_player_ref(best[2]), _player_ref(best[3]), _player_ref(best[4])],
            {"pin_distance_m": round(best[1], 2), "frames_pinned": len(pin_hits)},
            {"primitive": "spotlight_ring", "coords_m": [[best[2]["x_m"], best[2]["y_m"]], [best[3]["x_m"], best[3]["y_m"]]], "label": "PINNING DEFENDER", "color": "#F59E0B"},
        ))
    if raum_best is not None:
        out.append(raum_best)

    # 13: VACATED_SPACE_DUMMY (attacker A drags defender away >= 4.5m; teammate B or ball enters vacated zone)
    vac_best: Optional[Dict[str, Any]] = None
    for tid, seq in tracks.items():
        if len(seq) < 3 or str(seq[0][1]["team"]) != attack_team or seq[0][1]["is_gk"]:
            continue
        t0, p0 = seq[0]
        t1, p1 = seq[-1]
        origin = (float(p0["x_m"]), float(p0["y_m"]))
        end_xy = (float(p1["x_m"]), float(p1["y_m"]))
        if _dist(origin, end_xy) < 5.0:
            continue
        # Check if a defender followed A away from origin
        dragged_def: Optional[Dict[str, Any]] = None
        for d_tid, d_seq in tracks.items():
            if len(d_seq) < 3 or str(d_seq[0][1]["team"]) != defend_team or d_seq[0][1]["is_gk"]:
                continue
            d0 = (float(d_seq[0][1]["x_m"]), float(d_seq[0][1]["y_m"]))
            d1 = (float(d_seq[-1][1]["x_m"]), float(d_seq[-1][1]["y_m"]))
            if _dist(d0, origin) <= 5.0 and _dist(d0, d1) >= 3.5 and _dist(d1, end_xy) <= 5.5:
                dragged_def = d_seq[-1][1]
                break
        if dragged_def is None:
            continue
        # Check if another attacker B or the ball occupies the vacated pocket near `origin` later
        exploiter: Optional[Dict[str, Any]] = None
        exploit_t = t1
        for fr in frames:
            ft = float(fr["sec"])
            if ft < t0 + 0.5 or ft > t1 + 4.0:
                continue
            for m in fr["players"]:
                if str(m["team"]) == attack_team and int(m["track_id"]) != tid and not m["is_gk"]:
                    if _dist((float(m["x_m"]), float(m["y_m"])), origin) <= 5.5:
                        exploiter = m
                        exploit_t = ft
                        break
            if exploiter is not None:
                break
            b = fr.get("ball")
            if b is not None and _dist((float(b["x_m"]), float(b["y_m"])), origin) <= 5.5:
                exploit_t = ft
                exploiter = p1
                break
        if exploiter is not None:
            drag_m = _dist(origin, end_xy)
            conf = _clamp(76.0 + min(18.0, drag_m * 1.6), 76.0, 95.0)
            if vac_best is None or conf > vac_best["confidence"]:
                vac_best = _make_detection(
                    "VACATED_SPACE_DUMMY", "attacking_movement",
                    t0, exploit_t, exploit_t, conf,
                    [_player_ref(p1), _player_ref(dragged_def), _player_ref(exploiter)],
                    {"dummy_drag_m": round(drag_m, 2), "vacated_pocket_xy_m": [round(origin[0], 2), round(origin[1], 2)]},
                    {"primitive": "hatched_zone", "coords_m": [[origin[0], origin[1]]], "label": "VACATED POCKET", "color": "#22C55E"},
                )
    if vac_best is not None:
        out.append(vac_best)

    # 15: THIRD_MAN_RUN (A -> B -> C combination where C accelerates forward before B releases)
    att_passes = [p for p in passes if p["is_attack_pass"]]
    for i in range(len(att_passes) - 1):
        p1, p2 = att_passes[i], att_passes[i + 1]
        if (
            int(p1["receiver"]["track_id"]) == int(p2["passer"]["track_id"])
            and int(p2["receiver"]["track_id"]) != int(p1["passer"]["track_id"])
            and (p2["t_start_s"] - p1["t_end_s"]) <= 3.0
            and float(p2["receiver"]["vx_mps"]) >= 2.5
        ):
            out.append(_make_detection(
                "THIRD_MAN_RUN", "attacking_movement",
                p1["t_start_s"], p2["t_end_s"], p2["t_start_s"],
                _clamp(80.0 + float(p2["receiver"]["vx_mps"]) * 2.5, 78.0, 96.0),
                [_player_ref(p1["passer"]), _player_ref(p1["receiver"]), _player_ref(p2["receiver"])],
                {"bounce_delay_s": round(p2["t_start_s"] - p1["t_end_s"], 2), "third_man_vx_mps": round(float(p2["receiver"]["vx_mps"]), 2)},
                {"primitive": "pass_vector", "coords_m": [[p1["passer"]["x_m"], p1["passer"]["y_m"]], [p1["receiver"]["x_m"], p1["receiver"]["y_m"]], [p2["receiver"]["x_m"], p2["receiver"]["y_m"]]], "label": "THIRD-MAN COMBINATION", "color": "#38BDF8"},
            ))
            break

    # 16: FALSE_9_DROP (highest central attacker drops deep >= 6m toward midfield)
    for tid, seq in tracks.items():
        if len(seq) < 3 or str(seq[0][1]["team"]) != attack_team or seq[0][1]["is_gk"]:
            continue
        p0, p1 = seq[0][1], seq[-1][1]
        dx = float(p1["x_m"]) - float(p0["x_m"])
        if float(p0["x_m"]) >= 62.0 and 18.0 <= float(p0["y_m"]) <= 50.0 and dx <= -6.0:
            out.append(_make_detection(
                "FALSE_9_DROP", "attacking_movement",
                seq[0][0], seq[-1][0], seq[-1][0],
                _clamp(74.0 + min(20.0, abs(dx) * 1.8), 74.0, 94.0),
                [_player_ref(p1)],
                {"drop_depth_m": round(abs(dx), 2), "start_x_m": round(float(p0["x_m"]), 2), "end_x_m": round(float(p1["x_m"]), 2)},
                {"primitive": "curved_arrow", "coords_m": [[p0["x_m"], p0["y_m"]], [p1["x_m"], p1["y_m"]]], "label": f"FALSE-9 DROP ({abs(dx):.1f}m)", "color": "#A855F7"},
            ))
            break

    return out


# ---------------------------------------------------------------------------
# CATEGORY 3: SPACE, PASSING & TRANSITIONS (7 ARCHETYPES)
# ---------------------------------------------------------------------------

def _detect_space_passing_and_transitions(
    frames: Sequence[Dict[str, Any]],
    passes: Sequence[Dict[str, Any]],
    attack_team: str,
    defend_team: str,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if not frames:
        return out

    btl_hits: List[Tuple[float, float, Dict[str, Any]]] = []
    z14_hits: List[Tuple[float, str, Dict[str, Any]]] = []
    oti_best: Optional[Dict[str, Any]] = None

    for fr in frames:
        t_s = float(fr["sec"])
        ps = fr["players"]
        atts = [p for p in ps if p["team"] == attack_team and not p["is_gk"]]
        defs = [p for p in ps if p["team"] == defend_team and not p["is_gk"]]
        ball = fr.get("ball")
        carrier = _infer_frame_carrier(ps, ball)

        # 19: BETWEEN_THE_LINES
        if len(defs) >= 5 and atts:
            clusters = _cluster_defensive_lines_1d([float(d["x_m"]) for d in defs], gap_thresh_m=5.0)
            if len(clusters) >= 2:
                # Deepest line = clusters[-1] (closest to x=105), midfield line = clusters[-2]
                mid_x = float(np.mean(clusters[-2]))
                back_x = float(np.mean(clusters[-1]))
                if back_x - mid_x >= 5.0:
                    for a in atts:
                        ax = float(a["x_m"])
                        if mid_x + 1.2 <= ax <= back_x - 1.2:
                            sep = min(_dist((ax, float(a["y_m"])), (float(d["x_m"]), float(d["y_m"]))) for d in defs)
                            if sep >= 2.8:
                                btl_hits.append((t_s, sep, a))

        # 20: ZONE14_OR_HALFSPACE
        if carrier is not None and str(carrier["team"]) == attack_team:
            cx, cy = float(carrier["x_m"]), float(carrier["y_m"])
            if is_in_zone14(cx, cy):
                z14_hits.append((t_s, "ZONE_14", carrier))
            elif is_in_attacking_halfspace(cx, cy, min_x_m=65.0):
                z14_hits.append((t_s, classify_pitch_lane(cy), carrier))

        # 22: OVERLOAD_TO_ISOLATE (ball side overloaded >= 4 attackers or >= 6 players while far flank holds isolated attacker)
        if ball is not None and len(atts) >= 4:
            by = float(ball["y_m"])
            ball_left = by < (PITCH_WIDTH_M * 0.5)
            same_side_att = [a for a in atts if (float(a["y_m"]) < 34.0) == ball_left]
            same_side_all = [p for p in ps if not p["is_gk"] and (float(p["y_m"]) < 34.0) == ball_left]
            far_side_att = [a for a in atts if (float(a["y_m"]) >= 48.0 if ball_left else float(a["y_m"]) <= 20.0)]
            if (len(same_side_att) >= 4 or len(same_side_all) >= 6) and far_side_att:
                iso = max(far_side_att, key=lambda a: abs(float(a["y_m"]) - by))
                far_sep = min((_dist((float(iso["x_m"]), float(iso["y_m"])), (float(d["x_m"]), float(d["y_m"]))) for d in defs), default=10.0)
                if far_sep >= 5.0:
                    conf = _clamp(74.0 + len(same_side_att) * 3.0 + min(10.0, far_sep), 74.0, 95.0)
                    if oti_best is None or conf > oti_best["confidence"]:
                        oti_best = _make_detection(
                            "OVERLOAD_TO_ISOLATE", "space_passing",
                            max(float(frames[0]["sec"]), t_s - 1.5), t_s, t_s, conf,
                            [_player_ref(iso)] + [_player_ref(p) for p in same_side_att[:3]],
                            {"ball_side_attackers": len(same_side_att), "ball_side_total_players": len(same_side_all), "isolated_flank_gap_m": round(far_sep, 2), "switch_width_m": round(abs(float(iso["y_m"]) - by), 2)},
                            {"primitive": "curved_arrow", "coords_m": [[ball["x_m"], ball["y_m"]], [iso["x_m"], iso["y_m"]]], "label": f"OVERLOAD TO ISOLATE ({far_sep:.0f}m FREE)", "color": "#F59E0B"},
                        )

    if btl_hits:
        best = max(btl_hits, key=lambda x: x[1])
        out.append(_make_detection(
            "BETWEEN_THE_LINES", "space_passing",
            btl_hits[0][0], btl_hits[-1][0], best[0],
            _clamp(72.0 + best[1] * 3.0 + min(10.0, len(btl_hits) * 2.0), 72.0, 95.0),
            [_player_ref(best[2])],
            {"nearest_defender_m": round(best[1], 2), "frames_in_pocket": len(btl_hits)},
            {"primitive": "hatched_zone", "coords_m": [[best[2]["x_m"], best[2]["y_m"]]], "label": "BETWEEN THE LINES", "color": "#FACC15"},
        ))
    if z14_hits:
        best = next((z for z in z14_hits if z[1] == "ZONE_14"), z14_hits[0])
        out.append(_make_detection(
            "ZONE14_OR_HALFSPACE", "space_passing",
            z14_hits[0][0], z14_hits[-1][0], best[0],
            _clamp(76.0 + min(16.0, len(z14_hits) * 3.5), 76.0, 94.0),
            [_player_ref(best[2])],
            {"zone": best[1], "frames_controlled": len(z14_hits)},
            {"primitive": "hatched_zone", "coords_m": [[best[2]["x_m"], best[2]["y_m"]]], "label": best[1].replace("_", " "), "color": "#38BDF8"},
            sub_tag=best[1],
        ))

    # 21: LINE_BREAKING_PASS (counts exact `lines_broken` & `defenders_bypassed`)
    lbp_best: Optional[Dict[str, Any]] = None
    # 23: CUT_BACK
    cb_best: Optional[Dict[str, Any]] = None
    # 25: DIRECT_SECOND_BALL
    dsb_best: Optional[Dict[str, Any]] = None

    for ev in passes:
        if not ev["is_attack_pass"]:
            continue
        p0 = (float(ev["passer"]["x_m"]), float(ev["passer"]["y_m"]))
        p1 = (float(ev["receiver"]["x_m"]), float(ev["receiver"]["y_m"]))
        fr_mid = frames[ev["start_frame_idx"]]
        defs_mid = [p for p in fr_mid["players"] if p["team"] == defend_team and not p["is_gk"]]

        # Line-breaking pass
        if ev["dx_m"] >= 7.0 and defs_mid:
            bypassed = [
                d for d in defs_mid
                if (p0[0] + 1.0) <= float(d["x_m"]) <= (p1[0] - 1.0)
                and _point_to_segment_projection((float(d["x_m"]), float(d["y_m"])), p0, p1)[0] <= 20.0
            ]
            clusters = _cluster_defensive_lines_1d([float(d["x_m"]) for d in defs_mid], gap_thresh_m=5.0)
            lines_broken = sum(1 for cl in clusters if (p0[0] + 1.0) <= float(np.mean(cl)) <= (p1[0] - 1.0))
            if len(bypassed) >= 2 and lines_broken >= 1:
                conf = _clamp(74.0 + lines_broken * 7.0 + len(bypassed) * 3.0, 74.0, 97.0)
                if lbp_best is None or conf > lbp_best["confidence"]:
                    lbp_best = _make_detection(
                        "LINE_BREAKING_PASS", "space_passing",
                        ev["t_start_s"], ev["t_end_s"], ev["t_start_s"], conf,
                        [_player_ref(ev["passer"]), _player_ref(ev["receiver"])],
                        {"lines_broken": int(lines_broken), "defenders_bypassed": len(bypassed), "pass_dx_m": ev["dx_m"], "pass_dist_m": ev["dist_m"]},
                        {"primitive": "pass_vector", "coords_m": [[p0[0], p0[1]], [p1[0], p1[1]]], "label": f"LINE BREAK ({lines_broken}L / {len(bypassed)} DEF)", "color": "#22C55E"},
                    )

        # Cut-back (from deep wide byline zone x >= 94m played backward/diagonally into box x in [84, 98], y in [20, 48])
        if (
            p0[0] >= 94.0
            and (p0[1] <= 24.0 or p0[1] >= PITCH_WIDTH_M - 24.0)
            and ev["dx_m"] <= -1.5
            and abs(ev["dy_m"]) >= 4.5
            and 84.0 <= p1[0] <= 98.5
            and 18.0 <= p1[1] <= 50.0
        ):
            conf = _clamp(82.0 + abs(ev["dy_m"]) * 0.8, 80.0, 97.0)
            if cb_best is None or conf > cb_best["confidence"]:
                cb_best = _make_detection(
                    "CUT_BACK", "space_passing",
                    ev["t_start_s"], ev["t_end_s"], ev["t_end_s"], conf,
                    [_player_ref(ev["passer"]), _player_ref(ev["receiver"])],
                    {"origin_x_m": round(p0[0], 2), "pullback_dx_m": ev["dx_m"], "lateral_dy_m": ev["dy_m"]},
                    {"primitive": "pass_vector", "coords_m": [[p0[0], p0[1]], [p1[0], p1[1]]], "label": "CUT-BACK ZONE", "color": "#FACC15"},
                )

        # Overload-to-isolate wide switch upgrade if wide pass |dy| >= 22m
        if abs(ev["dy_m"]) >= 22.0:
            conf = _clamp(82.0 + min(14.0, (abs(ev["dy_m"]) - 20.0) * 0.7), 80.0, 96.0)
            if oti_best is None or conf > oti_best["confidence"]:
                oti_best = _make_detection(
                    "OVERLOAD_TO_ISOLATE", "space_passing",
                    ev["t_start_s"], ev["t_end_s"], ev["t_start_s"], conf,
                    [_player_ref(ev["passer"]), _player_ref(ev["receiver"])],
                    {"switch_dy_m": round(abs(ev["dy_m"]), 2), "pass_dist_m": ev["dist_m"]},
                    {"primitive": "curved_arrow", "coords_m": [[p0[0], p0[1]], [p1[0], p1[1]]], "label": f"WEAK-SIDE SWITCH ({abs(ev['dy_m']):.0f}m)", "color": "#F59E0B"},
                )

    # 25: DIRECT_SECOND_BALL (long direct pass >= 28m with contested duel <= 5.5m at landing)
    for ev in passes:
        if ev["dist_m"] >= 28.0:
            fr_end = frames[ev["end_frame_idx"]]
            rxy = (float(ev["receiver"]["x_m"]), float(ev["receiver"]["y_m"]))
            near_opp = [
                p for p in fr_end["players"]
                if str(p["team"]) != str(ev["receiver"]["team"])
                and _dist((float(p["x_m"]), float(p["y_m"])), rxy) <= 5.5
            ]
            if near_opp:
                dsb_best = _make_detection(
                    "DIRECT_SECOND_BALL", "transitions",
                    ev["t_start_s"], ev["t_end_s"], ev["t_end_s"],
                    _clamp(74.0 + min(18.0, (ev["dist_m"] - 25.0) * 0.6), 74.0, 94.0),
                    [_player_ref(ev["passer"]), _player_ref(ev["receiver"]), _player_ref(near_opp[0])],
                    {"direct_pass_dist_m": ev["dist_m"], "challengers_within_5_5m": len(near_opp)},
                    {"primitive": "curved_arrow", "coords_m": [[ev["passer"]["x_m"], ev["passer"]["y_m"]], [rxy[0], rxy[1]]], "label": f"DIRECT BALL ({ev['dist_m']:.0f}m)", "color": "#FB923C"},
                )
                break

    if lbp_best is not None:
        out.append(lbp_best)
    if oti_best is not None:
        out.append(oti_best)
    if cb_best is not None:
        out.append(cb_best)
    if dsb_best is not None:
        out.append(dsb_best)

    # 24: COUNTERATTACK (rapid vertical ball surge >= 26m in <= 7.0s against unsettled defense)
    ball_pts = [(fi, float(fr["sec"]), float(fr["ball"]["x_m"]), float(fr["ball"]["y_m"])) for fi, fr in enumerate(frames) if fr.get("ball") is not None]
    ca_best: Optional[Dict[str, Any]] = None
    for i in range(len(ball_pts)):
        fi0, t0, x0, y0 = ball_pts[i]
        for j in range(i + 1, len(ball_pts)):
            fi1, t1, x1, y1 = ball_pts[j]
            dt = t1 - t0
            if dt <= 0.8 or dt > 7.5:
                continue
            dx = x1 - x0
            prog_spd = dx / dt
            if dx >= 26.0 and prog_spd >= 5.2 and x0 <= 58.0:
                defs_end = [p for p in frames[fi1]["players"] if p["team"] == defend_team and not p["is_gk"] and float(p["x_m"]) >= x1 - 3.0]
                if len(defs_end) <= 5:
                    conf = _clamp(76.0 + min(20.0, prog_spd * 2.0), 76.0, 97.0)
                    if ca_best is None or conf > ca_best["confidence"]:
                        atts_end = [p for p in frames[fi1]["players"] if p["team"] == attack_team and not p["is_gk"]]
                        ca_best = _make_detection(
                            "COUNTERATTACK", "transitions",
                            t0, t1, t1, conf,
                            [_player_ref(p) for p in atts_end[:3]],
                            {"vertical_gain_m": round(dx, 2), "duration_s": round(dt, 2), "progression_mps": round(prog_spd, 2), "defenders_goal_side": len(defs_end)},
                            {"primitive": "curved_arrow", "coords_m": [[x0, y0], [x1, y1]], "label": f"COUNTERATTACK (+{dx:.0f}m / {dt:.1f}s)", "color": "#EF4444"},
                        )
    if ca_best is not None:
        out.append(ca_best)

    return out


# ---------------------------------------------------------------------------
# CATEGORY 4: MACRO SYSTEMS (3 ARCHETYPES)
# ---------------------------------------------------------------------------

def _detect_macro_systems(
    frames: Sequence[Dict[str, Any]],
    passes: Sequence[Dict[str, Any]],
    attack_team: str,
    defend_team: str,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if not frames:
        return out

    # 26: INVERTED_FB_BOX_MID (4-player central midfield box in [18..50m] width & <= 20m depth)
    box_hits: List[Tuple[float, float, List[Dict[str, Any]]]] = []
    # 27: POSITIONAL_GRID_SUPERIORITY (Numerical / Positional / Qualitative)
    sup_best: Optional[Dict[str, Any]] = None

    for fr in frames:
        t_s = float(fr["sec"])
        ps = fr["players"]
        atts = [p for p in ps if p["team"] == attack_team and not p["is_gk"]]
        defs = [p for p in ps if p["team"] == defend_team and not p["is_gk"]]
        ball = fr.get("ball")

        mid_central = [a for a in atts if 32.0 <= float(a["x_m"]) <= 78.0 and 18.0 <= float(a["y_m"]) <= 50.0]
        if len(mid_central) >= 4:
            mc_sorted = sorted(mid_central, key=lambda a: float(a["x_m"]))[:4]
            xs = [float(a["x_m"]) for a in mc_sorted]
            ys = [float(a["y_m"]) for a in mc_sorted]
            depth = max(xs) - min(xs)
            width = max(ys) - min(ys)
            if 6.0 <= depth <= 22.0 and 8.0 <= width <= 26.0:
                box_hits.append((t_s, depth * width, mc_sorted))

        if ball is not None and atts and defs:
            bxy = (float(ball["x_m"]), float(ball["y_m"]))
            att_z = [a for a in atts if _dist((float(a["x_m"]), float(a["y_m"])), bxy) <= 16.0]
            def_z = [d for d in defs if _dist((float(d["x_m"]), float(d["y_m"])), bxy) <= 16.0]
            if len(att_z) >= len(def_z) + 2 and len(att_z) >= 3:
                conf = _clamp(74.0 + (len(att_z) - len(def_z)) * 6.0, 74.0, 94.0)
                if sup_best is None or conf > sup_best["confidence"]:
                    sup_best = _make_detection(
                        "POSITIONAL_GRID_SUPERIORITY", "macro_systems",
                        max(float(frames[0]["sec"]), t_s - 1.0), t_s, t_s, conf,
                        [_player_ref(p) for p in att_z[:4]],
                        {"superiority_type": "NUMERICAL", "attackers_in_zone": len(att_z), "defenders_in_zone": len(def_z)},
                        {"primitive": "hatched_zone", "coords_m": [[bxy[0], bxy[1]]], "label": f"NUMERICAL {len(att_z)}v{len(def_z)}", "color": "#10B981"},
                        sub_tag="NUMERICAL",
                    )
            else:
                # Check Qualitative 1v1 isolation in final third
                for a in atts:
                    if float(a["x_m"]) >= 68.0:
                        d_dists = sorted(_dist((float(a["x_m"]), float(a["y_m"])), (float(d["x_m"]), float(d["y_m"]))) for d in defs)
                        if len(d_dists) >= 2 and d_dists[0] <= 5.5 and d_dists[1] >= 11.0:
                            conf = 78.0
                            if sup_best is None or conf > sup_best["confidence"]:
                                sup_best = _make_detection(
                                    "POSITIONAL_GRID_SUPERIORITY", "macro_systems",
                                    max(float(frames[0]["sec"]), t_s - 1.0), t_s, t_s, conf,
                                    [_player_ref(a)],
                                    {"superiority_type": "QUALITATIVE_1V1", "nearest_def_m": round(d_dists[0], 2), "cover_def_m": round(d_dists[1], 2)},
                                    {"primitive": "spotlight_ring", "coords_m": [[a["x_m"], a["y_m"]]], "label": "QUALITATIVE 1V1", "color": "#38BDF8"},
                                    sub_tag="QUALITATIVE",
                                )

    if len(box_hits) >= 2:
        best = box_hits[len(box_hits) // 2]
        out.append(_make_detection(
            "INVERTED_FB_BOX_MID", "macro_systems",
            box_hits[0][0], box_hits[-1][0], best[0],
            _clamp(72.0 + min(18.0, len(box_hits) * 3.0), 72.0, 92.0),
            [_player_ref(p) for p in best[2]],
            {"box_area_m2": round(best[1], 1), "frames_held": len(box_hits)},
            {"primitive": "pressing_cage", "coords_m": [[p["x_m"], p["y_m"]] for p in best[2]], "label": "BOX MIDFIELD", "color": "#A855F7"},
        ))
    if sup_best is not None:
        out.append(sup_best)

    # 28: TIKI_TAKA_PROBE (>= 3 consecutive short quick attack passes, median <= 15m)
    att_passes = [p for p in passes if p["is_attack_pass"]]
    streak: List[Dict[str, Any]] = []
    best_streak: List[Dict[str, Any]] = []
    for ev in att_passes:
        if ev["dist_m"] <= 16.0 and (not streak or (ev["t_start_s"] - streak[-1]["t_end_s"]) <= 2.8):
            streak.append(ev)
        else:
            if len(streak) > len(best_streak):
                best_streak = list(streak)
            streak = [ev] if ev["dist_m"] <= 16.0 else []
    if len(streak) > len(best_streak):
        best_streak = list(streak)

    if len(best_streak) >= 3:
        med_d = float(np.median([e["dist_m"] for e in best_streak]))
        out.append(_make_detection(
            "TIKI_TAKA_PROBE", "macro_systems",
            best_streak[0]["t_start_s"], best_streak[-1]["t_end_s"], best_streak[-1]["t_start_s"],
            _clamp(74.0 + len(best_streak) * 4.5, 74.0, 95.0),
            [_player_ref(e["passer"]) for e in best_streak[:4]],
            {"short_passes_count": len(best_streak), "median_pass_m": round(med_d, 2)},
            {"primitive": "pass_vector", "coords_m": [[e["passer"]["x_m"], e["passer"]["y_m"]] for e in best_streak] + [[best_streak[-1]["receiver"]["x_m"], best_streak[-1]["receiver"]["y_m"]]], "label": f"SHORT-PASS PROBE ({len(best_streak)}x)", "color": "#22D3EE"},
        ))

    return out


def _classify_game_state(
    minute: int,
    att_goals: int,
    def_goals: int,
) -> str:
    """Universal, zero-hardcoding match game-state classifier."""
    late = minute >= 75
    second_half = minute >= 46
    if att_goals == def_goals:
        if late:
            return "tied_late_2h"
        return "tied_2h" if second_half else "tied_1h"
    if att_goals < def_goals:
        return "attack_trailing_late" if late else "attack_trailing"
    return "attack_protecting_lead_late" if late else "attack_protecting_lead"


def _compute_rest_defense_ratio(
    frames: Sequence[Dict[str, Any]],
    attack_team: str,
    defend_team: str,
) -> Dict[str, Any]:
    """
    Universal rest-defense analyzer over 105m x 68m projected frames (attack toward `+X`):
      - ONLY flags `REST_DEFENSE` when the attacking team is genuinely in an attacking phase:
        `x_ball > 55m` OR attacking defensive line `x_def_line > 42m`.
      - Counts ONLY rest defenders strictly behind `x_ball - 5m` (`x_m < x_ball - 5.0`)
        vs. opponent counter-attacking outlets behind `x_ball` (`x_m < x_ball`).
      - NEVER reports a crowded/balanced midfield buildup (e.g., `7v7` or `>= 5` defenders
        behind the ball, or `x_ball <= 55m` & `x_def_line <= 42m`) as `"is_exposed": True`.
    """
    att_phase_samples: List[Tuple[float, int, int, float, float]] = []
    midfield_samples: List[Tuple[float, int, int, float, float]] = []
    for fr in frames:
        ball = fr.get("ball")
        ps = fr.get("players") or []
        atts = [p for p in ps if p.get("team") == attack_team and not p.get("is_gk")]
        defs = [p for p in ps if p.get("team") == defend_team and not p.get("is_gk")]
        if not atts or not defs:
            continue
        bx = float(ball["x_m"]) if isinstance(ball, dict) and ball.get("x_m") is not None else float(np.median([float(a["x_m"]) for a in atts]))
        att_xs_sorted = sorted(float(a["x_m"]) for a in atts)
        # 2nd-deepest attacking outfielder represents the attacking team's rest-defense line
        x_def_line = att_xs_sorted[min(1, len(att_xs_sorted) - 1)]
        rest_defs = sum(1 for a in atts if float(a["x_m"]) < bx - 5.0)
        opp_outlets = sum(1 for d in defs if float(d["x_m"]) < bx)
        t_s = float(fr.get("sec", 0.0))

        in_attacking_phase = (bx > 55.0) or (x_def_line > 42.0)
        if in_attacking_phase and rest_defs >= 1:
            att_phase_samples.append((t_s, rest_defs, opp_outlets, bx, x_def_line))
        else:
            midfield_samples.append((t_s, max(rest_defs, len(atts)), max(opp_outlets, len(defs)), bx, x_def_line))

    if not att_phase_samples:
        if midfield_samples:
            m = midfield_samples[len(midfield_samples) // 2]
            return {
                "defenders_behind_ball": int(m[1]),
                "opponent_outlets_behind_ball": int(m[2]),
                "attacking_outlets_high": int(m[2]),
                "ratio_str": f"{int(m[1])}v{int(m[2])}",
                "numeric_ratio": round(m[1] / max(1.0, float(m[2])), 2),
                "in_attacking_phase": False,
                "is_exposed": False,
                "status": "MIDFIELD_BUILDUP",
                "x_ball_m": round(float(m[3]), 1),
                "x_def_line_m": round(float(m[4]), 1),
                "sample_t_s": round(float(m[0]), 2),
            }
        return {
            "defenders_behind_ball": 0,
            "opponent_outlets_behind_ball": 0,
            "attacking_outlets_high": 0,
            "ratio_str": "0v0",
            "numeric_ratio": 1.0,
            "in_attacking_phase": False,
            "is_exposed": False,
            "status": "MIDFIELD_BUILDUP",
            "x_ball_m": None,
            "x_def_line_m": None,
            "sample_t_s": None,
        }

    # Prefer genuine settled attacking-phase samples (<= 4 rest defenders AND <= 4 opponent outlets).
    # If >= 5 opponents are behind x_ball (e.g. 4v9), the opponent was just caught high in transition — NOT exposed rest defense!
    true_rest = [s for s in att_phase_samples if s[1] <= 4 and s[2] <= 4]
    pool = true_rest or att_phase_samples
    worst = min(pool, key=lambda s: (s[1] - s[2], s[1] / max(1.0, float(s[2])), -s[2]))
    def_n = int(worst[1])
    out_n = int(worst[2])
    ratio_val = round(def_n / max(1.0, float(out_n)), 2) if out_n > 0 else float(def_n)
    # Never report crowded >= 5 defender buildup (e.g., 7v7) or >= 5 opponent transition (4v9) as exposed rest defense!
    is_transition_caught_high = out_n >= 5
    is_exposed = bool((not is_transition_caught_high) and def_n <= 4 and out_n >= 1 and def_n <= out_n)
    status = "TRANSITION_PHASE" if is_transition_caught_high else ("EXPOSED" if is_exposed else "SECURE")
    return {
        "defenders_behind_ball": def_n,
        "opponent_outlets_behind_ball": out_n,
        "attacking_outlets_high": out_n,
        "ratio_str": f"{def_n}v{out_n}",
        "numeric_ratio": ratio_val,
        "in_attacking_phase": True,
        "is_exposed": is_exposed,
        "status": status,
        "x_ball_m": round(float(worst[3]), 1),
        "x_def_line_m": round(float(worst[4]), 1),
        "sample_t_s": round(float(worst[0]), 2),
    }


def _extract_turnover_cause(
    events: Sequence[Dict[str, Any]],
    passes: Sequence[Dict[str, Any]],
    attack_team: str,
    defend_team: str,
    clip_start_sec: Optional[float],
    clip_end_sec: Optional[float],
    pmap: Dict[int, str],
    tmap: Dict[int, str],
) -> Dict[str, Any]:
    """Derives objective `turnover_cause` from match events or tracked pass transitions."""
    if events and clip_start_sec is not None and clip_end_sec is not None:
        win_evs: List[Dict[str, Any]] = []
        for ev in events:
            t_ev = float(int(ev.get("minute") or 0) * 60 + int(ev.get("second") or 0))
            if (clip_start_sec - 2.0) <= t_ev <= (clip_end_sec + 1.0):
                ev_type = str((ev.get("type") or {}).get("displayName") or "")
                t_short = tmap.get(int(ev["teamId"]), "?") if ev.get("teamId") is not None else "?"
                pname = pmap.get(int(ev["playerId"])) if ev.get("playerId") is not None else None
                out_type = str((ev.get("outcomeType") or {}).get("displayName") or "")
                win_evs.append({
                    "t_s": t_ev,
                    "clock": f"{int(ev.get('minute') or 0):02d}:{int(ev.get('second') or 0):02d}",
                    "team": t_short,
                    "player": pname,
                    "type": ev_type,
                    "outcome": out_type,
                    "x": ev.get("x"),
                    "y": ev.get("y"),
                    "endX": ev.get("endX"),
                    "endY": ev.get("endY"),
                })

        # Look for defending team losing possession to attacking team
        for idx in range(len(win_evs)):
            ev = win_evs[idx]
            prev = win_evs[idx - 1] if idx > 0 else None
            if ev["team"] == attack_team and ev["type"] in ("Interception", "BallRecovery", "Tackle", "Dispossessed"):
                x_pos = float(ev["x"] or 50.0)
                high_zone = x_pos >= 60.0
                if ev["type"] == "Interception":
                    prev_dx = (
                        (float(prev["endX"]) - float(prev["x"]))
                        if (prev and prev.get("endX") is not None and prev.get("x") is not None)
                        else 0.0
                    )
                    prev_dy = (
                        abs(float(prev["endY"]) - float(prev["y"]))
                        if (prev and prev.get("endY") is not None and prev.get("y") is not None)
                        else 0.0
                    )
                    if prev and prev["team"] == defend_team and prev["type"] == "Pass":
                        if abs(prev_dx) < 8.0 and prev_dy >= 12.0:
                            cause = "unforced_sideways_pass"
                        else:
                            cause = "intercepted_vertical_ball"
                    else:
                        cause = "high_press_win" if high_zone else "intercepted_vertical_ball"
                elif ev["type"] == "Tackle":
                    cause = "high_press_win" if high_zone else "tackled_in_buildup"
                else:
                    cause = "high_press_win" if high_zone else "loose_ball_recovery"
                loser_nm = prev["player"] if (prev and prev["team"] == defend_team) else None
                return {
                    "cause_type": cause,
                    "winner": ev["player"],
                    "winner_team": ev["team"],
                    "loser": loser_nm,
                    "loser_team": defend_team if loser_nm else None,
                    "clock": ev["clock"],
                    "zone_x": round(x_pos, 1),
                    "summary": f"{ev['player'] or attack_team} won possession via {cause.replace('_', ' ')}"
                    + (f" off {loser_nm}" if loser_nm else ""),
                }
            # Also catch an Unsuccessful Pass by defending team followed by an attacking team touch/takeon/pass
            if (
                prev is not None
                and prev["team"] == defend_team
                and prev["type"] == "Pass"
                and prev["outcome"] == "Unsuccessful"
                and ev["team"] == attack_team
            ):
                dx = (float(prev["endX"]) - float(prev["x"])) if (prev.get("endX") is not None and prev.get("x") is not None) else 0.0
                dy = abs(float(prev["endY"]) - float(prev["y"])) if (prev.get("endY") is not None and prev.get("y") is not None) else 0.0
                cause = "unforced_sideways_pass" if (abs(dx) < 10.0 and dy >= 10.0) else "intercepted_vertical_ball"
                return {
                    "cause_type": cause,
                    "winner": ev["player"],
                    "winner_team": ev["team"],
                    "loser": prev["player"],
                    "loser_team": defend_team,
                    "clock": prev["clock"],
                    "zone_x": round(float(prev["x"] or 50.0), 1),
                    "summary": f"{prev['player'] or defend_team} gave away a {cause.replace('_', ' ')} won by {ev['player'] or attack_team}",
                }

    # Fallback from tracked pass transitions when no event JSON is available
    for i in range(1, len(passes)):
        if (not passes[i - 1]["is_attack_pass"]) and passes[i]["is_attack_pass"]:
            return {
                "cause_type": "midfield_turnover",
                "winner": (passes[i].get("passer") or {}).get("name"),
                "winner_team": attack_team,
                "loser": (passes[i - 1].get("passer") or {}).get("name"),
                "loser_team": defend_team,
                "clock": None,
                "zone_x": round(float((passes[i].get("passer") or {}).get("x_m", 50.0)), 1),
                "summary": f"{attack_team} turned possession over in transition",
            }
    return {
        "cause_type": "open_play_progression",
        "winner": None,
        "winner_team": attack_team,
        "loser": None,
        "loser_team": None,
        "clock": None,
        "zone_x": None,
        "summary": f"{attack_team} progressed in open play",
    }


def extract_match_context(
    frames: Sequence[Dict[str, Any]],
    passes: Sequence[Dict[str, Any]],
    attack_team: str,
    defend_team: str,
    events_json_path: Optional[Path | str] = None,
    clip_clock_range: Optional[Dict[str, Any]] = None,
    involved_player_names: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Universal, zero-hardcoding objective match context extractor for `golden_plate.json`.
    Pulls `minute`, pre-climax `scoreline`, `game_state`, per-player `minutes_played` &
    `is_fresh_sub` (subbed in within last 20 mins), `fresh_sub_matchups`,
    `rest_defense_ratio`, and `turnover_cause` from `whoscored_raw` / `match_events.json`
    + 105m x 68m projected tracking frames.
    """
    rest_def = _compute_rest_defense_ratio(frames, attack_team=attack_team, defend_team=defend_team)

    clip_start_s: Optional[float] = None
    clip_end_s: Optional[float] = None
    if isinstance(clip_clock_range, dict):
        if clip_clock_range.get("start_sec") is not None:
            clip_start_s = float(clip_clock_range["start_sec"])
        if clip_clock_range.get("end_sec") is not None:
            clip_end_s = float(clip_clock_range["end_sec"])
    minute = int(round((clip_end_s if clip_end_s is not None else (clip_start_s or 0.0)) / 60.0)) if (clip_start_s is not None or clip_end_s is not None) else 0
    period = "2H" if minute >= 46 else "1H"

    home_name = defend_team
    away_name = attack_team
    home_short = defend_team
    away_short = attack_team
    home_goals = 0
    away_goals = 0
    player_fatigue: Dict[str, Dict[str, Any]] = {}
    pmap: Dict[int, str] = {}
    tmap: Dict[int, str] = {}
    raw_events: List[Dict[str, Any]] = []

    if events_json_path and Path(events_json_path).is_file():
        try:
            raw = json.loads(Path(events_json_path).read_text(encoding="utf-8"))
            pmap = {int(k): str(v) for k, v in (raw.get("playerIdNameDictionary") or {}).items()}
            home_obj = raw.get("home") or {}
            away_obj = raw.get("away") or {}
            home_name = str(home_obj.get("name") or defend_team)
            away_name = str(away_obj.get("name") or attack_team)
            home_tid = home_obj.get("teamId")
            away_tid = away_obj.get("teamId")
            home_short = home_name[:3].upper()
            away_short = away_name[:3].upper()
            if home_tid is not None:
                tmap[int(home_tid)] = home_short
            if away_tid is not None:
                tmap[int(away_tid)] = away_short

            raw_events = list(raw.get("events") or [])
            # Compute exact pre-climax scoreline strictly BEFORE the end of this clip (excluding a goal at clip_end_s!)
            cutoff_s = (clip_end_s - 4.0) if clip_end_s is not None else (minute * 60.0 - 4.0)
            goals_list = raw.get("goals")
            if isinstance(goals_list, list) and goals_list:
                for g in goals_list:
                    gt = float(g.get("t_sec") if g.get("t_sec") is not None else int(g.get("minute") or 0) * 60.0)
                    if gt < cutoff_s:
                        if str(g.get("team_side") or "") == "home":
                            home_goals += 1
                        elif str(g.get("team_side") or "") == "away":
                            away_goals += 1
            else:
                for ev in raw_events:
                    ev_type = str((ev.get("type") or {}).get("displayName") or "")
                    if not (ev.get("isGoal") or ev_type == "Goal"):
                        continue
                    t_ev = float(int(ev.get("minute") or 0) * 60 + int(ev.get("second") or 0))
                    if t_ev >= cutoff_s:
                        continue
                    quals = {str((q.get("type") or {}).get("displayName") or "") for q in (ev.get("qualifiers") or []) if isinstance(q, dict)}
                    is_og = "OwnGoal" in quals
                    ev_tid = ev.get("teamId")
                    if home_tid is not None and ev_tid == home_tid:
                        if is_og:
                            away_goals += 1
                        else:
                            home_goals += 1
                    elif away_tid is not None and ev_tid == away_tid:
                        if is_og:
                            home_goals += 1
                        else:
                            away_goals += 1

            # Extract substitution minutes from SubstitutionOn events too (for 1.0_match_events or FotMob)
            sub_in_by_name: Dict[str, int] = {}
            for s_ev in (raw.get("substitutions") or []):
                nm_s = str(s_ev.get("player_on_name") or "").strip()
                if nm_s and s_ev.get("minute") is not None:
                    sub_in_by_name[nm_s.lower()] = int(s_ev["minute"])

            # Populate minutes_played & is_fresh_sub for all active players on the pitch at `minute`
            eff_min = max(1, minute)
            for side, t_obj, t_short in (("home", home_obj, home_short), ("away", away_obj, away_short)):
                for p in (t_obj.get("players") or []):
                    nm = str(p.get("name") or "").strip()
                    if not nm:
                        continue
                    is_starter = bool(p.get("isFirstEleven"))
                    sub_in = p.get("subbedInExpandedMinute")
                    if sub_in is None and (not is_starter):
                        sub_in = sub_in_by_name.get(nm.lower())
                    sub_out = p.get("subbedOutExpandedMinute")

                    if is_starter:
                        on_pitch = (sub_out is None) or (float(sub_out) >= eff_min - 1.0)
                        mins_played = eff_min
                        fresh = False
                    elif sub_in is not None:
                        in_m = int(round(float(sub_in)))
                        on_pitch = (in_m <= eff_min + 1) and ((sub_out is None) or (float(sub_out) >= eff_min - 1.0))
                        mins_played = max(0, eff_min - in_m)
                        fresh = (0 <= mins_played <= 20)
                    else:
                        on_pitch = False
                        mins_played = 0
                        fresh = False

                    if on_pitch:
                        player_fatigue[nm] = {
                            "name": nm,
                            "team": t_short,
                            "shirt_no": p.get("shirtNo"),
                            "position": str(p.get("position") or ""),
                            "is_starter": is_starter,
                            "subbed_in_minute": int(round(float(sub_in))) if sub_in is not None else None,
                            "minutes_played": int(mins_played),
                            "is_fresh_sub": bool(fresh),
                        }
        except Exception as exc:
            logger.warning("[MatchContext] Could not parse events JSON %s: %s", events_json_path, exc)

    # Identify attacking vs defending scoreline for universal game_state
    att_is_away = (attack_team.upper() == away_short.upper())
    att_goals = away_goals if att_is_away else home_goals
    def_goals = home_goals if att_is_away else away_goals
    game_state = _classify_game_state(minute=minute, att_goals=att_goals, def_goals=def_goals)

    # Highlight objective fresh-sub vs high-minute opponent fatigue asymmetries
    fresh_attackers = [
        pf for pf in player_fatigue.values()
        if pf["team"].upper() == attack_team.upper() and pf["is_fresh_sub"]
    ]
    tired_defenders = [
        pf for pf in player_fatigue.values()
        if pf["team"].upper() == defend_team.upper() and (not pf["is_fresh_sub"]) and pf["minutes_played"] >= 65
    ]
    fresh_sub_matchups: List[Dict[str, Any]] = []
    for fa in fresh_attackers:
        for td in tired_defenders:
            if td["position"].upper() in ("DC", "DR", "DL", "DMC", "MC", "DEF", "D", ""):
                fresh_sub_matchups.append({
                    "fresh_attacker": fa["name"],
                    "fresh_attacker_minutes": fa["minutes_played"],
                    "subbed_in_minute": fa["subbed_in_minute"],
                    "fatigued_defender": td["name"],
                    "fatigued_defender_minutes": td["minutes_played"],
                    "minutes_delta": int(td["minutes_played"] - fa["minutes_played"]),
                })
    # Prioritize matchups involving players explicitly named in the clip/archetypes
    inv_set = {str(n).strip().lower() for n in (involved_player_names or []) if n}
    fresh_sub_matchups.sort(
        key=lambda m: (
            0 if (m["fresh_attacker"].lower() in inv_set or m["fatigued_defender"].lower() in inv_set) else 1,
            -m["minutes_delta"],
        )
    )

    turnover_cause = _extract_turnover_cause(
        events=raw_events,
        passes=passes,
        attack_team=attack_team,
        defend_team=defend_team,
        clip_start_sec=clip_start_s,
        clip_end_sec=clip_end_s,
        pmap=pmap,
        tmap=tmap,
    )

    return {
        "minute": int(minute),
        "period": period,
        "home_team": home_name,
        "away_team": away_name,
        "home_short": home_short,
        "away_short": away_short,
        "scoreline": f"{home_goals}-{away_goals}",
        "home_goals": int(home_goals),
        "away_goals": int(away_goals),
        "game_state": game_state,
        "rest_defense_ratio": rest_def,
        "turnover_cause": turnover_cause,
        "player_fatigue": player_fatigue,
        "fresh_sub_matchups": fresh_sub_matchups[:6],
    }


def detect_all_tactical_archetypes(
    pitch_data: Dict[str, Any],
    video_path: Optional[Path | str] = None,
    out_path: Optional[Path | str] = None,
    anchor_meta: Optional[Dict[str, Any]] = None,
    events_json_path: Optional[Path | str] = None,
    clip_clock_range: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Runs all 28 computable football tactical archetypes over 105m x 68m smoothed tracks
    with strict HSV kit-outlier referee exclusion, plus universal objective `match_context`,
    returning ranked `golden_plate.json`.
    """
    frames, attack_team, defend_team, ref_excluded = _sanitize_frames_and_filter_referees(
        pitch_data, video_path=video_path
    )
    passes = _extract_pass_events_from_frames(frames, attack_team=attack_team)

    detections: List[Dict[str, Any]] = []
    detections.extend(_detect_defensive_blocks_and_pressing(frames, passes, attack_team, defend_team))
    detections.extend(_detect_attacking_runs_and_movement(frames, passes, attack_team, defend_team))
    detections.extend(_detect_space_passing_and_transitions(frames, passes, attack_team, defend_team))
    detections.extend(_detect_macro_systems(frames, passes, attack_team, defend_team))

    # Deduplicate by archetype_id keeping highest confidence, then rank descending
    best_by_id: Dict[str, Dict[str, Any]] = {}
    for det in detections:
        aid = det["archetype_id"]
        if aid not in best_by_id or det["confidence"] > best_by_id[aid]["confidence"]:
            best_by_id[aid] = det
    ranked = sorted(best_by_id.values(), key=lambda d: (-int(d["confidence"]), float(d["peak_t_s"])))

    inv_names = [
        str(ip.get("name"))
        for d in ranked
        for ip in (d.get("involved_players") or [])
        if ip.get("name")
    ]
    match_context = extract_match_context(
        frames=frames,
        passes=passes,
        attack_team=attack_team,
        defend_team=defend_team,
        events_json_path=events_json_path,
        clip_clock_range=clip_clock_range,
        involved_player_names=inv_names,
    )

    plate = {
        "schema_version": "1.1_golden_plate",
        "pitch_model": "105m_x_68m_attack_plus_x",
        "supported_archetypes_count": len(ALL_ARCHETYPE_IDS),
        "supported_archetypes": list(ALL_ARCHETYPE_IDS),
        "attack_team": attack_team,
        "defend_team": defend_team,
        "frames_analyzed": len(frames),
        "passes_detected": len(passes),
        "referees_excluded_count": int(ref_excluded),
        "climax_anchor": anchor_meta,
        "match_context": match_context,
        "archetypes_detected_count": len(ranked),
        "high_confidence_count": sum(1 for d in ranked if int(d["confidence"]) >= 75),
        "archetypes": ranked,
    }
    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(plate, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info(
            "[Golden Plate] Saved %s | detected=%d (high_conf=%d) | refs_excluded=%d | state=%s (%s @ %d') | rest_def=%s",
            out_p,
            len(ranked),
            plate["high_confidence_count"],
            ref_excluded,
            match_context["game_state"],
            match_context["scoreline"],
            match_context["minute"],
            match_context["rest_defense_ratio"]["ratio_str"],
        )
    return plate


def build_golden_plate_from_timeline(
    timeline_path: Path | str,
    out_path: Path | str,
    video_path: Optional[Path | str] = None,
    attack_team: Optional[str] = None,
    anchor_meta: Optional[Dict[str, Any]] = None,
    events_json_path: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Convenience end-to-end wrapper: `tactical_timeline.json` -> `pitch_homography` -> `golden_plate.json`."""
    tl = json.loads(Path(timeline_path).read_text(encoding="utf-8"))
    pitch_data = project_timeline_to_pitch_meters(tl, video_path=video_path, attack_team=attack_team)
    clk_range = (tl.get("metadata") or {}).get("match_clock_range")
    return detect_all_tactical_archetypes(
        pitch_data=pitch_data,
        video_path=video_path,
        out_path=out_path,
        anchor_meta=anchor_meta,
        events_json_path=events_json_path,
        clip_clock_range=clk_range,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Golden Plate 28-Archetype Deterministic Tactical Engine")
    ap.add_argument("--timeline", required=True, help="Path to tactical_timeline.json")
    ap.add_argument("--video", default=None, help="Optional clean slice .mp4 for homography & HSV ref filtering")
    ap.add_argument("--anchor-json", default=None, help="Optional action_anchor.json metadata to embed")
    ap.add_argument("--events-json", "--whoscored", dest="events_json", default=None, help="Optional whoscored_raw / match_events.json for objective match_context")
    ap.add_argument("--attack-team", default=None, help="Optional attacking team short code")
    ap.add_argument("--out", required=True, help="Output golden_plate.json path")
    args = ap.parse_args()

    anchor_meta = None
    if args.anchor_json and Path(args.anchor_json).is_file():
        anchor_meta = json.loads(Path(args.anchor_json).read_text(encoding="utf-8"))
    plate = build_golden_plate_from_timeline(
        timeline_path=Path(args.timeline),
        out_path=Path(args.out),
        video_path=Path(args.video) if args.video else None,
        attack_team=args.attack_team,
        anchor_meta=anchor_meta,
        events_json_path=Path(args.events_json) if args.events_json else None,
    )
    print(json.dumps({
        "archetypes_detected_count": plate["archetypes_detected_count"],
        "high_confidence_count": plate["high_confidence_count"],
        "match_context": {
            k: v for k, v in (plate.get("match_context") or {}).items() if k != "player_fatigue"
        },
        "top_archetypes": [
            {"id": d["archetype_id"], "sub_tag": d["sub_tag"], "conf": d["confidence"], "peak_t_s": d["peak_t_s"], "metrics": d["metrics"]}
            for d in plate["archetypes"][:10]
        ],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
