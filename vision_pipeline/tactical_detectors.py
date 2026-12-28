"""
Milestone U1: Universal 5-Detector Mathematical Tactical Engine + Strict HSV Referee Exclusion
(`vision_pipeline/tactical_detectors.py`).

Pure NumPy geometric engine (`0` API tokens, `< 0.5s` CPU, ZERO hardcoded club names,
player names, or match IDs) operating on 2D tracking `(x_m, y_m)`, velocity vectors
`(vx, vy)`, and WhoScored events for ANY football match.

Modules:
  0. Strict Referee Exclusion (`filter_referees_strict`, `circular_hue_distance_deg`):
     Excludes explicit `REF`/`REFEREE`/`OFFICIAL` tracks AND any track whose median jersey
     HSV color is an outlier (`> 25 deg` circular hue distance from both teams' median kit
     clusters, or sky-blue/cyan/neon referee outlier).
  1. Detector 1 — Man-Marking vs. Zonal Block & Compactness (`detect_marking_and_compactness`).
  2. Detector 2 — Positional Rotations, Drops & Pinning (`detect_rotations_drops_and_pinning`).
  3. Detector 3 — 5 Vertical Lanes, Superiorities & Line-Breaking (`detect_lanes_superiorities_and_line_breaks`).
  4. Detector 4 — Pressing Triggers, Cover Shadows & Third-Man Runs (`detect_pressing_triggers_shadows_and_third_man`).
  5. Detector 5 — Transitions, Rest Defense, High Line & Second Balls (`detect_transitions_rest_defense_and_box_actions`).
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
    _point_to_segment_projection,
    infer_attacking_directions,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("vision_pipeline.tactical_detectors")

FULL_PITCH_LENGTH_M = 105.0
FULL_PITCH_WIDTH_M = 68.0
EXPLICIT_REF_TAGS = {"REF", "REFEREE", "OFFICIAL", ""}
VERTICAL_LANES = (
    "wide_left",
    "left_half_space",
    "center_zone14",
    "right_half_space",
    "wide_right",
)


# ---------------------------------------------------------------------------
# 0. Strict Referee Exclusion (Explicit Roles + > 25° HSV Kit-Cluster Outlier)
# ---------------------------------------------------------------------------

def circular_hue_distance_deg(h1_deg: float, h2_deg: float) -> float:
    """Shortest angular distance in degrees `[0, 180]` on the 360-degree hue circle."""
    diff = abs((float(h1_deg) % 360.0) - (float(h2_deg) % 360.0))
    return min(diff, 360.0 - diff)


def sample_torso_hsv_profile(
    frame_bgr: Optional[np.ndarray],
    bbox: Any,
) -> Optional[Dict[str, Any]]:
    """
    Samples turf-masked torso HSV statistics from raw BGR pixels (`x: 20%..80%, y: 15%..60%`).
    Returns OpenCV HSV median `[H_cv, S, V]`, `hue_deg` (`0..360`), `cyan_frac`, and `neon_frac`.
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
    tx1 = max(0, x1 + int(0.20 * bw))
    tx2 = min(w_img, x1 + int(0.80 * bw))
    ty1 = max(0, y1 + int(0.15 * bh))
    ty2 = min(h_img, y1 + int(0.60 * bh))
    crop = frame_bgr[ty1:ty2, tx1:tx2]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    non_turf = ~((hsv[:, :, 0] >= 32) & (hsv[:, :, 0] <= 86) & (hsv[:, :, 1] >= 45))
    px = hsv[non_turf] if np.any(non_turf) else hsv.reshape(-1, 3)
    bgr_px = crop[non_turf] if np.any(non_turf) else crop.reshape(-1, 3)
    med = np.median(px, axis=0)
    bgr_med = np.median(bgr_px, axis=0)
    cyan_frac = float(np.mean((px[:, 0] >= 82) & (px[:, 0] <= 112) & (px[:, 1] >= 60) & (px[:, 2] >= 75)))
    neon_frac = float(np.mean((px[:, 0] >= 24) & (px[:, 0] <= 52) & (px[:, 1] >= 110) & (px[:, 2] >= 150)))
    return {
        "torso_hsv": [round(float(med[0]), 1), round(float(med[1]), 1), round(float(med[2]), 1)],
        "hue_deg": round(float(med[0]) * 2.0, 1),
        "torso_rgb": [round(float(bgr_med[2]), 1), round(float(bgr_med[1]), 1), round(float(bgr_med[0]), 1)],
        "cyan_frac": round(cyan_frac, 3),
        "neon_frac": round(neon_frac, 3),
    }


def _extract_hsv_deg_sv(player: Dict[str, Any]) -> Optional[Tuple[float, float, float]]:
    """Extracts `(hue_deg [0..360), S [0..255], V [0..255])` from player dict."""
    if player.get("torso_hsv_deg") is not None:
        arr = player["torso_hsv_deg"]
        return float(arr[0]) % 360.0, float(arr[1]), float(arr[2])
    if player.get("torso_hsv") is not None:
        arr = player["torso_hsv"]
        h_val = float(arr[0])
        h_deg = float(player["hue_deg"]) if player.get("hue_deg") is not None else (h_val * 2.0 if h_val <= 180.0 else h_val % 360.0)
        return h_deg % 360.0, float(arr[1]), float(arr[2])
    return None


def _circular_median_hue_deg(hues_deg: Sequence[float]) -> float:
    """Robust circular medoid-anchored mean on `[0, 360)` immune to single-outlier refs."""
    if not hues_deg:
        return 0.0
    vals = [float(h) % 360.0 for h in hues_deg]
    if len(vals) <= 2:
        rads = np.deg2rad(np.asarray(vals, dtype=np.float64))
        ang = math.atan2(float(np.mean(np.sin(rads))), float(np.mean(np.cos(rads))))
        return float(math.degrees(ang) % 360.0)
    # Pick the circular medoid (minimizing sum of circular angular distances), then average inliers <= 30°
    medoid = min(vals, key=lambda h: sum(circular_hue_distance_deg(h, o) for o in vals))
    inliers = [h for h in vals if circular_hue_distance_deg(h, medoid) <= 30.0] or [medoid]
    rads = np.deg2rad(np.asarray(inliers, dtype=np.float64))
    ang = math.atan2(float(np.mean(np.sin(rads))), float(np.mean(np.cos(rads))))
    return float(math.degrees(ang) % 360.0)


def filter_referees_strict(
    players: Sequence[Dict[str, Any]],
    frame_bgr: Optional[np.ndarray] = None,
    hue_outlier_deg: float = 25.0,
    cyan_frac_thresh: float = 0.25,
    neon_frac_thresh: float = 0.30,
    ref_positions_px: Optional[Sequence[Tuple[float, float]]] = None,
    min_ref_proximity_px: float = 0.0,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Strict Referee Exclusion Gate:
      1. Excludes explicit `team`/`role` in `("REF", "REFEREE", "OFFICIAL", "")` or `is_ref=True`.
      2. Computes each active outfield team's median HSV kit cluster (`hue_deg`, `S`, `V`).
      3. Excludes any non-GK player whose torso jersey HSV is an outlier `> hue_outlier_deg`
         (default `25°`) from BOTH teams' median kit clusters, OR shows sky-blue/cyan
         (`cyan_frac >= 0.25`) or neon (`neon_frac >= 0.30`) referee colors when neither
         team wears that kit.
      4. Optionally excludes tracks whose foot pixel sits within `min_ref_proximity_px`
         of a known referee coordinate (preventing visually occluded connector rings).
    Returns `(clean_players, excluded_referees)`.
    """
    enriched: List[Dict[str, Any]] = []
    team_hsv_samples: Dict[str, List[Tuple[float, float, float]]] = defaultdict(list)

    for p in players:
        cp = dict(p)
        if frame_bgr is not None and cp.get("torso_hsv") is None and cp.get("torso_hsv_deg") is None and cp.get("bbox") is not None:
            prof = sample_torso_hsv_profile(frame_bgr, cp["bbox"])
            if prof:
                cp.update(prof)
        tm = str(cp.get("team", "")).strip().upper()
        rl = str(cp.get("role", "")).strip().upper()
        is_explicit_ref = bool(cp.get("is_ref")) or (tm in EXPLICIT_REF_TAGS) or (rl in EXPLICIT_REF_TAGS - {""})
        cp["_explicit_ref"] = is_explicit_ref
        if not is_explicit_ref and not cp.get("is_gk"):
            hsv_t = _extract_hsv_deg_sv(cp)
            if hsv_t is not None:
                team_hsv_samples[tm].append(hsv_t)
        enriched.append(cp)

    # Build per-team median kit clusters (using robust circular hue + median S/V)
    team_clusters: Dict[str, Dict[str, Any]] = {}
    for tm, samples in team_hsv_samples.items():
        if len(samples) < 2:
            continue
        s_med = float(np.median([x[1] for x in samples]))
        v_med = float(np.median([x[2] for x in samples]))
        # Use inlier samples (within 40 of median S) to avoid a single mislabeled ref skewing the cluster
        inliers = [x for x in samples if abs(x[1] - s_med) <= 55.0] or samples
        h_med = _circular_median_hue_deg([x[0] for x in inliers])
        s_in = float(np.median([x[1] for x in inliers]))
        v_in = float(np.median([x[2] for x in inliers]))
        team_clusters[tm] = {
            "hue_deg": h_med,
            "s_med": s_in,
            "v_med": v_in,
            "is_achromatic": s_in < 42.0,
        }

    # Check if any active team itself wears sky-blue/cyan or neon kits
    any_team_cyan = any(
        (not cl["is_achromatic"]) and (164.0 <= cl["hue_deg"] <= 224.0) and cl["s_med"] >= 55.0 and cl["v_med"] >= 80.0
        for cl in team_clusters.values()
    )
    any_team_neon = any(
        (not cl["is_achromatic"]) and (48.0 <= cl["hue_deg"] <= 104.0) and cl["s_med"] >= 100.0 and cl["v_med"] >= 145.0
        for cl in team_clusters.values()
    )

    clean: List[Dict[str, Any]] = []
    excluded: List[Dict[str, Any]] = []
    ref_pts = list(ref_positions_px or [])

    for cp in enriched:
        reason: Optional[str] = None
        if cp.pop("_explicit_ref", False):
            reason = "explicit_ref_role"
        elif not cp.get("is_gk"):
            cyan_f = float(cp.get("cyan_frac", 0.0) or 0.0)
            neon_f = float(cp.get("neon_frac", 0.0) or 0.0)
            hsv_t = _extract_hsv_deg_sv(cp)

            if not any_team_cyan and cyan_f >= float(cyan_frac_thresh):
                reason = f"cyan_ref_frac={cyan_f:.2f}"
            elif not any_team_neon and neon_f >= float(neon_frac_thresh):
                reason = f"neon_ref_frac={neon_f:.2f}"
            elif hsv_t is not None:
                h_d, s_v, v_v = hsv_t
                # First check if player matches any active chromatic team cluster within hue_outlier_deg
                matches_chromatic_team = any(
                    (not cl["is_achromatic"]) and circular_hue_distance_deg(h_d, cl["hue_deg"]) <= float(hue_outlier_deg)
                    for cl in team_clusters.values()
                )
                # Direct sky-blue/cyan & neon HSV band check when neither team wears them and player isn't in a team cluster
                if (not matches_chromatic_team) and (not any_team_cyan) and (164.0 <= h_d <= 224.0) and s_v >= 60.0 and v_v >= 85.0:
                    reason = f"cyan_hsv_band(H={h_d:.0f}deg,S={s_v:.0f})"
                elif (not matches_chromatic_team) and (not any_team_neon) and (48.0 <= h_d <= 104.0) and s_v >= 110.0 and v_v >= 150.0:
                    reason = f"neon_hsv_band(H={h_d:.0f}deg,S={s_v:.0f})"
                elif len(team_clusters) >= 2 and s_v >= 45.0:
                    # Check distance against ALL active team clusters:
                    # Achromatic teams match only achromatic jerseys (S < 45 & close V);
                    # Chromatic teams match within `hue_outlier_deg` (default 25°).
                    matches_any_team = matches_chromatic_team
                    min_hue_gap = 0.0 if matches_chromatic_team else 180.0
                    if not matches_any_team:
                        for cl in team_clusters.values():
                            if cl["is_achromatic"]:
                                if s_v < 52.0 and abs(v_v - cl["v_med"]) <= 45.0:
                                    matches_any_team = True
                                    min_hue_gap = 0.0
                                    break
                            else:
                                hd = circular_hue_distance_deg(h_d, cl["hue_deg"])
                                min_hue_gap = min(min_hue_gap, hd)
                                if hd <= float(hue_outlier_deg):
                                    matches_any_team = True
                                    break
                    if not matches_any_team and min_hue_gap > float(hue_outlier_deg):
                        reason = f"hsv_hue_outlier({min_hue_gap:.1f}deg>{hue_outlier_deg:.0f}deg)"

            # Optional visual ref-occlusion proximity exclusion (for connector/barrier cleanliness)
            if reason is None and ref_pts and float(min_ref_proximity_px) > 0.0:
                foot = cp.get("foot_xy")
                if foot is None and isinstance(cp.get("bbox"), (list, tuple)) and len(cp["bbox"]) == 4:
                    bb = cp["bbox"]
                    foot = [0.5 * (float(bb[0]) + float(bb[2])), float(bb[3])]
                if foot is not None:
                    d_ref = min(math.hypot(float(foot[0]) - float(rx), float(foot[1]) - float(ry)) for rx, ry in ref_pts)
                    if d_ref < float(min_ref_proximity_px):
                        reason = f"ref_visual_occlusion({d_ref:.1f}px<{min_ref_proximity_px:.0f}px)"

        if reason is not None:
            cp["is_hsv_ref_outlier"] = True
            cp["ref_exclusion_reason"] = reason
            excluded.append(cp)
        else:
            cp["is_hsv_ref_outlier"] = False
            clean.append(cp)

    return clean, excluded


# ---------------------------------------------------------------------------
# Coordinate & Velocity Helpers
# ---------------------------------------------------------------------------

def _player_xy_m(
    player: Dict[str, Any],
    pitch_x_m: float = DEFAULT_PITCH_X_M,
    pitch_y_m: float = DEFAULT_PITCH_Y_M,
) -> Optional[np.ndarray]:
    if player.get("x_m") is not None and player.get("y_m") is not None:
        return np.array([float(player["x_m"]), float(player["y_m"])], dtype=np.float64)
    nxy = player.get("norm_xy")
    if isinstance(nxy, (list, tuple)) and len(nxy) >= 2:
        return np.array([float(nxy[0]) * float(pitch_x_m), float(nxy[1]) * float(pitch_y_m)], dtype=np.float64)
    return None


def _ball_xy_m(
    frame: Dict[str, Any],
    pitch_x_m: float = DEFAULT_PITCH_X_M,
    pitch_y_m: float = DEFAULT_PITCH_Y_M,
) -> Optional[np.ndarray]:
    if frame.get("ball_x_m") is not None and frame.get("ball_y_m") is not None:
        return np.array([float(frame["ball_x_m"]), float(frame["ball_y_m"])], dtype=np.float64)
    bxy = frame.get("ball_norm_xy")
    if isinstance(bxy, (list, tuple)) and len(bxy) >= 2:
        return np.array([float(bxy[0]) * float(pitch_x_m), float(bxy[1]) * float(pitch_y_m)], dtype=np.float64)
    return None


def _frame_time(frame: Dict[str, Any], fallback_idx: int) -> float:
    for key in ("t_sec", "abs_sec", "sec"):
        if frame.get(key) is not None:
            return float(frame[key])
    return float(fallback_idx)


def _actor_label(player: Dict[str, Any]) -> str:
    nm = str(player.get("name") or "").strip()
    if nm:
        return nm
    tl = str(player.get("tts_label") or "").strip()
    if tl:
        return tl
    return f"{str(player.get('team') or 'player').upper()} #{player.get('shirt_no') or player.get('track_id')}"


def _frame_velocities(
    frames: Sequence[Dict[str, Any]],
    pitch_x_m: float = DEFAULT_PITCH_X_M,
    pitch_y_m: float = DEFAULT_PITCH_Y_M,
) -> List[Dict[int, np.ndarray]]:
    """Computes per-frame velocity vectors `(vx, vy)` in m/s (using explicit `vx, vy` if supplied)."""
    n = len(frames)
    times = [_frame_time(f, i) for i, f in enumerate(frames)]
    pos_maps: List[Dict[int, np.ndarray]] = []
    explicit_vels: List[Dict[int, np.ndarray]] = []
    for f in frames:
        pm: Dict[int, np.ndarray] = {}
        vm: Dict[int, np.ndarray] = {}
        for p in f.get("players", []) or []:
            tid = int(p["track_id"])
            xy = _player_xy_m(p, pitch_x_m, pitch_y_m)
            if xy is not None:
                pm[tid] = xy
            if p.get("vx") is not None and p.get("vy") is not None:
                vm[tid] = np.array([float(p["vx"]), float(p["vy"])], dtype=np.float64)
        pos_maps.append(pm)
        explicit_vels.append(vm)

    out: List[Dict[int, np.ndarray]] = []
    for i in range(n):
        vmap: Dict[int, np.ndarray] = {}
        for tid, pos_c in pos_maps[i].items():
            if tid in explicit_vels[i]:
                vmap[tid] = explicit_vels[i][tid]
                continue
            has_prev = i > 0 and tid in pos_maps[i - 1] and (times[i] - times[i - 1]) > 1e-3
            has_next = (i + 1 < n) and tid in pos_maps[i + 1] and (times[i + 1] - times[i]) > 1e-3
            if has_prev and has_next:
                v = (pos_maps[i + 1][tid] - pos_maps[i - 1][tid]) / max(1e-3, times[i + 1] - times[i - 1])
            elif has_next:
                v = (pos_maps[i + 1][tid] - pos_c) / max(1e-3, times[i + 1] - times[i])
            elif has_prev:
                v = (pos_c - pos_maps[i - 1][tid]) / max(1e-3, times[i] - times[i - 1])
            else:
                v = np.zeros(2, dtype=np.float64)
            spd = float(np.linalg.norm(v))
            if spd > 11.5:
                v = v * (11.5 / spd)
            vmap[tid] = v
        out.append(vmap)
    return out


def _infer_frame_possession_team(
    frame: Dict[str, Any],
    pitch_x_m: float = DEFAULT_PITCH_X_M,
    pitch_y_m: float = DEFAULT_PITCH_Y_M,
) -> Optional[str]:
    if frame.get("possession_team"):
        return str(frame["possession_team"]).strip().upper()
    b_xy = _ball_xy_m(frame, pitch_x_m, pitch_y_m)
    players = frame.get("players", []) or []
    if b_xy is None or not players:
        return None
    best_t: Optional[str] = None
    best_d = 1e9
    for p in players:
        xy = _player_xy_m(p, pitch_x_m, pitch_y_m)
        if xy is None:
            continue
        d = float(np.linalg.norm(xy - b_xy))
        if d < best_d:
            best_d = d
            best_t = str(p.get("team", "")).strip().upper()
    return best_t if best_d <= 12.0 else None


def _detect_pitch_scale(frames: Sequence[Dict[str, Any]]) -> Tuple[float, float, bool]:
    """Returns `(pitch_x_m, pitch_y_m, is_full_pitch_coords)`."""
    for f in frames:
        for p in f.get("players", []) or []:
            if p.get("x_m") is not None and p.get("y_m") is not None:
                return FULL_PITCH_LENGTH_M, FULL_PITCH_WIDTH_M, True
    return DEFAULT_PITCH_X_M, DEFAULT_PITCH_Y_M, False


def _attacking_x_progress(x_m: float, attack_dir: int, pitch_x_m: float) -> float:
    """Distance from team's own goal along attacking axis (`0` = own goal, `pitch_x_m` = opp goal)."""
    return float(x_m) if int(attack_dir) >= 0 else float(pitch_x_m) - float(x_m)


# ---------------------------------------------------------------------------
# Detector 1 — Man-Marking vs. Zonal Block & Compactness
# ---------------------------------------------------------------------------

def detect_marking_and_compactness(
    frames: Sequence[Dict[str, Any]],
    attack_dirs: Dict[str, int],
    man_mark_dist_m: float = 4.0,
    man_mark_min_follow_pct: float = 0.50,
    min_shared_frames: int = 4,
    pitch_x_m: Optional[float] = None,
    pitch_y_m: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Detector 1:
      - Pairwise defender-attacker distances across defensive frames -> `MAN_MARKING`
        whenever a defender stays `< 4.0m` from the same attacker for `>= 50%` of defensive
        frames across zones; otherwise `ZONAL_BLOCK`.
      - Computes `line_of_engagement` (`HIGH_BLOCK`, `MID_BLOCK`, `LOW_BLOCK`) and
        vertical `compactness_m` (meters between back line and midfield line).
    """
    auto_x, auto_y, _ = _detect_pitch_scale(frames)
    px_m = float(pitch_x_m if pitch_x_m is not None else auto_x)
    py_m = float(pitch_y_m if pitch_y_m is not None else auto_y)

    teams = sorted({
        str(p.get("team", "")).strip().upper()
        for f in frames
        for p in (f.get("players") or [])
        if str(p.get("team", "")).strip().upper() not in EXPLICIT_REF_TAGS
    })

    # Track pairwise distances per defending team
    pair_dists: Dict[Tuple[str, int, int], List[float]] = defaultdict(list)
    pair_zones: Dict[Tuple[str, int, int], set] = defaultdict(set)
    labels_by_tid: Dict[int, str] = {}
    compactness_samples: Dict[str, List[float]] = defaultdict(list)
    engage_samples: Dict[str, List[float]] = defaultdict(list)

    for f in frames:
        players = [p for p in (f.get("players") or []) if not p.get("is_gk")]
        if not players:
            continue
        poss_team = _infer_frame_possession_team(f, px_m, py_m)
        by_team: Dict[str, List[Tuple[Dict[str, Any], np.ndarray]]] = defaultdict(list)
        for p in players:
            xy = _player_xy_m(p, px_m, py_m)
            if xy is None:
                continue
            tm = str(p.get("team", "")).strip().upper()
            labels_by_tid[int(p["track_id"])] = _actor_label(p)
            by_team[tm].append((p, xy))

        for def_team in teams:
            # Evaluate on frames where opponent holds possession (or all frames if possession unknown)
            if poss_team is not None and poss_team == def_team:
                continue
            def_list = by_team.get(def_team) or []
            opp_list = [item for tm_k, lst in by_team.items() if tm_k != def_team for item in lst]
            if not def_list:
                continue

            atk = int(attack_dirs.get(def_team, 1))
            # Sort defenders deepest (own goal) -> highest (opponent goal)
            progs = sorted(_attacking_x_progress(float(xy[0]), atk, px_m) for _p, xy in def_list)
            n_d = len(progs)
            if n_d >= 4:
                n_back = min(4, max(2, n_d // 3))
                n_mid = min(4, max(2, (n_d - n_back + 1) // 2))
                back_x = float(np.mean(progs[:n_back]))
                mid_x = float(np.mean(progs[n_back:n_back + n_mid])) if n_back < n_d else back_x
                compactness_samples[def_team].append(max(0.0, mid_x - back_x))
                top_k = max(1, int(math.ceil(n_d * 0.30)))
                engage_samples[def_team].append(float(np.mean(progs[-top_k:])))
            elif n_d >= 2:
                compactness_samples[def_team].append(max(0.0, float(progs[-1] - progs[0])))
                engage_samples[def_team].append(float(progs[-1]))

            for dp, dxy in def_list:
                dtid = int(dp["track_id"])
                zx = min(2, max(0, int(3.0 * float(dxy[0]) / max(1.0, px_m))))
                zy = min(2, max(0, int(3.0 * float(dxy[1]) / max(1.0, py_m))))
                for ap, axy in opp_list:
                    atid = int(ap["track_id"])
                    dist = float(np.linalg.norm(dxy - axy))
                    key = (def_team, dtid, atid)
                    pair_dists[key].append(dist)
                    if dist < float(man_mark_dist_m):
                        pair_zones[key].add((zx, zy))

    by_team_out: Dict[str, Any] = {}
    all_man_marks: List[Dict[str, Any]] = []

    for def_team in teams:
        man_marks: List[Dict[str, Any]] = []
        best_per_def: Dict[int, Dict[str, Any]] = {}
        for (tm, dtid, atid), dists in pair_dists.items():
            if tm != def_team or len(dists) < int(min_shared_frames):
                continue
            close_n = sum(1 for d in dists if d < float(man_mark_dist_m))
            follow_pct = close_n / float(len(dists))
            avg_d = float(np.mean(dists))
            zones_n = len(pair_zones[(tm, dtid, atid)])
            if follow_pct >= float(man_mark_min_follow_pct):
                rec = {
                    "type": "MAN_MARKING",
                    "defending_team": def_team,
                    "defender_track_id": dtid,
                    "defender_label": labels_by_tid.get(dtid, str(dtid)),
                    "attacker_track_id": atid,
                    "attacker_label": labels_by_tid.get(atid, str(atid)),
                    "avg_dist_m": round(avg_d, 2),
                    "follow_pct": round(follow_pct, 3),
                    "frames_tracked": len(dists),
                    "zones_followed": zones_n,
                }
                prev = best_per_def.get(dtid)
                if prev is None or (rec["follow_pct"], -rec["avg_dist_m"]) > (prev["follow_pct"], -prev["avg_dist_m"]):
                    best_per_def[dtid] = rec
        man_marks = sorted(best_per_def.values(), key=lambda r: (-r["follow_pct"], r["avg_dist_m"]))
        all_man_marks.extend(man_marks)

        comp_m = round(float(np.mean(compactness_samples[def_team])), 2) if compactness_samples[def_team] else 0.0
        eng_m = float(np.mean(engage_samples[def_team])) if engage_samples[def_team] else (px_m * 0.5)
        eng_ratio = eng_m / max(1.0, px_m)
        if eng_ratio >= 0.56:
            loe = "HIGH_BLOCK"
        elif eng_ratio >= 0.36:
            loe = "MID_BLOCK"
        else:
            loe = "LOW_BLOCK"

        scheme = "MAN_MARKING" if len(man_marks) >= 2 else "ZONAL_BLOCK"
        by_team_out[def_team] = {
            "defensive_scheme": scheme,
            "line_of_engagement": loe,
            "line_of_engagement_m": round(eng_m, 2),
            "compactness_m": comp_m,
            "man_marking_pairs": man_marks,
        }

    return {
        "teams": by_team_out,
        "man_marking_pairs": all_man_marks,
    }


# ---------------------------------------------------------------------------
# Detector 2 — Positional Rotations, Drops & Pinning
# ---------------------------------------------------------------------------

def detect_rotations_drops_and_pinning(
    frames: Sequence[Dict[str, Any]],
    attack_dirs: Dict[str, int],
    drop_threshold_m: float = 12.0,
    pin_dist_m: float = 3.5,
    free_space_m: float = 3.5,
    pitch_x_m: Optional[float] = None,
    pitch_y_m: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Detector 2:
      - `PIVOT_DROP` / `FALSE_9`: forward drops `> 12m` deeper than baseline / behind opp midfield line.
      - `POSITIONAL_PERMUTATION` (`OVERLAP` / `UNDERLAP`): teammates swap vertical or wide/half-space lanes.
      - `PINNING`: off-ball attacker holds defender `< 3.5m` on touchline or last line while teammate receives free (`> 3.5m`).
    """
    auto_x, auto_y, _ = _detect_pitch_scale(frames)
    px_m = float(pitch_x_m if pitch_x_m is not None else auto_x)
    py_m = float(pitch_y_m if pitch_y_m is not None else auto_y)

    # 1) Compute baseline (median) attacking-progress X and Y per track
    track_progs: Dict[int, List[float]] = defaultdict(list)
    track_ys: Dict[int, List[float]] = defaultdict(list)
    track_meta: Dict[int, Dict[str, Any]] = {}

    for f in frames:
        for p in f.get("players", []) or []:
            if p.get("is_gk"):
                continue
            xy = _player_xy_m(p, px_m, py_m)
            if xy is None:
                continue
            tid = int(p["track_id"])
            tm = str(p.get("team", "")).strip().upper()
            atk = int(attack_dirs.get(tm, 1))
            track_progs[tid].append(_attacking_x_progress(float(xy[0]), atk, px_m))
            track_ys[tid].append(float(xy[1]))
            track_meta[tid] = {
                "team": tm,
                "label": _actor_label(p),
                "position": str(p.get("position") or "").upper(),
            }

    baseline_prog = {tid: float(np.median(vals)) for tid, vals in track_progs.items() if vals}
    baseline_y = {tid: float(np.median(vals)) for tid, vals in track_ys.items() if vals}

    # Identify baseline forwards per team (highest 25% baseline attacking progress or explicit FW/ST/CF/F9)
    team_tids: Dict[str, List[int]] = defaultdict(list)
    for tid, meta in track_meta.items():
        team_tids[meta["team"]].append(tid)
    forward_tids: set[int] = set()
    for tm, tids in team_tids.items():
        sorted_t = sorted(tids, key=lambda t: baseline_prog.get(t, 0.0), reverse=True)
        top_n = max(1, int(math.ceil(len(sorted_t) * 0.25)))
        for t in sorted_t[:top_n]:
            forward_tids.add(t)
        for t in tids:
            if any(tag in track_meta[t]["position"] for tag in ("FW", "ST", "CF", "F9", "STRIKER", "FORWARD")):
                forward_tids.add(t)

    pivot_drops: List[Dict[str, Any]] = []
    permutations: List[Dict[str, Any]] = []
    pinnings: List[Dict[str, Any]] = []
    seen_drop_keys: set[Tuple[int, int]] = set()
    seen_perm_pairs: set[Tuple[str, int, int]] = set()
    swap_counts: Dict[Tuple[str, int, int, str], int] = defaultdict(int)
    swap_meta_first: Dict[Tuple[str, int, int, str], Dict[str, Any]] = {}

    for fi, f in enumerate(frames):
        t_sec = _frame_time(f, fi)
        b_xy = _ball_xy_m(f, px_m, py_m)
        players = [p for p in (f.get("players") or []) if not p.get("is_gk")]
        by_team: Dict[str, List[Tuple[Dict[str, Any], np.ndarray]]] = defaultdict(list)
        for p in players:
            xy = _player_xy_m(p, px_m, py_m)
            if xy is not None:
                by_team[str(p.get("team", "")).strip().upper()].append((p, xy))

        poss_team = _infer_frame_possession_team(f, px_m, py_m)

        # A) PIVOT_DROP / FALSE_9
        for tm, plist in by_team.items():
            opp_list = [item for tk, lst in by_team.items() if tk != tm for item in lst]
            if not opp_list:
                continue
            atk = int(attack_dirs.get(tm, 1))
            # Opponent midfield line in `tm`'s attacking progress coordinates
            opp_progs_in_atk = sorted(_attacking_x_progress(float(xy[0]), atk, px_m) for _p, xy in opp_list)
            opp_mid_prog = float(np.median(opp_progs_in_atk))

            for p, xy in plist:
                tid = int(p["track_id"])
                if tid not in forward_tids:
                    continue
                cur_prog = _attacking_x_progress(float(xy[0]), atk, px_m)
                drop_from_base = baseline_prog.get(tid, cur_prog) - cur_prog
                drop_behind_opp_mid = opp_mid_prog - cur_prog
                eff_drop = max(drop_from_base, drop_behind_opp_mid)
                near_ball = True if b_xy is None else (float(np.linalg.norm(xy - b_xy)) <= 16.0)
                if eff_drop > float(drop_threshold_m) and cur_prog < opp_mid_prog and near_ball:
                    bucket = int(t_sec // 5.0)
                    if (tid, bucket) not in seen_drop_keys:
                        seen_drop_keys.add((tid, bucket))
                        pivot_drops.append({
                            "type": "FALSE_9" if "FW" in track_meta[tid]["position"] or "ST" in track_meta[tid]["position"] or "CF" in track_meta[tid]["position"] else "PIVOT_DROP",
                            "t_sec": round(t_sec, 2),
                            "team": tm,
                            "player_track_id": tid,
                            "player_label": track_meta[tid]["label"],
                            "drop_depth_m": round(eff_drop, 2),
                            "opp_midfield_x_m": round(opp_mid_prog, 2),
                        })

            # B) POSITIONAL_PERMUTATION (OVERLAP / UNDERLAP)
            for i in range(len(plist)):
                p1, xy1 = plist[i]
                t1 = int(p1["track_id"])
                for j in range(i + 1, len(plist)):
                    p2, xy2 = plist[j]
                    t2 = int(p2["track_id"])
                    # Must start in clearly distinct baseline X or Y positions
                    bx1, bx2 = baseline_prog.get(t1, 0.0), baseline_prog.get(t2, 0.0)
                    by1, by2 = baseline_y.get(t1, 0.0), baseline_y.get(t2, 0.0)
                    cx1, cx2 = _attacking_x_progress(float(xy1[0]), atk, px_m), _attacking_x_progress(float(xy2[0]), atk, px_m)
                    cy1, cy2 = float(xy1[1]), float(xy2[1])
                    # Same flank proximity so we detect true tactical rotations (not cross-pitch unrelated players)
                    if abs(by1 - by2) > 18.0 or abs(cy1 - cy2) > 18.0:
                        continue
                    # Vertical swap: deeper player overtakes higher teammate by >= 4m
                    swapped_x = ((bx1 < bx2 - 3.5) and (cx1 > cx2 + 3.5)) or ((bx2 < bx1 - 3.5) and (cx2 > cx1 + 3.5))
                    # Lateral wide/half-space lane swap by >= 3.5m
                    swapped_y = ((by1 < by2 - 3.5) and (cy1 > cy2 + 3.5)) or ((by2 < by1 - 3.5) and (cy2 > cy1 + 3.5))
                    if not (swapped_x or swapped_y):
                        continue
                    overtaker_y = cy1 if (bx1 < bx2) else cy2
                    teammate_y = cy2 if (bx1 < bx2) else cy1
                    dist_edge_ov = min(overtaker_y, py_m - overtaker_y)
                    dist_edge_tm = min(teammate_y, py_m - teammate_y)
                    if swapped_x:
                        subtype = "OVERLAP" if dist_edge_ov < dist_edge_tm else "UNDERLAP"
                    else:
                        subtype = "UNDERLAP" if dist_edge_ov > dist_edge_tm else "OVERLAP"
                    pair_key = (tm, min(t1, t2), max(t1, t2), subtype)
                    swap_counts[pair_key] += 1
                    if pair_key not in swap_meta_first:
                        swap_meta_first[pair_key] = {
                            "type": "POSITIONAL_PERMUTATION",
                            "subtype": subtype,
                            "t_sec": round(t_sec, 2),
                            "team": tm,
                            "player_a_track_id": t1,
                            "player_a_label": track_meta[t1]["label"],
                            "player_b_track_id": t2,
                            "player_b_label": track_meta[t2]["label"],
                        }

            # C) PINNING (off-ball attacker holds defender < 3.5m on touchline/last line while teammate free > 3.5m)
            if poss_team is not None and poss_team != tm:
                continue
            if len(plist) < 2 or not opp_list:
                continue
            # Deepest opponent line in `tm`'s attacking progress coordinates = highest values
            opp_last_line = float(np.percentile([_attacking_x_progress(float(xy[0]), atk, px_m) for _p, xy in opp_list], 80))

            # Find free attacking receiver/carrier (> 3.5m from nearest defender)
            free_attackers = []
            for p_a, xy_a in plist:
                min_d_opp = min(float(np.linalg.norm(xy_a - oxy)) for _op, oxy in opp_list)
                near_b = (b_xy is None) or (float(np.linalg.norm(xy_a - b_xy)) <= 10.0)
                if min_d_opp > float(free_space_m) and near_b:
                    free_attackers.append((p_a, xy_a, min_d_opp))
            if not free_attackers:
                continue

            for p_pin, xy_pin in plist:
                pin_tid = int(p_pin["track_id"])
                pin_prog = _attacking_x_progress(float(xy_pin[0]), atk, px_m)
                on_touchline = (float(xy_pin[1]) <= py_m * 0.16) or (float(xy_pin[1]) >= py_m * 0.84)
                on_last_line = pin_prog >= (opp_last_line - 3.5)
                if not (on_touchline or on_last_line):
                    continue
                # Must be off-ball
                if b_xy is not None and float(np.linalg.norm(xy_pin - b_xy)) < 4.0:
                    continue
                closest_def, closest_dxy = min(opp_list, key=lambda od: float(np.linalg.norm(xy_pin - od[1])))
                d_pin = float(np.linalg.norm(xy_pin - closest_dxy))
                if d_pin >= float(pin_dist_m):
                    continue
                # Find a distinct freed teammate inside
                freed = next((fa for fa in free_attackers if int(fa[0]["track_id"]) != pin_tid), None)
                if freed is not None:
                    fp, _fxy, f_space = freed
                    if not any(abs(t_sec - ex["t_sec"]) < 3.0 and ex["pinner_track_id"] == pin_tid for ex in pinnings):
                        pinnings.append({
                            "type": "PINNING",
                            "t_sec": round(t_sec, 2),
                            "team": tm,
                            "pinner_track_id": pin_tid,
                            "pinner_label": track_meta[pin_tid]["label"],
                            "pinned_defender_track_id": int(closest_def["track_id"]),
                            "pinned_defender_label": _actor_label(closest_def),
                            "pin_dist_m": round(d_pin, 2),
                            "pin_zone": "touchline" if on_touchline else "last_line",
                            "freed_teammate_track_id": int(fp["track_id"]),
                            "freed_teammate_label": _actor_label(fp),
                            "free_space_m": round(f_space, 2),
                        })

    for pair_key, cnt in swap_counts.items():
        if cnt >= 2:
            short_k = (pair_key[0], pair_key[1], pair_key[2])
            if short_k not in seen_perm_pairs:
                seen_perm_pairs.add(short_k)
                rec = dict(swap_meta_first[pair_key])
                rec["frames_sustained"] = cnt
                permutations.append(rec)

    return {
        "pivot_drops": pivot_drops,
        "positional_permutations": permutations,
        "pinnings": pinnings,
    }


# ---------------------------------------------------------------------------
# Detector 3 — 5 Vertical Lanes, Superiorities & Line-Breaking
# ---------------------------------------------------------------------------

def classify_vertical_lane(y_m: float, attack_dir: int = 1, pitch_y_m: float = FULL_PITCH_WIDTH_M) -> str:
    """Partitions pitch width into 5 vertical lanes aligned dynamically to `attack_dir`."""
    frac = max(0.0, min(1.0, float(y_m) / max(1e-6, float(pitch_y_m))))
    # When attacking left (-1), flip top/bottom so wide_left is always attacking left!
    eff = frac if int(attack_dir) >= 0 else (1.0 - frac)
    if eff < 0.18:
        return "wide_left"
    if eff < 0.38:
        return "left_half_space"
    if eff <= 0.62:
        return "center_zone14"
    if eff <= 0.82:
        return "right_half_space"
    return "wide_right"


def detect_lanes_superiorities_and_line_breaks(
    frames: Sequence[Dict[str, Any]],
    attack_dirs: Dict[str, int],
    possession_chain: Optional[Sequence[Dict[str, Any]]] = None,
    between_lines_space_m: float = 3.5,
    overload_ball_side_ratio: float = 0.65,
    switch_min_dy_m: float = 25.0,
    pitch_x_m: Optional[float] = None,
    pitch_y_m: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Detector 3:
      - 5 vertical lanes occupancy (`wide_left`, `left_half_space`, `center_zone14`,
        `right_half_space`, `wide_right`).
      - `BETWEEN_THE_LINES` (between opp midfield & defensive lines with `> 3.5m` space).
      - `LINE_BREAKING_PASS` (`defenders_bypassed >= 2`).
      - `NUMERICAL_SUPERIORITY` (`>= 3v2` overload in midfield/flank).
      - `OVERLOAD_TO_ISOLATE` (`ball_side_ratio >= 0.65` + diagonal switch `|dy| >= 25m` to isolated 1v1 winger).
    """
    auto_x, auto_y, is_full = _detect_pitch_scale(frames)
    px_m = float(pitch_x_m if pitch_x_m is not None else auto_x)
    # Broadcast wide TV camera captures ~68m touchline-to-touchline pitch width
    py_m = float(pitch_y_m if pitch_y_m is not None else (FULL_PITCH_WIDTH_M if not is_full else auto_y))

    lane_occupancy: Dict[str, Dict[str, int]] = defaultdict(lambda: {ln: 0 for ln in VERTICAL_LANES})
    between_the_lines: List[Dict[str, Any]] = []
    line_breaking_passes: List[Dict[str, Any]] = []
    numerical_superiorities: List[Dict[str, Any]] = []
    overload_to_isolates: List[Dict[str, Any]] = []

    frame_by_t = [(_frame_time(f, i), f) for i, f in enumerate(frames)]

    for fi, f in enumerate(frames):
        t_sec = _frame_time(f, fi)
        b_xy = _ball_xy_m(f, px_m, py_m)
        players = [p for p in (f.get("players") or []) if not p.get("is_gk")]
        if not players:
            continue
        by_team: Dict[str, List[Tuple[Dict[str, Any], np.ndarray]]] = defaultdict(list)
        for p in players:
            xy = _player_xy_m(p, px_m, py_m)
            if xy is not None:
                tm = str(p.get("team", "")).strip().upper()
                by_team[tm].append((p, xy))
                ln = classify_vertical_lane(float(xy[1]), int(attack_dirs.get(tm, 1)), py_m)
                lane_occupancy[tm][ln] += 1

        poss_team = _infer_frame_possession_team(f, px_m, py_m)
        check_teams = [poss_team] if (poss_team and poss_team in by_team) else list(by_team.keys())

        for atk_tm in check_teams:
            atk_list = by_team.get(atk_tm) or []
            def_list = [item for tk, lst in by_team.items() if tk != atk_tm for item in lst]
            if len(atk_list) < 2 or len(def_list) < 3:
                continue
            atk_dir = int(attack_dirs.get(atk_tm, 1))
            def_team = str(def_list[0][0].get("team", "")).strip().upper()
            def_atk = int(attack_dirs.get(def_team, -atk_dir))

            # Defending team's back line and midfield line via largest inter-line 1D gap split
            def_sorted = sorted(def_list, key=lambda item: _attacking_x_progress(float(item[1][0]), def_atk, px_m))
            def_progs = [_attacking_x_progress(float(xy[0]), def_atk, px_m) for _p, xy in def_sorted]
            n_def = len(def_sorted)
            k_lo = max(2, n_def // 3)
            k_hi = min(n_def - 1, max(k_lo, min(4, (2 * n_def) // 3)))
            if k_hi > k_lo:
                n_back = max(range(k_lo, k_hi + 1), key=lambda k: def_progs[k] - def_progs[k - 1])
            else:
                n_back = k_lo
            rem = n_def - n_back
            n_mid = min(4, max(1, rem))
            back_x_atk = float(np.mean([_attacking_x_progress(float(xy[0]), atk_dir, px_m) for _p, xy in def_sorted[:n_back]]))
            mid_x_atk = float(np.mean([_attacking_x_progress(float(xy[0]), atk_dir, px_m) for _p, xy in def_sorted[n_back:n_back + n_mid]]))
            lo_line, hi_line = min(mid_x_atk, back_x_atk), max(mid_x_atk, back_x_atk)

            # A) BETWEEN_THE_LINES
            if (hi_line - lo_line) >= 3.0:
                for ap, axy in atk_list:
                    a_prog = _attacking_x_progress(float(axy[0]), atk_dir, px_m)
                    if (lo_line + 0.8) <= a_prog <= (hi_line - 0.8):
                        min_d = min(float(np.linalg.norm(axy - dxy)) for _dp, dxy in def_list)
                        if min_d > float(between_lines_space_m):
                            atid = int(ap["track_id"])
                            if not any(abs(t_sec - ex["t_sec"]) < 3.0 and ex["receiver_track_id"] == atid for ex in between_the_lines):
                                between_the_lines.append({
                                    "type": "BETWEEN_THE_LINES",
                                    "t_sec": round(t_sec, 2),
                                    "team": atk_tm,
                                    "receiver_track_id": atid,
                                    "receiver_label": _actor_label(ap),
                                    "lane": classify_vertical_lane(float(axy[1]), atk_dir, py_m),
                                    "space_m": round(min_d, 2),
                                })

            # B) NUMERICAL_SUPERIORITY (>= 3v2 in midfield or flank)
            zones = {
                "midfield": lambda xy: (0.28 * px_m <= float(xy[0]) <= 0.72 * px_m) and (0.22 * py_m <= float(xy[1]) <= 0.78 * py_m),
                "top_flank": lambda xy: float(xy[1]) <= 0.40 * py_m,
                "bottom_flank": lambda xy: float(xy[1]) >= 0.60 * py_m,
            }
            for zname, zpred in zones.items():
                n_a = sum(1 for _p, xy in atk_list if zpred(xy))
                n_d = sum(1 for _p, xy in def_list if zpred(xy))
                if n_a >= 3 and n_d >= 1 and (n_a - n_d) >= 1 and (n_a >= 3 and n_d <= n_a - 1):
                    if not any(abs(t_sec - ex["t_sec"]) < 4.0 and ex["team"] == atk_tm and ex["zone"] == zname for ex in numerical_superiorities):
                        numerical_superiorities.append({
                            "type": "NUMERICAL_SUPERIORITY",
                            "t_sec": round(t_sec, 2),
                            "team": atk_tm,
                            "zone": zname,
                            "ratio": f"{n_a}v{n_d}",
                            "attackers": n_a,
                            "defenders": n_d,
                        })

            # C) OVERLOAD_TO_ISOLATE (ball_side_ratio >= 0.65 + switch |dy| >= 25m to isolated 1v1 winger)
            if b_xy is not None:
                ball_top = float(b_xy[1]) < (0.50 * py_m)
                all_outfield = atk_list + def_list
                on_ball_side = sum(1 for _p, xy in all_outfield if (float(xy[1]) < 0.52 * py_m if ball_top else float(xy[1]) > 0.48 * py_m))
                ball_side_ratio = on_ball_side / float(max(1, len(all_outfield)))
                if ball_side_ratio >= float(overload_ball_side_ratio):
                    for ap, axy in atk_list:
                        dy_m = abs(float(axy[1]) - float(b_xy[1]))
                        if dy_m < float(switch_min_dy_m):
                            continue
                        defs_near_winger = sum(1 for _dp, dxy in def_list if float(np.linalg.norm(axy - dxy)) <= 10.0)
                        if defs_near_winger <= 1:
                            if not any(abs(t_sec - ex["t_sec"]) < 4.0 and ex["team"] == atk_tm for ex in overload_to_isolates):
                                overload_to_isolates.append({
                                    "type": "OVERLOAD_TO_ISOLATE",
                                    "t_sec": round(t_sec, 2),
                                    "team": atk_tm,
                                    "ball_side_ratio": round(ball_side_ratio, 3),
                                    "switch_dy_m": round(dy_m, 2),
                                    "isolated_winger_track_id": int(ap["track_id"]),
                                    "isolated_winger_label": _actor_label(ap),
                                    "isolated_lane": classify_vertical_lane(float(axy[1]), atk_dir, py_m),
                                    "defenders_within_10m": defs_near_winger,
                                })

    # D) LINE_BREAKING_PASS (from possession_chain passes -> count bypassed defenders >= 2)
    for ev in (possession_chain or []):
        if str(ev.get("event_type", "")).lower() != "pass":
            continue
        t_ev = float(ev.get("start_sec", 0.0))
        team_ev = str(ev.get("team", "")).strip().upper()
        p_tid = (ev.get("passer") or {}).get("track_id")
        r_tid = (ev.get("receiver") or {}).get("track_id")
        if p_tid is None or r_tid is None or not frame_by_t:
            continue
        _tf, kf = min(frame_by_t, key=lambda item: abs(item[0] - t_ev))
        if abs(_tf - t_ev) > 2.5:
            continue
        p_map = {int(p["track_id"]): p for p in (kf.get("players") or [])}
        p_obj, r_obj = p_map.get(int(p_tid)), p_map.get(int(r_tid))
        if p_obj is None or r_obj is None:
            continue
        p_xy = _player_xy_m(p_obj, px_m, py_m)
        r_xy = _player_xy_m(r_obj, px_m, py_m)
        if p_xy is None or r_xy is None:
            continue
        atk_dir = int(attack_dirs.get(team_ev, 1))
        px_prog = _attacking_x_progress(float(p_xy[0]), atk_dir, px_m)
        rx_prog = _attacking_x_progress(float(r_xy[0]), atk_dir, px_m)
        if rx_prog <= px_prog + 2.0:
            continue

        bypassed = 0
        for p in (kf.get("players") or []):
            if p.get("is_gk") or str(p.get("team", "")).strip().upper() == team_ev:
                continue
            dxy = _player_xy_m(p, px_m, py_m)
            if dxy is None:
                continue
            dx_prog = _attacking_x_progress(float(dxy[0]), atk_dir, px_m)
            if (px_prog + 0.5) < dx_prog < (rx_prog - 0.5):
                perp_d, _t, _proj = _point_to_segment_projection(dxy, p_xy, r_xy)
                if perp_d <= 14.0:
                    bypassed += 1
        if bypassed >= 2:
            line_breaking_passes.append({
                "type": "LINE_BREAKING_PASS",
                "t_sec": round(t_ev, 2),
                "team": team_ev,
                "passer_track_id": int(p_tid),
                "passer_label": _actor_label(p_obj),
                "receiver_track_id": int(r_tid),
                "receiver_label": _actor_label(r_obj),
                "defenders_bypassed": bypassed,
                "forward_gain_m": round(rx_prog - px_prog, 2),
            })

    return {
        "lane_occupancy": dict(lane_occupancy),
        "between_the_lines": between_the_lines,
        "line_breaking_passes": line_breaking_passes,
        "numerical_superiorities": numerical_superiorities,
        "overload_to_isolates": overload_to_isolates,
    }


# ---------------------------------------------------------------------------
# Detector 4 — Pressing Triggers, Cover Shadows & Third-Man Runs
# ---------------------------------------------------------------------------

def detect_pressing_triggers_shadows_and_third_man(
    frames: Sequence[Dict[str, Any]],
    attack_dirs: Dict[str, int],
    possession_chain: Optional[Sequence[Dict[str, Any]]] = None,
    trigger_accel_mps2: float = 2.5,
    cover_shadow_max_angle_deg: float = 15.0,
    third_man_max_layoff_sec: float = 1.8,
    third_man_min_sprint_mps: float = 5.5,
    pitch_x_m: Optional[float] = None,
    pitch_y_m: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Detector 4:
      - `PRESSING_TRIGGER` (`BACKWARD_PASS`, `TOUCHLINE_RECEPTION`, `HEAVY_TOUCH` followed
        by `>= 2` defenders accelerating `> 2.5 m/s²`).
      - `COVER_SHADOW` (active presser's body within `< 15°` of carrier-to-central-teammate ray).
      - `THIRD_MAN_RUN` (`Pass(A->B)` + `< 1.8s` 1-touch `Pass(B->C)` where `C` was already
        sprinting `> 5.5 m/s` before `B` touched the ball).
    """
    auto_x, auto_y, _ = _detect_pitch_scale(frames)
    px_m = float(pitch_x_m if pitch_x_m is not None else auto_x)
    py_m = float(pitch_y_m if pitch_y_m is not None else auto_y)

    vels_by_frame = _frame_velocities(frames, px_m, py_m)
    times = [_frame_time(f, i) for i, f in enumerate(frames)]
    pressing_triggers: List[Dict[str, Any]] = []
    cover_shadows: List[Dict[str, Any]] = []
    third_man_runs: List[Dict[str, Any]] = []

    def _closing_speed(pos_d: np.ndarray, vel_d: np.ndarray, target: np.ndarray) -> float:
        vec = target - pos_d
        dist = float(np.linalg.norm(vec))
        if dist < 1e-4:
            return 0.0
        return float(np.dot(vel_d, vec / dist))

    # A) PRESSING_TRIGGER & B) COVER_SHADOW
    for i, f in enumerate(frames):
        t_cur = times[i]
        b_xy = _ball_xy_m(f, px_m, py_m)
        players = [p for p in (f.get("players") or []) if not p.get("is_gk")]
        if not players or b_xy is None:
            continue
        p_pos = {int(p["track_id"]): _player_xy_m(p, px_m, py_m) for p in players}
        p_obj = {int(p["track_id"]): p for p in players}
        carrier_tid = min(
            (tid for tid, xy in p_pos.items() if xy is not None),
            key=lambda tid: float(np.linalg.norm(p_pos[tid] - b_xy)),
            default=None,
        )
        if carrier_tid is None or float(np.linalg.norm(p_pos[carrier_tid] - b_xy)) > 8.0:
            continue
        c_xy = p_pos[carrier_tid]
        c_team = str(p_obj[carrier_tid].get("team", "")).strip().upper()
        c_atk = int(attack_dirs.get(c_team, 1))

        # Check trigger cue at frame i
        trigger_cue: Optional[str] = None
        if float(b_xy[1]) <= py_m * 0.14 or float(b_xy[1]) >= py_m * 0.86:
            trigger_cue = "TOUCHLINE_RECEPTION"
        if trigger_cue is None and i > 0:
            prev_b = _ball_xy_m(frames[i - 1], px_m, py_m)
            dt_prev = t_cur - times[i - 1]
            if prev_b is not None and dt_prev > 1e-3:
                dx_prog = _attacking_x_progress(float(b_xy[0]), c_atk, px_m) - _attacking_x_progress(float(prev_b[0]), c_atk, px_m)
                if dx_prog < -3.0:
                    trigger_cue = "BACKWARD_PASS"
                elif float(np.linalg.norm(b_xy - c_xy)) >= 2.5 and float(np.linalg.norm(b_xy - prev_b)) / dt_prev >= 6.0:
                    trigger_cue = "HEAVY_TOUCH"

        if trigger_cue is not None and (i + 1) < len(frames):
            # Look ahead up to 1.5s for >= 2 opposing defenders accelerating > 2.5 m/s^2 toward ball
            accelerators: List[Dict[str, Any]] = []
            for dtid, dp in p_obj.items():
                if str(dp.get("team", "")).strip().upper() == c_team or p_pos.get(dtid) is None:
                    continue
                if float(np.linalg.norm(p_pos[dtid] - b_xy)) > 18.0:
                    continue
                v0 = _closing_speed(p_pos[dtid], vels_by_frame[i].get(dtid, np.zeros(2)), b_xy)
                peak_acc = 0.0
                for j in range(i + 1, len(frames)):
                    dt = times[j] - t_cur
                    if dt > 1.6:
                        break
                    if dt < 0.15:
                        continue
                    nxt_p = next((p for p in (frames[j].get("players") or []) if int(p["track_id"]) == dtid), None)
                    nxt_xy = _player_xy_m(nxt_p, px_m, py_m) if nxt_p else None
                    nxt_b = _ball_xy_m(frames[j], px_m, py_m)
                    if nxt_xy is None or nxt_b is None:
                        continue
                    v1 = _closing_speed(nxt_xy, vels_by_frame[j].get(dtid, np.zeros(2)), nxt_b)
                    acc = (v1 - v0) / dt
                    if acc > peak_acc:
                        peak_acc = acc
                if peak_acc > float(trigger_accel_mps2):
                    accelerators.append({
                        "track_id": dtid,
                        "label": _actor_label(dp),
                        "accel_mps2": round(peak_acc, 2),
                    })
            if len(accelerators) >= 2:
                if not any(abs(t_cur - ex["t_sec"]) < 2.5 and ex["trigger_type"] == trigger_cue for ex in pressing_triggers):
                    pressing_triggers.append({
                        "type": "PRESSING_TRIGGER",
                        "trigger_type": trigger_cue,
                        "t_sec": round(t_cur, 2),
                        "carrier_team": c_team,
                        "carrier_track_id": carrier_tid,
                        "carrier_label": _actor_label(p_obj[carrier_tid]),
                        "accelerating_defenders": accelerators,
                        "accelerator_count": len(accelerators),
                    })

        # B) COVER_SHADOW (active presser within < 15 deg of carrier -> central teammate ray)
        central_teammates = [
            (tid, p_pos[tid])
            for tid, p in p_obj.items()
            if tid != carrier_tid
            and str(p.get("team", "")).strip().upper() == c_team
            and p_pos.get(tid) is not None
            and classify_vertical_lane(float(p_pos[tid][1]), c_atk, py_m) in ("left_half_space", "center_zone14", "right_half_space")
        ]
        for dtid, dp in p_obj.items():
            if str(dp.get("team", "")).strip().upper() == c_team or p_pos.get(dtid) is None:
                continue
            d_xy = p_pos[dtid]
            d_to_c = float(np.linalg.norm(d_xy - c_xy))
            if d_to_c < 0.8 or d_to_c > 12.0:
                continue
            vc = _closing_speed(d_xy, vels_by_frame[i].get(dtid, np.zeros(2)), c_xy)
            if vc < 1.2 and d_to_c > 7.0:
                continue
            v_cd = (d_xy - c_xy) / d_to_c
            for tm_tid, tm_xy in central_teammates:
                d_to_tm = float(np.linalg.norm(tm_xy - c_xy))
                if d_to_tm <= d_to_c + 1.0:
                    continue
                v_ctm = (tm_xy - c_xy) / d_to_tm
                cos_a = max(-1.0, min(1.0, float(np.dot(v_cd, v_ctm))))
                ang_deg = math.degrees(math.acos(cos_a))
                if ang_deg < float(cover_shadow_max_angle_deg):
                    if not any(abs(t_cur - ex["t_sec"]) < 3.0 and ex["presser_track_id"] == dtid and ex["screened_teammate_track_id"] == tm_tid for ex in cover_shadows):
                        cover_shadows.append({
                            "type": "COVER_SHADOW",
                            "t_sec": round(t_cur, 2),
                            "presser_track_id": dtid,
                            "presser_label": _actor_label(dp),
                            "carrier_track_id": carrier_tid,
                            "carrier_label": _actor_label(p_obj[carrier_tid]),
                            "screened_teammate_track_id": tm_tid,
                            "screened_teammate_label": _actor_label(p_obj[tm_tid]),
                            "ray_angle_deg": round(ang_deg, 2),
                        })

    # C) THIRD_MAN_RUN (Pass A->B + < 1.8s 1-touch Pass B->C where C already sprinting > 5.5 m/s before B touched ball)
    passes = [e for e in (possession_chain or []) if str(e.get("event_type", "")).lower() == "pass"]
    for idx in range(len(passes) - 1):
        p1, p2 = passes[idx], passes[idx + 1]
        if str(p1.get("team", "")).upper() != str(p2.get("team", "")).upper():
            continue
        a_tid = (p1.get("passer") or {}).get("track_id")
        b_tid_1 = (p1.get("receiver") or {}).get("track_id")
        b_tid_2 = (p2.get("passer") or {}).get("track_id")
        c_tid = (p2.get("receiver") or {}).get("track_id")
        if None in (a_tid, b_tid_1, b_tid_2, c_tid) or int(b_tid_1) != int(b_tid_2) or int(c_tid) == int(a_tid):
            continue
        t_b_touch = float(p1.get("end_sec", p1.get("start_sec", 0.0)))
        t_b_pass = float(p2.get("start_sec", 0.0))
        layoff_sec = t_b_pass - t_b_touch
        if not (-0.1 <= layoff_sec <= float(third_man_max_layoff_sec)):
            continue
        # Measure runner C's max speed BEFORE B touched the ball: [t_b_touch - 1.5s .. t_b_touch]
        max_pre_spd = 0.0
        for fi, t_f in enumerate(times):
            if (t_b_touch - 1.5) <= t_f <= (t_b_touch + 0.05):
                v_c = vels_by_frame[fi].get(int(c_tid))
                if v_c is not None:
                    spd_c = float(np.linalg.norm(v_c))
                    if spd_c > max_pre_spd:
                        max_pre_spd = spd_c
        if max_pre_spd > float(third_man_min_sprint_mps):
            third_man_runs.append({
                "type": "THIRD_MAN_RUN",
                "t_sec": round(t_b_pass, 2),
                "team": str(p1.get("team", "")).upper(),
                "passer_a_track_id": int(a_tid),
                "wall_b_track_id": int(b_tid_1),
                "runner_c_track_id": int(c_tid),
                "runner_c_label": str((p2.get("receiver") or {}).get("name") or f"Track {c_tid}"),
                "layoff_sec": round(max(0.0, layoff_sec), 2),
                "runner_pre_touch_speed_mps": round(max_pre_spd, 2),
            })

    return {
        "pressing_triggers": pressing_triggers,
        "cover_shadows": cover_shadows,
        "third_man_runs": third_man_runs,
    }


# ---------------------------------------------------------------------------
# Detector 5 — Transitions, Rest Defense, High Line & Second Balls
# ---------------------------------------------------------------------------

def detect_transitions_rest_defense_and_box_actions(
    frames: Sequence[Dict[str, Any]],
    attack_dirs: Dict[str, int],
    possession_chain: Optional[Sequence[Dict[str, Any]]] = None,
    whoscored_events: Optional[Sequence[Dict[str, Any]]] = None,
    high_line_x_m: float = 42.0,
    pitch_x_m: Optional[float] = None,
    pitch_y_m: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Detector 5:
      - `REST_DEFENSE`: exact defenders behind ball at turnover + 2s reaction (`COUNTER_PRESS` vs `DROP_BLOCK`).
      - `HIGH_LINE_OFFSIDE_TRAP`: backline `x > 42m` (in 105m pitch space) OR synchronized step-up (`>= 3` defenders `>= 2.0 m/s`).
      - `SECOND_BALL_BATTLE`: ground duel/recovery within `4.0s` of a long ball / aerial / clearance.
      - `CUT_BACK`: attacking pass from byline/box flank played backward into the central penalty area.
    """
    auto_x, auto_y, is_full = _detect_pitch_scale(frames)
    px_m = float(pitch_x_m if pitch_x_m is not None else auto_x)
    py_m = float(pitch_y_m if pitch_y_m is not None else auto_y)
    vels_by_frame = _frame_velocities(frames, px_m, py_m)
    times = [_frame_time(f, i) for i, f in enumerate(frames)]

    rest_defenses: List[Dict[str, Any]] = []
    high_lines: List[Dict[str, Any]] = []
    second_balls: List[Dict[str, Any]] = []
    cut_backs: List[Dict[str, Any]] = []

    chain = list(possession_chain or [])

    # A) REST_DEFENSE on possession turnovers
    turnover_points: List[Tuple[float, str, str]] = []
    for idx in range(1, len(chain)):
        t_prev = str(chain[idx - 1].get("team", "")).strip().upper()
        t_cur = str(chain[idx].get("team", "")).strip().upper()
        if t_prev and t_cur and t_prev != t_cur:
            turnover_points.append((float(chain[idx].get("start_sec", 0.0)), t_prev, t_cur))
    if not turnover_points and len(frames) >= 2:
        prev_pt = _infer_frame_possession_team(frames[0], px_m, py_m)
        for fi in range(1, len(frames)):
            cur_pt = _infer_frame_possession_team(frames[fi], px_m, py_m)
            if prev_pt and cur_pt and cur_pt != prev_pt:
                turnover_points.append((times[fi], prev_pt, cur_pt))
            if cur_pt:
                prev_pt = cur_pt

    for t_to, losing_team, winning_team in turnover_points:
        if not frames:
            break
        fi0 = min(range(len(frames)), key=lambda i: abs(times[i] - t_to))
        if abs(times[fi0] - t_to) > 2.5:
            continue
        f0 = frames[fi0]
        b0 = _ball_xy_m(f0, px_m, py_m)
        if b0 is None:
            continue
        los_atk = int(attack_dirs.get(losing_team, 1))
        ball_prog = _attacking_x_progress(float(b0[0]), los_atk, px_m)
        los_players = [
            p for p in (f0.get("players") or [])
            if not p.get("is_gk") and str(p.get("team", "")).strip().upper() == losing_team
        ]
        win_players = [
            p for p in (f0.get("players") or [])
            if not p.get("is_gk") and str(p.get("team", "")).strip().upper() == winning_team
        ]
        behind_ball = sum(
            1 for p in los_players
            if _player_xy_m(p, px_m, py_m) is not None
            and _attacking_x_progress(float(_player_xy_m(p, px_m, py_m)[0]), los_atk, px_m) < ball_prog
        )
        opp_ahead = sum(
            1 for p in win_players
            if _player_xy_m(p, px_m, py_m) is not None
            and _attacking_x_progress(float(_player_xy_m(p, px_m, py_m)[0]), los_atk, px_m) <= ball_prog + 5.0
        )

        # Measure 2.0s reaction: closing toward ball vs retreating toward own goal
        close_speeds: List[float] = []
        retreat_speeds: List[float] = []
        for fj in range(fi0, len(frames)):
            if times[fj] - times[fi0] > 2.1:
                break
            bj = _ball_xy_m(frames[fj], px_m, py_m)
            if bj is None:
                continue
            for p in (frames[fj].get("players") or []):
                if p.get("is_gk") or str(p.get("team", "")).strip().upper() != losing_team:
                    continue
                xy = _player_xy_m(p, px_m, py_m)
                v = vels_by_frame[fj].get(int(p["track_id"]))
                if xy is None or v is None:
                    continue
                d_b = float(np.linalg.norm(bj - xy))
                if d_b <= 15.0 and d_b > 0.5:
                    close_speeds.append(float(np.dot(v, (bj - xy) / d_b)))
                # Velocity toward own goal: negative of `los_atk`
                retreat_speeds.append(float(v[0]) * float(-los_atk))

        mean_close = float(np.mean(close_speeds)) if close_speeds else 0.0
        n_fast_close = sum(1 for v in close_speeds if v >= 2.0)
        mean_retreat = float(np.mean(retreat_speeds)) if retreat_speeds else 0.0
        reaction = "COUNTER_PRESS" if (mean_close >= 1.5 or (n_fast_close >= 2 and mean_close > mean_retreat)) else "DROP_BLOCK"
        if not any(abs(t_to - ex["t_sec"]) < 2.0 and ex["losing_team"] == losing_team for ex in rest_defenses):
            rest_defenses.append({
                "type": "REST_DEFENSE",
                "t_sec": round(t_to, 2),
                "losing_team": losing_team,
                "winning_team": winning_team,
                "defenders_behind_ball": behind_ball,
                "rest_defense_ratio": f"{behind_ball}v{max(1, opp_ahead)}",
                "reaction_2s": reaction,
                "mean_closing_mps": round(mean_close, 2),
                "mean_retreat_mps": round(mean_retreat, 2),
            })

    # B) HIGH_LINE_OFFSIDE_TRAP (backline x > 42m in 105m scale OR synchronized step-up >= 3 defs @ >= 2.0 m/s)
    for fi, f in enumerate(frames):
        t_cur = times[fi]
        players = [p for p in (f.get("players") or []) if not p.get("is_gk")]
        by_team: Dict[str, List[Tuple[Dict[str, Any], np.ndarray]]] = defaultdict(list)
        for p in players:
            xy = _player_xy_m(p, px_m, py_m)
            if xy is not None:
                by_team[str(p.get("team", "")).strip().upper()].append((p, xy))
        poss_tm = _infer_frame_possession_team(f, px_m, py_m)

        for tm, plist in by_team.items():
            if poss_tm is not None and poss_tm == tm:
                continue
            if len(plist) < 3:
                continue
            atk = int(attack_dirs.get(tm, 1))
            ordered = sorted(plist, key=lambda item: _attacking_x_progress(float(item[1][0]), atk, px_m))
            back_unit = ordered[: min(4, max(3, len(ordered) // 3))]
            back_x_raw = float(np.mean([_attacking_x_progress(float(xy[0]), atk, px_m) for _p, xy in back_unit]))
            back_x_105 = back_x_raw if is_full else (back_x_raw * (FULL_PITCH_LENGTH_M / max(1.0, px_m)))
            step_up_cnt = sum(
                1 for p, _xy in back_unit
                if float(vels_by_frame[fi].get(int(p["track_id"]), np.zeros(2))[0]) * float(atk) >= 2.0
            )
            if (is_full and back_x_raw > float(high_line_x_m)) or step_up_cnt >= 3:
                if not any(abs(t_cur - ex["t_sec"]) < 3.0 and ex["team"] == tm for ex in high_lines):
                    high_lines.append({
                        "type": "HIGH_LINE_OFFSIDE_TRAP",
                        "t_sec": round(t_cur, 2),
                        "team": tm,
                        "backline_x_m": round(back_x_105 if not is_full else back_x_raw, 2),
                        "synchronized_step_up_count": step_up_cnt,
                        "trigger": "synchronized_step_up" if step_up_cnt >= 3 else "high_line_depth",
                    })

    # C) SECOND_BALL_BATTLE
    for idx, ev in enumerate(chain):
        quals = {str(q).lower() for q in (ev.get("whoscored_qualifiers") or [])}
        etype = str(ev.get("event_type", "")).lower()
        is_long_or_aerial = ("longball" in quals) or ("headpass" in quals) or ("aerial" in etype) or ("clearance" in etype)
        if not is_long_or_aerial:
            continue
        t_launch = float(ev.get("start_sec", 0.0))
        # Look for next recovery/duel/touch within 4.0s
        for nxt in chain[idx + 1:]:
            t_n = float(nxt.get("start_sec", 0.0))
            if t_n - t_launch > 4.0:
                break
            if t_n - t_launch >= 0.5:
                fi_n = min(range(len(frames)), key=lambda i: abs(times[i] - t_n)) if frames else -1
                contestants = 2
                if fi_n >= 0 and _ball_xy_m(frames[fi_n], px_m, py_m) is not None:
                    bn = _ball_xy_m(frames[fi_n], px_m, py_m)
                    near_teams = {
                        str(p.get("team", "")).upper()
                        for p in (frames[fi_n].get("players") or [])
                        if _player_xy_m(p, px_m, py_m) is not None and float(np.linalg.norm(_player_xy_m(p, px_m, py_m) - bn)) <= 9.0
                    }
                    contestants = max(len(near_teams), 1)
                if contestants >= 2 or str(nxt.get("team", "")).upper() != str(ev.get("team", "")).upper():
                    second_balls.append({
                        "type": "SECOND_BALL_BATTLE",
                        "t_sec": round(t_n, 2),
                        "launch_team": str(ev.get("team", "")).upper(),
                        "winner_team": str(nxt.get("team", "")).upper(),
                        "winner_label": str((nxt.get("passer") or {}).get("name") or (nxt.get("passer") or {}).get("tts_label") or ""),
                        "delay_sec": round(t_n - t_launch, 2),
                    })
                    break

    # D) CUT_BACK (from WhoScored events with x/y/endX/endY or tracked possession_chain coordinates)
    all_pass_events = list(whoscored_events or []) + list(chain)
    for ev in all_pass_events:
        # Check WhoScored-style normalized 0..100 coords or meter coords
        sx = ev.get("x_m") if ev.get("x_m") is not None else (float(ev["x"]) * 1.05 if ev.get("x") is not None else None)
        sy = ev.get("y_m") if ev.get("y_m") is not None else (float(ev["y"]) * 0.68 if ev.get("y") is not None else None)
        ex = ev.get("end_x_m") if ev.get("end_x_m") is not None else (float(ev["endX"]) * 1.05 if ev.get("endX") is not None else None)
        ey = ev.get("end_y_m") if ev.get("end_y_m") is not None else (float(ev["endY"]) * 0.68 if ev.get("endY") is not None else None)
        if None in (sx, sy, ex, ey):
            continue
        sx_f, sy_f, ex_f, ey_f = float(sx), float(sy), float(ex), float(ey)
        # WhoScored normalizes every attacking event left-to-right (0 -> 105m); respect explicit attack_dir if meter coords
        atk = int(ev.get("attack_dir", 1))
        s_prog = _attacking_x_progress(sx_f, atk, FULL_PITCH_LENGTH_M)
        e_prog = _attacking_x_progress(ex_f, atk, FULL_PITCH_LENGTH_M)
        from_byline_flank = (s_prog >= 86.0) and (sy_f <= 24.0 or sy_f >= 44.0)
        pulled_back_central = (e_prog < s_prog - 1.0) and (e_prog >= 82.0) and (20.0 <= ey_f <= 48.0)
        if from_byline_flank and pulled_back_central:
            t_cb = float(ev.get("t_sec", ev.get("start_sec", float(ev.get("minute", 0)) * 60.0 + float(ev.get("second", 0)))))
            if not any(abs(t_cb - prev["t_sec"]) < 1.0 for prev in cut_backs):
                cut_backs.append({
                    "type": "CUT_BACK",
                    "t_sec": round(t_cb, 2),
                    "team": str(ev.get("team", ev.get("team_short", ""))).upper(),
                    "from_xy_m": [round(sx_f, 1), round(sy_f, 1)],
                    "to_xy_m": [round(ex_f, 1), round(ey_f, 1)],
                    "pullback_dx_m": round(s_prog - e_prog, 2),
                })

    return {
        "rest_defenses": rest_defenses,
        "high_line_offside_traps": high_lines,
        "second_ball_battles": second_balls,
        "cut_backs": cut_backs,
    }


# ---------------------------------------------------------------------------
# Universal End-to-End Orchestrator (< 0.5s CPU, 0 API tokens)
# ---------------------------------------------------------------------------

def analyze_match_tactics(
    timeline: Dict[str, Any],
    frame_bgr_by_idx: Optional[Dict[int, np.ndarray]] = None,
    whoscored_events: Optional[Sequence[Dict[str, Any]]] = None,
    out_path: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """
    Runs Strict HSV Referee Exclusion + all 5 universal mathematical detectors on any
    match timeline (`tactical_timeline.json`) in `< 0.5s` CPU (`0` API tokens).
    """
    t0 = time.time()
    raw_frames = list(timeline.get("keyframes_1hz") or timeline.get("frames") or [])
    chain = list(timeline.get("possession_chain") or [])
    attack_dirs = timeline.get("attacking_directions") or infer_attacking_directions(timeline)

    # Step 0: Strictly exclude all explicit & HSV-outlier referees before ANY detector runs!
    clean_frames: List[Dict[str, Any]] = []
    excluded_ref_count = 0
    excluded_ref_tids: set[int] = set()
    bgr_map = frame_bgr_by_idx or {}
    for fi, f in enumerate(raw_frames):
        f_idx = int(f.get("frame", f.get("frame_idx", fi)))
        clean_p, excl_p = filter_referees_strict(f.get("players") or [], frame_bgr=bgr_map.get(f_idx))
        excluded_ref_count += len(excl_p)
        for ep in excl_p:
            if ep.get("track_id") is not None:
                excluded_ref_tids.add(int(ep["track_id"]))
        nf = dict(f)
        nf["players"] = clean_p
        clean_frames.append(nf)

    # Run all 5 detectors on strictly referee-free frames
    d1 = detect_marking_and_compactness(clean_frames, attack_dirs)
    d2 = detect_rotations_drops_and_pinning(clean_frames, attack_dirs)
    d3 = detect_lanes_superiorities_and_line_breaks(clean_frames, attack_dirs, possession_chain=chain)
    d4 = detect_pressing_triggers_shadows_and_third_man(clean_frames, attack_dirs, possession_chain=chain)
    d5 = detect_transitions_rest_defense_and_box_actions(
        clean_frames, attack_dirs, possession_chain=chain, whoscored_events=whoscored_events
    )

    elapsed_ms = round((time.time() - t0) * 1000.0, 2)
    report = {
        "schema_version": "1.0_universal_detectors",
        "elapsed_ms": elapsed_ms,
        "api_tokens_used": 0,
        "attacking_directions": attack_dirs,
        "referee_filter_summary": {
            "excluded_observations": excluded_ref_count,
            "excluded_track_ids": sorted(excluded_ref_tids),
        },
        "detector_1_marking_and_compactness": d1,
        "detector_2_rotations_drops_and_pinning": d2,
        "detector_3_lanes_superiorities_and_line_breaks": d3,
        "detector_4_pressing_triggers_shadows_and_third_man": d4,
        "detector_5_transitions_rest_defense_and_box": d5,
        "summary_counts": {
            "man_marking_pairs": len(d1["man_marking_pairs"]),
            "pivot_drops": len(d2["pivot_drops"]),
            "positional_permutations": len(d2["positional_permutations"]),
            "pinnings": len(d2["pinnings"]),
            "between_the_lines": len(d3["between_the_lines"]),
            "line_breaking_passes": len(d3["line_breaking_passes"]),
            "numerical_superiorities": len(d3["numerical_superiorities"]),
            "overload_to_isolates": len(d3["overload_to_isolates"]),
            "pressing_triggers": len(d4["pressing_triggers"]),
            "cover_shadows": len(d4["cover_shadows"]),
            "third_man_runs": len(d4["third_man_runs"]),
            "rest_defenses": len(d5["rest_defenses"]),
            "high_line_offside_traps": len(d5["high_line_offside_traps"]),
            "second_ball_battles": len(d5["second_ball_battles"]),
            "cut_backs": len(d5["cut_backs"]),
        },
    }

    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info(
            "[U1 Tactical Detectors] Saved %s in %.1f ms (0 tokens) | counts=%s",
            out_p.name,
            elapsed_ms,
            report["summary_counts"],
        )
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Universal 5-Detector Tactical Engine (Milestone U1)")
    ap.add_argument("--timeline", default="output/screen_rec_171709_v13_prod/tactical_timeline.json")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    tl_p = Path(args.timeline)
    tl_data = json.loads(tl_p.read_text(encoding="utf-8"))
    out_p = Path(args.out) if args.out else (tl_p.parent / "universal_tactical_detections.json")
    analyze_match_tactics(tl_data, out_path=out_p)
