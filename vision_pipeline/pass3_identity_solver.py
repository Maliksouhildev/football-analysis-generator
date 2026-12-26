"""
Pass 3A — Deterministic Prep for Full-Pitch 22-Player Identification (Zero API Cost).

Implements three deterministic building blocks on top of Pass 1/2 outputs (`tracking_report.json`
+ `pass12_cache.pkl`):
  1. Free 1-of-1 Goalkeeper Auto-Lock (`auto_lock_goalkeepers`):
     Locks any `GK_<TEAM>` track to that team's starting GK from the Active XI
     (`status="CERTAIN"`, `conf=0.98`) and removes both starting GKs from the unknown pool.
  2. WhoScored Match-Average Position Priors (`compute_formation_priors`):
     Computes every Active XI player's match-average normalized `(x, y)` pitch position
     (handling attack direction cleanly), anchors each unnamed outfield track (`>= 15` hits)
     against co-visible locked `CERTAIN` teammates, and produces a soft row-normalized
     `P_position(Track_i, Player_j)` matrix (20% downstream weight; never a hard filter).
  3. Sharpest 5-Crop Contact Sheet Builder (`extract_track_contact_sheets`):
     Selects the Top 5 sharpest, largest, isolated (`IoU < 0.10` with any other player)
     crops per unnamed outfield track ranked by `laplacian_variance * bbox_area`, upscales
     cleanly 2x via bicubic interpolation, and stitches labeled horizontal strips saved to
     `<TEAM>_unknown_strips.jpg` alongside `pass3_manifest.json`.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import logging
import math
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

from vision_pipeline.ball_physics_engine import solve_ball_trajectory
from vision_pipeline.full_clip_tracker_sync import load_whoscored_context
from vision_pipeline.player_tracker_boxmot import (
    _box_iou_pair,
    apply_gsi_interpolation,
    stitch_tracklets_osnet,
)
from vision_pipeline.team_kit_classifier import (
    assign_gk_team_roles,
    split_cross_team_flips_and_assign_roles,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("vision_pipeline.pass3_identity_solver")

# Fallback normalized (x, y) pitch positions (left->right attack, 0=top touchline, 1=bottom touchline)
# used only if a player has 0 recorded WhoScored events in the match JSON.
_ROLE_DEFAULT_XY: Dict[str, Tuple[float, float]] = {
    "GK": (0.08, 0.50),
    "DR": (0.30, 0.16),
    "DC": (0.28, 0.50),
    "DL": (0.30, 0.84),
    "DMR": (0.42, 0.28),
    "DMC": (0.42, 0.50),
    "DML": (0.42, 0.72),
    "MR": (0.55, 0.16),
    "MC": (0.52, 0.50),
    "ML": (0.55, 0.84),
    "AMR": (0.68, 0.20),
    "AMC": (0.65, 0.50),
    "AML": (0.68, 0.80),
    "FWR": (0.74, 0.20),
    "FWL": (0.74, 0.80),
    "FW": (0.76, 0.50),
    "SUB": (0.50, 0.50),
}


def _whoscored_xy_to_screen_norm(x_ws: float, y_ws: float, attack_sign: int) -> Tuple[float, float]:
    """
    Converts WhoScored pitch coordinates (`x, y in [0, 100]` from the team's own attacking direction,
    where `y=100` is the team's left touchline and `y=0` is its right touchline) into broadcast
    screen-aligned normalized coordinates `(xn, yn) in [0, 1]^2` (`0=left goal, 1=right goal`,
    `0=top touchline, 1=bottom touchline`).
    """
    if int(attack_sign) >= 0:
        xn = float(x_ws) / 100.0
        yn = (100.0 - float(y_ws)) / 100.0
    else:
        xn = (100.0 - float(x_ws)) / 100.0
        yn = float(y_ws) / 100.0
    return max(0.0, min(1.0, xn)), max(0.0, min(1.0, yn))


def auto_lock_goalkeepers(
    tid_roles: Dict[int, str],
    track_history: Dict[int, List[Tuple[int, List[float], str]]],
    rosters: Dict[str, Dict[str, Any]],
    existing_certain: Optional[Dict[int, Dict[str, Any]]] = None,
) -> Tuple[Dict[int, Dict[str, Any]], Dict[str, Set[str]], Dict[str, Any]]:
    """
    Free 1-of-1 Goalkeeper Auto-Lock:
      - Locks any `GK_<TEAM>` track to that team's starting GK from the Active XI
        (`status="CERTAIN"`, `conf=0.98`, `source="gk_1of1_autolock"`).
      - Immediately removes BOTH starting GKs from the unknown candidate pool
        (even if one GK is off-screen during the clip).
    """
    gk_locks: Dict[int, Dict[str, Any]] = {}
    excluded_gks_by_team: Dict[str, Set[str]] = {}
    gk_status_by_team: Dict[str, Dict[str, Any]] = {}
    already_locked = existing_certain or {}

    for side in ("home", "away"):
        team_meta = rosters[side]
        team_short = str(team_meta["short"])
        excluded_gks_by_team[team_short] = set()

        gk_candidates = [
            p for p in team_meta.get("active_players", [])
            if p.get("is_gk") or str(p.get("position", "")).upper() == "GK"
        ]
        if not gk_candidates:
            gk_status_by_team[team_short] = {"locked": False, "reason": "no_gk_in_active_xi", "tids": []}
            continue

        gk_player = gk_candidates[0]
        gk_name = str(gk_player["name"])
        gk_shirt = gk_player.get("shirtNo")
        gk_pos = str(gk_player.get("position", "GK"))
        excluded_gks_by_team[team_short].add(gk_name)

        role_key = f"GK_{team_short}"
        gk_tids = [
            int(tid) for tid, role in tid_roles.items()
            if str(role) == role_key and tid in track_history and track_history[tid]
        ]
        gk_tids.sort(key=lambda t: len(track_history[t]), reverse=True)

        locked_tids: List[int] = []
        occupied_spans: List[Tuple[int, int]] = []
        for tid in gk_tids:
            hist = track_history[tid]
            f0, f1 = int(hist[0][0]), int(hist[-1][0])
            if tid in already_locked and already_locked[tid].get("name") == gk_name:
                locked_tids.append(tid)
                occupied_spans.append((f0, f1))
                gk_locks[tid] = {
                    **already_locked[tid],
                    "shirt_no": gk_shirt,
                    "position": gk_pos,
                    "status": "CERTAIN",
                    "conf": 0.98,
                    "source": "gk_1of1_autolock",
                    "is_gk": True,
                }
                continue
            # Ensure physical 1-of-1 non-overlap if multiple GK track fragments exist
            overlaps = any(max(f0, s0) <= min(f1, s1) for s0, s1 in occupied_spans)
            if overlaps:
                continue
            occupied_spans.append((f0, f1))
            locked_tids.append(tid)
            gk_locks[tid] = {
                "tid": tid,
                "name": gk_name,
                "shirtNo": gk_shirt,
                "shirt_no": gk_shirt,
                "position": gk_pos,
                "team_short": team_short,
                "track_role": role_key,
                "is_gk": True,
                "status": "CERTAIN",
                "conf": 0.98,
                "source": "gk_1of1_autolock",
                "span_frames": [f0, f1],
                "prop_span": [f0, f1],
                "hits": len(hist),
            }

        gk_status_by_team[team_short] = {
            "gk_name": gk_name,
            "shirt_no": gk_shirt,
            "locked": len(locked_tids) > 0,
            "tids": locked_tids,
            "excluded_from_unknown_pool": True,
        }

    return gk_locks, excluded_gks_by_team, gk_status_by_team


def compute_player_match_avg_positions(
    ws_json_path: Path,
    rosters: Dict[str, Dict[str, Any]],
    home_attack_sign: int = 1,
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """
    Computes every Active XI player's match-average normalized `(x, y)` pitch position
    directly from `whoscored_raw_*.json` events, transformed into broadcast screen orientation
    using `home_attack_sign`. Falls back to role defaults if a player has 0 recorded events.
    """
    raw = json.loads(Path(ws_json_path).read_text(encoding="utf-8"))
    home_team_id = int(rosters["home"]["team_id"])
    home_short = str(rosters["home"]["short"])
    away_short = str(rosters["away"]["short"])
    tid_to_side = {
        home_team_id: ("home", home_short, int(home_attack_sign)),
        int(rosters["away"]["team_id"]): ("away", away_short, -int(home_attack_sign)),
    }

    # Accumulate screen-aligned normalized (x, y) per (team_short, player_id)
    coords_by_pid: Dict[Tuple[str, int], List[Tuple[float, float]]] = defaultdict(list)
    for ev in raw.get("events", []):
        period_val = ev.get("period", {}).get("value") if isinstance(ev.get("period"), dict) else ev.get("period")
        if period_val not in (1, 2, 3, 4, None):
            continue
        x_val = ev.get("x")
        y_val = ev.get("y")
        pid = ev.get("playerId")
        tid = ev.get("teamId")
        if x_val is None or y_val is None or pid is None or tid is None:
            continue
        meta = tid_to_side.get(int(tid))
        if meta is None:
            continue
        _, tshort, atk_sign = meta
        xn, yn = _whoscored_xy_to_screen_norm(float(x_val), float(y_val), atk_sign)
        coords_by_pid[(tshort, int(pid))].append((xn, yn))

    result: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for side in ("home", "away"):
        tshort = str(rosters[side]["short"])
        atk_sign = int(home_attack_sign) if side == "home" else -int(home_attack_sign)
        team_map: Dict[str, Dict[str, Any]] = {}
        for p in rosters[side].get("active_players", []):
            pname = str(p["name"])
            pos = str(p.get("position", "SUB")).upper()
            pid = p.get("player_id")
            pts = coords_by_pid.get((tshort, int(pid)), []) if pid is not None else []
            if pts:
                xs = [pt[0] for pt in pts]
                ys = [pt[1] for pt in pts]
                avg_x = float(np.mean(xs))
                avg_y = float(np.mean(ys))
                n_ev = len(pts)
                source = "whoscored_events"
            else:
                dx, dy = _ROLE_DEFAULT_XY.get(pos, (0.50, 0.50))
                avg_x, avg_y = _whoscored_xy_to_screen_norm(dx * 100.0, (1.0 - dy) * 100.0, atk_sign)
                n_ev = 0
                source = "role_fallback"

            team_map[pname] = {
                "x": round(avg_x, 4),
                "y": round(avg_y, 4),
                "n_events": n_ev,
                "position": pos,
                "shirt_no": p.get("shirtNo"),
                "is_gk": bool(p.get("is_gk") or pos == "GK"),
                "source": source,
            }
        result[tshort] = team_map
    return result


def compute_formation_priors(
    ws_json_path: Path,
    rosters: Dict[str, Dict[str, Any]],
    track_history: Dict[int, List[Tuple[int, List[float], str]]],
    tid_roles: Dict[int, str],
    certain_by_tid: Dict[int, Dict[str, Any]],
    home_attack_sign: int = 1,
    w_img: int = 1920,
    h_img: int = 1040,
    min_hits: int = 15,
    sigma: float = 0.22,
    prior_weight: float = 0.20,
    excluded_names_by_team: Optional[Dict[str, Set[str]]] = None,
) -> Dict[str, Any]:
    """
    Computes WhoScored match-average normalized (x, y) positions and a soft row-normalized
    `P_position(Track_i, Player_j)` matrix (20% downstream weight; never a hard filter) for
    all remaining unnamed outfield tracks (`>= min_hits`).
    """
    player_avg_positions = compute_player_match_avg_positions(
        ws_json_path=ws_json_path,
        rosters=rosters,
        home_attack_sign=home_attack_sign,
    )

    excl_map: Dict[str, Set[str]] = {
        str(k): set(v) for k, v in (excluded_names_by_team or {}).items()
    }
    locked_names_by_team: Dict[str, Set[str]] = defaultdict(set)
    for info in certain_by_tid.values():
        locked_names_by_team[str(info["team_short"])].add(str(info["name"]))

    # Pre-index per-frame centers for fast anchor-relative positioning
    centers_by_frame: Dict[int, Dict[int, Tuple[float, float]]] = defaultdict(dict)
    for tid, hist in track_history.items():
        for f_idx, bbox, _ in hist:
            centers_by_frame[int(f_idx)][int(tid)] = (
                0.5 * (float(bbox[0]) + float(bbox[2])),
                0.5 * (float(bbox[1]) + float(bbox[3])),
            )

    p_position_matrix: Dict[str, Dict[str, Any]] = {}
    remaining_candidates: Dict[str, List[Dict[str, Any]]] = {}
    track_est_positions: Dict[str, Dict[str, Any]] = {}

    y_top = 0.14 * float(h_img)
    y_span = max(1.0, 0.72 * float(h_img))

    for side in ("home", "away"):
        tshort = str(rosters[side]["short"])
        excluded = set(locked_names_by_team.get(tshort, set())) | set(excl_map.get(tshort, set()))
        # Also remove any GK from unknown outfield candidate pool
        for p in rosters[side].get("active_players", []):
            if p.get("is_gk") or str(p.get("position", "")).upper() == "GK":
                excluded.add(str(p["name"]))

        candidates = [
            {
                "name": str(p["name"]),
                "shirt_no": p.get("shirtNo"),
                "position": str(p.get("position", "?")),
            }
            for p in rosters[side].get("active_players", [])
            if str(p["name"]) not in excluded
        ]
        remaining_candidates[tshort] = candidates

        # Locked same-team CERTAIN tracks with known match-average positions
        anchor_tids: List[Tuple[int, float, float, int, int]] = []
        for atid, info in certain_by_tid.items():
            if str(info.get("team_short")) != tshort:
                continue
            pname = str(info["name"])
            p_pos = player_avg_positions.get(tshort, {}).get(pname)
            if p_pos is None:
                continue
            ps = info.get("prop_span", info.get("span_frames", [0, 10**9]))
            anchor_tids.append((int(atid), float(p_pos["x"]), float(p_pos["y"]), int(ps[0]), int(ps[1])))

        # Unnamed outfield tracks (>= min_hits) belonging strictly to `tshort`
        unknown_tids = sorted(
            int(tid) for tid, role in tid_roles.items()
            if str(role) == tshort
            and int(tid) not in certain_by_tid
            and tid in track_history
            and len(track_history[tid]) >= min_hits
        )

        # Estimate clip-average normalized pitch position (tx, ty) anchored against CERTAIN teammates
        t_pos_list: List[Tuple[float, float]] = []
        for tid in unknown_tids:
            rel_xs: List[float] = []
            rel_ys: List[float] = []
            raw_xs: List[float] = []
            raw_ys: List[float] = []
            anchor_obs_count = 0

            for f_idx, bbox, _ in track_history[tid]:
                fi = int(f_idx)
                cx = 0.5 * (float(bbox[0]) + float(bbox[2]))
                cy = 0.5 * (float(bbox[1]) + float(bbox[3]))
                rx = max(0.0, min(1.0, cx / max(1.0, float(w_img))))
                ry = max(0.0, min(1.0, (cy - y_top) / y_span))
                raw_xs.append(rx)
                raw_ys.append(ry)

                frame_map = centers_by_frame.get(fi, {})
                covis_ax: List[float] = []
                covis_ay: List[float] = []
                covis_sx: List[float] = []
                covis_sy: List[float] = []
                for atid, ax_ws, ay_ws, s0, s1 in anchor_tids:
                    if s0 <= fi <= s1 and atid in frame_map:
                        asx, asy = frame_map[atid]
                        covis_ax.append(ax_ws)
                        covis_ay.append(ay_ws)
                        covis_sx.append(asx)
                        covis_sy.append(asy)
                if covis_ax:
                    est_x = float(np.mean(covis_ax)) + (cx - float(np.mean(covis_sx))) / max(1.0, float(w_img))
                    est_y = float(np.mean(covis_ay)) + (cy - float(np.mean(covis_sy))) / y_span
                    rel_xs.append(max(0.0, min(1.0, est_x)))
                    rel_ys.append(max(0.0, min(1.0, est_y)))
                    anchor_obs_count += 1

            if rel_xs:
                tx = float(np.median(rel_xs))
                ty = float(np.median(rel_ys))
                est_src = "anchored_relative"
            else:
                tx = float(np.median(raw_xs)) if raw_xs else 0.5
                ty = float(np.median(raw_ys)) if raw_ys else 0.5
                est_src = "screen_fallback"

            tx = float(max(0.0, min(1.0, tx)))
            ty = float(max(0.0, min(1.0, ty)))
            t_pos_list.append((tx, ty))
            track_est_positions[str(tid)] = {
                "tid": tid,
                "team_short": tshort,
                "x": round(tx, 4),
                "y": round(ty, 4),
                "hits": len(track_history[tid]),
                "anchor_frames": anchor_obs_count,
                "source": est_src,
            }

        # Build soft row-normalized P_position(Track_i, Player_j) matrix
        n_t = len(unknown_tids)
        n_c = len(candidates)
        mat = np.zeros((n_t, n_c), dtype=np.float64)
        inv_2sig2 = 1.0 / max(1e-6, 2.0 * float(sigma) * float(sigma))

        for i, (tx, ty) in enumerate(t_pos_list):
            if n_c == 0:
                continue
            d2s = np.empty(n_c, dtype=np.float64)
            for j, cand in enumerate(candidates):
                pp = player_avg_positions[tshort][cand["name"]]
                dx = tx - float(pp["x"])
                dy = ty - float(pp["y"])
                d2s[j] = dx * dx + dy * dy
            logits = -d2s * inv_2sig2
            logits -= float(np.max(logits))  # numerically stable softmax
            w = np.exp(logits)
            denom = float(np.sum(w))
            if denom <= 0.0 or not math.isfinite(denom):
                mat[i, :] = 1.0 / float(n_c)
            else:
                mat[i, :] = w / denom

        assert np.all(np.isfinite(mat)), f"NaN/Inf detected in P_position matrix for {tshort}"

        p_position_matrix[tshort] = {
            "track_ids": unknown_tids,
            "candidates": [c["name"] for c in candidates],
            "matrix": [[round(float(v), 5) for v in row] for row in mat],
            "prior_weight": float(prior_weight),
            "sigma": float(sigma),
        }

    return {
        "prior_weight": float(prior_weight),
        "sigma": float(sigma),
        "home_attack_sign": int(home_attack_sign),
        "player_avg_positions": player_avg_positions,
        "track_est_positions": track_est_positions,
        "remaining_candidates": remaining_candidates,
        "p_position_matrix": p_position_matrix,
    }


def _fit_crop_into_cell(crop_bgr: np.ndarray, cell_w: int, cell_h: int, upscale: float = 2.0) -> np.ndarray:
    """Upscales crop by `upscale` via bicubic interpolation and centers cleanly inside `(cell_h, cell_w)`."""
    canvas = np.full((cell_h, cell_w, 3), (24, 28, 36), dtype=np.uint8)
    if crop_bgr is None or crop_bgr.size == 0:
        return canvas
    up = cv2.resize(
        crop_bgr,
        None,
        fx=float(upscale),
        fy=float(upscale),
        interpolation=cv2.INTER_CUBIC,
    )
    uh, uw = up.shape[:2]
    scale = min(float(cell_w - 8) / max(1.0, float(uw)), float(cell_h - 24) / max(1.0, float(uh)))
    rw = max(1, int(round(uw * scale)))
    rh = max(1, int(round(uh * scale)))
    interp = cv2.INTER_CUBIC if scale >= 1.0 else cv2.INTER_AREA
    fitted = cv2.resize(up, (rw, rh), interpolation=interp)
    ox = (cell_w - rw) // 2
    oy = 20 + (cell_h - 20 - rh) // 2
    canvas[oy : oy + rh, ox : ox + rw] = fitted
    return canvas


def extract_track_contact_sheets(
    video_path: str,
    track_history: Dict[int, List[Tuple[int, List[float], str]]],
    tid_roles: Dict[int, str],
    certain_by_tid: Dict[int, Dict[str, Any]],
    team_shorts: List[str],
    out_dir: Path,
    min_hits: int = 15,
    top_k: int = 5,
    iou_thresh: float = 0.10,
    upscale: float = 2.0,
    cell_size: Tuple[int, int] = (140, 228),
    p_position_matrix: Optional[Dict[str, Any]] = None,
    track_est_positions: Optional[Dict[str, Any]] = None,
    remaining_candidates: Optional[Dict[str, List[Dict[str, Any]]]] = None,
) -> Dict[str, Any]:
    """
    Sharpest 5-Crop Contact Sheet Builder:
      - Reads raw video ONCE sequentially (zero slow backward seeks).
      - For every unnamed outfield track (`>= min_hits`) per team, picks its Top 5 sharpest,
        largest, isolated (`max_peer_iou < iou_thresh`) crops ranked by
        `laplacian_variance * bbox_area`.
      - Upscales each selected crop 2x via bicubic interpolation and stitches labeled horizontal
        strips into `<out_dir>/<TEAM>_unknown_strips.jpg`.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cell_w, cell_h = int(cell_size[0]), int(cell_size[1])
    header_w = 240

    target_tids_by_team: Dict[str, List[int]] = {}
    all_target_tids: Set[int] = set()
    for tshort in team_shorts:
        tids = sorted(
            int(tid) for tid, role in tid_roles.items()
            if str(role) == tshort
            and int(tid) not in certain_by_tid
            and tid in track_history
            and len(track_history[tid]) >= min_hits
        )
        target_tids_by_team[tshort] = tids
        all_target_tids.update(tids)

    # Index all player bboxes per frame for strict isolation check (IoU < 0.10 against ALL other players)
    all_boxes_by_frame: Dict[int, List[Tuple[int, List[float]]]] = defaultdict(list)
    needed_frames: Set[int] = set()
    for tid, hist in track_history.items():
        for f_idx, bbox, _ in hist:
            fi = int(f_idx)
            all_boxes_by_frame[fi].append((int(tid), [float(v) for v in bbox]))
            if int(tid) in all_target_tids:
                needed_frames.add(fi)

    # Single sequential video pass to score & capture Top-K isolated crops per track
    top_crops: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    isolated_counts: Dict[int, int] = defaultdict(int)
    if needed_frames:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"Could not open video for contact sheets: {video_path}")
        max_f = max(needed_frames)
        for f_idx in range(max_f + 1):
            ok, frame = cap.read()
            if not ok:
                break
            if f_idx not in needed_frames:
                continue
            h_img, w_img = frame.shape[:2]
            frame_peers = all_boxes_by_frame.get(f_idx, [])
            for tid, bbox in frame_peers:
                if tid not in all_target_tids:
                    continue
                # Strict isolation check: max IoU against every other player bbox < 0.10
                max_iou = 0.0
                for otid, obbox in frame_peers:
                    if otid == tid:
                        continue
                    iou_val = _box_iou_pair(bbox, obbox)
                    if iou_val > max_iou:
                        max_iou = iou_val
                        if max_iou >= iou_thresh:
                            break
                if max_iou >= iou_thresh:
                    continue

                x1, y1, x2, y2 = bbox
                bw = max(0.0, x2 - x1)
                bh = max(0.0, y2 - y1)
                area = bw * bh
                if bw < 6.0 or bh < 12.0:
                    continue
                pad_x = bw * 0.18
                pad_y = bh * 0.10
                cx1 = max(0, int(round(x1 - pad_x)))
                cy1 = max(0, int(round(y1 - pad_y)))
                cx2 = min(w_img, int(round(x2 + pad_x)))
                cy2 = min(h_img, int(round(y2 + pad_y)))
                if cx2 <= cx1 + 2 or cy2 <= cy1 + 2:
                    continue
                crop_raw = frame[cy1:cy2, cx1:cx2]
                # Measure Laplacian sharpness strictly on the player bbox region
                bx1 = max(0, int(round(x1)))
                by1 = max(0, int(round(y1)))
                bx2 = min(w_img, int(round(x2)))
                by2 = min(h_img, int(round(y2)))
                inner = frame[by1:by2, bx1:bx2]
                if inner.size == 0:
                    continue
                gray = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY)
                lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                score = lap_var * area
                isolated_counts[tid] += 1

                bucket = top_crops[tid]
                if len(bucket) < top_k or score > bucket[-1]["score"]:
                    bucket.append({
                        "frame": int(f_idx),
                        "bbox": [round(float(v), 1) for v in bbox],
                        "area": round(float(area), 1),
                        "laplacian_var": round(lap_var, 2),
                        "score": round(score, 1),
                        "max_peer_iou": round(max_iou, 4),
                        "crop_bgr": crop_raw.copy(),
                    })
                    bucket.sort(key=lambda d: d["score"], reverse=True)
                    if len(bucket) > top_k:
                        bucket.pop()
        cap.release()

    strip_files: Dict[str, str] = {}
    tracks_meta: Dict[str, Dict[str, Any]] = {}

    for tshort in team_shorts:
        tids = target_tids_by_team[tshort]
        row_h = cell_h + 6
        banner_h = 44
        sheet_w = header_w + top_k * (cell_w + 4) + 8
        sheet_h = banner_h + max(1, len(tids)) * row_h + 10
        sheet = np.full((sheet_h, sheet_w, 3), (18, 22, 28), dtype=np.uint8)

        cands_t = (remaining_candidates or {}).get(tshort, [])
        cand_summary = f" | Left ({len(cands_t)}): " + ", ".join(
            f"#{c.get('shirt_no')} {c['name'].split()[-1]}" for c in cands_t[:5]
        ) + ("..." if len(cands_t) > 5 else "")
        cv2.rectangle(sheet, (0, 0), (sheet_w, banner_h), (34, 42, 56), -1)
        cv2.putText(
            sheet,
            f"{tshort} UNKNOWN ({len(tids)} >= {min_hits}h){cand_summary if cands_t else ''}",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.47,
            (255, 220, 100),
            1,
        )

        # Map track_id -> top-2 formation prior hints
        prior_hints: Dict[int, List[str]] = {}
        pm_block = (p_position_matrix or {}).get(tshort)
        if pm_block and pm_block.get("track_ids") and pm_block.get("candidates"):
            c_names = pm_block["candidates"]
            for r_i, tid_r in enumerate(pm_block["track_ids"]):
                row_vals = pm_block["matrix"][r_i]
                order = np.argsort(row_vals)[::-1][:2]
                prior_hints[int(tid_r)] = [
                    f"{c_names[int(j)].split()[-1]} ({row_vals[int(j)]:.2f})" for j in order
                ]

        if not tids:
            cv2.putText(
                sheet,
                f"No unnamed outfield tracks (>= {min_hits} hits) for {tshort}",
                (20, banner_h + 48),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (180, 190, 200),
                1,
            )

        for r_idx, tid in enumerate(tids):
            y0 = banner_h + 4 + r_idx * row_h
            # Alternating subtle row background
            row_bg = (26, 32, 42) if (r_idx % 2 == 0) else (20, 25, 34)
            cv2.rectangle(sheet, (4, y0), (sheet_w - 4, y0 + cell_h), row_bg, -1)

            hits = len(track_history[tid])
            iso_n = int(isolated_counts.get(tid, 0))
            t_pos = (track_est_positions or {}).get(str(tid), {})
            pos_str = f"pos=({t_pos['x']:.2f},{t_pos['y']:.2f})" if t_pos else ""
            cv2.putText(sheet, f"ST{tid} ({tshort})", (12, y0 + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 215, 255), 2)
            cv2.putText(sheet, f"hits={hits}  iso={iso_n}", (12, y0 + 62), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 225, 230), 1)
            if pos_str:
                cv2.putText(sheet, pos_str, (12, y0 + 88), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (170, 210, 255), 1)
            hints = prior_hints.get(tid, [])
            if hints:
                cv2.putText(sheet, "P_pos top-2:", (12, y0 + 122), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (140, 230, 160), 1)
                for h_i, h_txt in enumerate(hints):
                    cv2.putText(sheet, f"  {h_txt}", (12, y0 + 144 + h_i * 20), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (200, 245, 210), 1)

            sel_crops = top_crops.get(tid, [])
            clean_meta_crops = []
            for k in range(top_k):
                x0 = header_w + k * (cell_w + 4)
                if k < len(sel_crops):
                    rec = sel_crops[k]
                    cell = _fit_crop_into_cell(rec["crop_bgr"], cell_w, cell_h, upscale=upscale)
                    cv2.putText(
                        cell,
                        f"f={rec['frame']} s={rec['laplacian_var']:.0f}",
                        (6, 15),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.40,
                        (255, 255, 255),
                        1,
                    )
                    sheet[y0 : y0 + cell_h, x0 : x0 + cell_w] = cell
                    clean_meta_crops.append({
                        "frame": rec["frame"],
                        "bbox": rec["bbox"],
                        "area": rec["area"],
                        "laplacian_var": rec["laplacian_var"],
                        "score": rec["score"],
                        "max_peer_iou": rec["max_peer_iou"],
                    })
                else:
                    cv2.rectangle(sheet, (x0, y0), (x0 + cell_w, y0 + cell_h), (38, 42, 50), 1)
                    cv2.putText(sheet, "NO ISO", (x0 + 36, y0 + cell_h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (100, 110, 125), 1)

            tracks_meta[str(tid)] = {
                "tid": tid,
                "team_short": tshort,
                "hits": hits,
                "isolated_frames_found": iso_n,
                "selected_crops": clean_meta_crops,
            }

        out_path = out_dir / f"{tshort}_unknown_strips.jpg"
        cv2.imwrite(str(out_path), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        strip_files[tshort] = str(out_path)
        logger.info("[Pass 3A] Saved %s (%d tracks, %dx%d px)", out_path.name, len(tids), sheet_w, sheet_h)

    return {
        "strip_files": strip_files,
        "tracks": tracks_meta,
        "total_unknown_tracks": len(all_target_tids),
        "tracks_with_zero_iso": sum(1 for tid in all_target_tids if isolated_counts.get(tid, 0) == 0),
    }


def _reconstruct_v12_tracks(
    cache_path: Path,
    report: Dict[str, Any],
    home_short: str,
    away_short: str,
) -> Tuple[
    Dict[int, List[Tuple[int, List[float], str]]],
    Dict[int, str],
    Dict[int, Dict[str, Any]],
]:
    """
    Deterministically reconstructs v12 stitched tracks & immutable team/GK roles from
    `pass12_cache.pkl`, and aligns `report['certain_tracks']` onto track IDs (splitting
    any Pass 2B conflict-split sub-spans cleanly when a child tid is absent from Pass 1).
    """
    with open(cache_path, "rb") as fh:
        c = pickle.load(fh)

    stride = int(c["stride"])
    cum_pan = c["cum_pan"]
    w_img, h_img = int(c["w_img"]), int(c["h_img"])
    profiles = c.get("pitch_top_profiles", {})
    iso = c["isolated_obs_by_tid"]

    gsi_h, _ = apply_gsi_interpolation(c["raw_track_history"], stride=stride, max_gap_frames=6, tau=6.0, min_track_hits=4)
    clean_h, _, clean_embs, _, _ = split_cross_team_flips_and_assign_roles(
        gsi_h, iso, c["raw_track_hists"], c["raw_track_embs"], confirm_window=3
    )
    imm_roles = {tid: Counter(item[2] for item in h).most_common(1)[0][0] for tid, h in clean_h.items() if h}
    st_h, st_kit, st_embs, _, _ = stitch_tracklets_osnet(
        clean_h, imm_roles, cum_pan, track_embs=clean_embs, isolated_obs_by_tid=iso,
        stride=stride, max_gap_frames=75, min_osnet_cos=0.76, unambiguity_radius_px=36.0,
        max_iterations=5, max_fill_gap_frames=6,
    )
    st_h, _ = apply_gsi_interpolation(st_h, stride=stride, max_gap_frames=6, tau=6.0, min_track_hits=10)

    # Re-run v12 ball-carrier continuity stitch pass if ball candidates exist
    if st_embs and c.get("raw_ball_candidates"):
        fb = defaultdict(list)
        for stid, hist in st_h.items():
            kb = st_kit[stid]
            for f_idx, bbox, _ in hist:
                cx_b = 0.5 * (bbox[0] + bbox[2])
                bh_b = max(1.0, bbox[3] - bbox[1])
                fb[f_idx].append({"tid": stid, "bbox": bbox, "foot": [cx_b, bbox[3]], "kit_bucket": kb})
        ball_backend = str(c.get("ball_backend", report.get("ball_backend", "wasb"))).lower()
        b_src = "wasb" if ("wasb" in ball_backend and "hybrid" not in ball_backend) else "yolo"
        ball_cache, _ = solve_ball_trajectory(sorted(fb.keys()), c["raw_ball_candidates"], fb, cum_pan, profiles, w_img, h_img, source=b_src)
        st_h, st_kit, st_embs, _, _ = stitch_tracklets_osnet(
            st_h, st_kit, cum_pan, track_embs=st_embs, isolated_obs_by_tid=iso,
            stride=stride, max_gap_frames=75, min_osnet_cos=0.76, unambiguity_radius_px=36.0,
            max_iterations=3, max_fill_gap_frames=6, ball_positions=ball_cache,
            ball_boost_radius_px=40.0, ball_boost_max_gap=24, ball_boost_min_cos=0.70,
        )
        st_h, _ = apply_gsi_interpolation(st_h, stride=stride, max_gap_frames=6, tau=6.0, min_track_hits=10)

    kit_mapping = report.get("kit_mapping", {"LIGHT": away_short, "DARK": home_short, "REF": "REF", "GK": "GK"})
    home_attack_sign = int(report.get("home_attack_sign", 1))
    tid_roles = assign_gk_team_roles(
        stitched_kit=st_kit,
        stitched_history=st_h,
        kit_to_team=kit_mapping,
        home_short=home_short,
        away_short=away_short,
        home_attack_sign=home_attack_sign,
        w_img=w_img,
    )

    # Align Pass 2B certain_tracks (including conflict-split child IDs such as 6421/6422)
    certain_by_tid: Dict[int, Dict[str, Any]] = {}
    missing_children: List[Dict[str, Any]] = []
    for ct in report.get("certain_tracks", []):
        ct_tid = int(ct["tid"])
        if ct_tid in st_h:
            certain_by_tid[ct_tid] = dict(ct)
        else:
            missing_children.append(dict(ct))

    # For any Pass 2B conflict-split child TID not in Pass 1 dict, match the parent track
    # containing its `anchor_frame` and carve out the exact `[s0, s1]` span cleanly.
    if missing_children:
        by_parent: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        for mc in missing_children:
            af = int(mc.get("anchor_frame", -1))
            tshort = str(mc.get("team_short", ""))
            matched_parent = None
            for ptid, hist in st_h.items():
                if tid_roles.get(ptid) != tshort:
                    continue
                if any(int(f) == af for f, _, _ in hist):
                    matched_parent = ptid
                    break
            if matched_parent is not None:
                by_parent[matched_parent].append(mc)

        for ptid, children in by_parent.items():
            full_hist = st_h[ptid]
            p_role = tid_roles[ptid]
            p_kit = st_kit[ptid]
            claimed_frames: Set[int] = set()
            for mc in children:
                s0, s1 = [int(v) for v in mc.get("span_frames", mc.get("prop_span", [0, 0]))]
                seg = [item for item in full_hist if s0 <= int(item[0]) <= s1]
                if not seg:
                    continue
                child_tid = int(mc["tid"])
                st_h[child_tid] = seg
                st_kit[child_tid] = p_kit
                tid_roles[child_tid] = p_role
                certain_by_tid[child_tid] = dict(mc)
                claimed_frames.update(int(item[0]) for item in seg)
            remainder = [item for item in full_hist if int(item[0]) not in claimed_frames]
            if remainder:
                st_h[ptid] = remainder
            else:
                st_h.pop(ptid, None)
                st_kit.pop(ptid, None)
                tid_roles.pop(ptid, None)

    return st_h, tid_roles, certain_by_tid


def run_pass3a_prep(
    run_dir: Path,
    video_path: str,
    ws_json_path: Path,
    start_sec: float = 660.0,
    min_hits: int = 15,
    top_k: int = 5,
    iou_thresh: float = 0.10,
    upscale: float = 2.0,
    prior_weight: float = 0.20,
    sigma: float = 0.22,
) -> Dict[str, Any]:
    """End-to-end zero-API Pass 3A deterministic prep pipeline."""
    run_dir = Path(run_dir)
    report_path = run_dir / "tracking_report.json"
    cache_path = run_dir / "pass12_cache.pkl"
    out_dir = run_dir / "pass3_strips"
    out_dir.mkdir(parents=True, exist_ok=True)

    report = json.loads(report_path.read_text(encoding="utf-8"))
    with open(cache_path, "rb") as fh:
        cache_meta = pickle.load(fh)
    fps = float(cache_meta.get("fps", 30.0))
    w_img = int(cache_meta.get("w_img", 1920))
    h_img = int(cache_meta.get("h_img", 1040))
    cut_frame = int(report.get("cut_frame", cache_meta.get("cut_frame", 2502)))
    end_sec = start_sec + cut_frame / max(1.0, fps)

    ws_ctx = load_whoscored_context(ws_json_path, start_sec, end_sec)
    rosters = ws_ctx["rosters"]
    home_short = str(ws_ctx["home_short"])
    away_short = str(ws_ctx["away_short"])
    team_shorts = [home_short, away_short]
    home_attack_sign = int(report.get("home_attack_sign", 1))

    st_h, tid_roles, certain_by_tid = _reconstruct_v12_tracks(
        cache_path=cache_path,
        report=report,
        home_short=home_short,
        away_short=away_short,
    )

    # 1. Free 1-of-1 Goalkeeper Auto-Lock (removes BOTH starting GKs from unknown pool)
    gk_locks, excluded_gks_by_team, gk_status = auto_lock_goalkeepers(
        tid_roles=tid_roles,
        track_history=st_h,
        rosters=rosters,
        existing_certain=certain_by_tid,
    )
    certain_all = {**certain_by_tid, **gk_locks}

    logger.info(
        "[Pass 3A GK Auto-Lock] %s",
        {t: f"{v.get('gk_name')} (locked={v['locked']}, tids={v['tids']})" for t, v in gk_status.items()},
    )

    # 2. WhoScored Match-Average Position Priors (soft 20% weight; never a hard filter)
    priors = compute_formation_priors(
        ws_json_path=ws_json_path,
        rosters=rosters,
        track_history=st_h,
        tid_roles=tid_roles,
        certain_by_tid=certain_all,
        home_attack_sign=home_attack_sign,
        w_img=w_img,
        h_img=h_img,
        min_hits=min_hits,
        sigma=sigma,
        prior_weight=prior_weight,
        excluded_names_by_team=excluded_gks_by_team,
    )

    # 3. Sharpest 5-Crop Isolated Contact Sheets
    sheets = extract_track_contact_sheets(
        video_path=video_path,
        track_history=st_h,
        tid_roles=tid_roles,
        certain_by_tid=certain_all,
        team_shorts=team_shorts,
        out_dir=out_dir,
        min_hits=min_hits,
        top_k=top_k,
        iou_thresh=iou_thresh,
        upscale=upscale,
        p_position_matrix=priors["p_position_matrix"],
        track_est_positions=priors["track_est_positions"],
        remaining_candidates=priors["remaining_candidates"],
    )

    manifest = {
        "run_dir": str(run_dir),
        "video_path": str(video_path),
        "whoscored_json": str(ws_json_path),
        "home_short": home_short,
        "away_short": away_short,
        "home_attack_sign": home_attack_sign,
        "min_hits": int(min_hits),
        "top_k": int(top_k),
        "iou_thresh": float(iou_thresh),
        "upscale": float(upscale),
        "prior_weight": float(prior_weight),
        "gk_status": gk_status,
        "gk_auto_locks": list(gk_locks.values()),
        "excluded_gks_by_team": {k: sorted(v) for k, v in excluded_gks_by_team.items()},
        "certain_tracks_total": len(certain_all),
        "certain_tracks": list(certain_all.values()),
        "remaining_candidates": priors["remaining_candidates"],
        "player_avg_positions": priors["player_avg_positions"],
        "track_est_positions": priors["track_est_positions"],
        "p_position_matrix": priors["p_position_matrix"],
        "strip_files": sheets["strip_files"],
        "unknown_tracks_total": sheets["total_unknown_tracks"],
        "tracks_with_zero_iso": sheets["tracks_with_zero_iso"],
        "tracks": sheets["tracks"],
    }
    manifest_path = out_dir / "pass3_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info(
        "[Pass 3A Complete] CERTAIN=%d (incl. GK locks=%d) | Unknown strips=%d (zero_iso=%d) -> %s",
        len(certain_all),
        len(gk_locks),
        sheets["total_unknown_tracks"],
        sheets["tracks_with_zero_iso"],
        manifest_path,
    )
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Pass 3A Deterministic Identity Prep (Zero API Cost)")
    ap.add_argument("--run-dir", default="output/screen_rec_171709_v12_final")
    ap.add_argument("--video", required=True)
    ap.add_argument("--whoscored", required=True)
    ap.add_argument("--start-sec", type=float, default=660.0)
    ap.add_argument("--min-hits", type=int, default=15)
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--iou-thresh", type=float, default=0.10)
    ap.add_argument("--upscale", type=float, default=2.0)
    args = ap.parse_args()
    run_pass3a_prep(
        run_dir=Path(args.run_dir),
        video_path=args.video,
        ws_json_path=Path(args.whoscored),
        start_sec=args.start_sec,
        min_hits=args.min_hits,
        top_k=args.top_k,
        iou_thresh=args.iou_thresh,
        upscale=args.upscale,
    )
