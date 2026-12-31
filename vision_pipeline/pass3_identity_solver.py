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
import base64
from collections import Counter, defaultdict
import json
import logging
import math
import os
import pickle
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
import requests
from scipy.optimize import linear_sum_assignment

from vision_pipeline.ball_physics_engine import solve_ball_trajectory
from vision_pipeline.full_clip_tracker_sync import load_whoscored_context
from vision_pipeline.player_tracker_boxmot import (
    _box_iou_pair,
    apply_gsi_interpolation,
    stitch_tracklets_osnet,
)
from vision_pipeline.team_kit_classifier import (
    assign_gk_team_roles,
    promote_contiguous_gk_fragments,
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


def _ev_match_sec(ev: Dict[str, Any]) -> float:
    """Computes monotonic match timestamp in seconds from WhoScored event fields."""
    m = int(ev.get("minute") or 0)
    s = int(ev.get("second") or 0)
    return float(m * 60 + s)


def parse_active_xi_timeline(ws_json_path: Path | Dict[str, Any]) -> Dict[str, Any]:
    """
    Parses WhoScored `SubstitutionOn`, `SubstitutionOff`, and `Card` (`Red`/`SecondYellow`)
    events into a dynamic Active-XI timeline per team so candidate pools and appearance banks
    swap cleanly at the exact match timestamp.
    """
    raw = (
        json.loads(Path(ws_json_path).read_text(encoding="utf-8"))
        if not isinstance(ws_json_path, dict)
        else ws_json_path
    )
    pmap = {int(k): str(v) for k, v in raw.get("playerIdNameDictionary", {}).items()}

    teams_by_id: Dict[int, str] = {}
    players_by_id: Dict[int, Dict[str, Any]] = {}
    starters_by_team: Dict[str, List[Dict[str, Any]]] = {}
    all_roster_by_team: Dict[str, Dict[int, Dict[str, Any]]] = {}
    substitutions: List[Dict[str, Any]] = []
    red_cards: List[Dict[str, Any]] = []

    for side in ("home", "away"):
        t = raw[side]
        team_id = int(t["teamId"])
        tname = str(t.get("name", side.title()))
        short = tname[:3].upper()
        teams_by_id[team_id] = short
        starters_by_team[short] = []
        all_roster_by_team[short] = {}

        for p in t.get("players", []):
            pid = int(p["playerId"]) if p.get("playerId") is not None else None
            if pid is None:
                continue
            pos_str = str(p.get("position", "?"))
            rec = {
                "player_id": pid,
                "name": str(p.get("name") or pmap.get(pid, "Unknown")),
                "shirtNo": p.get("shirtNo"),
                "shirt_no": p.get("shirtNo"),
                "position": pos_str,
                "is_gk": pos_str.upper() == "GK",
                "is_starter": bool(p.get("isFirstEleven")),
                "team_short": short,
            }
            players_by_id[pid] = rec
            all_roster_by_team[short][pid] = rec
            if rec["is_starter"]:
                starters_by_team[short].append(rec)

    # Track per-player active interval [from_sec, until_sec)
    player_windows: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for short, starters in starters_by_team.items():
        for rec in starters:
            player_windows[(short, int(rec["player_id"]))] = {
                "active_from_sec": 0.0,
                "active_until_sec": None,
                "shirt_no": rec.get("shirtNo"),
                "name": rec["name"],
            }

    events_sorted = sorted(
        (ev for ev in raw.get("events", []) if isinstance(ev, dict)),
        key=lambda e: (_ev_match_sec(e), int(e.get("eventId") or 0)),
    )

    for ev in events_sorted:
        ev_type = str(ev.get("type", {}).get("displayName", ""))
        tid_raw = ev.get("teamId")
        if tid_raw is None or int(tid_raw) not in teams_by_id:
            continue
        tshort = teams_by_id[int(tid_raw)]
        pid_raw = ev.get("playerId")
        if pid_raw is None:
            continue
        pid = int(pid_raw)
        t_sec = _ev_match_sec(ev)
        exp_min = int(ev.get("expandedMinute") or ev.get("minute") or 0)
        pinfo = players_by_id.get(pid, {
            "player_id": pid,
            "name": pmap.get(pid, "Unknown"),
            "shirtNo": None,
            "shirt_no": None,
            "position": "SUB",
            "is_gk": False,
            "team_short": tshort,
        })
        quals = {
            str(q.get("type", {}).get("displayName", "")): q.get("value")
            for q in ev.get("qualifiers", [])
            if isinstance(q, dict)
        }
        jersey_q = quals.get("JerseyNumber")
        if jersey_q is not None and pinfo.get("shirtNo") is None:
            pinfo["shirtNo"] = int(jersey_q) if str(jersey_q).isdigit() else jersey_q
            pinfo["shirt_no"] = pinfo["shirtNo"]

        if ev_type == "SubstitutionOff":
            substitutions.append({
                "kind": "SubstitutionOff",
                "team_short": tshort,
                "player_id": pid,
                "name": pinfo["name"],
                "shirt_no": pinfo.get("shirtNo"),
                "related_player_id": int(ev["relatedPlayerId"]) if ev.get("relatedPlayerId") is not None else None,
                "match_sec": t_sec,
                "minute": int(ev.get("minute") or 0),
                "second": int(ev.get("second") or 0),
                "expanded_minute": exp_min,
            })
            w = player_windows.setdefault((tshort, pid), {
                "active_from_sec": 0.0,
                "active_until_sec": None,
                "shirt_no": pinfo.get("shirtNo"),
                "name": pinfo["name"],
            })
            w["active_until_sec"] = t_sec

        elif ev_type == "SubstitutionOn":
            pos_q = quals.get("PlayerPosition")
            if pos_q and str(pinfo.get("position", "")).upper() in ("", "?", "SUB"):
                pinfo["position"] = str(pos_q)
            substitutions.append({
                "kind": "SubstitutionOn",
                "team_short": tshort,
                "player_id": pid,
                "name": pinfo["name"],
                "shirt_no": pinfo.get("shirtNo"),
                "position": pinfo.get("position", "SUB"),
                "related_player_id": int(ev["relatedPlayerId"]) if ev.get("relatedPlayerId") is not None else None,
                "match_sec": t_sec,
                "minute": int(ev.get("minute") or 0),
                "second": int(ev.get("second") or 0),
                "expanded_minute": exp_min,
            })
            player_windows[(tshort, pid)] = {
                "active_from_sec": t_sec,
                "active_until_sec": None,
                "shirt_no": pinfo.get("shirtNo"),
                "name": pinfo["name"],
            }
            all_roster_by_team[tshort][pid] = pinfo

        elif ev_type == "Card":
            card_name = str(ev.get("cardType", {}).get("displayName", ""))
            is_send_off = (
                card_name in ("Red", "SecondYellow")
                or "Red" in quals
                or "SecondYellow" in quals
            )
            if is_send_off:
                kind = "SecondYellow" if ("SecondYellow" in quals or card_name == "SecondYellow") else "Red"
                red_cards.append({
                    "kind": kind,
                    "team_short": tshort,
                    "player_id": pid,
                    "name": pinfo["name"],
                    "shirt_no": pinfo.get("shirtNo"),
                    "match_sec": t_sec,
                    "minute": int(ev.get("minute") or 0),
                    "second": int(ev.get("second") or 0),
                    "expanded_minute": exp_min,
                })
                w = player_windows.setdefault((tshort, pid), {
                    "active_from_sec": 0.0,
                    "active_until_sec": None,
                    "shirt_no": pinfo.get("shirtNo"),
                    "name": pinfo["name"],
                })
                if w["active_until_sec"] is None or t_sec < float(w["active_until_sec"]):
                    w["active_until_sec"] = t_sec

    windows_by_shirt: Dict[Tuple[str, str], Tuple[float, Optional[float]]] = {}
    for (tshort, _), w in player_windows.items():
        sno = w.get("shirt_no")
        if sno is not None:
            windows_by_shirt[(tshort, str(sno).strip())] = (
                float(w["active_from_sec"]),
                float(w["active_until_sec"]) if w["active_until_sec"] is not None else None,
            )

    return {
        "teams_by_id": teams_by_id,
        "starters_by_team": starters_by_team,
        "all_roster_by_team": all_roster_by_team,
        "substitutions": substitutions,
        "red_cards": red_cards,
        "player_windows": player_windows,
        "windows_by_shirt": windows_by_shirt,
    }


def get_active_xi_at_time(
    timeline: Dict[str, Any],
    team_short: str,
    match_sec: float,
) -> List[Dict[str, Any]]:
    """Returns the exact active player dicts on the pitch for `team_short` at `match_sec`."""
    tshort = str(team_short).upper()
    t = float(match_sec)
    roster = timeline.get("all_roster_by_team", {}).get(tshort, {})
    active: List[Dict[str, Any]] = []
    for (ts, pid), w in timeline.get("player_windows", {}).items():
        if ts != tshort:
            continue
        start_t = float(w.get("active_from_sec", 0.0))
        end_t = w.get("active_until_sec")
        if t >= start_t and (end_t is None or t < float(end_t)):
            p = roster.get(pid)
            if p is not None:
                active.append(dict(p))
    active.sort(key=lambda r: (0 if r.get("is_gk") else 1, int(r.get("shirtNo") or 999)))
    return active


def sync_bank_with_timeline(bank: Any, timeline: Dict[str, Any]) -> None:
    """Applies parsed Active-XI substitution/red-card windows onto a `PlayerAppearanceBank`."""
    if bank is None or not timeline:
        return
    for (tshort, sno), (start_t, end_t) in timeline.get("windows_by_shirt", {}).items():
        key = (tshort, sno)
        if key in bank.entries:
            bank.entries[key]["active_from_sec"] = float(start_t)
            bank.entries[key]["active_until_sec"] = float(end_t) if end_t is not None else None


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
    eff_fps = float(c.get("fps") or report.get("fps") or 50.0)
    promote_contiguous_gk_fragments(
        stitched_kit=st_kit,
        stitched_history=st_h,
        fps=eff_fps,
        w_img=w_img,
    )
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


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def _split_strip_into_batches(
    strip_image_path: Path,
    track_ids: List[int],
    max_tracks_per_call: int = 15,
    banner_h: int = 44,
    row_h: int = 234,
) -> List[Tuple[List[int], bytes]]:
    """Splits a tall `<TEAM>_unknown_strips.jpg` into 1-2 crisp JPEG slices preserving the banner."""
    img = cv2.imread(str(strip_image_path))
    if img is None:
        raise FileNotFoundError(f"Could not read contact sheet strip: {strip_image_path}")
    h_img = img.shape[0]
    if len(track_ids) <= max_tracks_per_call:
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        if not ok:
            raise RuntimeError(f"JPEG encode failed for {strip_image_path}")
        return [(list(track_ids), buf.tobytes())]

    batches: List[Tuple[List[int], bytes]] = []
    banner = img[: min(banner_h, h_img), :]
    n_tot = len(track_ids)
    # Balance into ceil(n_tot / max_tracks_per_call) even slices (28 tracks -> 14 + 14)
    n_batches = int(math.ceil(float(n_tot) / float(max(1, max_tracks_per_call))))
    per_batch = int(math.ceil(float(n_tot) / float(n_batches)))
    for start_i in range(0, n_tot, per_batch):
        end_i = min(n_tot, start_i + per_batch)
        y0 = min(h_img, banner_h + start_i * row_h)
        y1 = min(h_img, banner_h + end_i * row_h + 10)
        chunk = np.vstack([banner, img[y0:y1, :]]) if y1 > y0 else banner
        ok, buf = cv2.imencode(".jpg", chunk, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        if not ok:
            raise RuntimeError(f"JPEG encode failed for batch {start_i}:{end_i} of {strip_image_path}")
        batches.append((track_ids[start_i:end_i], buf.tobytes()))
    return batches


_PLACEHOLDER_KEY = "your_free_ai_studio_key_here"
_DEFAULT_DOTENV = Path(__file__).resolve().parent.parent / ".env"


def diagnose_pass3_api_key(dotenv_path: Optional[Path] = None) -> Dict[str, Any]:
    """
    Returns safe, secret-free diagnostic metadata describing where `PASS3_GEMINI_API_KEY`
    was searched and whether a non-placeholder key was found.
    """
    target_env = Path(dotenv_path) if dotenv_path is not None else _DEFAULT_DOTENV
    env_val = os.environ.get("PASS3_GEMINI_API_KEY", "").strip()
    if env_val and env_val != _PLACEHOLDER_KEY:
        return {
            "found": True,
            "source": "environment",
            "dotenv_path": str(target_env),
            "dotenv_exists": target_env.is_file(),
            "key_length": len(env_val),
            "is_placeholder": False,
        }
    if env_val == _PLACEHOLDER_KEY:
        return {
            "found": False,
            "source": "environment_placeholder",
            "dotenv_path": str(target_env),
            "dotenv_exists": target_env.is_file(),
            "key_length": 0,
            "is_placeholder": True,
        }

    if not target_env.is_file():
        return {
            "found": False,
            "source": "dotenv_missing",
            "dotenv_path": str(target_env),
            "dotenv_exists": False,
            "key_length": 0,
            "is_placeholder": False,
        }

    raw_val = ""
    try:
        from dotenv import dotenv_values  # type: ignore

        raw_val = str(dotenv_values(str(target_env)).get("PASS3_GEMINI_API_KEY") or "").strip()
    except ImportError:
        try:
            for line in target_env.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if not stripped or stripped.startswith("#") or "=" not in stripped:
                    continue
                k, v = stripped.split("=", 1)
                if k.strip() == "PASS3_GEMINI_API_KEY":
                    val = v.strip()
                    if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                        val = val[1:-1].strip()
                    raw_val = val
                    break
        except Exception as exc:
            logger.warning("[Pass 3B] Could not parse .env file %s: %s", target_env, exc)
            return {
                "found": False,
                "source": "dotenv_parse_error",
                "dotenv_path": str(target_env),
                "dotenv_exists": True,
                "key_length": 0,
                "is_placeholder": False,
                "error": str(exc),
            }

    if not raw_val:
        return {
            "found": False,
            "source": "key_missing_in_dotenv",
            "dotenv_path": str(target_env),
            "dotenv_exists": True,
            "key_length": 0,
            "is_placeholder": False,
        }
    if raw_val == _PLACEHOLDER_KEY:
        return {
            "found": False,
            "source": "dotenv_placeholder",
            "dotenv_path": str(target_env),
            "dotenv_exists": True,
            "key_length": 0,
            "is_placeholder": True,
        }
    return {
        "found": True,
        "source": "dotenv",
        "dotenv_path": str(target_env),
        "dotenv_exists": True,
        "key_length": len(raw_val),
        "is_placeholder": False,
    }


def load_pass3_api_key(dotenv_path: Optional[Path] = None) -> str:
    """
    Loads `PASS3_GEMINI_API_KEY` from environment or `.env` file (via `python-dotenv`
    if installed, else a minimal built-in parser). NEVER reads machine-level `GEMINI_API_KEY`
    so IDE / Antigravity Pro authentication stays untouched.
    """
    env_val = os.environ.get("PASS3_GEMINI_API_KEY", "").strip()
    if env_val and env_val != _PLACEHOLDER_KEY:
        return env_val

    target_env = Path(dotenv_path) if dotenv_path is not None else _DEFAULT_DOTENV
    if not target_env.is_file():
        return ""

    raw_val = ""
    try:
        from dotenv import dotenv_values  # type: ignore

        raw_val = str(dotenv_values(str(target_env)).get("PASS3_GEMINI_API_KEY") or "").strip()
    except ImportError:
        try:
            for line in target_env.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if not stripped or stripped.startswith("#") or "=" not in stripped:
                    continue
                k, v = stripped.split("=", 1)
                if k.strip() == "PASS3_GEMINI_API_KEY":
                    val = v.strip()
                    if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                        val = val[1:-1].strip()
                    raw_val = val
                    break
        except Exception as exc:
            logger.warning("[Pass 3B] Could not parse .env file %s: %s", target_env, exc)
            return ""

    if not raw_val or raw_val == _PLACEHOLDER_KEY:
        return ""
    return raw_val


def _validate_vision_batch_schema(
    parsed: Any,
    valid_tids: Set[str],
    valid_candidates: Set[str],
) -> Tuple[bool, Dict[str, Any]]:
    """Strict JSON schema validator for Pass 3B Gemini Vision batch responses."""
    if not isinstance(parsed, dict) or not isinstance(parsed.get("tracks"), dict):
        return False, {}

    cleaned: Dict[str, Any] = {}
    for tid_k, entry in parsed["tracks"].items():
        tk = str(tid_k).strip()
        if tk not in valid_tids or not isinstance(entry, dict):
            continue
        scores_in = entry.get("scores")
        if not isinstance(scores_in, dict):
            return False, {}
        obs_digits = entry.get("observed_digits")
        if obs_digits is not None:
            obs_digits = str(obs_digits).strip()
            if obs_digits.lower() in ("", "null", "none"):
                obs_digits = None
        obs_traits = entry.get("observed_traits")
        obs_traits_str = str(obs_traits) if obs_traits is not None else ""

        clean_scores: Dict[str, Dict[str, Optional[float]]] = {}
        for cname, cval in scores_in.items():
            cn = str(cname)
            if cn not in valid_candidates or not isinstance(cval, dict):
                continue
            p_num_raw = cval.get("p_number")
            if p_num_raw is None or (isinstance(p_num_raw, str) and p_num_raw.strip().lower() in ("", "null", "none")):
                p_num: Optional[float] = None
            else:
                try:
                    p_num = _clamp01(float(p_num_raw))
                except (TypeError, ValueError):
                    return False, {}
            p_vis_raw = cval.get("p_visual", 0.0)
            try:
                p_vis = _clamp01(float(p_vis_raw) if p_vis_raw is not None else 0.0)
            except (TypeError, ValueError):
                return False, {}
            clean_scores[cn] = {"p_number": p_num, "p_visual": p_vis}

        cleaned[tk] = {
            "observed_digits": obs_digits,
            "observed_traits": obs_traits_str,
            "scores": clean_scores,
        }
    return True, cleaned


def score_team_strips_gemini(
    team_short: str,
    strip_image_path: Path,
    track_ids: List[int],
    candidates: List[Dict[str, Any]],
    locked_shirt_nos: Optional[List[int]] = None,
    cache_path: Optional[Path] = None,
    api_key: Optional[str] = None,
    max_tracks_per_call: int = 15,
    dotenv_path: Optional[Path] = None,
    max_retries: int = 3,
    base_backoff_sec: float = 1.0,
) -> Dict[str, Any]:
    """
    Constrained-Pool Gemini Vision Scorer (1-2 batched calls per team, zero hardcoded rosters):
      - Reads `pass3_vision_cache.json` first so re-runs cost 0 API calls.
      - Loads `PASS3_GEMINI_API_KEY` from `.env` / environment (never touches `GEMINI_API_KEY`).
      - Defaults to `gemini-2.5-flash` with 3-attempt exponential backoff and strict JSON schema validation.
      - If `PASS3_GEMINI_API_KEY` is missing, logs a warning and falls back cleanly to local `P_position`.
    """
    cache_data: Dict[str, Any] = {}
    if cache_path is not None and Path(cache_path).is_file():
        try:
            cache_data = json.loads(Path(cache_path).read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Failed to read Pass 3 Vision cache %s (%s); ignoring cache.", cache_path, exc)
            cache_data = {}

    eff_key = api_key if api_key is not None else load_pass3_api_key(dotenv_path=dotenv_path)

    cached_team = cache_data.get(team_short)
    if isinstance(cached_team, dict) and isinstance(cached_team.get("tracks"), dict):
        cached_tracks = cached_team["tracks"]
        if all(str(tid) in cached_tracks for tid in track_ids) or (len(cached_tracks) > 0 and not eff_key):
            logger.info("[Pass 3B] Reusing cached Vision scores for %s (%d tracks) -> 0 API calls", team_short, len(cached_tracks))
            return cached_team

    if not eff_key:
        logger.warning(
            "[Pass 3B] PASS3_GEMINI_API_KEY not configured in environment or .env for %s; "
            "falling back cleanly to local P_position priors (no API call).",
            team_short,
        )
        return {"team_short": team_short, "source": "fallback_p_position_no_key", "candidates": [c["name"] for c in candidates], "tracks": {}}

    if not track_ids or not candidates:
        return {"team_short": team_short, "source": "empty_pool", "candidates": [c["name"] for c in candidates], "tracks": {}}

    cand_list_payload = [
        {"shirt_no": c.get("shirt_no"), "name": c["name"], "position": c.get("position", "?")}
        for c in candidates
    ]
    valid_cand_names = {str(c["name"]) for c in candidates}
    locked_note = (
        f"Already-locked teammates' shirt numbers (DO NOT score them as remaining candidates, "
        f"but if you clearly read one of these digits on a strip, report it honestly in observed_digits): "
        f"{sorted(set(int(x) for x in locked_shirt_nos if x is not None))}\n"
        if locked_shirt_nos else ""
    )

    batches = _split_strip_into_batches(Path(strip_image_path), track_ids, max_tracks_per_call=max_tracks_per_call)
    merged_tracks: Dict[str, Any] = {}
    url_models = [
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
        "gemini-3-flash-preview",
        "gemini-flash-latest",
    ]
    used_model = "unknown"

    for b_idx, (b_tids, jpg_bytes) in enumerate(batches, 1):
        valid_tid_strs = {str(t) for t in b_tids}
        b64_img = base64.b64encode(jpg_bytes).decode("utf-8")
        prompt = (
            f"You are analyzing cropped broadcast football track strips for team {team_short}.\n"
            f"Each row shows 5 sharpest isolated crops of ONE track labeled ST<id>.\n"
            f"Score ONLY these remaining unallocated {team_short} candidates:\n"
            f"{json.dumps(cand_list_payload, indent=2)}\n"
            f"{locked_note}"
            f"Track IDs present in this image: {b_tids}\n\n"
            "Rules:\n"
            "1. p_number: legible jersey number evidence across the 5 crops (0.0 to 1.0, or null if digits are unreadable/obscured).\n"
            "2. p_visual: visual elimination traits ONLY — hair style/color, skin tone, sleeve length/undershirt, socks/boots. "
            "Explicitly DO NOT use pixel height or bbox size!\n"
            "3. observed_digits: exact jersey digits visibly readable (e.g. \"10\" or \"4\"), or null if unreadable.\n"
            "4. observed_traits: concise factual note of hair, skin tone, sleeves, socks/boots.\n\n"
            "Return ONLY valid JSON matching this schema:\n"
            "{\n"
            '  "tracks": {\n'
            '    "<tid_int_str>": {\n'
            '      "observed_digits": "<digits or null>",\n'
            '      "observed_traits": "<hair/skin/sleeves/socks/boots>",\n'
            '      "scores": {\n'
            '        "<exact candidate name>": {"p_number": <0.0..1.0 or null>, "p_visual": <0.0..1.0>}\n'
            "      }\n"
            "    }\n"
            "  }\n"
            "}"
        )
        payload = {
            "contents": [{
                "parts": [
                    {"inlineData": {"mimeType": "image/jpeg", "data": b64_img}},
                    {"text": prompt},
                ]
            }],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0.1},
        }
        batch_ok = False
        for model_name in url_models:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={eff_key}"
            for attempt in range(max(1, int(max_retries))):
                try:
                    resp = requests.post(url, json=payload, timeout=60)
                    if resp.status_code in (429, 500, 502, 503, 504):
                        wait_s = float(base_backoff_sec) * (2.0 ** attempt)
                        logger.warning(
                            "[Pass 3B] %s batch %d/%d: %s HTTP %s (attempt %d/%d); backoff %.1fs...",
                            team_short, b_idx, len(batches), model_name, resp.status_code, attempt + 1, max_retries, wait_s,
                        )
                        if attempt + 1 < max_retries:
                            time.sleep(wait_s)
                        continue
                    if resp.status_code == 404:
                        logger.warning("[Pass 3B] %s batch %d/%d: %s HTTP 404; switching model...", team_short, b_idx, len(batches), model_name)
                        break
                    if resp.status_code != 200:
                        logger.warning("[Pass 3B] %s batch %d/%d: %s HTTP %s; skipping model.", team_short, b_idx, len(batches), model_name, resp.status_code)
                        break
                    raw_txt = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
                    parsed = json.loads(raw_txt)
                    schema_ok, clean_block = _validate_vision_batch_schema(parsed, valid_tid_strs, valid_cand_names)
                    if not schema_ok:
                        logger.warning(
                            "[Pass 3B] %s batch %d/%d: %s returned invalid JSON schema (attempt %d/%d).",
                            team_short, b_idx, len(batches), model_name, attempt + 1, max_retries,
                        )
                        if attempt + 1 < max_retries:
                            time.sleep(float(base_backoff_sec) * (2.0 ** attempt))
                        continue
                    merged_tracks.update(clean_block)
                    used_model = model_name
                    batch_ok = True
                    logger.info("[Pass 3B] %s batch %d/%d succeeded via %s (%d validated tracks)", team_short, b_idx, len(batches), model_name, len(clean_block))
                    break
                except Exception as exc:
                    wait_s = float(base_backoff_sec) * (2.0 ** attempt)
                    logger.warning(
                        "[Pass 3B] %s batch %d/%d model %s error (attempt %d/%d): %s",
                        team_short, b_idx, len(batches), model_name, attempt + 1, max_retries, exc,
                    )
                    if attempt + 1 < max_retries:
                        time.sleep(wait_s)
            if batch_ok:
                break
        if not batch_ok:
            logger.warning("[Pass 3B] %s batch %d/%d failed on all Gemini models; local P_position will apply.", team_short, b_idx, len(batches))

    team_result = {
        "team_short": team_short,
        "source": f"gemini:{used_model}" if merged_tracks else "fallback_p_position_failed",
        "candidates": [c["name"] for c in candidates],
        "batches": len(batches),
        "tracks": merged_tracks,
    }
    if cache_path is not None and merged_tracks:
        cache_data[team_short] = team_result
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        Path(cache_path).write_text(json.dumps(cache_data, indent=2), encoding="utf-8")
        logger.info("[Pass 3B] Cached Vision scores for %s -> %s", team_short, cache_path)
    return team_result


def classify_confidence_tier(
    score: float,
    certain_thresh: float = 0.85,
    probable_thresh: float = 0.60,
) -> str:
    """Calibrated 3-tier confidence threshold: CERTAIN (>=0.85), PROBABLE (0.60-0.84), UNKNOWN (<0.60)."""
    s = float(score)
    if s >= certain_thresh:
        return "CERTAIN"
    if s >= probable_thresh:
        return "PROBABLE"
    return "UNKNOWN"


def solve_team_assignment(
    team_short: str,
    track_ids: List[int],
    candidates: List[Dict[str, Any]],
    p_position_mat: np.ndarray,
    vision_scores: Dict[str, Any],
    track_history: Dict[int, List[Tuple[int, List[float], str]]],
    certain_by_tid: Optional[Dict[int, Dict[str, Any]]] = None,
    certain_thresh: float = 0.85,
    probable_thresh: float = 0.60,
    locked_player_by_shirt: Optional[Dict[str, str]] = None,
) -> Tuple[Dict[int, Dict[str, Any]], Dict[str, Any]]:
    """
    Global Bipartite Hungarian Solver with Hard Same-Frame Mutual Exclusion:
      - Readable jersey digits (`p_number != None`):
          `Score(i, j) = 0.50 * P_number + 0.30 * P_visual + 0.20 * P_position`
      - Unreadable jersey digits (`p_number == None`):
          `Score(i, j) = 0.60 * P_visual + 0.40 * P_position`
      - Hard Mutual Exclusion: two tracks sharing ANY video frame can NEVER share a player (`cost = +inf`).
      - Wave 1 solves global 1-to-1 elimination via `scipy.optimize.linear_sum_assignment`
        (augmented with UNMATCHED dummy columns at cost `1.0 - probable_thresh`).
      - Subsequent waves assign remaining non-overlapping temporal fragments cleanly under
        the same hard frame-disjointness guarantee.
    """
    n_t = len(track_ids)
    n_c = len(candidates)
    if n_t == 0 or n_c == 0:
        return {}, {
            "team_short": team_short,
            "tracks_in": n_t,
            "candidates_in": n_c,
            "certain_assigned": 0,
            "probable_assigned": 0,
            "unknown_left": n_t,
            "locked_shirt_skips": 0,
            "same_frame_duplicate_names": 0,
            "waves": 0,
        }

    p_pos = np.asarray(p_position_mat, dtype=np.float64)
    v_tracks = vision_scores.get("tracks", vision_scores) if isinstance(vision_scores, dict) else {}
    locked_shirts = {str(k).strip(): str(v) for k, v in (locked_player_by_shirt or {}).items()}
    cand_shirts = {str(c.get("shirt_no")).strip() for c in candidates if c.get("shirt_no") is not None}

    # Build combined Score(i, j) matrix and preserve audit metadata per cell
    score_mat = np.zeros((n_t, n_c), dtype=np.float64)
    cell_meta: List[List[Dict[str, Any]]] = [[{} for _ in range(n_c)] for _ in range(n_t)]
    track_meta: Dict[int, Dict[str, Any]] = {}
    locked_shirt_skips = 0
    locked_shirt_blocked: Set[int] = set()

    for i, tid in enumerate(track_ids):
        vt = v_tracks.get(str(tid), {}) if isinstance(v_tracks, dict) else {}
        obs_digits_raw = vt.get("observed_digits")
        obs_digits = str(obs_digits_raw).strip() if obs_digits_raw not in (None, "", "null", "None") else None
        obs_traits = str(vt.get("observed_traits") or "")
        cand_scores = vt.get("scores", {}) if isinstance(vt, dict) else {}
        track_meta[int(tid)] = {"observed_digits": obs_digits, "observed_traits": obs_traits}

        # Guard: if Vision clearly reads a digit belonging strictly to an already-locked teammate
        # (and not in the remaining candidate pool), block assigning this fragment to another player!
        if obs_digits is not None and obs_digits in locked_shirts and obs_digits not in cand_shirts:
            locked_shirt_blocked.add(i)
            locked_shirt_skips += 1
            continue

        for j, cand in enumerate(candidates):
            cname = str(cand["name"])
            c_sc = cand_scores.get(cname, {}) if isinstance(cand_scores, dict) else {}
            p_num_raw = c_sc.get("p_number") if isinstance(c_sc, dict) else None
            p_vis_raw = c_sc.get("p_visual", 0.0) if isinstance(c_sc, dict) else 0.0
            p_vis = _clamp01(float(p_vis_raw) if p_vis_raw is not None else 0.0)
            p_pos_ij = _clamp01(float(p_pos[i, j]))

            if p_num_raw is not None:
                p_num = _clamp01(float(p_num_raw))
                comb = 0.50 * p_num + 0.30 * p_vis + 0.20 * p_pos_ij
                digits_readable = True
            else:
                p_num = None
                comb = 0.60 * p_vis + 0.40 * p_pos_ij
                digits_readable = False

            score_mat[i, j] = comb
            cell_meta[i][j] = {
                "p_number": p_num,
                "p_visual": round(p_vis, 4),
                "p_position": round(p_pos_ij, 4),
                "digits_readable": digits_readable,
            }

    # Precompute frame sets for hard same-frame mutual exclusion
    frames_by_tid: Dict[int, Set[int]] = {
        int(tid): {int(f) for f, _, _ in track_history.get(int(tid), [])}
        for tid in track_ids
    }
    assigned_frames_by_cand: List[Set[int]] = [set() for _ in range(n_c)]
    for l_tid, l_info in (certain_by_tid or {}).items():
        if str(l_info.get("team_short")) != team_short:
            continue
        l_name = str(l_info.get("name"))
        for j, cand in enumerate(candidates):
            if str(cand["name"]) == l_name:
                if int(l_tid) in track_history:
                    assigned_frames_by_cand[j].update(int(f) for f, _, _ in track_history[int(l_tid)])
                else:
                    s0, s1 = l_info.get("prop_span", l_info.get("span_frames", [0, -1]))
                    assigned_frames_by_cand[j].update(range(int(s0), int(s1) + 1))

    # Multi-wave Global Bipartite Hungarian Assignment (exact global optimum per wave)
    unassigned_rows = [i for i in range(n_t) if i not in locked_shirt_blocked]
    assignments: Dict[int, Dict[str, Any]] = {}
    INF_COST = 1e9
    dummy_cost = 1.0 - float(probable_thresh)
    waves_run = 0

    while unassigned_rows:
        m = len(unassigned_rows)
        # Augmented matrix: real candidates [0..n_c-1] + UNMATCHED dummies [n_c..n_c+m-1]
        cost_mat = np.full((m, n_c + m), INF_COST, dtype=np.float64)
        for r_idx, i in enumerate(unassigned_rows):
            tid_i = int(track_ids[i])
            fset_i = frames_by_tid[tid_i]
            # Dummy unmatched option for this track
            cost_mat[r_idx, n_c + r_idx] = dummy_cost
            for j in range(n_c):
                s_ij = float(score_mat[i, j])
                if s_ij < probable_thresh:
                    continue
                # Hard mutual-exclusion constraint: ZERO frame overlap allowed
                if fset_i & assigned_frames_by_cand[j]:
                    continue
                cost_mat[r_idx, j] = 1.0 - s_ij

        row_ind, col_ind = linear_sum_assignment(cost_mat)
        new_assigned_indices: Set[int] = set()
        waves_run += 1

        # Guard against any rare post-assignment overlap inside a wave (always 1-to-1 per candidate in a wave)
        for r_idx, c_idx in zip(row_ind, col_ind):
            if c_idx >= n_c or cost_mat[r_idx, c_idx] >= INF_COST * 0.5:
                continue
            i = unassigned_rows[r_idx]
            tid_i = int(track_ids[i])
            fset_i = frames_by_tid[tid_i]
            if fset_i & assigned_frames_by_cand[c_idx]:
                continue
            cand = candidates[c_idx]
            s_val = float(score_mat[i, c_idx])
            tier = classify_confidence_tier(s_val, certain_thresh=certain_thresh, probable_thresh=probable_thresh)
            if tier == "UNKNOWN":
                continue
            hist = track_history.get(tid_i, [])
            span = [int(hist[0][0]), int(hist[-1][0])] if hist else [0, 0]
            cm = cell_meta[i][c_idx]
            tm = track_meta[tid_i]
            assignments[tid_i] = {
                "tid": tid_i,
                "team_short": team_short,
                "track_role": team_short,
                "name": str(cand["name"]),
                "shirtNo": cand.get("shirt_no"),
                "shirt_no": cand.get("shirt_no"),
                "position": str(cand.get("position", "?")),
                "score": round(s_val, 4),
                "confidence": round(s_val, 4),
                "conf": round(s_val, 4),
                "tier": tier,
                "status": tier,
                "is_gk": False,
                "p_number": cm.get("p_number"),
                "p_visual": cm.get("p_visual", 0.0),
                "p_position": cm.get("p_position", 0.0),
                "digits_readable": bool(cm.get("digits_readable", False)),
                "observed_digits": tm.get("observed_digits"),
                "observed_traits": tm.get("observed_traits", ""),
                "span_frames": span,
                "prop_span": span,
                "source": "pass3b_hungarian",
            }
            assigned_frames_by_cand[c_idx].update(fset_i)
            new_assigned_indices.add(i)

        if not new_assigned_indices:
            break
        unassigned_rows = [i for i in unassigned_rows if i not in new_assigned_indices]

    # Explicit post-solve bijection verification: 0 same-frame duplicate player names!
    seen_name_frames: Dict[str, Set[int]] = defaultdict(set)
    dup_names = 0
    for tid_a, info_a in assignments.items():
        nm = info_a["name"]
        fs_a = frames_by_tid.get(tid_a, set())
        if seen_name_frames[nm] & fs_a:
            dup_names += 1
        seen_name_frames[nm].update(fs_a)

    n_cert = sum(1 for v in assignments.values() if v["tier"] == "CERTAIN")
    n_prob = sum(1 for v in assignments.values() if v["tier"] == "PROBABLE")
    return assignments, {
        "team_short": team_short,
        "tracks_in": n_t,
        "candidates_in": n_c,
        "certain_assigned": n_cert,
        "probable_assigned": n_prob,
        "unknown_left": n_t - len(assignments),
        "locked_shirt_skips": locked_shirt_skips,
        "same_frame_duplicate_names": dup_names,
        "waves": waves_run,
    }


def run_pass3b_identity(
    manifest: Dict[str, Any],
    track_history: Dict[int, List[Tuple[int, List[float], str]]],
    certain_by_tid: Dict[int, Dict[str, Any]],
    vision_cache_path: Path,
    api_key: Optional[str] = None,
    certain_thresh: float = 0.85,
    probable_thresh: float = 0.60,
    appearance_bank: Optional[Any] = None,
    track_embs: Optional[Dict[int, Dict[int, np.ndarray]]] = None,
    tid_roles: Optional[Dict[int, str]] = None,
    isolated_obs_by_tid: Optional[Dict[int, Dict[int, Dict[str, Any]]]] = None,
    active_xi_timeline: Optional[Dict[str, Any]] = None,
    clip_start_sec: Optional[float] = None,
    fps: Optional[float] = None,
) -> Tuple[Dict[int, Dict[str, Any]], Dict[int, Dict[str, Any]], Dict[str, Any]]:
    """
    Runs Pass 3B (optional Wave-2 OSNet Appearance Bank Rescue -> Constrained-Pool Vision
    Scoring -> Global Hungarian Elimination) on top of a Pass 3A manifest and returns
    `(new_certain_by_tid, probable_by_tid, summary)`.
    """
    new_certain: Dict[int, Dict[str, Any]] = {}
    new_probable: Dict[int, Dict[str, Any]] = {}
    team_summaries: Dict[str, Any] = {}
    total_dup = 0
    wave2_summary: Dict[str, Any] = {"enabled": False, "rescued_total": 0, "api_calls": 0}

    # Seed bank + sync Active-XI windows and run zero-token Wave-2 rescue BEFORE Vision API!
    working_certain = dict(certain_by_tid)
    if appearance_bank is not None and track_embs:
        win_by_shirt = active_xi_timeline.get("windows_by_shirt") if active_xi_timeline else None
        appearance_bank.seed_from_certain_tracks(
            certain_by_tid=working_certain,
            track_embs=track_embs,
            isolated_obs_by_tid=isolated_obs_by_tid,
            active_windows_by_key=win_by_shirt,
        )
        if active_xi_timeline:
            sync_bank_with_timeline(appearance_bank, active_xi_timeline)

        all_unnamed: List[int] = []
        for tshort in [manifest["home_short"], manifest["away_short"]]:
            pm_b = manifest["p_position_matrix"].get(tshort, {})
            for tid_u in pm_b.get("track_ids", []):
                if int(tid_u) not in working_certain:
                    all_unnamed.append(int(tid_u))
        eff_roles = tid_roles or {
            int(tid_u): ts
            for ts in [manifest["home_short"], manifest["away_short"]]
            for tid_u in manifest["p_position_matrix"].get(ts, {}).get("track_ids", [])
        }
        w2_cert, w2_prob, w2_stats = appearance_bank.wave2_rescue_fragments(
            unnamed_track_ids=all_unnamed,
            track_history=track_history,
            tid_roles=eff_roles,
            track_embs=track_embs,
            locked_by_tid=working_certain,
            isolated_obs_by_tid=isolated_obs_by_tid,
            clip_start_sec=clip_start_sec,
            fps=fps,
        )
        wave2_summary = {"enabled": True, **w2_stats}
        working_certain.update(w2_cert)
        new_certain.update(w2_cert)
        new_probable.update(w2_prob)
        logger.info(
            "[Pass 3B Wave-2 Bank Rescue] +%d CERTAIN, +%d PROBABLE (0 API tokens, dups=%d)",
            len(w2_cert),
            len(w2_prob),
            w2_stats["same_frame_duplicate_names"],
        )

    for tshort in [manifest["home_short"], manifest["away_short"]]:
        pm_block = manifest["p_position_matrix"].get(tshort, {})
        raw_track_ids = [int(x) for x in pm_block.get("track_ids", [])]
        candidates = list(manifest["remaining_candidates"].get(tshort, []))
        strip_p = Path(manifest["strip_files"][tshort]) if tshort in manifest.get("strip_files", {}) else None
        raw_p_mat = np.asarray(pm_block.get("matrix", []), dtype=np.float64)

        # Skip tracks already rescued with high confidence (CERTAIN/PROBABLE) in Wave-2 to save tokens
        keep_indices = [
            idx for idx, tid_u in enumerate(raw_track_ids)
            if tid_u not in new_certain and tid_u not in new_probable
        ]
        track_ids = [raw_track_ids[idx] for idx in keep_indices]
        p_mat = raw_p_mat[keep_indices, :] if (raw_p_mat.ndim == 2 and keep_indices) else np.empty((0, len(candidates)))

        if not track_ids or not candidates or strip_p is None or not strip_p.is_file():
            team_summaries[tshort] = {"skipped": True, "tracks_in": len(track_ids), "candidates_in": len(candidates)}
            continue

        locked_by_shirt: Dict[str, str] = {}
        for l_info in working_certain.values():
            if str(l_info.get("team_short")) != tshort:
                continue
            sno = l_info.get("shirtNo", l_info.get("shirt_no"))
            if sno is not None:
                locked_by_shirt[str(sno).strip()] = str(l_info["name"])

        v_scores = score_team_strips_gemini(
            team_short=tshort,
            strip_image_path=strip_p,
            track_ids=track_ids,
            candidates=candidates,
            locked_shirt_nos=[int(k) for k in locked_by_shirt.keys() if k.isdigit()],
            cache_path=vision_cache_path,
            api_key=api_key,
        )

        assigned, diag = solve_team_assignment(
            team_short=tshort,
            track_ids=track_ids,
            candidates=candidates,
            p_position_mat=p_mat,
            vision_scores=v_scores,
            track_history=track_history,
            certain_by_tid={**working_certain, **new_probable},
            certain_thresh=certain_thresh,
            probable_thresh=probable_thresh,
            locked_player_by_shirt=locked_by_shirt,
        )
        total_dup += int(diag["same_frame_duplicate_names"])
        team_summaries[tshort] = {**diag, "vision_source": v_scores.get("source", "unknown")}
        for tid_k, rec in assigned.items():
            if rec["tier"] == "CERTAIN":
                new_certain[tid_k] = rec
            elif rec["tier"] == "PROBABLE":
                new_probable[tid_k] = rec

    # Update bank with newly locked CERTAIN identities from Pass 3B Vision
    if appearance_bank is not None and track_embs and new_certain:
        win_by_shirt = active_xi_timeline.get("windows_by_shirt") if active_xi_timeline else None
        appearance_bank.seed_from_certain_tracks(
            certain_by_tid=new_certain,
            track_embs=track_embs,
            isolated_obs_by_tid=isolated_obs_by_tid,
            active_windows_by_key=win_by_shirt,
        )

    all_ids = {**certain_by_tid, **new_certain, **new_probable}
    unique_players = sorted({str(v["name"]) for v in all_ids.values()})
    summary = {
        "wave2_bank_rescue": wave2_summary,
        "teams": team_summaries,
        "new_certain_tracks": len(new_certain),
        "new_probable_tracks": len(new_probable),
        "total_identified_players": len(unique_players),
        "identified_player_names": unique_players,
        "same_frame_duplicate_names": total_dup,
        "vision_cache_path": str(vision_cache_path),
    }
    return new_certain, new_probable, summary


# ---------------------------------------------------------------------------
# V5 Strict Roster Allowlist, Kit-Color Team Lock & Referee Color Exclusion
# ---------------------------------------------------------------------------

def _norm_roster_ascii(text: Optional[str]) -> str:
    import unicodedata
    s = unicodedata.normalize("NFKD", str(text or "")).encode("ascii", "ignore").decode("ascii")
    return " ".join(s.lower().strip().split())


def build_match_roster_allowlist(
    whoscored_path: Optional[Path | str] = None,
    canonical_roster_path: Optional[Path | str] = None,
    home_team: Optional[str] = None,
    away_team: Optional[str] = None,
    home_short: str = "",
    away_short: str = "",
) -> Dict[str, Any]:
    """
    Builds a strict match-squad allowlist `{norm_name -> {name, team}}` from:
      1. Authoritative `whoscored_raw_*.json` (`home.players` + `away.players`) when available, OR
      2. Explicit `canonical_roster_path` (or `test_data/canonical_el_clasico_roster.json` when
         home/away teams are Barcelona vs Real Madrid and WhoScored JSON is absent).
    Any player outside the active match squads (e.g., `RODRI` in Barcelona vs Real Madrid)
    is rejected and never rendered.
    """
    by_norm: Dict[str, Dict[str, str]] = {}
    by_last: Dict[str, List[Dict[str, str]]] = {}
    team_rosters: Dict[str, List[str]] = {}
    source = "none"

    def _alias_team(t: str) -> str:
        tu = str(t or "").strip().upper()
        if tu in ("RMA", "REAL MADRID", "REA"):
            return str(away_short or "REA").upper() if "REAL" in str(away_team or "").upper() or str(away_short or "").upper() in ("REA", "RMA") else "REA"
        if tu in ("BAR", "FCB", "BARCELONA", "FC BARCELONA"):
            return str(home_short or "BAR").upper() if "BARC" in str(home_team or "").upper() or str(home_short or "").upper() == "BAR" else "BAR"
        return tu

    def _register(name: str, team_code: str) -> None:
        nm = str(name or "").strip()
        tc = str(team_code or "").strip().upper()
        if not nm or not tc:
            return
        nk = _norm_roster_ascii(nm)
        entry = {"name": nm, "team": tc}
        by_norm[nk] = entry
        parts = [p for p in nk.split() if len(p) >= 3]
        if parts:
            last = parts[-1]
            by_last.setdefault(last, []).append(entry)
        team_rosters.setdefault(tc, [])
        if nm not in team_rosters[tc]:
            team_rosters[tc].append(nm)

    ws_p = Path(whoscored_path) if whoscored_path else None
    if ws_p is not None and ws_p.is_file():
        try:
            ws = json.loads(ws_p.read_text(encoding="utf-8"))
            h_short = str(home_short or (ws.get("home") or {}).get("name", "HOM")[:3]).upper()
            a_short = str(away_short or (ws.get("away") or {}).get("name", "AWY")[:3]).upper()
            for side_key, t_code in (("home", h_short), ("away", a_short)):
                for pl in ((ws.get(side_key) or {}).get("players") or []):
                    if pl.get("name"):
                        _register(str(pl["name"]), t_code)
            if by_norm:
                source = f"whoscored:{ws_p.name}"
        except Exception as exc:
            logger.warning("[RosterAllowlist] Could not parse WhoScored %s: %s", ws_p, exc)

    if not by_norm:
        cand_p = Path(canonical_roster_path) if canonical_roster_path else None
        if cand_p is None:
            pair = {_norm_roster_ascii(home_team), _norm_roster_ascii(away_team), _norm_roster_ascii(home_short), _norm_roster_ascii(away_short)}
            if any("barc" in x or x == "bar" for x in pair) and any("madrid" in x or x in ("rea", "rma") for x in pair):
                repo_root = Path(__file__).resolve().parent.parent
                default_can = repo_root / "test_data" / "canonical_el_clasico_roster.json"
                if default_can.is_file():
                    cand_p = default_can
        if cand_p is not None and cand_p.is_file():
            try:
                cr = json.loads(cand_p.read_text(encoding="utf-8"))
                for side_key, fallback_code in (("home_team", home_short), ("away_team", away_short)):
                    t_obj = cr.get(side_key) or {}
                    tc = _alias_team(str(t_obj.get("short_name") or fallback_code))
                    for grp in ("starting_xi", "substitutes"):
                        for pl in (t_obj.get(grp) or []):
                            if pl.get("name"):
                                _register(str(pl["name"]), tc)
                    for sub in (t_obj.get("substitutions") or []):
                        if sub.get("player_in"):
                            _register(str(sub["player_in"]), tc)
                if by_norm:
                    source = f"canonical:{cand_p.name}"
            except Exception as exc:
                logger.warning("[RosterAllowlist] Could not parse canonical roster %s: %s", cand_p, exc)

    return {
        "enforced": bool(by_norm),
        "source": source,
        "by_norm_name": by_norm,
        "by_last_name": by_last,
        "team_rosters": team_rosters,
    }


def _infer_side_from_position(pos: str) -> str:
    pu = str(pos or "").strip().upper()
    if pu in ("LB", "DL", "LWB", "LW", "LM", "AML", "FWL", "DML"):
        return "left"
    if pu in ("RB", "DR", "RWB", "RW", "RM", "AMR", "FWR", "DMR"):
        return "right"
    return "center"


def load_active_xi_for_minute(
    lineup_json_path: Optional[Path | str],
    match_minute: int,
    home_short: str = "",
    away_short: str = "",
) -> Dict[str, Any]:
    """
    HARD-LOCKS the closed Active-XI player allowlist for `match_minute` strictly from a real
    match lineup JSON (`1.0_match_lineup_active_xi` OR `whoscored_raw_*.json`).
    Raises FileNotFoundError/ValueError loudly if missing or malformed — NEVER silently
    falls back to stale rosters or lets Gemini guess player names from memory!
    """
    if not lineup_json_path:
        raise FileNotFoundError(
            "Active-XI match lineup JSON is REQUIRED before any player name can be used. "
            "Pass --lineup-json / lineup_json_path pointing to the real match lineup or WhoScored JSON."
        )
    lp = Path(lineup_json_path)
    if not lp.is_file():
        raise FileNotFoundError(
            f"Active-XI match lineup JSON not found at '{lp}'. "
            "Provide the real match lineup / WhoScored JSON before rendering."
        )

    raw = json.loads(lp.read_text(encoding="utf-8"))
    m_min = int(match_minute)
    active_by_team: Dict[str, List[Dict[str, Any]]] = {}
    by_norm: Dict[str, Dict[str, Any]] = {}
    by_last: Dict[str, List[Dict[str, Any]]] = {}
    team_rosters: Dict[str, List[str]] = {}
    all_known_out_of_xi: Set[str] = set()

    def _norm_team_code(raw_code: str, fallback: str) -> str:
        cu = str(raw_code or fallback or "").strip().upper()
        if cu == "RMA":
            return str(away_short or "REA").upper() if str(away_short or "").upper() in ("REA", "RMA") else "REA"
        return cu[:3]

    def _add_active(entry: Dict[str, Any]) -> None:
        nm = str(entry["name"]).strip()
        tc = str(entry["team"]).strip().upper()
        nk = _norm_roster_ascii(nm)
        active_by_team.setdefault(tc, []).append(entry)
        by_norm[nk] = entry
        parts = [p for p in nk.split() if len(p) >= 3]
        if parts:
            by_last.setdefault(parts[-1], []).append(entry)
        team_rosters.setdefault(tc, [])
        if nm not in team_rosters[tc]:
            team_rosters[tc].append(nm)

    if isinstance(raw.get("home_team"), dict) and isinstance(raw.get("away_team"), dict):
        # Schema: 1.0_match_lineup_active_xi / match lineup JSON
        for side_key, fb_code in (("home_team", home_short or "HOM"), ("away_team", away_short or "AWY")):
            t_obj = raw[side_key]
            tc = _norm_team_code(str(t_obj.get("short_name") or fb_code), fb_code)
            current: Dict[str, Dict[str, Any]] = {}
            for pl in (t_obj.get("starting_xi") or []):
                nm = str(pl.get("name") or "").strip()
                if not nm:
                    continue
                pos = str(pl.get("position") or pl.get("role") or "MF").strip().upper()
                side = str(pl.get("side") or _infer_side_from_position(pos)).strip().lower()
                is_gk = bool(pl.get("is_gk") or pos == "GK")
                current[_norm_roster_ascii(nm)] = {
                    "name": nm,
                    "shirt_number": int(pl.get("shirt_number") or pl.get("number") or 0),
                    "position": pos,
                    "side": side,
                    "is_gk": is_gk,
                    "team": tc,
                }
            for sub in (t_obj.get("substitutions") or []):
                sub_m = int(sub.get("minute") or 999)
                p_out = str(sub.get("player_out") or "").strip()
                p_in = str(sub.get("player_in") or "").strip()
                if sub_m <= m_min:
                    if p_out:
                        current.pop(_norm_roster_ascii(p_out), None)
                        all_known_out_of_xi.add(_norm_roster_ascii(p_out))
                    if p_in:
                        pos_in = str(sub.get("in_position") or sub.get("in_role") or "MF").strip().upper()
                        side_in = str(sub.get("in_side") or _infer_side_from_position(pos_in)).strip().lower()
                        current[_norm_roster_ascii(p_in)] = {
                            "name": p_in,
                            "shirt_number": int(sub.get("in_number") or 0),
                            "position": pos_in,
                            "side": side_in,
                            "is_gk": bool(pos_in == "GK"),
                            "team": tc,
                        }
                else:
                    if p_in:
                        all_known_out_of_xi.add(_norm_roster_ascii(p_in))
            for ent in current.values():
                _add_active(ent)
    elif isinstance(raw.get("home"), dict) and isinstance(raw.get("away"), dict):
        # Schema: WhoScored raw match JSON
        for side_key, fb_code in (("home", home_short or "HOM"), ("away", away_short or "AWY")):
            t_obj = raw[side_key]
            tc = _norm_team_code(str(fb_code or str(t_obj.get("name") or "")[:3]), fb_code)
            for pl in (t_obj.get("players") or []):
                nm = str(pl.get("name") or "").strip()
                if not nm:
                    continue
                is_starter = bool(pl.get("isFirstEleven"))
                sub_in = pl.get("subbedInExpandedMinute")
                sub_out = pl.get("subbedOutExpandedMinute")
                on_pitch = False
                if is_starter:
                    on_pitch = (sub_out is None) or (float(sub_out) > float(m_min))
                elif sub_in is not None:
                    on_pitch = (float(sub_in) <= float(m_min)) and ((sub_out is None) or (float(sub_out) > float(m_min)))
                if not on_pitch:
                    all_known_out_of_xi.add(_norm_roster_ascii(nm))
                    continue
                pos = str(pl.get("position") or "MF").strip().upper()
                _add_active({
                    "name": nm,
                    "shirt_number": int(pl.get("shirtNo") or 0),
                    "position": pos,
                    "side": _infer_side_from_position(pos),
                    "is_gk": bool(pos == "GK"),
                    "team": tc,
                })
    else:
        raise ValueError(f"Unrecognized match lineup JSON schema in '{lp}'")

    if len(by_norm) < 10:
        raise ValueError(f"Active-XI lineup JSON '{lp}' yielded only {len(by_norm)} active players at minute {m_min}' (expected ~22)")

    return {
        "enforced": True,
        "active_xi_locked": True,
        "source": f"active_xi:{lp.name}",
        "source_path": str(lp),
        "match_minute": m_min,
        "active_xi_by_team": active_by_team,
        "by_norm_name": by_norm,
        "by_last_name": by_last,
        "team_rosters": team_rosters,
        "out_of_xi_norm": sorted(all_known_out_of_xi - set(by_norm.keys())),
    }


def check_player_position_and_gk_sanity(
    player_meta: Optional[Dict[str, Any]],
    x_pct: Optional[float] = None,
    y_pct: Optional[float] = None,
    attack_dir_x: float = 1.0,
    is_outfield_action: bool = True,
) -> Tuple[bool, Optional[str]]:
    """
    Positional & Goalkeeper Sanity Check:
      1. NEVER attach a goalkeeper's name to an outfield midfield/attacking action or a track
         outside their own penalty-box third (`x_pct > 26%` when attacking +X, `< 74%` when -X).
      2. NEVER attach a dedicated left-side player (`LB`/`LW`/`LM`) to a far right-wing track,
         or a dedicated right-side player (`RB`/`RW`/`RM`) to a far left-wing track!
         (Left-to-right attack: top touchline `y < 36%` = team's LEFT flank, bottom `y > 64%` = RIGHT flank;
          right-to-left attack: inverted.)
    """
    if not isinstance(player_meta, dict):
        return True, None
    pos = str(player_meta.get("position") or "").strip().upper()
    is_gk = bool(player_meta.get("is_gk") or pos == "GK")
    side = str(player_meta.get("side") or _infer_side_from_position(pos)).strip().lower()
    atk_sign = -1.0 if float(attack_dir_x) < 0.0 else 1.0

    if is_gk:
        if x_pct is not None:
            own_box_ok = (float(x_pct) <= 26.0) if atk_sign > 0 else (float(x_pct) >= 74.0)
            if not own_box_ok:
                return False, f"gk_assigned_to_outfield_track(x={float(x_pct):.1f}%)"
        elif is_outfield_action:
            return False, "gk_assigned_to_outfield_action"

    if y_pct is not None and side in ("left", "right"):
        yp = float(y_pct)
        # In broadcast wide camera: attacking left-to-right (+1), team's LEFT flank is top of screen (y < 36%),
        # team's RIGHT flank is bottom of screen (y > 64%). Attacking right-to-left (-1) swaps top/bottom.
        track_flank = "center"
        if atk_sign > 0:
            if yp < 34.0:
                track_flank = "left"
            elif yp > 66.0:
                track_flank = "right"
        else:
            if yp < 34.0:
                track_flank = "right"
            elif yp > 66.0:
                track_flank = "left"
        if track_flank != "center" and track_flank != side:
            return False, f"positional_flank_mismatch({player_meta.get('name')}:{pos}/{side} on {track_flank} wing y={yp:.1f}%)"

    return True, None


_COMMON_NON_PLAYER_PROPER_WORDS = {
    "barcelona", "real", "madrid", "el", "clasico", "la", "liga", "camp", "nou", "bernabeu",
    "minute", "first", "second", "half", "freeze", "goal", "box", "press", "pass", "shot",
    "line", "space", "midfield", "defense", "defence", "attack", "wing", "left", "right",
    "center", "centre", "open", "high", "low", "wide", "deep", "clean", "calm", "sharp",
    "quick", "fast", "one", "two", "three", "four", "five", "the", "a", "an", "if", "as",
    "at", "in", "on", "to", "by", "for", "from", "with", "into", "over", "under", "now",
    "here", "watch", "look", "step", "steps", "cut", "back", "run", "runs", "play", "plays",
    "ball", "pitch", "grass", "penalty", "touchline", "halfway", "third", "channel", "pocket",
    "dilemma", "overload", "winner", "finish", "chance", "big", "break", "trap", "stop",
    "stretch", "key", "fresh", "legs", "precision", "movement", "opening", "carved", "broken",
    "home", "away", "fc", "cf", "bar", "rma", "rea", "hom", "awy", "madrid's", "barcelona's",
    "barca", "barca's", "catalans", "visitors", "hosts", "keeper", "goalkeeper", "striker",
    "winger", "midfielder", "defender", "fullback", "backline", "front", "post", "far", "near",
    "spanish", "european", "tactical", "breakdown", "verdict", "setup", "outcome", "turning",
    "point", "when", "while", "then", "that", "this", "they", "their", "them", "he", "his",
    "it", "its", "instead", "suddenly", "immediately", "forcing", "leaving", "opening", "pulling",
    "dragging", "splitting", "breaking", "bypassing", "exposing", "creating", "creating", "decisive",
    "smart", "calmly", "effortless", "rapid", "instant", "direct", "vertical", "central", "narrow",
    "compact", "flat", "tight", "free", "unmarked", "isolated", "outnumbered", "caught", "trapped",
}


def find_out_of_active_xi_names_in_text(
    text: str,
    active_xi_allowlist: Optional[Dict[str, Any]],
) -> List[str]:
    """
    Audits narration/VO/Outro text against a locked Active-XI allowlist:
      1. Explicitly rejects any known bench/subbed-off/ex-player name in `out_of_xi_norm`
         or common historical non-XI footballers (e.g. 'Iñaki Peña', 'Lewandowski', 'Balde' at 24').
      2. Flags any mid-sentence capitalized proper-name span (`[A-Z][a-z]+`) that is NOT in
         `active_xi_allowlist` and not a standard English/football word.
    """
    if not active_xi_allowlist or not active_xi_allowlist.get("active_xi_locked"):
        return []
    txt = str(text or "").strip()
    if not txt:
        return []
    import re as _re

    by_norm = dict(active_xi_allowlist.get("by_norm_name") or {})
    by_last = dict(active_xi_allowlist.get("by_last_name") or {})
    if not by_norm:
        # Hydrate directly from compact serialized `active_xi_by_team` or `team_rosters`
        for tm_k, pl_list in (active_xi_allowlist.get("active_xi_by_team") or {}).items():
            for pl_d in (pl_list or []):
                if isinstance(pl_d, dict) and pl_d.get("name"):
                    nk_d = _norm_roster_ascii(pl_d["name"])
                    by_norm[nk_d] = pl_d
                    pts_d = [p for p in nk_d.split() if len(p) >= 3]
                    if pts_d:
                        by_last.setdefault(pts_d[-1], []).append(pl_d)
        for tm_k, nm_list in (active_xi_allowlist.get("team_rosters") or {}).items():
            for nm_s in (nm_list or []):
                if nm_s:
                    nk_s = _norm_roster_ascii(nm_s)
                    if nk_s not in by_norm:
                        by_norm[nk_s] = {"name": str(nm_s), "team": str(tm_k)}
                    pts_s = [p for p in nk_s.split() if len(p) >= 3]
                    if pts_s:
                        by_last.setdefault(pts_s[-1], []).append(by_norm[nk_s])
    valid_tokens: Set[str] = set()
    for nk in by_norm.keys():
        for tok in nk.split():
            if len(tok) >= 2:
                valid_tokens.add(tok)
    for lk in by_last.keys():
        valid_tokens.add(lk)

    norm_txt = _norm_roster_ascii(txt)
    violations: List[str] = []

    # 1) Explicit check against known out-of-XI players (e.g. subs not yet on pitch like Balde at 24'!)
    for out_nm in (active_xi_allowlist.get("out_of_xi_norm") or []):
        parts_o = [p for p in str(out_nm).split() if len(p) >= 3]
        if out_nm and _re.search(rf"(?<!\w){_re.escape(out_nm)}(?!\w)", norm_txt):
            violations.append(f"not_in_active_xi:{out_nm}")
        elif parts_o and parts_o[-1] not in valid_tokens:
            if _re.search(rf"(?<!\w){_re.escape(parts_o[-1])}(?:'s)?(?!\w)", norm_txt):
                violations.append(f"not_in_active_xi:{out_nm}")

    # 2) Catch ANY capitalized player-name tokens mid-sentence (or multi-word proper names anywhere) not in Active XI
    # Split into sentences so sentence-initial ordinary English words don't false-positive,
    # while multi-word Capitalized Pairs (e.g. 'Iñaki Peña', 'Robert Lewandowski') ARE caught even at sentence start!
    for m_pair in _re.finditer(r"\b([A-ZÀ-Ý][a-zà-ÿ']+(?:\s+(?:de|da|van|von|del|el))?\s+[A-ZÀ-Ý][a-zà-ÿ']+)\b", txt):
        span = m_pair.group(1)
        ns = _norm_roster_ascii(span)
        toks = [t.rstrip("'s") for t in ns.split() if len(t) >= 2]
        if all(t in _COMMON_NON_PLAYER_PROPER_WORDS or t in valid_tokens for t in toks):
            continue
        if ns not in by_norm:
            violations.append(f"unknown_player_not_in_active_xi:{span}")

    # Mid-sentence single capitalized names (e.g. '... pass to Lewandowski ...')
    for sent in _re.split(r"[.!?—–\n]+", txt):
        words_s = _re.findall(r"[A-Za-zÀ-ÿ']+", sent.strip())
        for w_s in words_s[1:]:
            if len(w_s) >= 3 and w_s[0].isupper() and any(ch.islower() for ch in w_s[1:]):
                nw = _norm_roster_ascii(w_s).replace("'s", "")
                if nw in _COMMON_NON_PLAYER_PROPER_WORDS or nw in valid_tokens:
                    continue
                violations.append(f"unknown_player_not_in_active_xi:{w_s}")

    # Deduplicate preserving order
    return list(dict.fromkeys(violations))


def is_player_in_roster_allowlist(
    player_name: Optional[str],
    team_code: Optional[str],
    allowlist: Optional[Dict[str, Any]],
) -> Tuple[bool, Optional[str]]:
    """
    Validates `(player_name, team_code)` against the match roster allowlist.
    Returns `(True, None)` if valid or if no allowlist is enforced;
    returns `(False, reason)` when player is outside both squads (e.g., `RODRI` in BAR vs REA)
    or assigned to the wrong club!
    """
    if not allowlist or not allowlist.get("enforced"):
        return True, None
    nm = str(player_name or "").strip()
    if not nm:
        return True, None
    nk = _norm_roster_ascii(nm)
    by_norm = allowlist.get("by_norm_name") or {}
    by_last = allowlist.get("by_last_name") or {}

    matched: Optional[Dict[str, str]] = by_norm.get(nk)
    if matched is None:
        parts = [p for p in nk.split() if len(p) >= 3]
        if parts:
            cands = by_last.get(parts[-1]) or []
            if len(cands) == 1:
                matched = cands[0]
            elif len(cands) > 1 and team_code:
                tc_u = str(team_code).strip().upper()
                for c in cands:
                    if c["team"] == tc_u:
                        matched = c
                        break

    if matched is None:
        return False, f"player_not_in_match_roster:{nm}"

    if team_code:
        tc_u = str(team_code).strip().upper()
        if tc_u in ("RMA", "REA") and matched["team"] in ("RMA", "REA"):
            return True, None
        if tc_u != matched["team"]:
            return False, f"roster_team_mismatch:{nm}({tc_u}!={matched['team']})"
    return True, None


def _sample_torso_hsv_signature(
    frame_bgr: np.ndarray,
    bbox: Sequence[float],
) -> Dict[str, Any]:
    """Samples non-green torso pixels inside `bbox` to classify light/white, dark, or referee kit."""
    h_img, w_img = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    bw = max(4.0, x2 - x1)
    bh = max(8.0, y2 - y1)
    tx1 = max(0, int(round(x1 + 0.24 * bw)))
    tx2 = min(w_img, int(round(x1 + 0.76 * bw)))
    ty1 = max(0, int(round(y1 + 0.18 * bh)))
    ty2 = min(h_img, int(round(y1 + 0.52 * bh)))
    crop = frame_bgr[ty1:ty2, tx1:tx2]
    if crop.size == 0:
        return {"valid": False, "is_referee": False, "white_frac": 0.0, "dark_frac": 0.0, "cyan_frac": 0.0, "neon_frac": 0.0, "med_hsv": [0.0, 0.0, 0.0]}

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h_c, s_c, v_c = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    # Exclude green turf background
    non_green = ~((h_c >= 28) & (h_c <= 92) & (s_c >= 42) & (v_c >= 35))
    if int(np.count_nonzero(non_green)) < 10:
        return {"valid": False, "is_referee": False, "white_frac": 0.0, "dark_frac": 0.0, "cyan_frac": 0.0, "neon_frac": 0.0, "med_hsv": [0.0, 0.0, 0.0]}

    hn, sn, vn = h_c[non_green], s_c[non_green], v_c[non_green]
    cyan_frac = float(np.mean((hn >= 82) & (hn <= 114) & (sn >= 58) & (vn >= 100)))
    neon_frac = float(np.mean((hn >= 22) & (hn <= 42) & (sn >= 115) & (vn >= 150)))
    white_frac = float(np.mean((sn <= 58) & (vn >= 155)))
    dark_frac = float(np.mean(vn <= 115))
    med_hsv = [float(np.median(hn)), float(np.median(sn)), float(np.median(vn))]
    is_ref = bool(cyan_frac >= 0.22 or neon_frac >= 0.28)
    return {
        "valid": True,
        "is_referee": is_ref,
        "white_frac": round(white_frac, 4),
        "dark_frac": round(dark_frac, 4),
        "cyan_frac": round(cyan_frac, 4),
        "neon_frac": round(neon_frac, 4),
        "med_hsv": [round(v, 1) for v in med_hsv],
    }


def infer_team_kit_lightness_map(
    frame_bgr: np.ndarray,
    snapshot_players: Sequence[Dict[str, Any]],
) -> Dict[str, str]:
    """
    Dynamically infers which team wears the LIGHT/WHITE kit vs DARK kit in `frame_bgr`
    from median non-referee torso signatures (zero hardcoded club colors!).
    Returns e.g. `{'REA': 'LIGHT', 'BAR': 'DARK'}` when the two teams clearly separate.
    """
    by_team: Dict[str, List[float]] = {}
    for sp in snapshot_players:
        tm = str(sp.get("team") or "").strip().upper()
        if not tm or tm in ("REF", "REFEREE", "OFFICIAL") or sp.get("is_gk"):
            continue
        bbox = sp.get("bbox")
        if not (isinstance(bbox, (list, tuple)) and len(bbox) == 4):
            px = sp.get("px")
            if isinstance(px, (list, tuple)) and len(px) >= 2:
                bbox = [float(px[0]) - 18.0, float(px[1]) - 72.0, float(px[0]) + 18.0, float(px[1])]
            else:
                continue
        sig = _sample_torso_hsv_signature(frame_bgr, bbox)
        if sig["valid"] and not sig["is_referee"]:
            by_team.setdefault(tm, []).append(sig["white_frac"])
    if len(by_team) < 2:
        return {}
    medians = {tm: float(np.median(vals)) for tm, vals in by_team.items() if vals}
    teams_sorted = sorted(medians.items(), key=lambda kv: -kv[1])
    if len(teams_sorted) >= 2 and (teams_sorted[0][1] - teams_sorted[-1][1]) >= 0.18:
        return {teams_sorted[0][0]: "LIGHT", teams_sorted[-1][0]: "DARK"}
    return {}


def verify_track_kit_color_and_referee(
    frame_bgr: np.ndarray,
    bbox: Sequence[float],
    expected_team: Optional[str],
    team_kit_map: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """
    Verifies a track's torso jersey color on `frame_bgr`:
      1. Detects and excludes the referee color cluster (cyan/light-blue, neon yellow/lime).
      2. When `team_kit_map` distinguishes LIGHT vs DARK teams (e.g., white vs dark blue/red),
         verifies the track's jersey matches `expected_team`'s kit polarity — preventing a
         Barcelona player like `CUBARSÍ` from EVER attaching to a white-kit Real Madrid track!
    """
    sig = _sample_torso_hsv_signature(frame_bgr, bbox)
    if not sig["valid"]:
        return {"is_referee": False, "matches_team": True, "detected_kit": "UNKNOWN", "reason": "crop_empty"}

    if sig["is_referee"]:
        return {
            "is_referee": True,
            "matches_team": False,
            "detected_kit": "REF",
            "reason": f"referee_kit_detected(cyan={sig['cyan_frac']:.2f},neon={sig['neon_frac']:.2f})",
        }

    detected_kit = "LIGHT" if sig["white_frac"] >= 0.34 else ("DARK" if sig["white_frac"] <= 0.16 else "MID")
    exp_u = str(expected_team or "").strip().upper()
    expected_pol = (team_kit_map or {}).get(exp_u)
    if expected_pol and detected_kit in ("LIGHT", "DARK") and detected_kit != expected_pol:
        return {
            "is_referee": False,
            "matches_team": False,
            "detected_kit": detected_kit,
            "reason": f"kit_color_team_mismatch(expected={exp_u}:{expected_pol},detected={detected_kit},white_frac={sig['white_frac']:.2f})",
        }
    return {"is_referee": False, "matches_team": True, "detected_kit": detected_kit, "reason": "ok"}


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
