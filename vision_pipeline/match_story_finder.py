"""
Data-First Match Intelligence & Tactical Story Finder (Milestone B2).

Mines a full 90-minute WhoScored raw JSON BEFORE running CV tracking to produce:
  1. `compute_match_player_profiles`: per-player pass accuracy, progressive passes,
     turnovers, long balls attempted & lost (`"3/9 long balls lost (33%)"`), pressing
     recoveries, normalized `12x8` 2D Heatmap grid, and 2D Pass Map vectors.
  2. `find_tactical_stories`: continuous `15-45s` event chains with clear narrative arcs
     (`turnover_counter_attack`, `press_forced_long_ball`, `progressive_buildup_switch`)
     and 1-2 attached 4-second `"Receipt Clip"` timestamps from elsewhere in the match.
  3. `scan_uncut_wide_shot` / `select_verified_stories`: reuses `SceneCutGuard` to verify
     `0` camera cuts and `turf_ratio >= 0.35`, trimming cleanly to the longest unbroken
     wide shot or falling back to the #2 ranked story.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from vision_pipeline.scene_cut_guard import SceneCutGuard, compute_green_turf_ratio

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("vision_pipeline.match_story_finder")

_GRID_COLS = 12
_GRID_ROWS = 8
_SHOT_TYPES = {"SavedShot", "MissedShots", "ShotOnPost", "Goal"}
_RESTART_QUALS = {"CornerTaken", "GoalKick", "ThrowIn", "ThrowinSetPiece"}


def _fmt_clock(sec: float) -> str:
    s = max(0, int(round(sec)))
    return f"{s // 60:02d}:{s % 60:02d}"


def _ev_sec(ev: Dict[str, Any]) -> float:
    return float(int(ev.get("minute") or 0) * 60 + int(ev.get("second") or 0))


def _ev_quals(ev: Dict[str, Any]) -> set[str]:
    return {
        str(q.get("type", {}).get("displayName", ""))
        for q in (ev.get("qualifiers") or [])
        if isinstance(q, dict)
    }


def _bin_xy(x: float, y: float, cols: int = _GRID_COLS, rows: int = _GRID_ROWS) -> Tuple[int, int]:
    cx = max(0, min(cols - 1, int((max(0.0, min(100.0, float(x))) / 100.0) * cols)))
    # Invert y so row 0 is top touchline (WhoScored y=100) and row 7 is bottom touchline (y=0)
    ry = max(0, min(rows - 1, int(((100.0 - max(0.0, min(100.0, float(y)))) / 100.0) * rows)))
    return ry, cx


def _is_progressive_pass(ev: Dict[str, Any], quals: set[str], outcome: str) -> bool:
    if outcome != "Successful":
        return False
    x, end_x = ev.get("x"), ev.get("endX")
    if x is None or end_x is None:
        return False
    dx = float(end_x) - float(x)
    if dx >= 10.0:
        return True
    if float(end_x) >= 66.7 and dx >= 6.0:
        return True
    if "Throughball" in quals and dx >= 5.0:
        return True
    return False


def compute_match_player_profiles(ws_json_path: Path | Dict[str, Any]) -> Dict[str, Any]:
    """
    Computes full 90-minute player stat profiles, normalized `12x8` heatmaps, and
    2D pass-map vectors dynamically from `whoscored_raw_*.json` (zero hardcoded rosters).
    """
    raw = (
        json.loads(Path(ws_json_path).read_text(encoding="utf-8"))
        if not isinstance(ws_json_path, dict)
        else ws_json_path
    )
    pmap = {int(k): str(v) for k, v in (raw.get("playerIdNameDictionary") or {}).items()}

    team_meta: Dict[int, Dict[str, Any]] = {}
    player_meta: Dict[int, Dict[str, Any]] = {}
    for side in ("home", "away"):
        t = raw[side]
        tid = int(t["teamId"])
        tname = str(t.get("name", side.title()))
        tshort = tname[:3].upper()
        scores_obj = t.get("scores") or {}
        team_meta[tid] = {
            "team_id": tid,
            "name": tname,
            "short": tshort,
            "side": side,
            "goals_fulltime": int(scores_obj.get("fulltime", scores_obj.get("running", 0)) or 0),
            "goals_halftime": int(scores_obj.get("halftime", 0) or 0),
        }
        for p in t.get("players", []):
            pid = p.get("playerId")
            if pid is None:
                continue
            pid_i = int(pid)
            player_meta[pid_i] = {
                "player_id": pid_i,
                "name": str(p.get("name") or pmap.get(pid_i, "Unknown")),
                "shirt_no": p.get("shirtNo"),
                "position": str(p.get("position", "?")),
                "team_id": tid,
                "team_name": tname,
                "team_short": tshort,
                "side": side,
                "is_starter": bool(p.get("isFirstEleven")),
            }

    stats_by_pid: Dict[int, Dict[str, Any]] = {}
    heat_grids: Dict[int, np.ndarray] = {}
    pass_maps: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    receipt_events: Dict[int, Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))

    def _ensure(pid_i: int, team_id_fallback: int) -> Dict[str, Any]:
        if pid_i not in stats_by_pid:
            pm = player_meta.get(pid_i)
            tm = team_meta.get(pm["team_id"] if pm else team_id_fallback, {"name": "?", "short": "?", "side": "home"})
            stats_by_pid[pid_i] = {
                "player_id": pid_i,
                "name": pm["name"] if pm else pmap.get(pid_i, f"Player {pid_i}"),
                "shirt_no": pm.get("shirt_no") if pm else None,
                "position": pm.get("position", "?") if pm else "?",
                "team_name": tm["name"],
                "team_short": tm["short"],
                "side": tm["side"],
                "is_starter": bool(pm.get("is_starter", False)) if pm else False,
                "touches": 0,
                "passes_attempted": 0,
                "passes_completed": 0,
                "progressive_passes": 0,
                "key_passes": 0,
                "through_balls": 0,
                "long_balls_attempted": 0,
                "long_balls_completed": 0,
                "long_balls_lost": 0,
                "turnovers": 0,
                "dispossessed_count": 0,
                "pressing_recoveries": 0,
                "tackles_won": 0,
                "interceptions": 0,
                "shots": 0,
                "shots_on_target": 0,
                "goals": 0,
                "gk_saves": 0,
                "aerials_won": 0,
                "aerials_lost": 0,
                "fouls_committed": 0,
                "yellow_cards": 0,
                "red_cards": 0,
            }
            heat_grids[pid_i] = np.zeros((_GRID_ROWS, _GRID_COLS), dtype=np.float32)
        return stats_by_pid[pid_i]

    events = [ev for ev in (raw.get("events") or []) if isinstance(ev, dict)]
    # Exclude penalty shootouts (period 16)
    events = [ev for ev in events if int((ev.get("period") or {}).get("value") or 1) != 16]
    events.sort(key=lambda e: (_ev_sec(e), int(e.get("eventId") or 0)))

    # Pre-index GK Save OppositeRelatedEvent IDs so SavedShot distinguishes true shots-on-target from outfield blocks
    gk_saved_shot_ref_ids: set[int] = set()
    for ev in events:
        if str((ev.get("type") or {}).get("displayName", "")) == "Save":
            qmap = {str((q.get("type") or {}).get("displayName", "")): q.get("value") for q in (ev.get("qualifiers") or []) if isinstance(q, dict)}
            pid_s = int(ev["playerId"]) if ev.get("playerId") is not None else -1
            is_gk_s = (
                str(player_meta.get(pid_s, {}).get("position", "")).upper() == "GK"
                or "KeeperSaveInTheBox" in qmap
                or "KeeperSaveObox" in qmap
                or "Hands" in qmap
            )
            if is_gk_s and qmap.get("OppositeRelatedEvent") is not None:
                try:
                    gk_saved_shot_ref_ids.add(int(qmap["OppositeRelatedEvent"]))
                except Exception:
                    pass

    for ev in events:
        pid_raw = ev.get("playerId")
        tid_raw = ev.get("teamId")
        if pid_raw is None or tid_raw is None:
            continue
        pid = int(pid_raw)
        tid = int(tid_raw)
        if tid not in team_meta:
            continue
        st = _ensure(pid, tid)
        ev_type = str((ev.get("type") or {}).get("displayName", ""))
        outcome = str((ev.get("outcomeType") or {}).get("displayName", ""))
        quals = _ev_quals(ev)
        t_sec = _ev_sec(ev)
        clk = _fmt_clock(t_sec)
        x, y = ev.get("x"), ev.get("y")
        ex, ey = ev.get("endX"), ev.get("endY")

        if ev.get("isTouch") and x is not None and y is not None:
            st["touches"] += 1
            ry, cx = _bin_xy(float(x), float(y))
            heat_grids[pid][ry, cx] += 1.0

        ev_stamp = {
            "event_id": ev.get("eventId"),
            "t_sec": round(t_sec, 1),
            "clock": clk,
            "type": ev_type,
            "outcome": outcome,
            "start_sec": round(max(0.0, t_sec - 2.0), 1),
            "end_sec": round(t_sec + 2.0, 1),
            "duration_sec": 4.0,
        }

        if ev_type == "Pass":
            st["passes_attempted"] += 1
            is_ok = outcome == "Successful"
            is_long = "Longball" in quals
            is_prog = _is_progressive_pass(ev, quals, outcome)
            if is_ok:
                st["passes_completed"] += 1
            else:
                st["turnovers"] += 1
                receipt_events[pid]["turnover"].append(ev_stamp)
            if is_prog:
                st["progressive_passes"] += 1
                receipt_events[pid]["progressive_pass"].append(ev_stamp)
            if "KeyPass" in quals:
                st["key_passes"] += 1
                receipt_events[pid]["key_pass"].append(ev_stamp)
            if "Throughball" in quals:
                st["through_balls"] += 1
            if is_long:
                st["long_balls_attempted"] += 1
                if is_ok:
                    st["long_balls_completed"] += 1
                else:
                    st["long_balls_lost"] += 1
                    receipt_events[pid]["long_ball_lost"].append(ev_stamp)
            if x is not None and y is not None and ex is not None and ey is not None:
                pass_maps[pid].append({
                    "x": round(float(x), 1),
                    "y": round(float(y), 1),
                    "endX": round(float(ex), 1),
                    "endY": round(float(ey), 1),
                    "outcome": outcome,
                    "is_long_ball": is_long,
                    "is_progressive": is_prog,
                    "t_sec": round(t_sec, 1),
                    "clock": clk,
                })

        elif ev_type == "Dispossessed":
            st["dispossessed_count"] += 1
            st["turnovers"] += 1
            receipt_events[pid]["turnover"].append(ev_stamp)

        elif ev_type in ("TakeOn", "BallTouch") and outcome == "Unsuccessful":
            st["turnovers"] += 1
            receipt_events[pid]["turnover"].append(ev_stamp)

        elif ev_type == "BallRecovery":
            st["pressing_recoveries"] += 1
            receipt_events[pid]["pressing_recovery"].append(ev_stamp)

        elif ev_type == "Tackle" and outcome == "Successful":
            st["tackles_won"] += 1
            st["pressing_recoveries"] += 1
            receipt_events[pid]["pressing_recovery"].append(ev_stamp)

        elif ev_type == "Interception":
            st["interceptions"] += 1
            st["pressing_recoveries"] += 1
            receipt_events[pid]["pressing_recovery"].append(ev_stamp)

        elif ev_type in _SHOT_TYPES:
            st["shots"] += 1
            if ev_type == "Goal" and "OwnGoal" not in quals:
                st["goals"] += 1
                st["shots_on_target"] += 1
            elif ev_type == "SavedShot":
                ev_id_i = int(ev.get("eventId") or -1)
                bx_val = None
                for q in (ev.get("qualifiers") or []):
                    if isinstance(q, dict) and str((q.get("type") or {}).get("displayName", "")) == "BlockedX":
                        try:
                            bx_val = float(q.get("value"))
                        except Exception:
                            bx_val = None
                if ev_id_i in gk_saved_shot_ref_ids or (not gk_saved_shot_ref_ids and (bx_val is None or bx_val >= 94.0)):
                    st["shots_on_target"] += 1
            receipt_events[pid]["shot"].append(ev_stamp)

        elif ev_type == "Save":
            is_gk_save = (
                str(st.get("position", "")).upper() == "GK"
                or "KeeperSaveInTheBox" in quals
                or "KeeperSaveObox" in quals
                or "Hands" in quals
            )
            if is_gk_save:
                st["gk_saves"] += 1

        elif ev_type == "Aerial":
            if outcome == "Successful":
                st["aerials_won"] += 1
            else:
                st["aerials_lost"] += 1

        elif ev_type == "Foul":
            # In WhoScored, outcomeType == "Unsuccessful" marks the fouling player/team
            if outcome == "Unsuccessful":
                st["fouls_committed"] += 1

        elif ev_type == "Card":
            if "Red" in quals or "SecondYellow" in quals:
                st["red_cards"] += 1
            elif "Yellow" in quals:
                st["yellow_cards"] += 1

    profiles: Dict[str, Dict[str, Any]] = {}
    for pid, st in sorted(stats_by_pid.items(), key=lambda kv: (kv[1]["team_short"], -kv[1]["touches"])):
        p_att = st["passes_attempted"]
        lb_att = st["long_balls_attempted"]
        lb_lost = st["long_balls_lost"]
        pass_acc = round(100.0 * st["passes_completed"] / float(p_att), 1) if p_att > 0 else 0.0
        lb_loss_pct = round(100.0 * lb_lost / float(lb_att), 1) if lb_att > 0 else 0.0
        lb_summary = f"{lb_lost}/{lb_att} long balls lost ({int(round(lb_loss_pct))}%)" if lb_att > 0 else "0/0 long balls lost (0%)"

        grid = heat_grids[pid]
        gmax = float(grid.max())
        norm_grid = (grid / gmax) if gmax > 0.0 else grid

        # Store crisp, stat-backed receipt candidates
        receipt_buckets = {k: v for k, v in receipt_events[pid].items() if v}
        profiles[str(pid)] = {
            **st,
            "pass_accuracy_pct": pass_acc,
            "long_ball_loss_pct": lb_loss_pct,
            "long_ball_summary": lb_summary,
            "heatmap_12x8": [[round(float(val), 3) for val in row] for row in norm_grid],
            "pass_map": pass_maps[pid],
            "receipt_candidates": receipt_buckets,
        }

    home_meta = next(v for v in team_meta.values() if v["side"] == "home")
    away_meta = next(v for v in team_meta.values() if v["side"] == "away")
    return {
        "home_team": home_meta,
        "away_team": away_meta,
        "total_events_parsed": len(events),
        "players_count": len(profiles),
        "players": profiles,
    }


def _build_receipt_clips(
    featured_pids: Sequence[int],
    profiles_map: Dict[str, Dict[str, Any]],
    story_start_sec: float,
    story_end_sec: float,
    max_receipts: int = 2,
) -> List[Dict[str, Any]]:
    """Attaches 1-2 short 4-second receipt clips from elsewhere in the match backing a player's standout stat."""
    receipts: List[Dict[str, Any]] = []
    used_times: List[float] = []

    def _overlaps_story(t_s: float) -> bool:
        return (story_start_sec - 4.0) <= t_s <= (story_end_sec + 4.0)

    def _too_close(t_s: float) -> bool:
        return any(abs(t_s - ut) < 8.0 for ut in used_times)

    for pid in featured_pids:
        if len(receipts) >= max_receipts:
            break
        prof = profiles_map.get(str(pid))
        if not prof:
            continue
        cands = prof.get("receipt_candidates") or {}
        # Priority order: standout negative/proof stats first (long balls lost -> turnovers -> recoveries -> progressive)
        checks = []
        if prof["long_balls_lost"] >= 2 and cands.get("long_ball_lost"):
            checks.append(("long_ball_lost", prof["long_ball_summary"], cands["long_ball_lost"]))
        if prof["turnovers"] >= 3 and cands.get("turnover"):
            checks.append(("turnover", f"{prof['turnovers']} turnovers in match", cands["turnover"]))
        if prof["pressing_recoveries"] >= 3 and cands.get("pressing_recovery"):
            checks.append(("pressing_recovery", f"{prof['pressing_recoveries']} pressing recoveries", cands["pressing_recovery"]))
        if prof["progressive_passes"] >= 3 and cands.get("progressive_pass"):
            checks.append(("progressive_pass", f"{prof['progressive_passes']} progressive passes", cands["progressive_pass"]))

        for stat_key, stat_claim, ev_list in checks:
            if len(receipts) >= max_receipts:
                break
            chosen = next(
                (e for e in ev_list if not _overlaps_story(float(e["t_sec"])) and not _too_close(float(e["t_sec"]))),
                None,
            )
            if chosen is None:
                continue
            used_times.append(float(chosen["t_sec"]))
            receipts.append({
                "player_id": int(pid),
                "player_name": prof["name"],
                "team_short": prof["team_short"],
                "shirt_no": prof.get("shirt_no"),
                "stat_key": stat_key,
                "stat_claim": stat_claim,
                "clock": chosen["clock"],
                "event_type": chosen["type"],
                "outcome": chosen["outcome"],
                "start_sec": chosen["start_sec"],
                "end_sec": chosen["end_sec"],
                "duration_sec": 4.0,
            })
            break
    return receipts


def find_tactical_stories(
    ws_json_path: Path | Dict[str, Any],
    profiles: Optional[Dict[str, Any]] = None,
    focus_window_sec: Optional[Tuple[float, float]] = None,
    max_stories: int = 5,
    min_chain_sec: float = 15.0,
    max_chain_sec: float = 45.0,
) -> List[Dict[str, Any]]:
    """
    Mines continuous `15-45s` WhoScored event chains with coherent tactical narrative arcs
    and attaches 1-2 short 4-second receipt clips backing featured players' standout stats.
    """
    raw = (
        json.loads(Path(ws_json_path).read_text(encoding="utf-8"))
        if not isinstance(ws_json_path, dict)
        else ws_json_path
    )
    prof_bundle = profiles if profiles is not None else compute_match_player_profiles(raw)
    profiles_map = prof_bundle["players"]
    team_shorts = {
        int(prof_bundle["home_team"]["team_id"]): prof_bundle["home_team"]["short"],
        int(prof_bundle["away_team"]["team_id"]): prof_bundle["away_team"]["short"],
    }

    events = [
        ev for ev in (raw.get("events") or [])
        if isinstance(ev, dict)
        and int((ev.get("period") or {}).get("value") or 1) != 16
        and ev.get("isTouch")
        and ev.get("playerId") is not None
        and ev.get("teamId") is not None
        and int(ev["teamId"]) in team_shorts
    ]
    events.sort(key=lambda e: (_ev_sec(e), int(e.get("eventId") or 0)))

    # Segment into continuous 15-45s chains (break on >10s pause or period change)
    chains: List[List[Dict[str, Any]]] = []
    cur: List[Dict[str, Any]] = []
    for ev in events:
        if not cur:
            cur = [ev]
            continue
        prev = cur[-1]
        t_cur, t_prev = _ev_sec(ev), _ev_sec(prev)
        p_cur = int((ev.get("period") or {}).get("value") or 1)
        p_prev = int((prev.get("period") or {}).get("value") or 1)
        span = t_cur - _ev_sec(cur[0])
        if p_cur != p_prev or (t_cur - t_prev) > 10.0 or span > float(max_chain_sec):
            if len(cur) >= 5 and (_ev_sec(cur[-1]) - _ev_sec(cur[0])) >= float(min_chain_sec):
                chains.append(cur)
            cur = [ev]
        else:
            cur.append(ev)
    if len(cur) >= 5 and (_ev_sec(cur[-1]) - _ev_sec(cur[0])) >= float(min_chain_sec):
        chains.append(cur)

    # Also evaluate explicit focus_window_sec as a candidate chain when provided
    if focus_window_sec is not None:
        fw0, fw1 = float(focus_window_sec[0]), float(focus_window_sec[1])
        fw_evs = [ev for ev in events if fw0 <= _ev_sec(ev) <= fw1]
        if len(fw_evs) >= 5:
            chains.append(fw_evs)

    stories: List[Dict[str, Any]] = []
    seen_spans: List[Tuple[float, float]] = []

    for ch in chains:
        s_sec = _ev_sec(ch[0])
        e_sec = _ev_sec(ch[-1])
        dur = max(0.0, e_sec - s_sec)
        if dur < float(min_chain_sec) - 0.5:
            continue
        # Deduplicate near-identical overlapping chains
        if any(abs(s_sec - a) < 10.0 and abs(e_sec - b) < 10.0 for a, b in seen_spans):
            continue

        n_turnovers = 0
        n_recoveries = 0
        n_long_lost = 0
        n_prog = 0
        n_switches = 0
        n_shots = 0
        n_key_passes = 0
        teams_seen = set()
        touch_counts: Dict[int, int] = defaultdict(int)
        key_beats: List[Dict[str, Any]] = []

        for ev in ch:
            pid = int(ev["playerId"])
            tshort = team_shorts[int(ev["teamId"])]
            teams_seen.add(tshort)
            touch_counts[pid] += 1
            ev_type = str((ev.get("type") or {}).get("displayName", ""))
            outcome = str((ev.get("outcomeType") or {}).get("displayName", ""))
            quals = _ev_quals(ev)
            is_switch = (
                ev_type == "Pass"
                and ev.get("y") is not None
                and ev.get("endY") is not None
                and abs(float(ev["endY"]) - float(ev["y"])) >= 30.0
            )
            is_prog = ev_type == "Pass" and _is_progressive_pass(ev, quals, outcome)
            is_lb_lost = ev_type == "Pass" and "Longball" in quals and outcome != "Successful"

            if ev_type == "Dispossessed" or (ev_type in ("Pass", "TakeOn", "BallTouch") and outcome != "Successful"):
                n_turnovers += 1
            if ev_type in ("BallRecovery", "Interception") or (ev_type == "Tackle" and outcome == "Successful"):
                n_recoveries += 1
            if is_lb_lost:
                n_long_lost += 1
            if is_prog:
                n_prog += 1
            if is_switch:
                n_switches += 1
            if "KeyPass" in quals:
                n_key_passes += 1
            if ev_type in _SHOT_TYPES:
                n_shots += 1

            if is_lb_lost or is_switch or is_prog or ev_type in _SHOT_TYPES or ev_type in ("Dispossessed", "BallRecovery"):
                key_beats.append({
                    "clock": _fmt_clock(_ev_sec(ev)),
                    "t_sec": round(_ev_sec(ev), 1),
                    "team": tshort,
                    "player_id": pid,
                    "player_name": profiles_map.get(str(pid), {}).get("name", f"Player {pid}"),
                    "type": ev_type,
                    "outcome": outcome,
                    "tag": (
                        "shot" if ev_type in _SHOT_TYPES
                        else "long_ball_lost" if is_lb_lost
                        else "switch_of_play" if is_switch
                        else "progressive_pass" if is_prog
                        else "turnover" if ev_type == "Dispossessed"
                        else "recovery"
                    ),
                })

        # Classify narrative arc
        if n_turnovers >= 1 and (n_shots >= 1 or n_switches >= 1) and len(teams_seen) >= 2:
            arc_type = "turnover_counter_attack"
            arc_title = "Build-up -> Turnover -> Transition Attack"
        elif n_long_lost >= 1 and n_recoveries >= 1:
            arc_type = "press_forced_long_ball"
            arc_title = "Sustained Press -> Forced Long Ball -> Recovery"
        elif n_prog >= 2 or n_switches >= 1:
            arc_type = "progressive_buildup_switch"
            arc_title = "Possession Circulation -> Progressive Switch"
        else:
            arc_type = "sustained_possession_sequence"
            arc_title = "Connected Tactical Sequence"

        score = (
            len(ch) * 1.4
            + n_shots * 18.0
            + n_key_passes * 14.0
            + n_switches * 11.0
            + n_long_lost * 10.0
            + n_turnovers * 6.5
            + n_recoveries * 5.0
            + n_prog * 4.5
            + (8.0 if len(teams_seen) >= 2 else 0.0)
        )

        # Rank featured players by involvement inside the chain
        featured_pids = [pid for pid, _ in sorted(touch_counts.items(), key=lambda x: -x[1])[:4]]
        featured_players = [
            {
                "player_id": int(pid),
                "name": profiles_map[str(pid)]["name"],
                "team_short": profiles_map[str(pid)]["team_short"],
                "shirt_no": profiles_map[str(pid)]["shirt_no"],
                "touches_in_story": int(touch_counts[pid]),
                "pass_accuracy_pct": profiles_map[str(pid)]["pass_accuracy_pct"],
                "long_ball_summary": profiles_map[str(pid)]["long_ball_summary"],
                "turnovers": profiles_map[str(pid)]["turnovers"],
                "pressing_recoveries": profiles_map[str(pid)]["pressing_recoveries"],
            }
            for pid in featured_pids
            if str(pid) in profiles_map
        ]

        receipts = _build_receipt_clips(featured_pids, profiles_map, s_sec, e_sec, max_receipts=2)
        overlaps_clip = False
        if focus_window_sec is not None:
            overlaps_clip = max(s_sec, focus_window_sec[0]) <= min(e_sec, focus_window_sec[1])

        seen_spans.append((s_sec, e_sec))
        stories.append({
            "arc_type": arc_type,
            "arc_title": arc_title,
            "start_sec": round(s_sec, 1),
            "end_sec": round(e_sec, 1),
            "duration_sec": round(dur, 1),
            "start_clock": _fmt_clock(s_sec),
            "end_clock": _fmt_clock(e_sec),
            "events_count": len(ch),
            "score": round(score, 2),
            "metrics": {
                "turnovers": n_turnovers,
                "recoveries": n_recoveries,
                "long_balls_lost": n_long_lost,
                "progressive_passes": n_prog,
                "switches_of_play": n_switches,
                "shots": n_shots,
                "key_passes": n_key_passes,
            },
            "featured_players": featured_players,
            "key_beats": key_beats[:8],
            "receipt_clips": receipts,
            "overlaps_clip": overlaps_clip,
            "shot_check": None,
        })

    stories.sort(key=lambda s: (1 if s["overlaps_clip"] else 0, s["score"]), reverse=True)
    ranked = stories[: max(1, int(max_stories))]
    for idx, st in enumerate(ranked, 1):
        st["rank"] = idx
        st["story_id"] = f"story_{idx:02d}_{st['arc_type']}"
    return ranked


def scan_uncut_wide_shot(
    video_path: Path | str,
    start_sec: float,
    end_sec: float,
    min_turf_ratio: float = 0.35,
    sample_step: int = 3,
    min_keep_sec: float = 10.0,
) -> Dict[str, Any]:
    """
    Reuses `SceneCutGuard` to scan `[start_sec, end_sec]` for camera cuts and turf ratio.
    Verifies `0` cuts and `turf_ratio >= 0.35`, and returns the longest unbroken wide shot.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"is_clean_uncut": False, "reason": "video_open_failed", "camera_cuts": -1}
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    f0 = max(0, int(round(float(start_sec) * fps)))
    f1 = min(max(0, total_f - 1), int(round(float(end_sec) * fps)))
    if f1 <= f0:
        cap.release()
        return {"is_clean_uncut": False, "reason": "out_of_video_bounds", "camera_cuts": -1}

    guard = SceneCutGuard(min_turf_ratio=float(min_turf_ratio), min_players=0, non_tactical_min_frames=3)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)

    good_segments: List[Tuple[int, int]] = []
    cur_start: Optional[int] = None
    turf_vals: List[float] = []
    cuts = 0

    for fi in range(f0, f1 + 1):
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        if (fi - f0) % max(1, int(sample_step)) != 0:
            continue
        turf = compute_green_turf_ratio(frame)
        turf_vals.append(turf)
        # Player count not yet run pre-tracking -> pass sentinel 10 so turf + cuts drive gate
        dec = guard.evaluate_frame(fi, frame, detected_players=10, turf_ratio=turf)
        if dec.is_cut:
            cuts += 1
            if cur_start is not None:
                good_segments.append((cur_start, fi - 1))
                cur_start = None
        if turf >= float(min_turf_ratio):
            if cur_start is None:
                cur_start = fi
        else:
            if cur_start is not None:
                good_segments.append((cur_start, fi - 1))
                cur_start = None
    if cur_start is not None:
        good_segments.append((cur_start, f1))
    cap.release()

    if not good_segments:
        return {
            "is_clean_uncut": False,
            "camera_cuts": cuts,
            "avg_turf_ratio": round(float(np.mean(turf_vals)) if turf_vals else 0.0, 3),
            "min_turf_ratio": round(float(np.min(turf_vals)) if turf_vals else 0.0, 3),
            "reason": "no_wide_turf_segment",
        }

    best_f0, best_f1 = max(good_segments, key=lambda sp: sp[1] - sp[0])
    best_dur = (best_f1 - best_f0) / fps
    avg_turf = float(np.mean(turf_vals)) if turf_vals else 0.0
    min_turf = float(np.min(turf_vals)) if turf_vals else 0.0
    is_clean = (cuts == 0 and min_turf >= float(min_turf_ratio)) or (best_dur >= float(min_keep_sec) and avg_turf >= float(min_turf_ratio))
    return {
        "is_clean_uncut": bool(is_clean),
        "camera_cuts": int(cuts),
        "avg_turf_ratio": round(avg_turf, 3),
        "min_turf_ratio": round(min_turf, 3),
        "trimmed_start_sec": round(best_f0 / fps, 2),
        "trimmed_end_sec": round(best_f1 / fps, 2),
        "trimmed_duration_sec": round(best_dur, 2),
    }


def select_verified_stories(
    stories: List[Dict[str, Any]],
    video_path: Optional[Path | str] = None,
    video_start_sec: float = 0.0,
    min_turf_ratio: float = 0.35,
) -> Optional[Dict[str, Any]]:
    """Checks ranked stories against `SceneCutGuard`; trims to longest wide shot or falls back to #2."""
    if not stories:
        return None
    if video_path is None or not Path(video_path).is_file():
        return stories[0]

    cap = cv2.VideoCapture(str(video_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    vid_dur = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) / max(1.0, fps)
    cap.release()
    v_end = float(video_start_sec) + vid_dur

    for st in stories:
        s0, s1 = float(st["start_sec"]), float(st["end_sec"])
        if s1 < float(video_start_sec) or s0 > v_end:
            continue
        rel0 = max(0.0, s0 - float(video_start_sec))
        rel1 = min(vid_dur, s1 - float(video_start_sec))
        chk = scan_uncut_wide_shot(video_path, rel0, rel1, min_turf_ratio=min_turf_ratio)
        st["shot_check"] = chk
        if chk.get("is_clean_uncut"):
            return st
    return stories[0]


def compute_team_comparison_summary(profiles_bundle: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """
    Aggregates comprehensive match-wide team stats per side (`home` / `away`):
    goals, shots, shots on target, GK saves, possession/pass count, pass accuracy,
    progressive passes, long-ball accuracy, turnovers, pressing recoveries, aerial
    duels, and fouls/cards.
    """
    summary: Dict[str, Dict[str, Any]] = {}
    pass_totals = {
        side: sum(int(p.get("passes_attempted", 0)) for p in profiles_bundle["players"].values() if p.get("side") == side)
        for side in ("home", "away")
    }
    total_match_passes = max(1, pass_totals["home"] + pass_totals["away"])

    for side in ("home", "away"):
        t_meta = profiles_bundle[f"{side}_team"]
        t_players = [p for p in profiles_bundle["players"].values() if p.get("side") == side]
        p_att = pass_totals[side]
        p_cmp = sum(int(p.get("passes_completed", 0)) for p in t_players)
        lb_att = sum(int(p.get("long_balls_attempted", 0)) for p in t_players)
        lb_cmp = sum(int(p.get("long_balls_completed", 0)) for p in t_players)
        lb_lost = sum(int(p.get("long_balls_lost", 0)) for p in t_players)
        aer_won = sum(int(p.get("aerials_won", 0)) for p in t_players)
        aer_lost = sum(int(p.get("aerials_lost", 0)) for p in t_players)
        aer_tot = aer_won + aer_lost
        player_goals = sum(int(p.get("goals", 0)) for p in t_players)
        ft_goals = int(t_meta.get("goals_fulltime", player_goals) or 0)
        if ft_goals == 0 and player_goals > 0:
            ft_goals = player_goals

        summary[side] = {
            "team_id": t_meta.get("team_id"),
            "team_name": t_meta["name"],
            "team_short": t_meta["short"],
            "goals": ft_goals,
            "halftime_goals": int(t_meta.get("goals_halftime", 0) or 0),
            "shots": sum(int(p.get("shots", 0)) for p in t_players),
            "shots_on_target": sum(int(p.get("shots_on_target", 0)) for p in t_players),
            "gk_saves": sum(int(p.get("gk_saves", 0)) for p in t_players),
            "possession_pct": round(100.0 * p_att / float(total_match_passes), 1),
            "passes_attempted": p_att,
            "passes_completed": p_cmp,
            "pass_accuracy_pct": round(100.0 * p_cmp / float(p_att), 1) if p_att > 0 else 0.0,
            "progressive_passes": sum(int(p.get("progressive_passes", 0)) for p in t_players),
            "key_passes": sum(int(p.get("key_passes", 0)) for p in t_players),
            "long_balls_attempted": lb_att,
            "long_balls_completed": lb_cmp,
            "long_balls_lost": lb_lost,
            "long_ball_accuracy_pct": round(100.0 * lb_cmp / float(lb_att), 1) if lb_att > 0 else 0.0,
            "long_ball_loss_pct": round(100.0 * lb_lost / float(lb_att), 1) if lb_att > 0 else 0.0,
            "pressing_recoveries": sum(int(p.get("pressing_recoveries", 0)) for p in t_players),
            "tackles_won": sum(int(p.get("tackles_won", 0)) for p in t_players),
            "interceptions": sum(int(p.get("interceptions", 0)) for p in t_players),
            "turnovers": sum(int(p.get("turnovers", 0)) for p in t_players),
            "aerials_won": aer_won,
            "aerials_lost": aer_lost,
            "aerial_win_pct": round(100.0 * aer_won / float(aer_tot), 1) if aer_tot > 0 else 0.0,
            "fouls_committed": sum(int(p.get("fouls_committed", 0)) for p in t_players),
            "yellow_cards": sum(int(p.get("yellow_cards", 0)) for p in t_players),
            "red_cards": sum(int(p.get("red_cards", 0)) for p in t_players),
        }
    return summary


def _compute_window_team_stats(
    events: List[Dict[str, Any]],
    team_id: int,
    start_sec: float,
    end_sec: float,
) -> Dict[str, Any]:
    """Computes compact team metrics over `[start_sec, end_sec)` for pre-sub vs. post-sub impact."""
    span_min = max(1.0, (float(end_sec) - float(start_sec)) / 60.0)
    p_att = p_cmp = prog = shots = sot = recov = tov = goals = 0
    for ev in events:
        if int(ev.get("teamId") or -1) != int(team_id):
            continue
        t = _ev_sec(ev)
        if not (float(start_sec) <= t < float(end_sec)):
            continue
        ev_type = str((ev.get("type") or {}).get("displayName", ""))
        outcome = str((ev.get("outcomeType") or {}).get("displayName", ""))
        quals = _ev_quals(ev)
        if ev_type == "Pass":
            p_att += 1
            if outcome == "Successful":
                p_cmp += 1
            else:
                tov += 1
            if _is_progressive_pass(ev, quals, outcome):
                prog += 1
        elif ev_type == "Dispossessed" or (ev_type in ("TakeOn", "BallTouch") and outcome == "Unsuccessful"):
            tov += 1
        elif ev_type in ("BallRecovery", "Interception") or (ev_type == "Tackle" and outcome == "Successful"):
            recov += 1
        elif ev_type in _SHOT_TYPES:
            shots += 1
            if ev_type == "Goal" and "OwnGoal" not in quals:
                goals += 1
                sot += 1
            elif ev_type == "SavedShot" and "BlockedX" not in quals:
                sot += 1
    return {
        "minutes_span": round(span_min, 1),
        "goals": goals,
        "shots": shots,
        "shots_per_15m": round(15.0 * shots / span_min, 2),
        "shots_on_target": sot,
        "passes_attempted": p_att,
        "pass_accuracy_pct": round(100.0 * p_cmp / float(p_att), 1) if p_att > 0 else 0.0,
        "progressive_passes": prog,
        "progressive_per_15m": round(15.0 * prog / span_min, 2),
        "pressing_recoveries": recov,
        "recoveries_per_15m": round(15.0 * recov / span_min, 2),
        "turnovers": tov,
    }


def extract_substitutions_with_impact(
    raw: Dict[str, Any],
    profiles_bundle: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """
    Extracts every halftime and in-game substitution from WhoScored JSON paired with
    exact pre-sub vs. post-sub team performance metrics.
    """
    pmap = {int(k): str(v) for k, v in (raw.get("playerIdNameDictionary") or {}).items()}
    team_by_id = {
        int(profiles_bundle["home_team"]["team_id"]): profiles_bundle["home_team"],
        int(profiles_bundle["away_team"]["team_id"]): profiles_bundle["away_team"],
    }
    events = [
        ev for ev in (raw.get("events") or [])
        if isinstance(ev, dict) and int((ev.get("period") or {}).get("value") or 1) != 16
    ]
    events.sort(key=lambda e: (_ev_sec(e), int(e.get("eventId") or 0)))
    max_t = max((_ev_sec(e) for e in events), default=5400.0) + 1.0

    offs = [e for e in events if str((e.get("type") or {}).get("displayName", "")) == "SubstitutionOff"]
    ons = [e for e in events if str((e.get("type") or {}).get("displayName", "")) == "SubstitutionOn"]
    used_ons: set[int] = set()
    subs: List[Dict[str, Any]] = []

    for off_ev in offs:
        tid = int(off_ev.get("teamId") or -1)
        if tid not in team_by_id:
            continue
        t_off = _ev_sec(off_ev)
        off_pid = int(off_ev["playerId"]) if off_ev.get("playerId") is not None else None
        rel_id = None
        for q in off_ev.get("qualifiers") or []:
            if str((q.get("type") or {}).get("displayName", "")) == "RelatedEventId":
                try:
                    rel_id = int(q.get("value"))
                except Exception:
                    rel_id = None

        matched_idx = None
        for idx, on_ev in enumerate(ons):
            if idx in used_ons or int(on_ev.get("teamId") or -1) != tid:
                continue
            if rel_id is not None and int(on_ev.get("eventId") or -99) == rel_id:
                matched_idx = idx
                break
            if abs(_ev_sec(on_ev) - t_off) <= 2.0:
                matched_idx = idx
                break

        on_pid = None
        on_pos = ""
        if matched_idx is not None:
            used_ons.add(matched_idx)
            on_ev = ons[matched_idx]
            on_pid = int(on_ev["playerId"]) if on_ev.get("playerId") is not None else None
            for q in on_ev.get("qualifiers") or []:
                if str((q.get("type") or {}).get("displayName", "")) == "PlayerPosition":
                    on_pos = str(q.get("value") or "")

        minute = int(off_ev.get("minute") or 0)
        period_val = int((off_ev.get("period") or {}).get("value") or 1)
        is_ht = bool(minute == 45 and period_val == 2)
        pre_stats = _compute_window_team_stats(events, tid, 0.0, max(60.0, t_off))
        post_stats = _compute_window_team_stats(events, tid, t_off, max(t_off + 60.0, max_t))
        subs.append({
            "minute": minute,
            "clock": _fmt_clock(t_off),
            "t_sec": round(t_off, 1),
            "is_halftime": is_ht,
            "team_id": tid,
            "team_name": team_by_id[tid]["name"],
            "team_short": team_by_id[tid]["short"],
            "player_off_id": off_pid,
            "player_off_name": pmap.get(off_pid, f"Player {off_pid}") if off_pid else "Unknown",
            "player_on_id": on_pid,
            "player_on_name": pmap.get(on_pid, f"Player {on_pid}") if on_pid else "Unknown",
            "player_on_position": on_pos,
            "pre_sub_team_stats": pre_stats,
            "post_sub_team_stats": post_stats,
            "delta_shots_per_15m": round(post_stats["shots_per_15m"] - pre_stats["shots_per_15m"], 2),
            "delta_progressive_per_15m": round(post_stats["progressive_per_15m"] - pre_stats["progressive_per_15m"], 2),
            "delta_pass_accuracy_pct": round(post_stats["pass_accuracy_pct"] - pre_stats["pass_accuracy_pct"], 1),
        })

    subs.sort(key=lambda s: (s["t_sec"], s["team_short"]))
    return subs


def detect_paradoxes_and_turning_points(
    raw: Dict[str, Any],
    team_summary: Dict[str, Dict[str, Any]],
    profiles_bundle: Dict[str, Any],
    substitutions: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """
    Paradox & Turning-Point Detector: dynamically flags high-retention broadcast narrative
    hooks grounded strictly in real match stats (zero hardcoded teams or players).
    """
    h = team_summary["home"]
    a = team_summary["away"]
    players = list(profiles_bundle["players"].values())
    hooks: List[Dict[str, Any]] = []

    # 1) Scoreline vs. Territory / Possession / Shot Volume Paradox
    if h["goals"] != a["goals"]:
        winner, loser = (h, a) if h["goals"] > a["goals"] else (a, h)
        if loser["possession_pct"] >= winner["possession_pct"] + 4.0 or loser["shots"] >= winner["shots"] + 2:
            hooks.append({
                "hook_id": "paradox_result_vs_territory",
                "category": "result_vs_dominance",
                "headline": (
                    f"{winner['team_name']} won {winner['goals']}-{loser['goals']} despite "
                    f"{loser['team_name']} controlling {loser['possession_pct']:.0f}% of the ball and {loser['shots']} shots"
                ),
                "narrative_angle": "efficiency_and_transition_punishment",
                "stats_evidence": {
                    "winner": winner["team_name"],
                    "score": f"{winner['goals']}-{loser['goals']}",
                    "winner_possession_pct": winner["possession_pct"],
                    "loser_possession_pct": loser["possession_pct"],
                    "winner_shots": winner["shots"],
                    "loser_shots": loser["shots"],
                    "winner_gk_saves": winner["gk_saves"],
                },
            })

    # 2) Goalkeeper Wall / Shot-Suppression Paradox
    for side_key, opp_key in (("home", "away"), ("away", "home")):
        ts, os_ = team_summary[side_key], team_summary[opp_key]
        if ts["gk_saves"] >= 4:
            gk_p = max(
                [p for p in players if p.get("side") == side_key],
                key=lambda p: int(p.get("gk_saves", 0)),
                default=None,
            )
            gk_name = gk_p["name"] if gk_p else f"{ts['team_name']} GK"
            hooks.append({
                "hook_id": f"paradox_gk_wall_{side_key}",
                "category": "goalkeeper_survival",
                "headline": (
                    f"{gk_name} made {ts['gk_saves']} saves against {os_['shots_on_target']} shots on target "
                    f"to keep {ts['team_name']} alive under {os_['team_name']}'s siege"
                ),
                "narrative_angle": "defensive_concession_masked_by_keeper",
                "stats_evidence": {
                    "team": ts["team_name"],
                    "goalkeeper": gk_name,
                    "gk_saves": ts["gk_saves"],
                    "shots_faced": os_["shots"],
                    "shots_on_target_faced": os_["shots_on_target"],
                },
            })

    # 3) Long-Ball Retention Vulnerability Paradox
    for side_key in ("home", "away"):
        ts = team_summary[side_key]
        if ts["long_balls_attempted"] >= 10 and ts["long_ball_loss_pct"] >= 40.0:
            top_lb = max(
                [p for p in players if p.get("side") == side_key],
                key=lambda p: int(p.get("long_balls_lost", 0)),
                default=None,
            )
            hooks.append({
                "hook_id": f"paradox_long_ball_leak_{side_key}",
                "category": "press_forced_long_balls",
                "headline": (
                    f"{ts['team_name']} lost {ts['long_balls_lost']} of {ts['long_balls_attempted']} long balls "
                    f"({ts['long_ball_loss_pct']:.0f}% loss rate) whenever pressed out of short build-up"
                ),
                "narrative_angle": "pressing_trap_forcing_direct_turnovers",
                "stats_evidence": {
                    "team": ts["team_name"],
                    "long_balls_lost": ts["long_balls_lost"],
                    "long_balls_attempted": ts["long_balls_attempted"],
                    "long_ball_loss_pct": ts["long_ball_loss_pct"],
                    "most_affected_player": top_lb["name"] if top_lb else None,
                    "most_affected_summary": top_lb["long_ball_summary"] if top_lb else None,
                },
            })

    # 4) Pressing Recovery vs. Turnover Control Hook
    press_leader, press_trailer = (h, a) if h["pressing_recoveries"] >= a["pressing_recoveries"] else (a, h)
    if press_leader["pressing_recoveries"] >= press_trailer["pressing_recoveries"] + 5:
        hooks.append({
            "hook_id": "paradox_pressing_battle",
            "category": "pressing_asymmetry",
            "headline": (
                f"{press_leader['team_name']} won {press_leader['pressing_recoveries']} pressing recoveries "
                f"vs. {press_trailer['pressing_recoveries']}, yet still committed {press_leader['turnovers']} turnovers"
            ),
            "narrative_angle": "high_risk_counterpress_tradeoff",
            "stats_evidence": {
                "leader": press_leader["team_name"],
                "leader_recoveries": press_leader["pressing_recoveries"],
                "trailer_recoveries": press_trailer["pressing_recoveries"],
                "leader_turnovers": press_leader["turnovers"],
            },
        })

    # 5) Highest-Impact Substitution Turning Point (exclude stoppage-time cameos with < 8 min remaining)
    subs_list = substitutions if substitutions is not None else extract_substitutions_with_impact(raw, profiles_bundle)
    meaningful_subs = [
        s for s in subs_list
        if float(s["pre_sub_team_stats"]["minutes_span"]) >= 8.0 and float(s["post_sub_team_stats"]["minutes_span"]) >= 8.0
    ] or subs_list
    if meaningful_subs:
        best_sub = max(
            meaningful_subs,
            key=lambda s: abs(float(s["delta_shots_per_15m"])) * 2.0 + abs(float(s["delta_progressive_per_15m"])),
        )
        hooks.append({
            "hook_id": f"turning_point_sub_{best_sub['minute']}m",
            "category": "substitution_shift",
            "headline": (
                f"{best_sub['team_name']}'s {best_sub['minute']}' switch ({best_sub['player_on_name']} for "
                f"{best_sub['player_off_name']}) shifted progressive passes by {best_sub['delta_progressive_per_15m']:+.1f}/15m "
                f"and shots by {best_sub['delta_shots_per_15m']:+.1f}/15m"
            ),
            "narrative_angle": "in_game_tactical_adjustment",
            "stats_evidence": {
                "minute": best_sub["minute"],
                "team": best_sub["team_name"],
                "player_on": best_sub["player_on_name"],
                "player_off": best_sub["player_off_name"],
                "pre_sub": best_sub["pre_sub_team_stats"],
                "post_sub": best_sub["post_sub_team_stats"],
            },
        })

    return hooks


def export_rich_match_dossier(
    ws_json_path: Path,
    out_path: Path,
    video_path: Optional[Path] = None,
    clip_start_sec: Optional[float] = None,
    clip_end_sec: Optional[float] = None,
    max_stories: int = 8,
    min_turf_ratio: float = 0.35,
) -> Dict[str, Any]:
    """
    Exports `rich_match_dossier.json` with full team-vs-team stats, Paradox & Turning-Point
    hooks, halftime/in-game substitutions with pre-sub vs. post-sub metrics, per-player
    90-minute profiles (heatmaps + pass maps), ranked tactical stories, and receipt clips.
    """
    ws_json_path = Path(ws_json_path)
    raw = json.loads(ws_json_path.read_text(encoding="utf-8"))
    profiles = compute_match_player_profiles(raw)
    team_summary = compute_team_comparison_summary(profiles)
    substitutions = extract_substitutions_with_impact(raw, profiles)
    paradox_hooks = detect_paradoxes_and_turning_points(raw, team_summary, profiles, substitutions=substitutions)
    focus_win = (float(clip_start_sec), float(clip_end_sec)) if (clip_start_sec is not None and clip_end_sec is not None) else None
    stories = find_tactical_stories(
        ws_json_path=raw,
        profiles=profiles,
        focus_window_sec=focus_win,
        max_stories=max_stories,
    )
    verified = select_verified_stories(
        stories=stories,
        video_path=video_path,
        video_start_sec=float(clip_start_sec or 0.0),
        min_turf_ratio=min_turf_ratio,
    )

    receipt_index = [
        {"story_id": st["story_id"], **rc}
        for st in stories
        for rc in st.get("receipt_clips", [])
    ]

    dossier = {
        "schema_version": "3.0_rich",
        "metadata": {
            "whoscored_json": str(ws_json_path),
            "video_path": str(video_path) if video_path else None,
            "focus_window_sec": list(focus_win) if focus_win else None,
            "score": str(raw.get("score") or f"{team_summary['home']['goals']} : {team_summary['away']['goals']}"),
            "ht_score": str(raw.get("htScore") or f"{team_summary['home']['halftime_goals']} : {team_summary['away']['halftime_goals']}"),
            "ft_score": str(raw.get("ftScore") or f"{team_summary['home']['goals']} : {team_summary['away']['goals']}"),
            "venue": str(raw.get("venueName") or ""),
            "home_team": profiles["home_team"],
            "away_team": profiles["away_team"],
            "total_events_parsed": profiles["total_events_parsed"],
            "players_count": profiles["players_count"],
        },
        "verified_story_id": verified["story_id"] if verified else None,
        "team_summary": team_summary,
        "paradox_hooks": paradox_hooks,
        "substitutions": substitutions,
        "top_stories": stories,
        "receipt_clips_index": receipt_index,
        "player_profiles": profiles["players"],
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(dossier, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(
        "[Rich Match Dossier] Saved %s | score=%s | players=%d | hooks=%d | subs=%d | stories=%d",
        out_path,
        dossier["metadata"]["ft_score"],
        profiles["players_count"],
        len(paradox_hooks),
        len(substitutions),
        len(stories),
    )
    return dossier


def export_match_dossier(
    ws_json_path: Path,
    out_path: Path,
    video_path: Optional[Path] = None,
    clip_start_sec: Optional[float] = None,
    clip_end_sec: Optional[float] = None,
    max_stories: int = 8,
    min_turf_ratio: float = 0.35,
) -> Dict[str, Any]:
    """Exports `match_dossier.json` (backward-compatible alias powered by rich telemetry dossier)."""
    return export_rich_match_dossier(
        ws_json_path=ws_json_path,
        out_path=out_path,
        video_path=video_path,
        clip_start_sec=clip_start_sec,
        clip_end_sec=clip_end_sec,
        max_stories=max_stories,
        min_turf_ratio=min_turf_ratio,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Mine 90-min WhoScored JSON into match_dossier.json")
    ap.add_argument("--whoscored", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--video", default=None)
    ap.add_argument("--clip-start-sec", type=float, default=None)
    ap.add_argument("--clip-end-sec", type=float, default=None)
    ap.add_argument("--max-stories", type=int, default=8)
    args = ap.parse_args()
    export_match_dossier(
        ws_json_path=Path(args.whoscored),
        out_path=Path(args.out),
        video_path=Path(args.video) if args.video else None,
        clip_start_sec=args.clip_start_sec,
        clip_end_sec=args.clip_end_sec,
        max_stories=args.max_stories,
    )
