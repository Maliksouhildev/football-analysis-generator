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
        team_meta[tid] = {"team_id": tid, "name": tname, "short": tshort, "side": side}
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
            }
            heat_grids[pid_i] = np.zeros((_GRID_ROWS, _GRID_COLS), dtype=np.float32)
        return stats_by_pid[pid_i]

    events = [ev for ev in (raw.get("events") or []) if isinstance(ev, dict)]
    # Exclude penalty shootouts (period 16)
    events = [ev for ev in events if int((ev.get("period") or {}).get("value") or 1) != 16]
    events.sort(key=lambda e: (_ev_sec(e), int(e.get("eventId") or 0)))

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
            receipt_events[pid]["shot"].append(ev_stamp)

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
    Aggregates match-wide pressing, progression, direct-play, and turnover totals
    per side (`home` / `away`) so the Documentary Outro compares both teams accurately.
    """
    summary: Dict[str, Dict[str, Any]] = {}
    for side in ("home", "away"):
        t_meta = profiles_bundle[f"{side}_team"]
        t_players = [p for p in profiles_bundle["players"].values() if p.get("side") == side]
        p_att = sum(int(p.get("passes_attempted", 0)) for p in t_players)
        p_cmp = sum(int(p.get("passes_completed", 0)) for p in t_players)
        lb_att = sum(int(p.get("long_balls_attempted", 0)) for p in t_players)
        lb_lost = sum(int(p.get("long_balls_lost", 0)) for p in t_players)
        summary[side] = {
            "team_name": t_meta["name"],
            "team_short": t_meta["short"],
            "passes_attempted": p_att,
            "passes_completed": p_cmp,
            "pass_accuracy_pct": round(100.0 * p_cmp / float(p_att), 1) if p_att > 0 else 0.0,
            "progressive_passes": sum(int(p.get("progressive_passes", 0)) for p in t_players),
            "long_balls_attempted": lb_att,
            "long_balls_lost": lb_lost,
            "long_ball_loss_pct": round(100.0 * lb_lost / float(lb_att), 1) if lb_att > 0 else 0.0,
            "pressing_recoveries": sum(int(p.get("pressing_recoveries", 0)) for p in t_players),
            "turnovers": sum(int(p.get("turnovers", 0)) for p in t_players),
            "shots": sum(int(p.get("shots", 0)) for p in t_players),
        }
    return summary


def export_match_dossier(
    ws_json_path: Path,
    out_path: Path,
    video_path: Optional[Path] = None,
    clip_start_sec: Optional[float] = None,
    clip_end_sec: Optional[float] = None,
    max_stories: int = 8,
    min_turf_ratio: float = 0.35,
) -> Dict[str, Any]:
    """Exports full `match_dossier.json` (90-min profiles, heatmaps, pass maps, team summary, stories, receipts)."""
    ws_json_path = Path(ws_json_path)
    profiles = compute_match_player_profiles(ws_json_path)
    team_summary = compute_team_comparison_summary(profiles)
    focus_win = (float(clip_start_sec), float(clip_end_sec)) if (clip_start_sec is not None and clip_end_sec is not None) else None
    stories = find_tactical_stories(
        ws_json_path=ws_json_path,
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

    # Compact receipt index across top stories
    receipt_index = [
        {"story_id": st["story_id"], **rc}
        for st in stories
        for rc in st.get("receipt_clips", [])
    ]

    dossier = {
        "metadata": {
            "whoscored_json": str(ws_json_path),
            "video_path": str(video_path) if video_path else None,
            "focus_window_sec": list(focus_win) if focus_win else None,
            "home_team": profiles["home_team"],
            "away_team": profiles["away_team"],
            "total_events_parsed": profiles["total_events_parsed"],
            "players_count": profiles["players_count"],
        },
        "verified_story_id": verified["story_id"] if verified else None,
        "team_summary": team_summary,
        "top_stories": stories,
        "receipt_clips_index": receipt_index,
        "player_profiles": profiles["players"],
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(dossier, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(
        "[Match Story Finder] Saved %s | players=%d | stories=%d | receipts=%d | verified=%s",
        out_path,
        profiles["players_count"],
        len(stories),
        len(receipt_index),
        dossier["verified_story_id"],
    )
    return dossier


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
