"""
Structured Tactical Timeline Exporter for Remotion Telestration & Kokoro TTS.

Converts Pass 1–3 outputs (`tracking_report.json` + `pass12_cache.pkl` + WhoScored context)
into a clean, self-contained `tactical_timeline.json`:
  - `metadata`: fps, resolution, match clock range, team colors, certain/probable counts
  - `possession_chain`: monotonic time-ordered passes/carries/duels with safe UNKNOWN role fallbacks
  - `keyframes_1hz`: per-second pitch snapshot (visible players + ball_xy/ball_state)
  - `telestration_cues`: auto-detected tactical highlights (`line_breaking_pass`, `high_press`,
    `switch_of_play`, `box_entry`) with exact frame ranges and track IDs to highlight
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import logging
import math
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from vision_pipeline.ball_physics_engine import solve_ball_trajectory
from vision_pipeline.full_clip_tracker_sync import load_whoscored_context
from vision_pipeline.pass3_identity_solver import _reconstruct_v12_tracks

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("vision_pipeline.export_tactical_timeline")


def _format_clock(total_sec: float) -> str:
    s = max(0, int(round(total_sec)))
    return f"{s // 60:02d}:{s % 60:02d}"


def build_role_fallback_phrase(
    team_name: str,
    norm_x: float,
    team_attack_sign: int,
    is_gk: bool = False,
) -> str:
    """
    Returns a safe, TTS-friendly anonymous role phrase (e.g., `"a Real Madrid midfielder"`)
    when a player track has `tier == "UNKNOWN"`. Zero hardcoded teams or guessed player names.
    """
    tname = str(team_name or "team").strip()
    if is_gk:
        return f"the {tname} goalkeeper"
    depth = float(norm_x) if int(team_attack_sign) >= 0 else (1.0 - float(norm_x))
    if depth < 0.36:
        role = "defender"
    elif depth <= 0.66:
        role = "midfielder"
    else:
        role = "forward"
    return f"a {tname} {role}"


def _derive_team_colors(kit_mapping: Dict[str, str], home_short: str, away_short: str) -> Dict[str, Dict[str, str]]:
    """Derives Remotion UI palette dynamically from Pass 2B `kit_mapping`."""
    inv: Dict[str, str] = {}
    for bucket, tshort in (kit_mapping or {}).items():
        if tshort in (home_short, away_short):
            inv[str(tshort)] = str(bucket)

    def _palette(bucket: str) -> Dict[str, str]:
        if bucket == "LIGHT":
            return {"kit_bucket": "LIGHT", "primary": "#F8FAFC", "accent": "#38BDF8", "text": "#0F172A"}
        return {"kit_bucket": "DARK", "primary": "#6D28D9", "accent": "#F59E0B", "text": "#FFFFFF"}

    return {
        home_short: _palette(inv.get(home_short, "DARK")),
        away_short: _palette(inv.get(away_short, "LIGHT")),
    }


def _resolve_track_identity(
    tid: int,
    frame_idx: int,
    team_short: str,
    team_name: str,
    norm_x: float,
    team_attack_sign: int,
    certain_by_tid: Dict[int, Dict[str, Any]],
    probable_by_tid: Dict[int, Dict[str, Any]],
    is_gk: bool = False,
) -> Dict[str, Any]:
    """Resolves a track's calibrated 3-tier identity at `frame_idx` with zero UNKNOWN hallucination."""
    if tid in certain_by_tid:
        c = certain_by_tid[tid]
        s0, s1 = c.get("prop_span", c.get("span_frames", [0, 10**9]))
        if int(s0) <= int(frame_idx) <= int(s1):
            conf = float(c.get("conf", c.get("confidence", 0.95)))
            sno = c.get("shirtNo", c.get("shirt_no"))
            nm = str(c["name"])
            return {
                "name": nm,
                "shirt_no": int(sno) if sno is not None else None,
                "tier": "CERTAIN",
                "confidence": round(min(1.0, max(0.0, conf)), 3),
                "track_id": int(tid),
                "tts_label": nm,
            }
    if tid in probable_by_tid:
        p = probable_by_tid[tid]
        s0, s1 = p.get("prop_span", p.get("span_frames", [0, 10**9]))
        if int(s0) <= int(frame_idx) <= int(s1):
            conf = float(p.get("confidence", p.get("conf", p.get("score", 0.70))))
            sno = p.get("shirtNo", p.get("shirt_no"))
            nm = str(p["name"])
            return {
                "name": nm,
                "shirt_no": int(sno) if sno is not None else None,
                "tier": "PROBABLE",
                "confidence": round(min(1.0, max(0.0, conf)), 3),
                "track_id": int(tid),
                "tts_label": nm,
            }
    return {
        "name": None,
        "shirt_no": None,
        "tier": "UNKNOWN",
        "confidence": 0.0,
        "track_id": int(tid) if tid >= 0 else None,
        "tts_label": build_role_fallback_phrase(team_name, norm_x, team_attack_sign, is_gk=is_gk),
    }


def _nearest_ball(ball_cache: Dict[int, Optional[Dict[str, Any]]], f_idx: int, stride: int = 2) -> Optional[Dict[str, Any]]:
    for df in (0, -stride, stride):
        rec = ball_cache.get(f_idx + df)
        if rec is not None and not rec.get("predicted_only"):
            return rec
    return None


def _entity_from_touch_and_tracks(
    touch: Dict[str, Any],
    anchor_rec: Optional[Dict[str, Any]],
    team_name_by_short: Dict[str, str],
    attack_sign_by_short: Dict[str, int],
    certain_by_tid: Dict[int, Dict[str, Any]],
    probable_by_tid: Dict[int, Dict[str, Any]],
    track_history: Dict[int, List[Tuple[int, List[float], str]]],
    w_img: int,
) -> Dict[str, Any]:
    """
    Builds a safe `passer`/`receiver` entity dict.
    NEVER emits a guessed name when `tier == "UNKNOWN"`; falls back to a role phrase.
    """
    tshort = str(touch.get("team_short", "?"))
    tname = team_name_by_short.get(tshort, tshort)
    atk_sign = attack_sign_by_short.get(tshort, 1)
    is_gk = bool(touch.get("is_gk", False))
    x_ws = float(touch.get("x")) / 100.0 if touch.get("x") is not None else 0.5
    norm_x = x_ws if atk_sign >= 0 else (1.0 - x_ws)

    # 1) Directly locked Pass 2B anchor record
    if anchor_rec is not None and anchor_rec.get("status") == "LOCKED" and anchor_rec.get("tid") is not None:
        tid = int(anchor_rec["tid"])
        f_idx = int(anchor_rec["frame"])
        sno = None
        if tid in certain_by_tid:
            sno = certain_by_tid[tid].get("shirtNo", certain_by_tid[tid].get("shirt_no"))
        return {
            "name": str(anchor_rec.get("player", touch.get("player"))),
            "shirt_no": int(sno) if sno is not None else None,
            "tier": "CERTAIN",
            "confidence": 0.95,
            "track_id": tid,
            "tts_label": str(anchor_rec.get("player", touch.get("player"))),
        }

    # 2) If anchor was not locked, check if WhoScored's player already owns a CERTAIN/PROBABLE track
    #    (strictly matched by exact WhoScored player name & team_short)
    ws_player = str(touch.get("player", "") or "").strip()
    if ws_player and ws_player != "?":
        for rec_map, tier_lbl, def_conf in ((certain_by_tid, "CERTAIN", 0.90), (probable_by_tid, "PROBABLE", 0.75)):
            for tid, info in rec_map.items():
                if str(info.get("team_short")) == tshort and str(info.get("name")) == ws_player:
                    sno = info.get("shirtNo", info.get("shirt_no"))
                    conf = float(info.get("confidence", info.get("conf", def_conf)))
                    return {
                        "name": ws_player,
                        "shirt_no": int(sno) if sno is not None else None,
                        "tier": tier_lbl,
                        "confidence": round(min(1.0, max(0.0, conf)), 3),
                        "track_id": int(tid),
                        "tts_label": ws_player,
                    }

    # 3) Strictly UNKNOWN -> name MUST be None, emit TTS-safe role phrase!
    return {
        "name": None,
        "shirt_no": None,
        "tier": "UNKNOWN",
        "confidence": 0.0,
        "track_id": None,
        "tts_label": build_role_fallback_phrase(tname, norm_x, atk_sign, is_gk=is_gk),
    }


def build_possession_chain(
    touches: List[Dict[str, Any]],
    anchor_records: List[Dict[str, Any]],
    ball_cache: Dict[int, Optional[Dict[str, Any]]],
    certain_by_tid: Dict[int, Dict[str, Any]],
    probable_by_tid: Dict[int, Dict[str, Any]],
    track_history: Dict[int, List[Tuple[int, List[float], str]]],
    team_name_by_short: Dict[str, str],
    attack_sign_by_short: Dict[str, int],
    clip_start_sec: float,
    fps: float,
    stride: int,
    cut_frame: int,
    w_img: int,
) -> List[Dict[str, Any]]:
    """Constructs a strictly monotonic time-ordered `possession_chain` for Remotion & Kokoro TTS."""
    anchor_by_idx: Dict[int, Dict[str, Any]] = {
        int(a["event_index"]): a for a in anchor_records if a.get("event_index") is not None
    }
    ordered_touches = sorted(enumerate(touches, 1), key=lambda pair: (float(pair[1]["t_sec"]), pair[0]))

    raw_items: List[Dict[str, Any]] = []
    for ev_i, t in ordered_touches:
        a_rec = anchor_by_idx.get(ev_i)
        if a_rec is not None and a_rec.get("status") == "LOCKED" and a_rec.get("frame") is not None:
            start_f = max(0, min(cut_frame - 1, int(a_rec["frame"])))
            start_sec = round(float(clip_start_sec) + float(start_f) / max(1.0, fps), 3)
        else:
            start_sec = round(float(t["t_sec"]), 3)
            start_f = max(0, min(cut_frame - 1, int(round((start_sec - clip_start_sec) * fps))))

        snapped_f = (start_f // max(1, stride)) * max(1, stride)
        b_rec = _nearest_ball(ball_cache, snapped_f, stride=stride)
        ball_seg_id = int(b_rec["segment_id"]) if (b_rec is not None and b_rec.get("segment_id") is not None) else None

        ev_type_ws = str(t.get("type", "BallTouch"))
        if ev_type_ws in ("Pass", "Cross", "Clearance", "CornerAwarded"):
            chain_type = "pass"
        elif ev_type_ws in ("TakeOn", "GoodSkill"):
            chain_type = "carry"
        elif ev_type_ws in ("Tackle", "Challenge", "Interception", "Aerial", "BallRecovery"):
            chain_type = "duel"
        else:
            chain_type = ev_type_ws.lower()

        passer = _entity_from_touch_and_tracks(
            t, a_rec, team_name_by_short, attack_sign_by_short,
            certain_by_tid, probable_by_tid, track_history, w_img,
        )
        raw_items.append({
            "event_id": int(ev_i),
            "event_type": chain_type,
            "whoscored_type": ev_type_ws,
            "start_sec": start_sec,
            "end_sec": start_sec,
            "start_frame": start_f,
            "end_frame": start_f,
            "clock": str(t.get("clock", _format_clock(start_sec))),
            "team": str(t.get("team_short", "?")),
            "passer": passer,
            "receiver": None,
            "whoscored_qualifiers": list(t.get("qualifiers", [])),
            "ball_segment_id": ball_seg_id,
            "_ws_x": t.get("x"),
            "_ws_y": t.get("y"),
            "_ws_endX": t.get("endX"),
            "_ws_endY": t.get("endY"),
        })

    # Re-sort by resolved video start_sec to guarantee monotonic timestamps even after sync offsets
    raw_items.sort(key=lambda item: (float(item["start_sec"]), int(item["event_id"])))
    max_clip_end = round(float(clip_start_sec) + float(cut_frame) / max(1.0, fps), 3)

    for k, item in enumerate(raw_items):
        if k + 1 < len(raw_items):
            nxt = raw_items[k + 1]
            dt = float(nxt["start_sec"]) - float(item["start_sec"])
            item["end_sec"] = round(max(float(item["start_sec"]), min(float(nxt["start_sec"]), float(item["start_sec"]) + 8.0)), 3)
            item["end_frame"] = max(int(item["start_frame"]), min(int(nxt["start_frame"]), int(item["start_frame"]) + int(round(8.0 * fps))))
            if item["event_type"] in ("pass", "carry") and 0.0 <= dt <= 8.0:
                item["receiver"] = dict(nxt["passer"])
        else:
            item["end_sec"] = round(max(float(item["start_sec"]), min(max_clip_end, float(item["start_sec"]) + 1.5)), 3)
            item["end_frame"] = max(int(item["start_frame"]), min(cut_frame - 1, int(round((item["end_sec"] - clip_start_sec) * fps))))

    return raw_items


def build_keyframes_1hz(
    frame_bodies: Dict[int, List[Dict[str, Any]]],
    tid_roles: Dict[int, str],
    ball_cache: Dict[int, Optional[Dict[str, Any]]],
    certain_by_tid: Dict[int, Dict[str, Any]],
    probable_by_tid: Dict[int, Dict[str, Any]],
    team_name_by_short: Dict[str, str],
    attack_sign_by_short: Dict[str, int],
    clip_start_sec: float,
    fps: float,
    stride: int,
    cut_frame: int,
    w_img: int,
    h_img: int,
) -> List[Dict[str, Any]]:
    """Builds clean 1 Hz pitch snapshots for Remotion rendering & tactical analytics."""
    duration_sec = int(cut_frame // max(1.0, fps))
    keyframes: List[Dict[str, Any]] = []
    sorted_f_keys = sorted(frame_bodies.keys())
    if not sorted_f_keys:
        return keyframes

    for rel_s in range(duration_sec + 1):
        target_f = min(cut_frame - 1, int(round(rel_s * fps)))
        nearest_f = min(sorted_f_keys, key=lambda fk: abs(fk - target_f))
        abs_sec = round(float(clip_start_sec) + float(rel_s), 3)

        players_out: List[Dict[str, Any]] = []
        for b in frame_bodies.get(nearest_f, []):
            tid = int(b["tid"])
            role = str(tid_roles.get(tid, b.get("kit_bucket", "REF")))
            if role == "REF":
                continue
            is_gk = role.startswith("GK_") or role == "GK"
            tshort = role.replace("GK_", "") if role.startswith("GK_") else role
            tname = team_name_by_short.get(tshort, tshort)
            atk_sign = attack_sign_by_short.get(tshort, 1)
            x1, y1, x2, y2 = [float(v) for v in b["bbox"]]
            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)
            nx = round(max(0.0, min(1.0, cx / max(1.0, float(w_img)))), 4)
            ny = round(max(0.0, min(1.0, cy / max(1.0, float(h_img)))), 4)
            ident = _resolve_track_identity(
                tid=tid,
                frame_idx=nearest_f,
                team_short=tshort,
                team_name=tname,
                norm_x=nx,
                team_attack_sign=atk_sign,
                certain_by_tid=certain_by_tid,
                probable_by_tid=probable_by_tid,
                is_gk=is_gk,
            )
            players_out.append({
                "track_id": tid,
                "name": ident["name"],
                "shirt_no": ident["shirt_no"],
                "tier": ident["tier"],
                "confidence": ident["confidence"],
                "team": tshort,
                "is_gk": is_gk,
                "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                "norm_xy": [nx, ny],
                "tts_label": ident["tts_label"],
            })

        b_rec = _nearest_ball(ball_cache, nearest_f, stride=stride)
        if b_rec is not None:
            bx, by = float(b_rec["center"][0]), float(b_rec["center"][1])
            ball_xy = [round(bx, 1), round(by, 1)]
            ball_norm_xy = [
                round(max(0.0, min(1.0, bx / max(1.0, float(w_img)))), 4),
                round(max(0.0, min(1.0, by / max(1.0, float(h_img)))), 4),
            ]
            ball_state = str(b_rec.get("state", "DETECTED"))
            ball_seg_id = int(b_rec["segment_id"]) if b_rec.get("segment_id") is not None else None
        else:
            ball_xy = None
            ball_norm_xy = None
            ball_state = "MISSING"
            ball_seg_id = None

        keyframes.append({
            "sec": int(rel_s),
            "abs_sec": abs_sec,
            "frame": int(nearest_f),
            "clock": _format_clock(abs_sec),
            "players": players_out,
            "ball_xy": ball_xy,
            "ball_norm_xy": ball_norm_xy,
            "ball_state": ball_state,
            "ball_segment_id": ball_seg_id,
        })

    return keyframes


def detect_telestration_cues(
    possession_chain: List[Dict[str, Any]],
    frame_bodies: Dict[int, List[Dict[str, Any]]],
    tid_roles: Dict[int, str],
    ball_cache: Dict[int, Optional[Dict[str, Any]]],
    fps: float,
    clip_start_sec: float,
    press_radius_px: float = 120.0,
    press_min_defenders: int = 3,
) -> List[Dict[str, Any]]:
    """
    Auto-detects Remotion telestration highlight cues:
      - `high_press`: 3+ opposing defenders within `120px` of the ball
      - `line_breaking_pass`: forward pass (`endX - x >= 10`) bypassing `>= 2` opponents
      - `switch_of_play`: lateral pass spanning `>= 35` WhoScored pitch `y` units
      - `box_entry`: pass/carry entering the attacking penalty box (`endX >= 83`, `21 <= endY <= 79`)
    """
    cues: List[Dict[str, Any]] = []
    sorted_f_keys = sorted(frame_bodies.keys())

    # 1) Event-driven tactical cues from possession_chain
    for item in possession_chain:
        team = str(item["team"])
        f0 = int(item["start_frame"])
        f1 = max(f0, int(item["end_frame"]))
        t0 = round(float(item["start_sec"]), 3)
        t1 = round(float(item["end_sec"]), 3)
        wx, wy = item.get("_ws_x"), item.get("_ws_y")
        ex, ey = item.get("_ws_endX"), item.get("_ws_endY")

        hl_tids: List[int] = []
        if item["passer"].get("track_id") is not None:
            hl_tids.append(int(item["passer"]["track_id"]))
        if item.get("receiver") and item["receiver"].get("track_id") is not None:
            rtid = int(item["receiver"]["track_id"])
            if rtid not in hl_tids:
                hl_tids.append(rtid)

        if item["event_type"] == "pass" and wx is not None and wy is not None and ex is not None and ey is not None:
            dx_ws = float(ex) - float(wx)
            dy_ws = abs(float(ey) - float(wy))

            # Switch of play
            if dy_ws >= 35.0:
                cues.append({
                    "cue_type": "switch_of_play",
                    "team": team,
                    "frame_range": [f0, f1],
                    "time_range_sec": [t0, t1],
                    "clock": item["clock"],
                    "primary_track_id": item["passer"].get("track_id"),
                    "track_ids": hl_tids,
                    "metric": {"lateral_y_span": round(dy_ws, 1)},
                    "description": f"{item['passer']['tts_label']} switches play across {dy_ws:.0f} pitch units",
                    "tts_hint": f"{item['passer']['tts_label']} switches the ball across the pitch.",
                })

            # Line-breaking pass (forward >= 10 WhoScored units bypassing >= 2 opponents on screen)
            if dx_ws >= 10.0:
                p_tid = item["passer"].get("track_id")
                r_tid = item["receiver"].get("track_id") if item.get("receiver") else None
                bypassed_opps: List[int] = []
                bodies_f = frame_bodies.get(min(sorted_f_keys, key=lambda fk: abs(fk - f0)), []) if sorted_f_keys else []
                p_box = next((b["bbox"] for b in bodies_f if int(b["tid"]) == p_tid), None) if p_tid is not None else None
                r_box = next((b["bbox"] for b in bodies_f if int(b["tid"]) == r_tid), None) if r_tid is not None else None
                if p_box is not None and r_box is not None:
                    px_lo = min(0.5 * (p_box[0] + p_box[2]), 0.5 * (r_box[0] + r_box[2]))
                    px_hi = max(0.5 * (p_box[0] + p_box[2]), 0.5 * (r_box[0] + r_box[2]))
                    for b in bodies_f:
                        role_b = str(tid_roles.get(int(b["tid"]), "REF"))
                        if role_b == "REF" or role_b == team or role_b == f"GK_{team}":
                            continue
                        bcx = 0.5 * (b["bbox"][0] + b["bbox"][2])
                        if px_lo < bcx < px_hi:
                            bypassed_opps.append(int(b["tid"]))
                if len(bypassed_opps) >= 2 or dx_ws >= 20.0:
                    cues.append({
                        "cue_type": "line_breaking_pass",
                        "team": team,
                        "frame_range": [f0, f1],
                        "time_range_sec": [t0, t1],
                        "clock": item["clock"],
                        "primary_track_id": p_tid,
                        "track_ids": hl_tids + bypassed_opps[:4],
                        "metric": {"forward_x_gain": round(dx_ws, 1), "opponents_bypassed": len(bypassed_opps)},
                        "description": f"Line-breaking forward pass (+{dx_ws:.0f}x, bypassed {len(bypassed_opps)} defenders)",
                        "tts_hint": f"{item['passer']['tts_label']} plays a line-breaking ball forward.",
                    })

            # Box entry
            if float(ex) >= 83.0 and 21.0 <= float(ey) <= 79.0 and float(wx) < 83.0:
                cues.append({
                    "cue_type": "box_entry",
                    "team": team,
                    "frame_range": [f0, f1],
                    "time_range_sec": [t0, t1],
                    "clock": item["clock"],
                    "primary_track_id": item["passer"].get("track_id"),
                    "track_ids": hl_tids,
                    "metric": {"end_x": round(float(ex), 1), "end_y": round(float(ey), 1)},
                    "description": f"{item['passer']['tts_label']} plays the ball into the penalty area",
                    "tts_hint": f"The ball is driven into the penalty box by {item['passer']['tts_label']}.",
                })

    # 2) Frame-geometry High Press cues (3+ OPPOSING non-REF defenders within 120px of ball carrier)
    def _is_ref_or_gk(role_s: str) -> bool:
        ru = str(role_s or "").upper()
        return ru == "REF" or ru == "REFEREE" or ru.startswith("GK")

    press_frames: List[Tuple[int, str, str, int, List[int], int]] = []
    for f_idx in sorted_f_keys:
        b_rec = ball_cache.get(f_idx)
        if b_rec is None or b_rec.get("predicted_only"):
            continue
        bx, by = float(b_rec["center"][0]), float(b_rec["center"][1])
        near_players: List[Tuple[float, int, str]] = []
        for b in frame_bodies.get(f_idx, []):
            role_b = str(tid_roles.get(int(b["tid"]), "REF"))
            if _is_ref_or_gk(role_b):
                continue
            cx = 0.5 * (b["bbox"][0] + b["bbox"][2])
            fy = float(b["bbox"][3])
            cy = 0.5 * (b["bbox"][1] + b["bbox"][3])
            d = min(math.hypot(cx - bx, fy - by), math.hypot(cx - bx, cy - by))
            if d <= press_radius_px:
                near_players.append((d, int(b["tid"]), role_b))
        if not near_players:
            continue
        near_players.sort(key=lambda x: x[0])
        # Actual ball carrier is the closest non-REF, non-GK player to the ball
        _, carrier_tid, carrier_team = near_players[0]
        # Pressing defenders MUST belong strictly to the OPPOSITE team (never carrier teammates, never REF!)
        opp_def_tids = sorted({
            tid_p for _, tid_p, team_p in near_players[1:]
            if team_p != carrier_team and not _is_ref_or_gk(team_p)
        })
        if len(opp_def_tids) >= press_min_defenders:
            press_team = next(
                (team_p for _, tid_p, team_p in near_players[1:] if tid_p == opp_def_tids[0]),
                None,
            )
            if press_team and press_team != carrier_team:
                press_frames.append((int(f_idx), press_team, carrier_team, int(carrier_tid), opp_def_tids, len(opp_def_tids)))

    # Group contiguous high-press frames (merge gaps <= 16 video frames)
    if press_frames:
        def _emit_press_cue(f0_p: int, f1_p: int, p_team: str, c_team: str, c_tid: int, d_tids: Set[int], pk: int) -> Dict[str, Any]:
            clean_defs = sorted(t for t in d_tids if t != c_tid)
            return {
                "cue_type": "high_press",
                "team": p_team,
                "carrier_team": c_team,
                "carrier_track_id": int(c_tid),
                "pressing_team": p_team,
                "pressing_track_ids": clean_defs,
                "frame_range": [f0_p, f1_p],
                "time_range_sec": [round(clip_start_sec + f0_p / fps, 3), round(clip_start_sec + f1_p / fps, 3)],
                "clock": _format_clock(clip_start_sec + f0_p / fps),
                "primary_track_id": int(c_tid),
                "track_ids": [int(c_tid)] + clean_defs,
                "metric": {"peak_defenders_within_120px": int(pk)},
                "description": f"{p_team} high press on {c_team} carrier ({pk} defenders within {int(press_radius_px)}px)",
                "tts_hint": f"{p_team} swarms the {c_team} ball carrier with {pk} pressing defenders.",
            }

        cur_f0, cur_f1, cur_pt, cur_ct, cur_ctid, cur_defs, cur_peak = (
            press_frames[0][0], press_frames[0][0], press_frames[0][1],
            press_frames[0][2], press_frames[0][3], set(press_frames[0][4]), press_frames[0][5],
        )
        for f_p, pt_p, ct_p, ctid_p, dtids_p, cnt_p in press_frames[1:]:
            if f_p - cur_f1 <= 16 and pt_p == cur_pt and ct_p == cur_ct:
                cur_f1 = f_p
                cur_defs.update(dtids_p)
                if cnt_p >= cur_peak:
                    cur_peak = cnt_p
                    cur_ctid = ctid_p
            else:
                if cur_f1 - cur_f0 >= 4:
                    cues.append(_emit_press_cue(cur_f0, cur_f1, cur_pt, cur_ct, cur_ctid, cur_defs, cur_peak))
                cur_f0, cur_f1, cur_pt, cur_ct, cur_ctid, cur_defs, cur_peak = (
                    f_p, f_p, pt_p, ct_p, ctid_p, set(dtids_p), cnt_p,
                )
        if cur_f1 - cur_f0 >= 4:
            cues.append(_emit_press_cue(cur_f0, cur_f1, cur_pt, cur_ct, cur_ctid, cur_defs, cur_peak))

    cues.sort(key=lambda c: (int(c["frame_range"][0]), c["cue_type"]))
    return cues


def export_tactical_timeline(
    run_dir: Path,
    ws_json_path: Path,
    start_sec: float = 660.0,
    out_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Exports self-contained `tactical_timeline.json` from a completed v12 + Pass 3 run directory."""
    run_dir = Path(run_dir)
    report = json.loads((run_dir / "tracking_report.json").read_text(encoding="utf-8"))
    cache_path = run_dir / "pass12_cache.pkl"
    with open(cache_path, "rb") as fh:
        cache = pickle.load(fh)

    fps = float(cache.get("fps", 30.0))
    w_img = int(cache.get("w_img", 1920))
    h_img = int(cache.get("h_img", 1040))
    stride = int(report.get("stride", cache.get("stride", 2)))
    cut_frame = int(report.get("cut_frame", cache.get("cut_frame", 2502)))
    clip_end_sec = float(start_sec) + float(cut_frame) / max(1.0, fps)

    ws_ctx = load_whoscored_context(Path(ws_json_path), start_sec, clip_end_sec)
    rosters = ws_ctx["rosters"]
    touches = ws_ctx["touches"]
    home_short = str(ws_ctx["home_short"])
    away_short = str(ws_ctx["away_short"])
    home_atk = int(report.get("home_attack_sign", 1))

    team_name_by_short = {home_short: str(rosters["home"]["name"]), away_short: str(rosters["away"]["name"])}
    attack_sign_by_short = {home_short: home_atk, away_short: -home_atk}

    st_h, tid_roles, _ = _reconstruct_v12_tracks(
        cache_path=cache_path,
        report=report,
        home_short=home_short,
        away_short=away_short,
    )

    frame_bodies: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for stid, hist in st_h.items():
        role = str(tid_roles.get(stid, "REF"))
        for f_idx, bbox, kb in hist:
            cx_b = 0.5 * (bbox[0] + bbox[2])
            bh_b = max(1.0, bbox[3] - bbox[1])
            frame_bodies[int(f_idx)].append({
                "tid": int(stid),
                "bbox": bbox,
                "foot": [cx_b, bbox[3]],
                "height": bh_b,
                "kit_bucket": kb,
                "role": role,
            })

    ball_backend = str(cache.get("ball_backend", report.get("ball_backend", "wasb"))).lower()
    b_src = "wasb" if ("wasb" in ball_backend and "hybrid" not in ball_backend) else "yolo"
    ball_cache, _ = solve_ball_trajectory(
        frame_order=sorted(frame_bodies.keys()),
        raw_candidates=cache.get("raw_ball_candidates", {}),
        player_data_by_frame=frame_bodies,
        cum_pan=cache.get("cum_pan", {}),
        pitch_top_profiles=cache.get("pitch_top_profiles", {}),
        w_img=w_img,
        h_img=h_img,
        source=b_src,
    )

    certain_by_tid = {int(c["tid"]): dict(c) for c in report.get("certain_tracks", [])}
    probable_by_tid = {int(p["tid"]): dict(p) for p in report.get("probable_tracks", [])}

    possession_chain = build_possession_chain(
        touches=touches,
        anchor_records=report.get("anchor_records", []),
        ball_cache=ball_cache,
        certain_by_tid=certain_by_tid,
        probable_by_tid=probable_by_tid,
        track_history=st_h,
        team_name_by_short=team_name_by_short,
        attack_sign_by_short=attack_sign_by_short,
        clip_start_sec=start_sec,
        fps=fps,
        stride=stride,
        cut_frame=cut_frame,
        w_img=w_img,
    )

    keyframes_1hz = build_keyframes_1hz(
        frame_bodies=frame_bodies,
        tid_roles=tid_roles,
        ball_cache=ball_cache,
        certain_by_tid=certain_by_tid,
        probable_by_tid=probable_by_tid,
        team_name_by_short=team_name_by_short,
        attack_sign_by_short=attack_sign_by_short,
        clip_start_sec=start_sec,
        fps=fps,
        stride=stride,
        cut_frame=cut_frame,
        w_img=w_img,
        h_img=h_img,
    )

    telestration_cues = detect_telestration_cues(
        possession_chain=possession_chain,
        frame_bodies=frame_bodies,
        tid_roles=tid_roles,
        ball_cache=ball_cache,
        fps=fps,
        clip_start_sec=start_sec,
    )

    # Strip internal `_ws_*` helper keys before writing clean JSON schema
    clean_chain = [
        {k: v for k, v in item.items() if not k.startswith("_")}
        for item in possession_chain
    ]

    # Export dense per-track trajectories (>=15Hz native tracker cadence) so Remotion foot rings
    # stay locked onto players during rapid broadcast whip-pans (eliminates 1Hz interpolation lag!).
    dense_tracks: Dict[str, List[List[float]]] = {}
    for stid, hist in st_h.items():
        role = str(tid_roles.get(int(stid), "REF"))
        if role == "REF":
            continue
        pts: List[List[float]] = []
        for f_idx, bbox, _kb in hist:
            if int(f_idx) >= cut_frame:
                continue
            t_rel = round(float(f_idx) / max(1.0, float(fps)), 3)
            fx = round(0.5 * (float(bbox[0]) + float(bbox[2])), 1)
            fy = round(float(bbox[3]), 1)
            pts.append([t_rel, fx, fy])
        if pts:
            dense_tracks[str(int(stid))] = pts

    timeline = {
        "metadata": {
            "fps": round(fps, 3),
            "resolution": {"width": w_img, "height": h_img},
            "stride": stride,
            "cut_frame": cut_frame,
            "match_clock_range": {
                "start_sec": round(float(start_sec), 3),
                "end_sec": round(clip_end_sec, 3),
                "duration_sec": round(clip_end_sec - float(start_sec), 3),
                "start_clock": _format_clock(start_sec),
                "end_clock": _format_clock(clip_end_sec),
            },
            "home_team": {"short": home_short, "name": team_name_by_short[home_short]},
            "away_team": {"short": away_short, "name": team_name_by_short[away_short]},
            "home_attack_sign": home_atk,
            "team_colors": _derive_team_colors(report.get("kit_mapping", {}), home_short, away_short),
            "certain_count": len(certain_by_tid),
            "probable_count": len(probable_by_tid),
            "total_identified_players": int(report.get("total_identified_players", len({c["name"] for c in certain_by_tid.values()} | {p["name"] for p in probable_by_tid.values()}))),
            "ball_detected_frame_pct": float(report.get("ball_detected_frame_pct", 0.0)),
            "same_frame_duplicate_names": int(report.get("same_frame_duplicate_names", 0)),
        },
        "possession_chain": clean_chain,
        "keyframes_1hz": keyframes_1hz,
        "dense_tracks": dense_tracks,
        "telestration_cues": telestration_cues,
    }

    target_out = Path(out_path) if out_path is not None else (run_dir / "tactical_timeline.json")
    target_out.write_text(json.dumps(timeline, indent=2), encoding="utf-8")
    logger.info(
        "[Timeline Export] Saved %s | chain=%d events | keyframes_1hz=%d | cues=%d",
        target_out,
        len(clean_chain),
        len(keyframes_1hz),
        len(telestration_cues),
    )
    return timeline


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Export tactical_timeline.json for Remotion & Kokoro TTS")
    ap.add_argument("--run-dir", default="output/screen_rec_171709_v12_pass3")
    ap.add_argument("--whoscored", required=True)
    ap.add_argument("--start-sec", type=float, default=660.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    export_tactical_timeline(
        run_dir=Path(args.run_dir),
        ws_json_path=Path(args.whoscored),
        start_sec=args.start_sec,
        out_path=Path(args.out) if args.out else None,
    )
