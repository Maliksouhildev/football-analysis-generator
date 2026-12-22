"""
End-to-End Dynamic Football Clip Tracker + Velocity-Extrapolated Hungarian Stitching
+ Stateful Ball Continuity + Two-Pass Kit Filtering + Feet-Only Kick-Impulse Anchoring
+ Anti-Poisoning Conflict Splitting + Gemini VLM Elimination Guessing.

Zero hardcoded teams, players, or formations:
1. Dynamically loads Starting XI, shirt numbers, positions, and substitutions from WhoScored JSON.
2. Pass 1: Runs BoT-SORT (botsort_football.yaml, stride=2, conf=0.15) + phase-correlation camera pan
   + global velocity-extrapolated Hungarian tracklet stitching.
3. Pass 2A: Runs StatefulBallTracker (sock filtering, 2D speed gating, dropout interpolation) across
   WhoScored [-1.8s, +1.6s] touch windows.
4. Pass 2B: Two-pass dynamic kit lock -> strict same-team feet-only kick-impulse anchoring ->
   anti-poisoning conflict splitting at crossing/midpoint frames.
5. Pass 3 & 4: Preserves Gemini Vision elimination guessing and MP4/screenshot rendering interfaces.
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import math
import os
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import requests
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO

from vision_pipeline.ball_carrier_detector import StatefulBallTracker, TiledBallCarrierDetector

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("vision_pipeline.full_clip_tracker_sync")

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BOTSORT_CFG = REPO_ROOT / "configs" / "botsort_football.yaml"
DEFAULT_PLAYER_OV_MODEL = REPO_ROOT / "models" / "yolov8n_openvino_model"


def resolve_default_player_model() -> str:
    if DEFAULT_PLAYER_OV_MODEL.is_dir():
        return str(DEFAULT_PLAYER_OV_MODEL)
    return "yolov8n.pt"


def load_whoscored_context(ws_json_path: Path, clip_start_sec: float, clip_end_sec: float) -> Dict[str, Any]:
    """Dynamically extracts active rosters, formations, and ball-touch events from WhoScored JSON."""
    raw = json.loads(ws_json_path.read_text(encoding="utf-8"))
    pmap = {int(k): v for k, v in raw.get("playerIdNameDictionary", {}).items()}
    clip_min = int(clip_start_sec // 60)

    rosters: Dict[str, Dict[str, Any]] = {}
    tmap: Dict[int, str] = {}
    team_short_map: Dict[int, str] = {}

    for side in ("home", "away"):
        t = raw[side]
        tid = int(t["teamId"])
        tname = t.get("name", side.title())
        short = tname[:3].upper()
        tmap[tid] = tname
        team_short_map[tid] = short

        formations = t.get("formations", [])
        formation = formations[0].get("formationName", "?") if formations else "?"

        active_players = []
        for p in t.get("players", []):
            is_starter = bool(p.get("isFirstEleven"))
            sub_in = p.get("subbedInExpandedMinutes")
            sub_out = p.get("subbedOutExpandedMinutes")
            active = (is_starter and (sub_out is None or clip_min < int(sub_out))) or (
                sub_in is not None and clip_min >= int(sub_in) and (sub_out is None or clip_min < int(sub_out))
            )
            if active:
                active_players.append({
                    "player_id": p.get("playerId"),
                    "name": p.get("name", pmap.get(int(p.get("playerId", 0)), "Unknown")),
                    "shirtNo": p.get("shirtNo"),
                    "position": p.get("position", "?"),
                })

        rosters[side] = {
            "team_id": tid,
            "name": tname,
            "short": short,
            "formation": formation,
            "active_players": active_players,
        }

    touches: List[Dict[str, Any]] = []
    for ev in raw.get("events", []):
        if not ev.get("isTouch"):
            continue
        m = int(ev.get("minute") or 0)
        s = int(ev.get("second") or 0)
        t_sec = m * 60 + s
        if clip_start_sec <= t_sec <= clip_end_sec:
            tid = int(ev["teamId"]) if ev.get("teamId") is not None else -1
            pid = int(ev["playerId"]) if ev.get("playerId") is not None else None
            pname = pmap.get(pid, "?") if pid is not None else "?"
            touches.append({
                "t_sec": t_sec,
                "clock": f"{m:02d}:{s:02d}",
                "team_name": tmap.get(tid, "?"),
                "team_short": team_short_map.get(tid, "?"),
                "player": pname,
                "player_id": pid,
                "type": ev.get("type", {}).get("displayName", ""),
                "x": ev.get("x"),
                "y": ev.get("y"),
            })

    return {"rosters": rosters, "touches": touches, "home_short": rosters["home"]["short"], "away_short": rosters["away"]["short"]}


def classify_kit_dynamic(
    frame: np.ndarray,
    turf_mask: np.ndarray,
    x1: float, y1: float, x2: float, y2: float,
) -> str:
    """Classifies upper-torso shirt color into LIGHT, DARK, or REF using median BGR/HSV."""
    h_img, w_img = frame.shape[:2]
    tx1 = max(0, int(x1 + (x2 - x1) * 0.28))
    tx2 = min(w_img, int(x2 - (x2 - x1) * 0.28))
    ty1 = max(0, int(y1 + (y2 - y1) * 0.20))
    ty2 = min(h_img, int(y1 + (y2 - y1) * 0.45))
    patch = frame[ty1:ty2, tx1:tx2]
    if patch.size == 0:
        return "DARK"

    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    med_h = float(np.median(hsv[:, :, 0]))
    med_s = float(np.median(hsv[:, :, 1]))
    med_v = float(np.median(hsv[:, :, 2]))
    med_b, med_g, med_r = [float(np.median(patch[:, :, c])) for c in range(3)]

    if med_v > 148 and med_s < 65:
        return "LIGHT"

    if (
        (med_b - med_r > 28 and med_g > 120 and med_b > 135)
        or (82 <= med_h <= 102 and med_s > 90 and med_v > 135)
        or (20 <= med_h <= 38 and med_s > 120 and med_v > 150)
    ):
        return "REF"

    fy = min(h_img - 1, int(y2))
    fx = min(w_img - 1, max(0, int((x1 + x2) / 2.0)))
    turf_above = int(np.sum(turf_mask[max(0, int(y1)):fy, max(0, fx - 10):min(w_img, fx + 10)] > 0))
    if y1 < 175 and turf_above < 60:
        return "REF"

    return "DARK"


def estimate_camera_pan(prev_gray: np.ndarray, curr_gray: np.ndarray) -> Tuple[float, float]:
    """Fast phase-correlation estimate of global camera pan (dx, dy) in full-res pixels."""
    shift, _ = cv2.phaseCorrelate(np.float32(prev_gray), np.float32(curr_gray))
    return float(shift[0] * 4.0), float(shift[1] * 4.0)


def _compute_clamped_velocity(
    pts: List[Tuple[int, float, float]],
    fps: float,
    max_sprint_px_per_sec: float = 240.0,
) -> Tuple[float, float]:
    """Computes median per-second world velocity over 2-5 samples, clamped to realistic sprint speed."""
    if len(pts) < 2:
        return 0.0, 0.0
    vxs, vys = [], []
    for k in range(1, len(pts)):
        df = pts[k][0] - pts[k - 1][0]
        if df <= 0:
            continue
        dt = df / fps
        vxs.append((pts[k][1] - pts[k - 1][1]) / dt)
        vys.append((pts[k][2] - pts[k - 1][2]) / dt)
    if not vxs:
        return 0.0, 0.0
    vx = float(np.median(vxs))
    vy = float(np.median(vys))
    spd = math.hypot(vx, vy)
    if spd > max_sprint_px_per_sec:
        scale = max_sprint_px_per_sec / spd
        vx *= scale
        vy *= scale
    return vx, vy


def stitch_tracklets(
    track_history: Dict[int, List[Tuple[int, List[float], str]]],
    cum_pan: Dict[int, Tuple[float, float]],
    fps: float,
    max_gap_frames: int = 90,
    max_sprint_px_per_sec: float = 240.0,
) -> Tuple[Dict[int, List[Tuple[int, List[float], str]]], Dict[int, str]]:
    """
    Global velocity-extrapolated Hungarian tracklet stitching:
    - Computes pan-compensated world exit/entry velocities (clamped to realistic sprint speed)
      and median start/end bbox heights per tracklet.
    - Builds a time-scaled cost matrix for non-overlapping same-kit tracklets across
      1 <= gap_frames <= 90 (up to 3.0s):
        p_pred = p_end_A + v_end_A * gap_sec
        max_dist = 45.0 + 130.0 * gap_sec
        height_rel_diff <= 0.30
        cost = extrapolated_dist + abs(h_end_A - h_start_B) * 2.0
    - Solves globally via scipy.optimize.linear_sum_assignment and chains A -> B -> C into ST<id>.
    """
    by_kit: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for tid, hist in track_history.items():
        if not hist:
            continue
        hist_sorted = sorted(hist, key=lambda x: x[0])
        maj_kb = Counter(item[2] for item in hist_sorted).most_common(1)[0][0]

        world_pts: List[Tuple[int, float, float]] = []
        heights: List[float] = []
        for f_idx, bbox, _ in hist_sorted:
            px, py = cum_pan.get(f_idx, (0.0, 0.0))
            wx = (bbox[0] + bbox[2]) / 2.0 + px
            wy = (bbox[1] + bbox[3]) / 2.0 + py
            world_pts.append((f_idx, wx, wy))
            heights.append(max(1.0, bbox[3] - bbox[1]))

        start_slice = world_pts[: min(5, len(world_pts))]
        end_slice = world_pts[-min(5, len(world_pts)):]
        v_start = _compute_clamped_velocity(start_slice, fps, max_sprint_px_per_sec)
        v_end = _compute_clamped_velocity(end_slice, fps, max_sprint_px_per_sec)
        h_start = float(np.median(heights[: min(5, len(heights))]))
        h_end = float(np.median(heights[-min(5, len(heights)):]))

        by_kit[maj_kb].append({
            "tid": tid,
            "kit": maj_kb,
            "f_start": world_pts[0][0],
            "f_end": world_pts[-1][0],
            "p_start": (world_pts[0][1], world_pts[0][2]),
            "p_end": (world_pts[-1][1], world_pts[-1][2]),
            "v_start": v_start,
            "v_end": v_end,
            "h_start": h_start,
            "h_end": h_end,
        })

    parent: Dict[int, int] = {tid: tid for tid in track_history.keys()}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    INF = 1e9
    for kit, nodes in by_kit.items():
        n = len(nodes)
        if n < 2:
            continue
        nodes.sort(key=lambda m: m["f_start"])
        cost_matrix = np.full((n, n), INF, dtype=np.float64)

        for i in range(n):
            a = nodes[i]
            for j in range(n):
                if i == j:
                    continue
                b = nodes[j]
                gap_frames = b["f_start"] - a["f_end"]
                if not (1 <= gap_frames <= max_gap_frames):
                    continue
                gap_sec = gap_frames / fps

                pred_x = a["p_end"][0] + a["v_end"][0] * gap_sec
                pred_y = a["p_end"][1] + a["v_end"][1] * gap_sec
                extrapolated_dist = math.hypot(pred_x - b["p_start"][0], pred_y - b["p_start"][1])

                max_dist = 45.0 + 130.0 * gap_sec
                if extrapolated_dist > max_dist:
                    continue

                h_diff = abs(a["h_end"] - b["h_start"])
                if h_diff / max(a["h_end"], b["h_start"], 1.0) > 0.30:
                    continue

                cost_matrix[i, j] = extrapolated_dist + h_diff * 2.0

        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        # Valid edges form disjoint directed chains A -> B -> C; union into root track ID
        for r, c in zip(row_ind, col_ind):
            if cost_matrix[r, c] < INF * 0.5:
                root_a = find(nodes[r]["tid"])
                root_b = find(nodes[c]["tid"])
                if root_a != root_b:
                    # Keep the earlier tracklet as root
                    parent[root_b] = root_a

    stitched: Dict[int, List[Tuple[int, List[float], str]]] = defaultdict(list)
    for tid, hist in track_history.items():
        if hist:
            stitched[find(tid)].extend(hist)

    stitched_kit: Dict[int, str] = {}
    for root_tid, hist in list(stitched.items()):
        by_f: Dict[int, Tuple[int, List[float], str]] = {}
        for item in hist:
            by_f[item[0]] = item
        stitched[root_tid] = [by_f[f] for f in sorted(by_f.keys())]
        stitched_kit[root_tid] = Counter(item[2] for item in stitched[root_tid]).most_common(1)[0][0]

    return stitched, stitched_kit


def infer_team_kit_mapping(
    unambiguous_votes: List[Tuple[str, str]],
    home_short: str,
    away_short: str,
) -> Tuple[Dict[str, str], float]:
    """
    Locks LIGHT/DARK <-> team_short from high-confidence unambiguous pre-pass votes.
    Returns (kit_to_team_map, confidence_fraction).
    """
    votes: Dict[str, Counter] = {home_short: Counter(), away_short: Counter()}
    for tshort, kb in unambiguous_votes:
        if kb in ("LIGHT", "DARK") and tshort in votes:
            votes[tshort][kb] += 1

    score_home_light = votes[home_short]["LIGHT"] + votes[away_short]["DARK"]
    score_away_light = votes[away_short]["LIGHT"] + votes[home_short]["DARK"]
    total = score_home_light + score_away_light

    if score_home_light >= score_away_light:
        light_team, dark_team = home_short, away_short
        agreeing = score_home_light
    else:
        light_team, dark_team = away_short, home_short
        agreeing = score_away_light

    confidence = (agreeing / float(total)) if total > 0 else 0.0
    return {"LIGHT": light_team, "DARK": dark_team, "REF": "REF"}, confidence


def split_conflicting_tracks(
    anchors_by_tid: Dict[int, List[Dict[str, Any]]],
    stitched_history: Dict[int, List[Tuple[int, List[float], str]]],
    stitched_kit: Dict[int, str],
    tid_team_short: Dict[int, str],
    frame_bodies: Dict[int, List[Dict[str, Any]]],
    shirt_lookup: Dict[str, Any],
) -> Tuple[Dict[int, Dict[str, Any]], int]:
    """
    Anti-Poisoning Conflict Splitting:
    If a stitched tracklet ST<id> receives anchors for 2+ different WhoScored players at
    timestamps t1 < t2, splits ST<id> at the crossing frame t_split inside [t1, t2] where
    ST<id> was closest to another same-kit tracklet (within 80px, else midpoint (t1+t2)//2).
    Updates stitched_history, stitched_kit, tid_team_short, and frame_bodies in-place.
    """
    certain_tid_info: Dict[int, Dict[str, Any]] = {}
    conflict_splits = 0
    next_tid = (max(stitched_history.keys()) + 1000) if stitched_history else 10000

    for orig_tid, anchor_list in list(anchors_by_tid.items()):
        if not anchor_list or orig_tid not in stitched_history:
            continue

        # Sort anchors chronologically and collapse consecutive identical-player anchors
        anchor_list.sort(key=lambda a: a["frame"])
        grouped: List[Dict[str, Any]] = []
        for a in anchor_list:
            if not grouped or grouped[-1]["touch"]["player"] != a["touch"]["player"]:
                grouped.append(a)
            elif a["dist"] < grouped[-1]["dist"]:
                grouped[-1] = a

        if len(grouped) == 1:
            a = grouped[0]
            w = a["touch"]
            hist = stitched_history[orig_tid]
            certain_tid_info[orig_tid] = {
                "tid": orig_tid,
                "name": w["player"],
                "shirtNo": shirt_lookup.get(w["player"]),
                "team_short": w["team_short"],
                "dist": a["dist"],
                "consec": int(a.get("consec", 1)),
                "anchor_frame": a["frame"],
                "clock": w["clock"],
                "span_frames": [hist[0][0], hist[-1][0]],
            }
            continue

        # Multi-player conflict detected on orig_tid -> compute split frames between adjacent players
        kit_bucket = stitched_kit[orig_tid]
        team_short = tid_team_short[orig_tid]
        full_hist = stitched_history[orig_tid]
        hist_by_f = {f: bbox for f, bbox, _ in full_hist}

        split_points: List[int] = []
        for k in range(len(grouped) - 1):
            t1 = grouped[k]["frame"]
            t2 = grouped[k + 1]["frame"]
            best_split_f = (t1 + t2) // 2
            min_peer_dist = 80.0

            for f_idx in sorted(hist_by_f.keys()):
                if not (t1 <= f_idx <= t2):
                    continue
                b_self = hist_by_f[f_idx]
                sx = (b_self[0] + b_self[2]) / 2.0
                sy = (b_self[1] + b_self[3]) / 2.0
                for peer in frame_bodies.get(f_idx, []):
                    if peer["tid"] == orig_tid or peer["kit_bucket"] != kit_bucket:
                        continue
                    pb = peer["bbox"]
                    px = (pb[0] + pb[2]) / 2.0
                    py = (pb[1] + pb[3]) / 2.0
                    d = math.hypot(sx - px, sy - py)
                    if d < min_peer_dist:
                        min_peer_dist = d
                        best_split_f = f_idx

            split_points.append(best_split_f)
            conflict_splits += 1

        # Partition full_hist into len(grouped) sub-tracklets
        boundaries = [-1] + split_points + [10**9]
        for seg_idx, anchor in enumerate(grouped):
            lo, hi = boundaries[seg_idx], boundaries[seg_idx + 1]
            seg_hist = [item for item in full_hist if lo < item[0] <= hi]
            if not seg_hist:
                continue

            seg_tid = orig_tid if seg_idx == 0 else next_tid
            if seg_idx > 0:
                next_tid += 1

            stitched_history[seg_tid] = seg_hist
            stitched_kit[seg_tid] = kit_bucket
            tid_team_short[seg_tid] = team_short

            # Re-tag frame_bodies entries belonging to this split segment
            if seg_tid != orig_tid:
                seg_frames = {item[0] for item in seg_hist}
                for f_idx in seg_frames:
                    for b in frame_bodies.get(f_idx, []):
                        if b["tid"] == orig_tid:
                            b["tid"] = seg_tid

            w = anchor["touch"]
            certain_tid_info[seg_tid] = {
                "tid": seg_tid,
                "name": w["player"],
                "shirtNo": shirt_lookup.get(w["player"]),
                "team_short": w["team_short"],
                "dist": anchor["dist"],
                "consec": int(anchor.get("consec", 1)),
                "anchor_frame": anchor["frame"],
                "clock": w["clock"],
                "span_frames": [seg_hist[0][0], seg_hist[-1][0]],
            }

    # Enforce physical bijection: the same player cannot be CERTAIN on two overlapping tracklets simultaneously
    by_name: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for info in certain_tid_info.values():
        by_name[info["name"]].append(info)
    for pname, infos in by_name.items():
        if len(infos) < 2:
            continue
        # Rank stronger anchors first (higher hysteresis consec, then tighter foot distance)
        infos.sort(key=lambda x: (-int(x.get("consec", 1)), float(x["dist"])))
        kept: List[Dict[str, Any]] = []
        for cand in infos:
            s1, e1 = cand["span_frames"]
            overlaps = any(max(s1, k["span_frames"][0]) <= min(e1, k["span_frames"][1]) for k in kept)
            if overlaps:
                certain_tid_info.pop(cand["tid"], None)
            else:
                kept.append(cand)

    return certain_tid_info, conflict_splits


def build_montage_and_guess_gemini(
    ref_frame: np.ndarray,
    unanchored_tracks: List[Dict[str, Any]],
    certain_anchors: List[Dict[str, Any]],
    remaining_rosters: Dict[str, List[Dict[str, Any]]],
    rosters_meta: Dict[str, Any],
    out_dir: Path,
) -> Dict[int, Dict[str, Any]]:
    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key or not unanchored_tracks:
        return {}

    ref_vis = ref_frame.copy()
    for a in certain_anchors:
        x1, y1, x2, y2 = map(int, a["bbox"])
        cv2.rectangle(ref_vis, (x1, y1), (x2, y2), (0, 255, 0), 3)
        cv2.putText(ref_vis, f"CERTAIN: {a['name']} ({a['team_short']})", (x1, max(20, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
    for u in unanchored_tracks:
        x1, y1, x2, y2 = map(int, u["bbox"])
        cv2.rectangle(ref_vis, (x1, y1), (x2, y2), (0, 180, 255), 2)
        cv2.putText(ref_vis, f"T{u['tid']} ({u['team_short']})", (x1, max(20, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 180, 255), 2)

    ref_path = out_dir / "gemini_ref_frame.jpg"
    cv2.imwrite(str(ref_path), ref_vis)

    cols = min(6, max(1, len(unanchored_tracks)))
    rows = math.ceil(len(unanchored_tracks) / cols)
    cw, ch = 150, 210
    grid = Image.new("RGB", (cols * cw, rows * ch), (20, 24, 32))
    draw = ImageDraw.Draw(grid)
    h_img, w_img = ref_frame.shape[:2]

    for idx, u in enumerate(unanchored_tracks):
        x1, y1, x2, y2 = map(int, u["bbox"])
        pad_w, pad_h = int((x2 - x1) * 0.25), int((y2 - y1) * 0.15)
        cx1, cy1 = max(0, x1 - pad_w), max(0, y1 - pad_h)
        cx2, cy2 = min(w_img, x2 + pad_w), min(h_img, y2 + pad_h)
        crop_bgr = ref_frame[cy1:cy2, cx1:cx2]
        if crop_bgr.size == 0:
            continue
        crop_pil = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)).resize((cw - 16, ch - 40))
        r_i, c_i = divmod(idx, cols)
        ox, oy = c_i * cw, r_i * ch
        grid.paste(crop_pil, (ox + 8, oy + 30))
        draw.text((ox + 8, oy + 6), f"T{u['tid']} ({u['team_short']})", fill=(255, 200, 0))

    montage_path = out_dir / "gemini_unanchored_montage.jpg"
    grid.save(str(montage_path), quality=92)

    spatial_desc = []
    for u in unanchored_tracks:
        ux, uy = u["center"]
        rels = []
        for a in certain_anchors[:5]:
            ax, ay = a["center"]
            dx = "right of" if ux > ax + 40 else ("left of" if ux < ax - 40 else "inline with")
            dy = "below" if uy > ay + 40 else ("above" if uy < ay - 40 else "same depth as")
            rels.append(f"{dx} & {dy} {a['name']}({a['team_short']})")
        spatial_desc.append(f"- T{u['tid']} ({u['team_short']}, screen_xy=({int(ux)},{int(uy)})): {'; '.join(rels[:3])}")

    home_meta = rosters_meta["home"]
    away_meta = rosters_meta["away"]
    prompt = f"""You are an elite football tactical analyst identifying unanchored player tracks in a broadcast frame.
We ALREADY know the CERTAIN players (labeled green on the full-pitch reference image):
{json.dumps([{'name': a['name'], 'team': a['team_short'], 'xy': [int(a['center'][0]), int(a['center'][1])]} for a in certain_anchors], indent=2)}

Unanchored tracks to identify (shown in the cropped sprite montage AND amber boxes on the full frame):
{chr(10).join(spatial_desc)}

Remaining ELIMINATED-FREE active roster candidates (DO NOT reuse any CERTAIN player already locked):
- {home_meta['name']} ({home_meta['short']}, formation {home_meta['formation']}):
{json.dumps(remaining_rosters['home'], indent=2)}
- {away_meta['name']} ({away_meta['short']}, formation {away_meta['formation']}):
{json.dumps(remaining_rosters['away'], indent=2)}

Using visible jersey numbers, hair/skin/build cues, and pitch position relative to CERTAIN anchors, return ONLY valid JSON:
{{
  "guesses": [
    {{
      "tid": <int>,
      "player_name": "<exact name from remaining roster>",
      "shirtNo": <int or null>,
      "confidence": <0.0..1.0>,
      "reason": "<brief visual + positional cue>"
    }}
  ]
}}"""

    def encode_b64(p: Path) -> str:
        return base64.b64encode(p.read_bytes()).decode("utf-8")

    url_models = [
        "gemini-3.5-flash",
        "gemini-3-flash-preview",
        "gemini-3.1-flash-lite",
        "gemini-2.5-flash",
        "gemini-flash-latest",
    ]
    payload = {
        "contents": [{
            "parts": [
                {"inlineData": {"mimeType": "image/jpeg", "data": encode_b64(ref_path)}},
                {"inlineData": {"mimeType": "image/jpeg", "data": encode_b64(montage_path)}},
                {"text": prompt},
            ]
        }],
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.1},
    }

    for model_name in url_models:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"
        try:
            resp = requests.post(url, json=payload, timeout=45)
            if resp.status_code in (404, 429, 503):
                logger.warning("Gemini model %s returned HTTP %s; failing over...", model_name, resp.status_code)
                time.sleep(1.5)
                continue
            if resp.status_code != 200:
                continue
            text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
            parsed = json.loads(text)
            guesses: Dict[int, Dict[str, Any]] = {}
            used_names = set()
            for g in parsed.get("guesses", []):
                tid = int(g["tid"])
                pname = str(g["player_name"])
                if pname in used_names:
                    continue
                used_names.add(pname)
                guesses[tid] = g
            logger.info("Gemini VLM succeeded via %s (%d guesses)", model_name, len(guesses))
            return guesses
        except Exception as e:
            logger.warning("Gemini model %s failed: %s", model_name, e)
    return {}


def run_full_pipeline(
    video_path: str,
    ws_json_path: Path,
    out_dir: Path,
    clip_start_sec: float = 660.0,
    stride: int = 2,
    max_seconds: Optional[float] = None,
    tracker_cfg: Optional[Path] = None,
) -> Dict[str, Any]:
    t_start = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    botsort_cfg_path = Path(tracker_cfg) if tracker_cfg else DEFAULT_BOTSORT_CFG
    if not botsort_cfg_path.is_file():
        raise FileNotFoundError(f"Custom BoT-SORT config not found: {botsort_cfg_path}")

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if max_seconds is not None and max_seconds > 0:
        total_frames = min(total_frames, int(max_seconds * fps))
    w_img = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h_img = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    clip_end_sec = clip_start_sec + total_frames / fps

    ctx = load_whoscored_context(ws_json_path, clip_start_sec, clip_end_sec)
    rosters = ctx["rosters"]
    touches = ctx["touches"]
    home_short, away_short = ctx["home_short"], ctx["away_short"]
    logger.info(
        f"Loaded dynamic rosters: {rosters['home']['name']} ({len(rosters['home']['active_players'])}) "
        f"vs {rosters['away']['name']} ({len(rosters['away']['active_players'])}) | {len(touches)} touches"
    )

    # =========================================================================
    # PASS 1: Stride=2 BoT-SORT (botsort_football.yaml, conf=0.15) + Pan + Hungarian Stitching
    # =========================================================================
    player_model_path = resolve_default_player_model()
    logger.info(
        f"Pass 1: Running BoT-SORT ({Path(player_model_path).name}, {botsort_cfg_path.name}, stride={stride}, conf=0.15) "
        "+ camera-pan estimation..."
    )
    body_model = YOLO(player_model_path, task="detect")
    raw_track_history: Dict[int, List[Tuple[int, List[float], str]]] = defaultdict(list)
    cum_pan: Dict[int, Tuple[float, float]] = {}
    prev_small_gray = None
    pan_x, pan_y = 0.0, 0.0
    cut_frame = total_frames
    frame_area = w_img * h_img

    for f_idx in range(0, total_frames, stride):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
        ok, frame = cap.read()
        if not ok:
            break
        work = frame.copy()
        work[:45, :] = 0
        work[880:, :] = 0

        small_gray = cv2.resize(cv2.cvtColor(work[160:860, :], cv2.COLOR_BGR2GRAY), (w_img // 4, 700 // 4))
        if prev_small_gray is not None:
            dx, dy = estimate_camera_pan(prev_small_gray, small_gray)
            pan_x += dx
            pan_y += dy
        prev_small_gray = small_gray
        cum_pan[f_idx] = (pan_x, pan_y)

        hsv_full = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)
        turf_mask = cv2.inRange(hsv_full, (30, 25, 20), (90, 255, 255))

        res = body_model.track(
            work,
            persist=True,
            tracker=str(botsort_cfg_path),
            classes=[0],
            conf=0.15,
            imgsz=960,
            verbose=False,
        )[0]

        max_area_ratio = 0.0
        if res.boxes is not None and len(res.boxes) > 0:
            boxes_xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            tids = res.boxes.id.cpu().numpy().astype(int) if res.boxes.id is not None else [-1] * len(boxes_xyxy)
            for box, conf, tid in zip(boxes_xyxy, confs, tids):
                if tid == -1:
                    continue
                x1, y1, x2, y2 = map(float, box)
                if y2 < 65 or y1 > 870:
                    continue
                area_ratio = ((x2 - x1) * (y2 - y1)) / frame_area
                max_area_ratio = max(max_area_ratio, area_ratio)
                kb = classify_kit_dynamic(frame, turf_mask, x1, y1, x2, y2)
                raw_track_history[int(tid)].append((f_idx, [x1, y1, x2, y2], kb))

        if max_area_ratio > 0.08:
            cut_frame = f_idx
            logger.info(f"Detected close-up cut at frame {f_idx} ({f_idx/fps:.1f}s)")
            break

    cap.release()

    stitched_history, stitched_kit = stitch_tracklets(
        raw_track_history,
        cum_pan,
        fps=fps,
        max_gap_frames=90,
        max_sprint_px_per_sec=240.0,
    )
    avg_track_duration_sec = (
        float(np.mean([(hist[-1][0] - hist[0][0]) / fps for hist in stitched_history.values() if hist]))
        if stitched_history else 0.0
    )
    logger.info(
        f"[Pass 1 Summary] Raw tracklets: {len(raw_track_history)} -> Stitched ST<id>: {len(stitched_history)} "
        f"| Avg track duration: {avg_track_duration_sec:.2f}s (cut @ frame {cut_frame})"
    )

    frame_bodies: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for stid, hist in stitched_history.items():
        kb = stitched_kit[stid]
        for f_idx, bbox, _ in hist:
            frame_bodies[f_idx].append({
                "tid": stid,
                "bbox": bbox,
                "foot": [(bbox[0] + bbox[2]) / 2.0, bbox[3]],
                "height": max(1.0, bbox[3] - bbox[1]),
                "kit_bucket": kb,
            })

    # =========================================================================
    # PASS 2A: Continuous OpenVINO 320x320 ROI + Pan-Compensated Kalman + Bidirectional Ball Tracker
    # =========================================================================
    sorted_f_keys = sorted(frame_bodies.keys())
    ball_det = TiledBallCarrierDetector(ball_conf=0.12)
    logger.info(
        f"Pass 2A: Tracking ball continuously across {len(sorted_f_keys)} strided frames "
        f"using {Path(ball_det.model_path).name} (320x320 ROI + pan-compensated Kalman + backward smoother)..."
    )
    ball_cache, ball_stats = ball_det.track_ball_clip_roi(
        video_path=video_path,
        frame_order=sorted_f_keys,
        player_data_by_frame=frame_bodies,
        cum_pan=cum_pan,
        stride=stride,
        mask_top=45,
        mask_bottom=880,
        reacquire_miss_frames=5,
    )

    # Slice continuous ball trajectory into [-1.8s, +1.6s] WhoScored touch windows
    window_tracked_balls: List[Tuple[Dict[str, Any], List[int], Dict[int, Optional[Dict[str, Any]]]]] = []
    total_win_frames = 0
    total_win_covered = 0
    for w in touches:
        rel_sec = w["t_sec"] - clip_start_sec
        center_f = int(rel_sec * fps)
        win_start = max(0, center_f - int(1.8 * fps))
        win_end = min(cut_frame - 1, center_f + int(1.6 * fps))
        if win_start >= cut_frame:
            continue
        win_frames = [f for f in sorted_f_keys if win_start <= f <= win_end]
        if win_frames:
            win_map = {f: ball_cache.get(f) for f in win_frames}
            window_tracked_balls.append((w, win_frames, win_map))
            total_win_frames += len(win_frames)
            total_win_covered += sum(1 for f in win_frames if win_map[f] is not None)

    ball_coverage_pct = round(100.0 * total_win_covered / max(1, total_win_frames), 1)
    total_interpolated = int(ball_stats["interpolated_frames"])
    total_rejected_teleports = int(ball_stats["rejected_teleports"])
    total_sock_rejects = int(ball_stats["sock_rejects"])
    total_ref_rejects = int(ball_stats.get("ref_rejects", 0))
    logger.info(
        f"[Pass 2A Summary] Ball coverage (clip={ball_stats['coverage_pct']:.1f}%, windows={ball_coverage_pct:.1f}%) "
        f"| ROI320 hits: {ball_stats.get('roi320_hits', 0)} | Full searches: {ball_stats.get('full_searches', 0)} "
        f"| Interpolated: {total_interpolated} | Rejected teleports: {total_rejected_teleports} "
        f"| Cleat rejects: {total_sock_rejects} | Ref upper-body rejects: {total_ref_rejects}"
    )

    # =========================================================================
    # PASS 2B: Two-Pass Kit Lock -> Feet-Only Hysteresis + Kick-Impulse Anchoring -> Conflict Splitting
    # =========================================================================
    # Pre-Pass (Kit Lock): unambiguous contacts where EXACTLY ONE non-REF tracklet has feet within 0.45 * bbox_height
    unambiguous_votes: List[Tuple[str, str]] = []
    for w, win_frames, tracked_balls in window_tracked_balls:
        for f_idx in win_frames:
            ball = tracked_balls.get(f_idx)
            if ball is None:
                continue
            bx, by = ball["center"]
            near_players = []
            for b in frame_bodies.get(f_idx, []):
                if b["kit_bucket"] == "REF":
                    continue
                d_foot = math.hypot(b["foot"][0] - bx, b["foot"][1] - by)
                if d_foot <= max(35.0, 0.45 * b["height"]):
                    near_players.append(b)
            if len(near_players) == 1:
                unambiguous_votes.append((w["team_short"], near_players[0]["kit_bucket"]))

    kit_to_team, kit_confidence = infer_team_kit_mapping(unambiguous_votes, home_short, away_short)
    tid_team_short: Dict[int, str] = {
        stid: kit_to_team.get(kb, kb) for stid, kb in stitched_kit.items()
    }

    # Main Anchor Pass: strict same-team feet-only + possession hysteresis (>=2 strided frames) OR kick-impulse
    anchors_by_tid: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    anchor_events_log: List[str] = []
    last_anchor_frame = -18
    last_player_name: Optional[str] = None
    last_pos: Optional[Tuple[float, float]] = None

    for w, win_frames, tracked_balls in window_tracked_balls:
        step_vels: Dict[int, Tuple[float, float]] = {}
        for i in range(len(win_frames) - 1):
            fa, fb = win_frames[i], win_frames[i + 1]
            ba, bb = tracked_balls.get(fa), tracked_balls.get(fb)
            if ba is not None and bb is not None:
                pxa, pya = cum_pan.get(fa, (0.0, 0.0))
                pxb, pyb = cum_pan.get(fb, (0.0, 0.0))
                step_vels[fa] = ((bb["center"][0] + pxb) - (ba["center"][0] + pxa), (bb["center"][1] + pyb) - (ba["center"][1] + pya))

        step_impulse: Dict[int, float] = {}
        for i in range(1, len(win_frames) - 1):
            f_prev, f_curr = win_frames[i - 1], win_frames[i]
            if f_prev in step_vels and f_curr in step_vels:
                dvx = step_vels[f_curr][0] - step_vels[f_prev][0]
                dvy = step_vels[f_curr][1] - step_vels[f_prev][1]
                step_impulse[f_curr] = math.hypot(dvx, dvy)

        contact_candidates: List[Dict[str, Any]] = []
        consec_by_tid: Dict[int, int] = defaultdict(int)
        prev_contact_tid: Optional[int] = None

        for f_idx in win_frames:
            if f_idx < last_anchor_frame + 10:
                continue
            ball = tracked_balls.get(f_idx)
            if ball is None:
                prev_contact_tid = None
                continue
            bx, by = ball["center"]

            frame_best = None
            for b in frame_bodies.get(f_idx, []):
                tid = b["tid"]
                if tid_team_short.get(tid) != w["team_short"]:
                    continue
                contact_radius = max(45.0, 0.50 * b["height"])
                d_foot = math.hypot(b["foot"][0] - bx, b["foot"][1] - by)
                # For throw-ins at top touchline (y1 < 230), also allow hand/head contact distance
                if b["bbox"][1] < 230 and d_foot > contact_radius:
                    d_hand = math.hypot((b["bbox"][0] + b["bbox"][2]) / 2.0 - bx, b["bbox"][1] - by)
                    d_foot = min(d_foot, d_hand)
                if d_foot > contact_radius:
                    continue

                cx = (b["bbox"][0] + b["bbox"][2]) / 2.0
                cy = (b["bbox"][1] + b["bbox"][3]) / 2.0
                if (
                    last_player_name
                    and w["player"] != last_player_name
                    and last_pos is not None
                    and (f_idx - last_anchor_frame) < int(1.2 * fps)
                    and math.hypot(cx - last_pos[0], cy - last_pos[1]) < 75.0
                ):
                    continue

                if frame_best is None or d_foot < frame_best["dist"]:
                    frame_best = {
                        "touch": w,
                        "frame": f_idx,
                        "dist": d_foot,
                        "tid": tid,
                        "bbox": b["bbox"],
                        "ball": ball,
                        "impulse": step_impulse.get(f_idx, 0.0),
                    }

            if frame_best is not None:
                tid = frame_best["tid"]
                consec_by_tid[tid] = (consec_by_tid[tid] + 1) if tid == prev_contact_tid else 1
                prev_contact_tid = tid
                frame_best["consec"] = consec_by_tid[tid]
                contact_candidates.append(frame_best)
            else:
                prev_contact_tid = None

        if not contact_candidates:
            continue

        # Possession hysteresis: prefer candidates with >=2 consecutive strided frames (4+ frames) OR sharp kick impulse (>=22)
        hysteresis_hits = [c for c in contact_candidates if c["consec"] >= 2 or c["impulse"] >= 22.0]
        pool = hysteresis_hits if hysteresis_hits else contact_candidates

        impulse_hits = [c for c in pool if c["impulse"] >= 22.0]
        if impulse_hits:
            first_imp_f = impulse_hits[0]["frame"]
            cluster = [c for c in impulse_hits if c["frame"] - first_imp_f <= int(0.45 * fps)]
            chosen = min(cluster, key=lambda c: c["dist"] - 0.15 * c["impulse"])
        else:
            first_f = pool[0]["frame"]
            cluster = [pool[0]]
            for c in pool[1:]:
                if c["frame"] - cluster[-1]["frame"] <= stride * 3 and c["frame"] - first_f <= int(0.7 * fps):
                    cluster.append(c)
                else:
                    break
            chosen = min(cluster, key=lambda c: c["dist"])

        if chosen is not None:
            last_anchor_frame = chosen["frame"]
            last_player_name = w["player"]
            pb = chosen["bbox"]
            last_pos = ((pb[0] + pb[2]) / 2.0, (pb[1] + pb[3]) / 2.0)
            anchors_by_tid[chosen["tid"]].append(chosen)
            anchor_events_log.append(
                f"{w['clock']} (f={chosen['frame']}) -> ST{chosen['tid']}: {w['player']} "
                f"({w['team_short']}, foot_dist={chosen['dist']:.1f}px, consec={chosen['consec']}, impulse={chosen['impulse']:.1f})"
            )

    shirt_lookup = {}
    for side in ("home", "away"):
        for p in rosters[side]["active_players"]:
            shirt_lookup[p["name"]] = p.get("shirtNo")

    certain_tid_info, conflict_splits = split_conflicting_tracks(
        anchors_by_tid=anchors_by_tid,
        stitched_history=stitched_history,
        stitched_kit=stitched_kit,
        tid_team_short=tid_team_short,
        frame_bodies=frame_bodies,
        shirt_lookup=shirt_lookup,
    )

    logger.info(
        f"[Pass 2B Summary] CERTAIN anchors locked: {len(certain_tid_info)} "
        f"| Pre-pass kit mapping: {kit_to_team} (confidence={kit_confidence * 100:.1f}% from {len(unambiguous_votes)} unambiguous touches) "
        f"| Conflict splits triggered: {conflict_splits}"
    )
    for line in anchor_events_log:
        logger.info("  %s", line)

    # =========================================================================
    # PASS 3: Elimination + Gemini VLM Guessing (Interface Preserved)
    # =========================================================================
    locked_names = {info["name"] for info in certain_tid_info.values()}
    remaining_rosters = {
        side: [p for p in rosters[side]["active_players"] if p["name"] not in locked_names]
        for side in ("home", "away")
    }

    sorted_f_keys = sorted(frame_bodies.keys())
    chunk_bounds = [
        (0, cut_frame // 3),
        (cut_frame // 3, (2 * cut_frame) // 3),
        ((2 * cut_frame) // 3, cut_frame),
    ]
    gemini_guesses: Dict[int, Dict[str, Any]] = {}

    for c_idx, (c_start, c_end) in enumerate(chunk_bounds, 1):
        chunk_frames = [f for f in sorted_f_keys if c_start <= f < c_end]
        if not chunk_frames:
            continue
        ref_f = max(
            chunk_frames,
            key=lambda f: sum(3 if b["tid"] in certain_tid_info else 1 for b in frame_bodies[f]),
        )
        cap = cv2.VideoCapture(video_path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, ref_f)
        _, ref_frame = cap.read()
        cap.release()

        certain_ref_list = []
        unanchored_ref_list = []
        for b in frame_bodies[ref_f]:
            tid = b["tid"]
            tshort = tid_team_short.get(tid, "REF")
            if tshort == "REF":
                continue
            cx = (b["bbox"][0] + b["bbox"][2]) / 2.0
            cy = (b["bbox"][1] + b["bbox"][3]) / 2.0
            if tid in certain_tid_info:
                certain_ref_list.append({**certain_tid_info[tid], "bbox": b["bbox"], "center": (cx, cy)})
            elif tid not in gemini_guesses:
                unanchored_ref_list.append({"tid": tid, "team_short": tshort, "bbox": b["bbox"], "center": (cx, cy)})

        chunk_dir = out_dir / f"vlm_chunk_{c_idx}"
        chunk_dir.mkdir(parents=True, exist_ok=True)
        chunk_guesses = build_montage_and_guess_gemini(
            ref_frame=ref_frame,
            unanchored_tracks=unanchored_ref_list,
            certain_anchors=certain_ref_list,
            remaining_rosters=remaining_rosters,
            rosters_meta=rosters,
            out_dir=chunk_dir,
        )
        gemini_guesses.update(chunk_guesses)

    logger.info(f"Pass 3 complete: Gemini VLM returned {len(gemini_guesses)} player guesses across 3 clip chunks")

    # =========================================================================
    # PASS 4: Render Tracked Video + Screenshots (Interface Preserved)
    # =========================================================================
    out_video_path = out_dir / "tracked_el_clasico.mp4"
    writer = cv2.VideoWriter(str(out_video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w_img, h_img))
    cap = cv2.VideoCapture(video_path)

    shot_frames = [
        0,
        int(cut_frame * 0.12),
        int(cut_frame * 0.25),
        int(cut_frame * 0.38),
        int(cut_frame * 0.50),
        int(cut_frame * 0.65),
        int(cut_frame * 0.78),
        min(cut_frame - 1, int(cut_frame * 0.92)),
    ]
    shot_set = set(shot_frames)

    def draw_head_badge(img: np.ndarray, bbox: List[float], text: str, color: Tuple[int, int, int], thick: int = 2):
        x1, y1, x2, y2 = map(int, bbox)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thick)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 2)
        ly = max(24, y1 - 6)
        cv2.rectangle(img, (x1, ly - th - 6), (x1 + tw + 8, ly + 2), color, -1)
        cv2.putText(img, text, (x1 + 4, ly - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 0, 0), 2)

    recent_ball_pts: List[Tuple[int, int]] = []
    for f_idx in range(cut_frame):
        ok, frame = cap.read()
        if not ok:
            break
        nearest_f = min((f_idx // stride) * stride, sorted_f_keys[-1]) if sorted_f_keys else 0
        bodies = frame_bodies.get(nearest_f, [])

        for b in bodies:
            tid = b["tid"]
            tshort = tid_team_short.get(tid, "REF")
            if tshort == "REF":
                draw_head_badge(frame, b["bbox"], "REF", (255, 200, 0), 1)
            elif tid in certain_tid_info:
                info = certain_tid_info[tid]
                no_str = f" #{info['shirtNo']}" if info.get("shirtNo") else ""
                draw_head_badge(frame, b["bbox"], f"CERTAIN: {info['name']}{no_str} ({tshort})", (0, 230, 0), 3)
            elif tid in gemini_guesses:
                g = gemini_guesses[tid]
                no_str = f" #{g['shirtNo']}" if g.get("shirtNo") else ""
                draw_head_badge(frame, b["bbox"], f"GUESS: {g['player_name']}{no_str} ({tshort})", (0, 180, 255), 2)
            else:
                draw_head_badge(frame, b["bbox"], f"TRACK: ST{tid} ({tshort})", (0, 140, 220), 1)

        ball = ball_cache.get(nearest_f)
        if ball is not None:
            bx, by = map(int, ball["center"])
            if not recent_ball_pts or math.hypot(bx - recent_ball_pts[-1][0], by - recent_ball_pts[-1][1]) <= 160.0:
                if not recent_ball_pts or (bx, by) != recent_ball_pts[-1]:
                    recent_ball_pts.append((bx, by))
                    if len(recent_ball_pts) > 10:
                        recent_ball_pts.pop(0)
            else:
                recent_ball_pts = [(bx, by)]
            for k in range(1, len(recent_ball_pts)):
                cv2.line(frame, recent_ball_pts[k - 1], recent_ball_pts[k], (0, 220, 255), max(1, k // 3))
            bcol = (0, 200, 255) if ball.get("interpolated") else (0, 255, 255)
            cv2.circle(frame, (bx, by), 11, bcol, 2)
        else:
            recent_ball_pts.clear()

        clk_s = int(clip_start_sec + f_idx / fps)
        cv2.putText(
            frame,
            f"Clock ~{clk_s//60:02d}:{clk_s%60:02d} | CERTAIN={len(certain_tid_info)} | GUESSED={len(gemini_guesses)} | ST={len(stitched_history)} | Splits={conflict_splits}",
            (28, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2,
        )
        writer.write(frame)

        if f_idx in shot_set:
            cv2.imwrite(str(out_dir / f"shot_{f_idx:04d}_{clk_s//60:02d}{clk_s%60:02d}.jpg"), frame)

    cap.release()
    writer.release()

    report = {
        "elapsed_sec": round(time.time() - t_start, 1),
        "cut_frame": cut_frame,
        "stride": stride,
        "raw_fragments": len(raw_track_history),
        "stitched_tracks": len(stitched_history),
        "avg_track_duration_sec": round(avg_track_duration_sec, 2),
        "ball_coverage_pct": ball_coverage_pct,
        "ball_clip_coverage_pct": ball_stats.get("coverage_pct", 0.0),
        "roi320_hits": ball_stats.get("roi320_hits", 0),
        "full_searches": ball_stats.get("full_searches", 0),
        "interpolated_ball_frames": total_interpolated,
        "rejected_teleports": total_rejected_teleports,
        "sock_rejects": total_sock_rejects,
        "ref_rejects": total_ref_rejects,
        "kit_mapping": kit_to_team,
        "kit_mapping_confidence": round(kit_confidence, 3),
        "conflict_splits": conflict_splits,
        "certain_tracks": list(certain_tid_info.values()),
        "gemini_guesses": list(gemini_guesses.values()),
        "anchor_events": anchor_events_log,
        "output_video": str(out_video_path),
    }
    (out_dir / "tracking_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info(f"Pipeline finished in {report['elapsed_sec']}s -> {out_video_path}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--whoscored", required=True)
    parser.add_argument("--out", default="output/screen_rec_171709_v3")
    parser.add_argument("--start-sec", type=float, default=660.0)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--max-seconds", type=float, default=None)
    parser.add_argument("--tracker-cfg", default=None)
    args = parser.parse_args()
    run_full_pipeline(
        args.video,
        Path(args.whoscored),
        Path(args.out),
        args.start_sec,
        args.stride,
        args.max_seconds,
        Path(args.tracker_cfg) if args.tracker_cfg else None,
    )
