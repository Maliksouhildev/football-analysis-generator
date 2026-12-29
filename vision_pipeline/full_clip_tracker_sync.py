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
import pickle
import shutil
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
import requests
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO

from vision_pipeline.ball_carrier_detector import StatefulBallTracker, TiledBallCarrierDetector
from vision_pipeline.ball_detector_wasb import WASBBallDetector, load_external_ball_json
from vision_pipeline.ball_physics_engine import compute_pitch_top_profile, solve_ball_trajectory
from vision_pipeline.player_tracker_boxmot import (
    BoxMOTPlayerTracker,
    apply_gsi_interpolation,
    stitch_tracklets_osnet,
    suppress_duplicate_player_boxes,
)
from vision_pipeline.team_kit_classifier import (
    assign_gk_team_roles,
    extract_isolated_torso_obs,
    infer_home_attack_sign_from_events,
    promote_contiguous_gk_fragments,
    split_cross_team_flips_and_assign_roles,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("vision_pipeline.full_clip_tracker_sync")

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BOTSORT_CFG = REPO_ROOT / "configs" / "botsort_football.yaml"
DEFAULT_PLAYER_OV_MODEL = REPO_ROOT / "models" / "yolov8n_openvino_model"


def validate_raw_video_input(video_path: str, allow_rendered: bool = False) -> None:
    """Raw-Frame Integrity Guard: prevents Pass 1 / Pass 2A from accidentally running on rendered overlays."""
    vp = Path(video_path)
    if not vp.is_file():
        raise FileNotFoundError(f"Input video not found: {video_path}")
    if allow_rendered:
        return
    name_l = vp.name.lower()
    parts_l = [p.lower() for p in vp.parts]
    if name_l.startswith("tracked_") or ("output" in parts_l and "tracked" in name_l):
        raise ValueError(
            f"Raw-Frame Integrity Guard rejected rendered/annotated video input '{video_path}'. "
            "Pass the clean raw broadcast clip to --video (or pass --allow-rendered to override)."
        )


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
    gk_player_ids: set[int] = set()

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
            # WhoScored uses singular `subbedInExpandedMinute` / `subbedOutExpandedMinute`
            sub_in = p.get("subbedInExpandedMinute")
            if sub_in is None:
                sub_in = p.get("subbedInExpandedMinutes")
            sub_out = p.get("subbedOutExpandedMinute")
            if sub_out is None:
                sub_out = p.get("subbedOutExpandedMinutes")
            active = (is_starter and (sub_out is None or clip_min < int(sub_out))) or (
                sub_in is not None and clip_min >= int(sub_in) and (sub_out is None or clip_min < int(sub_out))
            )
            if active:
                pid_val = p.get("playerId")
                pos_str = str(p.get("position", "?"))
                is_gk = pos_str.upper() == "GK"
                if is_gk and pid_val is not None:
                    gk_player_ids.add(int(pid_val))
                active_players.append({
                    "player_id": pid_val,
                    "name": p.get("name", pmap.get(int(pid_val or 0), "Unknown")),
                    "shirtNo": p.get("shirtNo"),
                    "position": pos_str,
                    "is_gk": is_gk,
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
            quals = {
                str(q.get("type", {}).get("displayName", ""))
                for q in ev.get("qualifiers", [])
                if isinstance(q, dict)
            }
            touches.append({
                "t_sec": t_sec,
                "clock": f"{m:02d}:{s:02d}",
                "team_name": tmap.get(tid, "?"),
                "team_short": team_short_map.get(tid, "?"),
                "player": pname,
                "player_id": pid,
                "is_gk": bool(pid is not None and pid in gk_player_ids),
                "type": ev.get("type", {}).get("displayName", ""),
                "qualifiers": sorted(q for q in quals if q),
                "is_throw_in": bool(quals & {"ThrowIn", "ThrowinSetPiece"}),
                "is_hands": bool(quals & {"ThrowIn", "ThrowinSetPiece", "Hands", "KeeperThrow"}),
                "is_header": bool(quals & {"Head", "HeadPass"}),
                "is_aerial_long": bool(quals & {"Longball", "Chipped"}),
                "is_restart": bool(
                    quals & {"ThrowIn", "ThrowinSetPiece", "GoalKick", "CornerTaken", "FreekickTaken", "IndirectFreekickTaken"}
                ),
                "x": ev.get("x"),
                "y": ev.get("y"),
                "endX": ev.get("endX"),
                "endY": ev.get("endY"),
            })

    return {"rosters": rosters, "touches": touches, "home_short": rosters["home"]["short"], "away_short": rosters["away"]["short"]}


def extract_torso_hsv_hist(
    frame: np.ndarray,
    x1: float, y1: float, x2: float, y2: float,
) -> Optional[np.ndarray]:
    """Extracts an L2-normalized 16x8 Hue-Saturation torso histogram for appearance-gated stitching."""
    h_img, w_img = frame.shape[:2]
    tx1 = max(0, int(x1 + (x2 - x1) * 0.25))
    tx2 = min(w_img, int(x2 - (x2 - x1) * 0.25))
    ty1 = max(0, int(y1 + (y2 - y1) * 0.20))
    ty2 = min(h_img, int(y1 + (y2 - y1) * 0.48))
    if tx2 <= tx1 + 1 or ty2 <= ty1 + 1:
        return None
    patch = frame[ty1:ty2, tx1:tx2]
    if patch.size == 0:
        return None
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256]).flatten().astype(np.float32)
    norm = float(np.linalg.norm(hist))
    if norm < 1e-6:
        return None
    return hist / norm


def classify_kit_dynamic(
    frame: np.ndarray,
    turf_mask: np.ndarray,
    x1: float, y1: float, x2: float, y2: float,
) -> str:
    """Classifies upper-torso shirt color into LIGHT, DARK, REF, or GK using median BGR/HSV."""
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

    # Distinct goalkeeper bright neon-green / bright-orange / hot-pink kits
    # (threshold V > 155 & G > 155 prevents background pitch grass V~115..135 from triggering GK on thin running players)
    if (
        (med_g - med_r > 24 and med_g - med_b > 16 and med_g > 155 and med_v > 155)
        or (40 <= med_h <= 80 and med_s > 85 and med_v > 155)
        or (6 <= med_h <= 18 and med_s > 145 and med_v > 165)
        or (142 <= med_h <= 168 and med_s > 120 and med_v > 150)
    ):
        return "GK"

    fy = min(h_img - 1, int(y2))
    fx = min(w_img - 1, max(0, int((x1 + x2) / 2.0)))
    turf_above = int(np.sum(turf_mask[max(0, int(y1)):fy, max(0, fx - 10):min(w_img, fx + 10)] > 0))
    if y1 < 175 and turf_above < 60:
        return "REF"

    return "DARK"


def estimate_camera_pan(prev_gray: np.ndarray, curr_gray: np.ndarray) -> Tuple[float, float]:
    """
    Fast phase-correlation estimate of global camera pan (cam_dx, cam_dy) in full-res pixels.
    OpenCV phaseCorrelate(prev, curr) returns image shift (-cam_dx, -cam_dy): when the camera
    pans right (+cam_dx), static pitch features shift left in curr. Negating returns true
    camera motion so world_pos = screen_pos + cum_pan is pan-invariant.
    """
    shift, _ = cv2.phaseCorrelate(np.float32(prev_gray), np.float32(curr_gray))
    return float(-shift[0] * 4.0), float(-shift[1] * 4.0)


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


def _avg_hist(hists: List[np.ndarray]) -> Optional[np.ndarray]:
    if not hists:
        return None
    mean_h = np.mean(np.stack(hists, axis=0), axis=0).astype(np.float32)
    norm = float(np.linalg.norm(mean_h))
    if norm < 1e-6:
        return None
    return mean_h / norm


def stitch_tracklets(
    track_history: Dict[int, List[Tuple[int, List[float], str]]],
    cum_pan: Dict[int, Tuple[float, float]],
    fps: float,
    max_gap_frames: Optional[int] = None,
    max_sprint_px_per_sec: float = 240.0,
    track_hists: Optional[Dict[int, Dict[int, np.ndarray]]] = None,
    min_torso_cosine: float = 0.75,
    track_embs: Optional[Dict[int, Dict[int, np.ndarray]]] = None,
    min_osnet_cosine: float = 0.55,
    out_merged_embs: Optional[Dict[int, Dict[int, np.ndarray]]] = None,
) -> Tuple[Dict[int, List[Tuple[int, List[float], str]]], Dict[int, str], Dict[int, set]]:
    """
    Tightened global velocity-extrapolated + appearance/ReID-gated Hungarian tracklet stitching:
    - Hard cross-team veto: groups strictly by immutable kit bucket (`LIGHT`/`DARK`/`GK`/`REF`).
    - Restricts gap to <= 1.0s (default max_gap_frames = int(round(fps))) and pan-compensated
      extrapolated distance to <= min(80.0, 35.0 + 45.0 * gap_sec).
    - Requires torso HSV histogram cosine >= min_torso_cosine AND (when available) OSNet ReID
      cosine >= min_osnet_cosine.
    - Returns (stitched_history, stitched_kit, stitch_boundaries); if `out_merged_embs` dict is
      provided, populates `{root_tid: {f: emb}}` in-place for downstream Guard 4 crossing checks.
    """
    if max_gap_frames is None:
        max_gap_frames = max(1, int(round(1.0 * fps)))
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

        hist_start = None
        hist_end = None
        if track_hists is not None and tid in track_hists:
            th = track_hists[tid]
            s_hists = [th[pt[0]] for pt in start_slice if pt[0] in th]
            e_hists = [th[pt[0]] for pt in end_slice if pt[0] in th]
            hist_start = _avg_hist(s_hists)
            hist_end = _avg_hist(e_hists)

        emb_start = None
        emb_end = None
        if track_embs is not None and tid in track_embs:
            te = track_embs[tid]
            s_embs = [te[pt[0]] for pt in start_slice if pt[0] in te]
            e_embs = [te[pt[0]] for pt in end_slice if pt[0] in te]
            emb_start = _avg_hist(s_embs)
            emb_end = _avg_hist(e_embs)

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
            "hist_start": hist_start,
            "hist_end": hist_end,
            "emb_start": emb_start,
            "emb_end": emb_end,
        })

    parent: Dict[int, int] = {tid: tid for tid in track_history.keys()}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    seam_edges: List[Tuple[int, int, int]] = []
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
                if gap_sec > (max_gap_frames / fps) + 1e-6:
                    continue

                pred_x = a["p_end"][0] + a["v_end"][0] * gap_sec
                pred_y = a["p_end"][1] + a["v_end"][1] * gap_sec
                extrapolated_dist = math.hypot(pred_x - b["p_start"][0], pred_y - b["p_start"][1])

                max_dist = min(105.0, 35.0 + 48.0 * gap_sec) if (track_embs is not None) else min(80.0, 35.0 + 45.0 * gap_sec)
                if extrapolated_dist > max_dist:
                    continue

                h_diff = abs(a["h_end"] - b["h_start"])
                if h_diff / max(a["h_end"], b["h_start"], 1.0) > 0.30:
                    continue

                app_pen = 0.0
                if a["hist_end"] is not None and b["hist_start"] is not None:
                    cos_sim = float(np.dot(a["hist_end"], b["hist_start"]))
                    if cos_sim < min_torso_cosine:
                        continue
                    app_pen += (1.0 - cos_sim) * 40.0

                if a["emb_end"] is not None and b["emb_start"] is not None:
                    emb_cos = float(np.dot(a["emb_end"], b["emb_start"]))
                    if emb_cos < min_osnet_cosine:
                        continue
                    app_pen += (1.0 - emb_cos) * 35.0

                cost_matrix[i, j] = extrapolated_dist + h_diff * 2.0 + app_pen

        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        for r, c in zip(row_ind, col_ind):
            if cost_matrix[r, c] < INF * 0.5:
                root_a = find(nodes[r]["tid"])
                root_b = find(nodes[c]["tid"])
                if root_a != root_b:
                    parent[root_b] = root_a
                    seam_edges.append((nodes[r]["tid"], nodes[r]["f_end"], nodes[c]["f_start"]))

    stitched: Dict[int, List[Tuple[int, List[float], str]]] = defaultdict(list)
    for tid, hist in track_history.items():
        if hist:
            root_tid = find(tid)
            stitched[root_tid].extend(hist)
            if out_merged_embs is not None and track_embs is not None and tid in track_embs:
                out_merged_embs.setdefault(root_tid, {}).update(track_embs[tid])

    stitch_boundaries: Dict[int, set] = defaultdict(set)
    for src_tid, f_end_a, f_start_b in seam_edges:
        root_tid = find(src_tid)
        stitch_boundaries[root_tid].add(f_end_a)
        stitch_boundaries[root_tid].add(f_start_b)

    stitched_kit: Dict[int, str] = {}
    for root_tid, hist in list(stitched.items()):
        by_f: Dict[int, Tuple[int, List[float], str]] = {}
        for item in hist:
            by_f[item[0]] = item
        ordered = [by_f[f] for f in sorted(by_f.keys())]
        imm_kb = Counter(item[2] for item in ordered).most_common(1)[0][0]
        # Stamp ONE immutable kit across every frame of the stitched track -> 0 team flashing
        stitched[root_tid] = [(f, bbox, imm_kb) for f, bbox, _ in ordered]
        stitched_kit[root_tid] = imm_kb

    return stitched, stitched_kit, stitch_boundaries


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
    return {"LIGHT": light_team, "DARK": dark_team, "REF": "REF", "GK": "GK"}, confidence


def _bbox_iou(b1: List[float], b2: List[float]) -> float:
    ix1 = max(b1[0], b2[0])
    iy1 = max(b1[1], b2[1])
    ix2 = min(b1[2], b2[2])
    iy2 = min(b1[3], b2[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    a1 = max(1.0, (b1[2] - b1[0]) * (b1[3] - b1[1]))
    a2 = max(1.0, (b2[2] - b2[0]) * (b2[3] - b2[1]))
    return inter / max(1.0, a1 + a2 - inter)


def compute_bounded_span(
    tid: int,
    anchor_frame: int,
    stitched_history: Dict[int, List[Tuple[int, List[float], str]]],
    stitch_boundaries: Dict[int, set],
    frame_bodies: Dict[int, List[Dict[str, Any]]],
    stitched_kit: Dict[int, str],
    fps: float = 30.0,
    max_gap_sec: float = 0.5,
    max_same_team_iou: float = 0.25,
    track_embs: Optional[Dict[int, Dict[int, np.ndarray]]] = None,
    crossing_iou_thresh: float = 0.35,
    min_crossing_osnet_cos: float = 0.65,
    halt_at_stitch_seams: bool = True,
) -> List[int]:
    """
    Computes safe propagation span [prop_start, prop_end] walking backward and forward from anchor_frame:
      - Legacy mode (`track_embs is None`): halts at stitch seams, gaps > `max_gap_sec`, or any
        same-kit overlap with `IoU > max_same_team_iou`.
      - ReID Guard 4 mode (`track_embs` provided for `tid`): propagates unbroken backward/forward
        across camera visibility, halting ONLY on:
          1. Unbridged occlusion gap > `max_gap_sec` (default 1.5s in v9),
          2. Optional stitch seam (if `halt_at_stitch_seams=True`), OR
          3. Guard 4: same-kit peer overlap with `IoU > crossing_iou_thresh` (0.35) AND OSNet
             embedding cosine similarity across that crossing dropping below `min_crossing_osnet_cos` (0.65).
    """
    hist = stitched_history.get(tid, [])
    if not hist:
        return [anchor_frame, anchor_frame]

    frames = [item[0] for item in hist]
    bboxes = {item[0]: item[1] for item in hist}
    kb = stitched_kit.get(tid, "DARK")
    seams = stitch_boundaries.get(tid, set())
    max_gap_f = max_gap_sec * fps
    emb_map = (track_embs.get(tid, {}) if track_embs is not None else {})
    use_reid_guard = bool(track_embs is not None and len(emb_map) > 0)

    # Locate anchor index (or closest frame in track history)
    anchor_idx = min(range(len(frames)), key=lambda i: abs(frames[i] - anchor_frame))

    def max_same_team_peer_iou(f_idx: int) -> float:
        self_box = bboxes[f_idx]
        best_iou = 0.0
        for peer in frame_bodies.get(f_idx, []):
            if peer["tid"] == tid:
                continue
            if peer.get("kit_bucket") != kb:
                continue
            iou = _bbox_iou(self_box, peer["bbox"])
            if iou > best_iou:
                best_iou = iou
        return best_iou

    peer_iou_arr = [max_same_team_peer_iou(f) for f in frames]

    def _crossing_breaks_osnet(cross_idx: int, direction: int) -> bool:
        """
        Guard 4: compares mean OSNet embedding on the anchor-side of the crossing against the
        far-side (walking in `direction` = -1 backward or +1 forward). Returns True (HALT) if
        cosine similarity drops below `min_crossing_osnet_cos` (0.65).
        """
        # Anchor-side embeddings: up to 3 clean frames strictly on the anchor side of cross_idx
        pre_embs: List[np.ndarray] = []
        k = cross_idx - direction
        while 0 <= k < len(frames) and len(pre_embs) < 3 and abs(frames[k] - frames[cross_idx]) <= int(round(1.0 * fps)):
            if peer_iou_arr[k] <= crossing_iou_thresh and frames[k] in emb_map:
                pre_embs.append(emb_map[frames[k]])
            k -= direction
        if not pre_embs and frames[anchor_idx] in emb_map:
            pre_embs.append(emb_map[frames[anchor_idx]])

        # Skip through contiguous crossing frames to find far-side post-crossing embeddings
        j = cross_idx
        while 0 <= j < len(frames) and peer_iou_arr[j] > crossing_iou_thresh:
            j += direction
        post_embs: List[np.ndarray] = []
        while 0 <= j < len(frames) and len(post_embs) < 3 and abs(frames[j] - frames[cross_idx]) <= int(round(1.0 * fps)):
            if peer_iou_arr[j] <= crossing_iou_thresh and frames[j] in emb_map:
                post_embs.append(emb_map[frames[j]])
            j += direction
        if not post_embs and frames[cross_idx] in emb_map:
            post_embs.append(emb_map[frames[cross_idx]])

        pre_avg = _avg_hist(pre_embs)
        post_avg = _avg_hist(post_embs)
        if pre_avg is None or post_avg is None:
            return False
        cos_sim = float(np.dot(pre_avg, post_avg))
        return cos_sim < float(min_crossing_osnet_cos)

    # Walk backward from anchor_idx
    start_idx = anchor_idx
    for i in range(anchor_idx - 1, -1, -1):
        f_prev = frames[i + 1]
        f_curr = frames[i]
        if (f_prev - f_curr) > max_gap_f:
            break
        if halt_at_stitch_seams and (f_prev in seams or f_curr in seams):
            break
        if use_reid_guard:
            if peer_iou_arr[i] > crossing_iou_thresh and _crossing_breaks_osnet(i, direction=-1):
                break
        else:
            if peer_iou_arr[i] > max_same_team_iou:
                break
        start_idx = i

    # Walk forward from anchor_idx
    end_idx = anchor_idx
    for i in range(anchor_idx + 1, len(frames)):
        f_prev = frames[i - 1]
        f_curr = frames[i]
        if (f_curr - f_prev) > max_gap_f:
            break
        if halt_at_stitch_seams and (f_prev in seams or f_curr in seams):
            break
        if use_reid_guard:
            if peer_iou_arr[i] > crossing_iou_thresh and _crossing_breaks_osnet(i, direction=+1):
                break
        else:
            if peer_iou_arr[i] > max_same_team_iou:
                break
        end_idx = i

    return [frames[start_idx], frames[end_idx]]


def classify_touch_kinematics(
    f_idx: int,
    tid: int,
    ball_map: Dict[int, Optional[Dict[str, Any]]],
    tid_feet_by_frame: Dict[int, Dict[int, Tuple[float, float]]],
    cum_pan: Dict[int, Tuple[float, float]],
    stride: int = 2,
) -> Dict[str, Any]:
    """
    Directional radial kinematics around f_idx relative to candidate player tid:
    Distinguishes KICK/RELEASE (ball leaves player with outgoing acceleration or sharp redirect)
    from TRAP/CONTROL (ball approaches player and decelerates toward rest).
    """
    b_now = ball_map.get(f_idx)
    feet_map = tid_feet_by_frame.get(tid, {})
    if b_now is None or b_now.get("predicted_only") or f_idx not in feet_map:
        return {
            "is_kick": False,
            "is_trap": False,
            "impulse": 0.0,
            "v_before": 0.0,
            "v_after": 0.0,
            "dr_before": 0.0,
            "dr_after": 0.0,
            "out_vx": 0.0,
            "out_vy": 0.0,
        }

    cur_seg = b_now.get("segment_id")

    def _valid_ball(f: int) -> Optional[Dict[str, Any]]:
        b = ball_map.get(f)
        if b is None or b.get("predicted_only"):
            return None
        if cur_seg is not None and b.get("segment_id") is not None and b.get("segment_id") != cur_seg:
            return None
        return b

    def ball_world(f: int) -> Optional[Tuple[float, float]]:
        b = _valid_ball(f)
        if b is None:
            return None
        px, py = cum_pan.get(f, (0.0, 0.0))
        return (b["center"][0] + px, b["center"][1] + py)

    def foot_world(f: int, fallback_f: int) -> Tuple[float, float]:
        ft = feet_map.get(f, feet_map[fallback_f])
        px, py = cum_pan.get(f if f in feet_map else fallback_f, (0.0, 0.0))
        return (ft[0] + px, ft[1] + py)

    wb_now = ball_world(f_idx)
    assert wb_now is not None
    wf_now = foot_world(f_idx, f_idx)
    d_now = math.hypot(wb_now[0] - wf_now[0], wb_now[1] - wf_now[1])

    # Nearest valid ball frame before (2..6 video frames back) and after (2..6 video frames ahead, plus far 4..10)
    f_prev = None
    for df in range(max(1, stride), 7):
        if _valid_ball(f_idx - df) is not None:
            f_prev = f_idx - df
            break

    f_next = None
    for df in range(max(1, stride), 7):
        if _valid_ball(f_idx + df) is not None:
            f_next = f_idx + df
            break

    f_far = None
    for df in range(max(4, stride * 2), 11):
        if _valid_ball(f_idx + df) is not None:
            f_far = f_idx + df
            break

    in_vx, in_vy, v_before, d_before = 0.0, 0.0, 0.0, d_now
    if f_prev is not None:
        wb_prev = ball_world(f_prev)
        assert wb_prev is not None
        wf_prev = foot_world(f_prev, f_idx)
        d_before = math.hypot(wb_prev[0] - wf_prev[0], wb_prev[1] - wf_prev[1])
        dt_b = float(max(1, f_idx - f_prev))
        in_vx = (wb_now[0] - wb_prev[0]) / dt_b
        in_vy = (wb_now[1] - wb_prev[1]) / dt_b
        v_before = math.hypot(in_vx, in_vy)

    out_vx, out_vy, v_after, d_after = 0.0, 0.0, 0.0, d_now
    if f_next is not None:
        wb_next = ball_world(f_next)
        assert wb_next is not None
        wf_next = foot_world(f_next, f_idx)
        d_after = math.hypot(wb_next[0] - wf_next[0], wb_next[1] - wf_next[1])
        dt_a = float(max(1, f_next - f_idx))
        out_vx = (wb_next[0] - wb_now[0]) / dt_a
        out_vy = (wb_next[1] - wb_now[1]) / dt_a
        v_after = math.hypot(out_vx, out_vy)

    d_after_far = d_after
    if f_far is not None:
        wb_far = ball_world(f_far)
        assert wb_far is not None
        wf_far = foot_world(f_far, f_idx)
        d_after_far = math.hypot(wb_far[0] - wf_far[0], wb_far[1] - wf_far[1])

    dr_before = d_now - d_before   # negative means ball approached player
    dr_after = d_after - d_now     # positive means ball departed player
    dr_far = d_after_far - d_now

    # Vector impulse strictly in world_px / video_frame (Amendment #1)
    impulse = 0.0
    if f_prev is not None and f_next is not None:
        impulse = math.hypot(out_vx - in_vx, out_vy - in_vy)
    elif f_next is not None:
        impulse = v_after

    # Trap: ball approached from afar and decelerated onto player without launching away
    is_trap = (
        f_prev is not None
        and (d_before - d_now) > 6.0
        and v_before >= 4.0
        and v_after < v_before * 0.80
        and dr_after <= 10.0
        and dr_far <= 18.0
    )

    # Kick/Release: ball clearly moves away after f_idx with outgoing acceleration OR sharp one-touch redirect
    departing = (dr_after > 5.0) or (dr_far > 14.0 and dr_after > 1.0)
    accelerating_out = (v_after > v_before * 1.15 and v_after >= 3.0)
    one_touch_redirect = (v_after >= 4.5 and impulse >= 5.0 and dr_far > 14.0)
    is_kick = (f_next is not None) and departing and (not is_trap) and (accelerating_out or one_touch_redirect)

    return {
        "is_kick": bool(is_kick),
        "is_trap": bool(is_trap),
        "impulse": float(impulse),
        "v_before": float(v_before),
        "v_after": float(v_after),
        "dr_before": float(dr_before),
        "dr_after": float(dr_after),
        "dr_far": float(dr_far),
        "out_vx": float(out_vx),
        "out_vy": float(out_vy),
    }


def align_events_monotonic_dp(
    events: List[Dict[str, Any]],
    candidates_by_event: List[List[Dict[str, Any]]],
    clip_start_sec: float,
    fps: float,
    max_offset_drift_sec: float = 0.6,
    max_global_offset_dev_sec: float = 1.4,
    skip_cost: float = 68.0,
    return_cost: bool = False,
) -> Any:
    """
    Global monotonic Dynamic Programming alignment between ordered WhoScored events
    and detected kick/touch candidates with explicit ABSTAIN/SKIP state and bounded
    local clock-offset drift (|Δt_i - Δt_{prev}| <= max_offset_drift_sec).
    Returns (aligned_candidates_per_event, baseline_global_offset_sec) or
    (aligned_candidates_per_event, baseline_global_offset_sec, best_final_cost) when return_cost=True.
    """
    m = len(events)
    if m == 0:
        return ([], 0.0, 0.0) if return_cost else ([], 0.0)

    # Estimate global baseline clock offset Δt = t_video - t_whoscored from high-confidence multi-frame kicks
    prior_offsets: List[float] = []
    for ev, cands in zip(events, candidates_by_event):
        strong = [
            c for c in cands
            if c.get("is_kick") and int(c.get("consec", 1)) >= 2 and c["dist"] <= 26.0 and c.get("dir_penalty", 0.0) <= 1.0
        ]
        if not strong:
            strong = [c for c in cands if c.get("is_kick") and c["dist"] <= 22.0 and c.get("dir_penalty", 0.0) <= 1.0]
        if not strong:
            continue
        best = min(strong, key=lambda c: c["dist"] - 0.25 * c["impulse"])
        t_vid = clip_start_sec + best["frame"] / fps
        prior_offsets.append(t_vid - float(ev["t_sec"]))
    delta_global = float(np.median(prior_offsets)) if len(prior_offsets) >= 3 else 0.0

    def cand_offset(ev_idx: int, c: Dict[str, Any]) -> float:
        return (clip_start_sec + c["frame"] / fps) - float(events[ev_idx]["t_sec"])

    def unary_cost(ev_idx: int, c: Dict[str, Any]) -> float:
        off = cand_offset(ev_idx, c)
        off_pen = 10.0 * abs(off - delta_global)
        imp_bonus = min(18.0, 0.70 * float(c.get("impulse", 0.0)))
        consec_bonus = min(8.0, 3.5 * max(0, int(c.get("consec", 1)) - 1))
        kick_pen = 0.0 if c.get("is_kick") else 14.0
        dir_pen = float(c.get("dir_penalty", 0.0))
        return float(c["dist"]) - imp_bonus - consec_bonus + off_pen + kick_pen + dir_pen

    INF = 1e12
    dp: List[List[float]] = []
    parent: List[List[Optional[Tuple[int, int]]]] = []
    min_distinct_gap_f = max(4, int(round(0.20 * fps)))
    same_tid_conflict_gap_f = int(round(0.80 * fps))

    for i in range(m):
        cands_i = candidates_by_event[i]
        dp_i = [INF] * len(cands_i)
        par_i: List[Optional[Tuple[int, int]]] = [None] * len(cands_i)

        for j, cj in enumerate(cands_i):
            off_cur = cand_offset(i, cj)
            if prior_offsets and abs(off_cur - delta_global) > max_global_offset_dev_sec:
                continue
            u_cost = unary_cost(i, cj)
            # Option 1: match event i as the FIRST matched event (skipping 0..i-1)
            best_c = i * skip_cost + u_cost
            best_p: Optional[Tuple[int, int]] = None

            # Option 2: transition from any earlier matched (p, k)
            for p in range(i):
                cands_p = candidates_by_event[p]
                dp_p = dp[p]
                gap_skips_cost = (i - p - 1) * skip_cost
                same_player = (events[i]["player"] == events[p]["player"])
                for k, ck in enumerate(cands_p):
                    prev_cost = dp_p[k]
                    if prev_cost >= INF * 0.5:
                        continue
                    f_prev = ck["frame"]
                    f_cur = cj["frame"]
                    if f_cur <= f_prev:
                        continue
                    if (not same_player) and (f_cur - f_prev < min_distinct_gap_f):
                        continue
                    # Forbid tagging the exact same track ID as two different players within 0.8s
                    if (not same_player) and (cj["tid"] == ck["tid"]) and (f_cur - f_prev < same_tid_conflict_gap_f):
                        continue

                    off_prev = cand_offset(p, ck)
                    drift = abs(off_cur - off_prev)
                    if drift > max_offset_drift_sec + 1e-6:
                        continue

                    cand_total = prev_cost + gap_skips_cost + u_cost + 24.0 * drift
                    if cand_total < best_c:
                        best_c = cand_total
                        best_p = (p, k)

            dp_i[j] = best_c
            par_i[j] = best_p

        dp.append(dp_i)
        parent.append(par_i)

    # Choose optimal terminal state (including skipping all events)
    best_final_cost = m * skip_cost
    best_end: Optional[Tuple[int, int]] = None
    for i in range(m):
        tail_skip = (m - 1 - i) * skip_cost
        for j, cost_ij in enumerate(dp[i]):
            if cost_ij + tail_skip < best_final_cost:
                best_final_cost = cost_ij + tail_skip
                best_end = (i, j)

    chosen: List[Optional[Dict[str, Any]]] = [None] * m
    cur = best_end
    while cur is not None:
        i, j = cur
        chosen[i] = candidates_by_event[i][j]
        cur = parent[i][j]

    if return_cost:
        return chosen, delta_global, best_final_cost
    return chosen, delta_global


def split_conflicting_tracks(
    anchors_by_tid: Dict[int, List[Dict[str, Any]]],
    stitched_history: Dict[int, List[Tuple[int, List[float], str]]],
    stitched_kit: Dict[int, str],
    tid_team_short: Dict[int, str],
    frame_bodies: Dict[int, List[Dict[str, Any]]],
    shirt_lookup: Dict[str, Any],
    stitch_boundaries: Optional[Dict[int, set]] = None,
    fps: float = 30.0,
    track_embs: Optional[Dict[int, Dict[int, np.ndarray]]] = None,
    prop_max_gap_sec: float = 0.5,
    halt_at_stitch_seams: bool = True,
    crossing_iou_thresh: float = 0.35,
    min_crossing_osnet_cos: float = 0.65,
) -> Tuple[Dict[int, Dict[str, Any]], int, int]:
    """
    Hard Conflict Quarantine + Anti-Poisoning Splitting + Hard Cross-Team Veto + Bounded/ReID Propagation:
    - Never allows a single track ID to hold two different player identities.
    - Hard Cross-Team Veto: rejects any anchor whose WhoScored team_short contradicts the track's
      immutable isolated-frame `tid_team_short` (allowing `GK_<team>` only for GK events).
    - If a track receives anchors for 2+ different players:
        * Searches inside (t1, t2) for a real uncertainty frame: stitch seam, occlusion gap > 0.3s,
          or same-kit peer crossing (dist < 80px or IoU > 0.15).
        * Splits cleanly if all pairs have a real uncertainty frame; otherwise quarantines the track.
    - Computes safe propagation span [prop_start, prop_end] via `compute_bounded_span` (including Guard 4).
    Returns (certain_tid_info, conflict_splits, quarantined_tracks).
    """
    if stitch_boundaries is None:
        stitch_boundaries = defaultdict(set)
    certain_tid_info: Dict[int, Dict[str, Any]] = {}
    conflict_splits = 0
    quarantined_tracks = 0
    next_tid = (max(stitched_history.keys()) + 1000) if stitched_history else 10000

    def _team_matches_role(track_role: str, ev_team: str, is_gk: bool) -> bool:
        if track_role == ev_team:
            return not is_gk or not track_role.startswith("GK_")
        if is_gk and (track_role == f"GK_{ev_team}" or track_role == "GK"):
            return True
        return False

    for orig_tid, anchor_list in list(anchors_by_tid.items()):
        if not anchor_list or orig_tid not in stitched_history:
            continue

        track_role = str(tid_team_short.get(orig_tid, "REF"))
        valid_anchors = [
            a for a in anchor_list
            if _team_matches_role(track_role, str(a["touch"]["team_short"]), bool(a["touch"].get("is_gk")))
        ]
        if not valid_anchors:
            continue

        valid_anchors.sort(key=lambda a: a["frame"])
        grouped: List[Dict[str, Any]] = []
        for a in valid_anchors:
            if not grouped or grouped[-1]["touch"]["player"] != a["touch"]["player"]:
                grouped.append(a)
            elif a["dist"] < grouped[-1]["dist"]:
                grouped[-1] = a

        if len(grouped) == 1:
            a = grouped[0]
            w = a["touch"]
            hist = stitched_history[orig_tid]
            prop_span = compute_bounded_span(
                orig_tid,
                a["frame"],
                stitched_history,
                stitch_boundaries,
                frame_bodies,
                stitched_kit,
                fps=fps,
                max_gap_sec=prop_max_gap_sec,
                track_embs=track_embs,
                crossing_iou_thresh=crossing_iou_thresh,
                min_crossing_osnet_cos=min_crossing_osnet_cos,
                halt_at_stitch_seams=halt_at_stitch_seams,
            )
            certain_tid_info[orig_tid] = {
                "tid": orig_tid,
                "name": w["player"],
                "shirtNo": shirt_lookup.get(w["player"]),
                "team_short": w["team_short"],
                "track_role": track_role,
                "is_gk": bool(w.get("is_gk")),
                "dist": a["dist"],
                "consec": int(a.get("consec", 1)),
                "impulse": float(a.get("impulse", 0.0)),
                "anchor_frame": a["frame"],
                "clock": w["clock"],
                "span_frames": [hist[0][0], hist[-1][0]],
                "prop_span": prop_span,
            }
            continue

        # Multi-player conflict detected on orig_tid
        kit_bucket = stitched_kit[orig_tid]
        team_short = tid_team_short[orig_tid]
        full_hist = stitched_history[orig_tid]
        hist_by_f = {f: bbox for f, bbox, _ in full_hist}
        sorted_fs = sorted(hist_by_f.keys())
        seams = stitch_boundaries.get(orig_tid, set())

        split_points: List[int] = []
        can_cleanly_split = True

        for k in range(len(grouped) - 1):
            t1 = grouped[k]["frame"]
            t2 = grouped[k + 1]["frame"]
            best_split_f: Optional[int] = None

            # Priority 1: Stitch seam inside (t1, t2)
            seam_in_range = [f for f in sorted_fs if t1 < f < t2 and f in seams]
            if seam_in_range:
                best_split_f = seam_in_range[len(seam_in_range) // 2]

            # Priority 2: Occlusion gap > 0.3s inside [t1, t2]
            if best_split_f is None:
                in_range = [f for f in sorted_fs if t1 <= f <= t2]
                max_gap = 0
                gap_f = None
                for idx_r in range(len(in_range) - 1):
                    g = in_range[idx_r + 1] - in_range[idx_r]
                    if g > max_gap:
                        max_gap = g
                        gap_f = in_range[idx_r]
                if gap_f is not None and (max_gap / fps) > 0.30:
                    best_split_f = gap_f

            # Priority 3: Same-kit peer crossing (dist < 80px or IoU > 0.15)
            if best_split_f is None:
                min_peer_dist = 80.0
                for f_idx in sorted_fs:
                    if not (t1 <= f_idx <= t2):
                        continue
                    b_self = hist_by_f[f_idx]
                    sx = (b_self[0] + b_self[2]) / 2.0
                    sy = (b_self[1] + b_self[3]) / 2.0
                    for peer in frame_bodies.get(f_idx, []):
                        if peer["tid"] == orig_tid or peer.get("kit_bucket") != kit_bucket:
                            continue
                        pb = peer["bbox"]
                        px = (pb[0] + pb[2]) / 2.0
                        py = (pb[1] + pb[3]) / 2.0
                        d = math.hypot(sx - px, sy - py)
                        iou = _bbox_iou(b_self, pb)
                        if d < min_peer_dist or iou > 0.15:
                            min_peer_dist = min(min_peer_dist, d)
                            best_split_f = f_idx

            if best_split_f is None:
                can_cleanly_split = False
                break
            split_points.append(best_split_f)

        if not can_cleanly_split:
            # Quarantine unresolvable conflict: strip CERTAIN status completely from orig_tid
            quarantined_tracks += 1
            continue

        # Partition full_hist into len(grouped) sub-tracklets
        conflict_splits += len(split_points)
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
            seg_frames = {item[0] for item in seg_hist}
            stitch_boundaries[seg_tid] = {f for f in seams if f in seg_frames}

            if seg_tid != orig_tid:
                if track_embs is not None and orig_tid in track_embs:
                    track_embs[seg_tid] = {f: e for f, e in track_embs[orig_tid].items() if f in seg_frames}
                for f_idx in seg_frames:
                    for b in frame_bodies.get(f_idx, []):
                        if b["tid"] == orig_tid:
                            b["tid"] = seg_tid

            w = anchor["touch"]
            prop_span = compute_bounded_span(
                seg_tid,
                anchor["frame"],
                stitched_history,
                stitch_boundaries,
                frame_bodies,
                stitched_kit,
                fps=fps,
                max_gap_sec=prop_max_gap_sec,
                track_embs=track_embs,
                crossing_iou_thresh=crossing_iou_thresh,
                min_crossing_osnet_cos=min_crossing_osnet_cos,
                halt_at_stitch_seams=halt_at_stitch_seams,
            )
            certain_tid_info[seg_tid] = {
                "tid": seg_tid,
                "name": w["player"],
                "shirtNo": shirt_lookup.get(w["player"]),
                "team_short": w["team_short"],
                "track_role": team_short,
                "is_gk": bool(w.get("is_gk")),
                "dist": anchor["dist"],
                "consec": int(anchor.get("consec", 1)),
                "impulse": float(anchor.get("impulse", 0.0)),
                "anchor_frame": anchor["frame"],
                "clock": w["clock"],
                "span_frames": [seg_hist[0][0], seg_hist[-1][0]],
                "prop_span": prop_span,
            }

    # Enforce physical bijection on bounded propagation spans: same player cannot be CERTAIN on two overlapping tracks
    by_name: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for info in certain_tid_info.values():
        by_name[info["name"]].append(info)
    for pname, infos in by_name.items():
        if len(infos) < 2:
            continue
        infos.sort(key=lambda x: (-float(x.get("impulse", 0.0)), -int(x.get("consec", 1)), float(x["dist"])))
        kept: List[Dict[str, Any]] = []
        for cand in infos:
            s1, e1 = cand["prop_span"]
            overlaps = any(max(s1, k["prop_span"][0]) <= min(e1, k["prop_span"][1]) for k in kept)
            if overlaps:
                certain_tid_info.pop(cand["tid"], None)
            else:
                kept.append(cand)

    return certain_tid_info, conflict_splits, quarantined_tracks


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


def check_same_team_cluster_ambiguity(
    bx: float,
    by: float,
    same_team_bodies: List[Dict[str, Any]],
    body_part: str = "foot",
    d2_thresh_px: float = 45.0,
    margin_thresh_px: float = 18.0,
) -> Tuple[bool, float, float]:
    """
    Hard Same-Team Crowded-Cluster Ambiguity Gate (fixes `Mbappé -> Jude Bellingham #5`):
      - Computes effective distance `min(contact_part_dist, bbox_edge_dist + 10.0)` from ball
        `(bx, by)` to every active track belonging to the event's `whoscored_team`.
      - Returns `(is_ambiguous, d1, d2)` where `is_ambiguous = (d2 <= d2_thresh_px and (d2 - d1) < margin_thresh_px)`.
    """
    dists: List[float] = []
    for p in same_team_bodies:
        x1, y1, x2, y2 = p["bbox"]
        bh = max(1.0, y2 - y1)
        cx_b = 0.5 * (x1 + x2)
        if body_part == "hands":
            pt = p.get("hands", [cx_b, y1])
        elif body_part == "head":
            pt = p.get("head", [cx_b, y1 + 0.12 * bh])
        else:
            pt = p.get("foot", [cx_b, y2])
        d_part = math.hypot(float(pt[0]) - bx, float(pt[1]) - by)
        cl_x = max(x1, min(x2, bx))
        cl_y = max(y1, min(y2, by))
        d_edge = math.hypot(bx - cl_x, by - cl_y)
        dists.append(min(d_part, d_edge + 10.0))

    if len(dists) < 2:
        d1_only = dists[0] if dists else 1e9
        return False, float(d1_only), 1e9
    dists.sort()
    d1, d2 = float(dists[0]), float(dists[1])
    is_ambiguous = (d2 <= float(d2_thresh_px)) and ((d2 - d1) < float(margin_thresh_px))
    return bool(is_ambiguous), d1, d2


def _merge_hybrid_ball_candidates(
    wasb_cands: Dict[int, List[Dict[str, Any]]],
    yolo_cands: Dict[int, List[Dict[str, Any]]],
    frame_order: List[int],
    match_dist_px: float = 16.0,
) -> Dict[int, List[Dict[str, Any]]]:
    """Fuses 3-frame temporal WASB-SBDT peaks with native-res YOLO peaks per frame."""
    merged: Dict[int, List[Dict[str, Any]]] = {}
    for f in frame_order:
        w_list = [dict(c) for c in wasb_cands.get(f, [])]
        y_list = [dict(c) for c in yolo_cands.get(f, [])]
        out_f: List[Dict[str, Any]] = []
        used_y: Set[int] = set()
        for wc in w_list:
            best_j = -1
            best_d = match_dist_px
            for j, yc in enumerate(y_list):
                if j in used_y:
                    continue
                d = math.hypot(wc["cx"] - yc["cx"], wc["cy"] - yc["cy"])
                if d <= best_d:
                    best_d = d
                    best_j = j
            if best_j >= 0:
                used_y.add(best_j)
                yc = y_list[best_j]
                out_f.append({
                    **yc,
                    "conf": min(0.99, max(float(wc["conf"]), float(yc["conf"])) + 0.18),
                    "source": "wasb+yolo",
                })
            else:
                out_f.append(wc)
        for j, yc in enumerate(y_list):
            if j not in used_y:
                out_f.append(yc)
        out_f.sort(key=lambda c: float(c["conf"]), reverse=True)
        merged[f] = out_f
    return merged


def run_full_pipeline(
    video_path: str,
    ws_json_path: Path,
    out_dir: Path,
    clip_start_sec: float = 660.0,
    stride: int = 2,
    max_seconds: Optional[float] = None,
    tracker_cfg: Optional[Path] = None,
    reuse_cache: Optional[Path] = None,
    skip_video: bool = False,
    player_tracker: str = "boxmot",
    ball_backend: str = "wasb",
    ball_json: Optional[Path] = None,
    allow_rendered: bool = False,
    reuse_ball_cache: Optional[Path] = None,
    fuse_ball_cache: Optional[Path] = None,
    pass3_vision_cache: Optional[Path] = None,
    pass3_strips_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    t_start = time.time()
    validate_raw_video_input(video_path, allow_rendered=allow_rendered)
    out_dir.mkdir(parents=True, exist_ok=True)
    botsort_cfg_path = Path(tracker_cfg) if tracker_cfg else DEFAULT_BOTSORT_CFG
    if player_tracker == "botsort" and not botsort_cfg_path.is_file():
        raise FileNotFoundError(f"Custom BoT-SORT config not found: {botsort_cfg_path}")

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if max_seconds is not None and max_seconds > 0:
        total_frames = min(total_frames, int(max_seconds * fps))
    w_img = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h_img = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    mask_top = int(round(0.12 * h_img))
    mask_bottom = int(round(0.88 * h_img))
    clip_end_sec = clip_start_sec + total_frames / fps

    ctx = load_whoscored_context(ws_json_path, clip_start_sec, clip_end_sec)
    rosters = ctx["rosters"]
    touches = ctx["touches"]
    home_short, away_short = ctx["home_short"], ctx["away_short"]
    logger.info(
        f"Loaded dynamic rosters: {rosters['home']['name']} ({len(rosters['home']['active_players'])}) "
        f"vs {rosters['away']['name']} ({len(rosters['away']['active_players'])}) | {len(touches)} touches "
        f"(throw_ins={sum(1 for t in touches if t['is_throw_in'])}, headers={sum(1 for t in touches if t['is_header'])}, "
        f"restarts={sum(1 for t in touches if t['is_restart'])})"
    )

    cache_data: Optional[Dict[str, Any]] = None
    raw_track_embs: Dict[int, Dict[int, np.ndarray]] = defaultdict(dict)
    isolated_obs_by_tid: Dict[int, Dict[int, Dict[str, Any]]] = defaultdict(dict)
    scene_cut_frames: List[int] = []
    scene_cut_telemetry: Dict[str, Any] = {}
    player_tracker_used = player_tracker

    if reuse_cache is not None and Path(reuse_cache).is_file():
        logger.info("Loading Pass 1 + Pass 2A raw-candidate cache from %s ...", reuse_cache)
        with open(reuse_cache, "rb") as fh:
            cache_data = pickle.load(fh)
        cap.release()
        fps = float(cache_data.get("fps", fps))
        w_img = int(cache_data.get("w_img", w_img))
        h_img = int(cache_data.get("h_img", h_img))
        cut_frame = int(cache_data["cut_frame"])
        raw_track_history = cache_data["raw_track_history"]
        raw_track_hists = cache_data.get("raw_track_hists", {})
        raw_track_embs = cache_data.get("raw_track_embs", {})
        isolated_obs_by_tid = cache_data.get("isolated_obs_by_tid", {})
        scene_cut_frames = [int(x) for x in cache_data.get("scene_cut_frames", [])]
        cum_pan = cache_data["cum_pan"]
        player_tracker_used = str(cache_data.get("player_tracker", player_tracker))
    else:
        # =========================================================================
        # PASS 1: BoxMOT DeepOCSORT + OpenVINO OSNet (iou=0.72) OR legacy BoT-SORT
        # Strictly sequential frame reading (ZERO cap.set backward seeks!)
        # =========================================================================
        player_model_path = resolve_default_player_model()
        body_model = YOLO(player_model_path, task="detect")
        boxmot_inst: Optional[BoxMOTPlayerTracker] = None
        if player_tracker in ("boxmot", "boxmot_botsort", "boxmot_deepocsort"):
            bm_method = "deepocsort" if player_tracker == "boxmot_deepocsort" else "botsort"
            boxmot_inst = BoxMOTPlayerTracker(
                stride=stride, method=bm_method, cmc_method="sparseOptFlow", det_thresh=0.15, fps=fps
            )
            player_tracker_used = f"boxmot_{bm_method}_{boxmot_inst.encoder.backend_name}"
            logger.info(
                f"Pass 1: Running BoxMOT {bm_method.upper()} (patched SOF CMC) + OSNet ({Path(player_model_path).name}, "
                f"iou=0.60, dup_suppress, stride={stride}, max_age={boxmot_inst.max_age}, ui_mask=12%/12%)..."
            )
        else:
            player_tracker_used = "botsort_legacy"
            logger.info(
                f"Pass 1: Running legacy BoT-SORT ({Path(player_model_path).name}, {botsort_cfg_path.name}, "
                f"stride={stride}, conf=0.15, iou=0.60)..."
            )

        raw_track_history = defaultdict(list)
        raw_track_hists = defaultdict(dict)
        cum_pan = {}
        prev_small_gray = None
        pan_x, pan_y = 0.0, 0.0
        cut_frame = total_frames
        frame_area = w_img * h_img
        from vision_pipeline.scene_cut_guard import SceneCutGuard
        scene_guard = SceneCutGuard(min_turf_ratio=0.25, min_players=5, non_tactical_min_frames=10)
        cached_p1_top_profile: Optional[np.ndarray] = None
        p1_prof_cnt = 0
        bm_method_active = "deepocsort" if player_tracker == "boxmot_deepocsort" else "botsort"
        turf_ratio_eval = 1.0

        for f_idx in range(total_frames):
            ok, frame = cap.read()
            if not ok:
                break
            if f_idx % stride != 0:
                continue

            work = frame.copy()
            # Dynamic 12% top/bottom UI overlay masking (scorebug, DAZN, Media Player controls)
            work[:mask_top, :] = 0
            work[mask_bottom:, :] = 0

            if cached_p1_top_profile is None or (p1_prof_cnt % 8 == 0):
                cached_p1_top_profile = compute_pitch_top_profile(frame, mask_top=mask_top, mask_bottom=mask_bottom)
            p1_prof_cnt += 1

            pan_y0 = max(mask_top, int(round(0.15 * h_img)))
            pan_y1 = min(mask_bottom, int(round(0.85 * h_img)))
            small_gray = cv2.resize(cv2.cvtColor(work[pan_y0:pan_y1, :], cv2.COLOR_BGR2GRAY), (w_img // 4, max(16, (pan_y1 - pan_y0) // 4)))
            if prev_small_gray is not None:
                dx, dy = estimate_camera_pan(prev_small_gray, small_gray)
                pan_x += dx
                pan_y += dy
            prev_small_gray = small_gray
            cum_pan[f_idx] = (pan_x, pan_y)

            hsv_full = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)
            turf_mask = cv2.inRange(hsv_full, (30, 25, 20), (90, 255, 255))
            turf_roi_slice = turf_mask[mask_top:mask_bottom, :]
            turf_ratio_eval = float(np.count_nonzero(turf_roi_slice)) / float(max(1, turf_roi_slice.size))

            max_area_ratio = 0.0
            tracked_bodies: List[Dict[str, Any]] = []
            emb_by_tid: Dict[int, np.ndarray] = {}

            def _is_on_pitch_person(x1_p: float, y1_p: float, x2_p: float, y2_p: float) -> bool:
                cx_p = 0.5 * (x1_p + x2_p)
                cy_p = 0.5 * (y1_p + y2_p)
                # Drop centers in top/bottom 12% UI bands unless explicitly inside green turf_mask
                if cy_p < float(mask_top) or cy_p > float(mask_bottom):
                    ix_p = min(w_img - 1, max(0, int(round(cx_p))))
                    iy_p = min(h_img - 1, max(0, int(round(cy_p))))
                    if int(turf_mask[iy_p, ix_p]) == 0:
                        return False
                if y2_p < float(mask_top) + 30.0 or y1_p > float(mask_bottom) - 10.0:
                    return False
                if cached_p1_top_profile is not None:
                    idx_p = int(round(max(0.0, min(1.0, cx_p / max(1.0, float(w_img)))) * (len(cached_p1_top_profile) - 1)))
                    top_y_p = float(cached_p1_top_profile[idx_p])
                    if y2_p < top_y_p - 12.0:
                        return False
                return True

            if boxmot_inst is not None:
                res = body_model.predict(
                    work,
                    classes=[0],
                    conf=0.15,
                    iou=0.60,
                    imgsz=960,
                    verbose=False,
                )[0]
                dets_list = []
                if res.boxes is not None and len(res.boxes) > 0:
                    boxes_xyxy = res.boxes.xyxy.cpu().numpy()
                    confs = res.boxes.conf.cpu().numpy()
                    for box, conf in zip(boxes_xyxy, confs):
                        x1, y1, x2, y2 = map(float, box)
                        if y2 < 65 or y1 > 890:
                            continue
                        area_ratio = ((x2 - x1) * (y2 - y1)) / frame_area
                        max_area_ratio = max(max_area_ratio, area_ratio)
                        if not _is_on_pitch_person(x1, y1, x2, y2):
                            continue
                        dets_list.append([x1, y1, x2, y2, float(conf), 0.0])
                dets_arr = np.asarray(dets_list, dtype=np.float32) if dets_list else np.empty((0, 6), dtype=np.float32)
                dets_arr = suppress_duplicate_player_boxes(dets_arr)
                tracked_bodies, emb_by_tid = boxmot_inst.update(dets_arr, frame)
            else:
                res = body_model.track(
                    work,
                    persist=True,
                    tracker=str(botsort_cfg_path),
                    classes=[0],
                    conf=0.15,
                    iou=0.60,
                    imgsz=960,
                    verbose=False,
                )[0]
                if res.boxes is not None and len(res.boxes) > 0:
                    boxes_xyxy = res.boxes.xyxy.cpu().numpy()
                    confs = res.boxes.conf.cpu().numpy()
                    tids = res.boxes.id.cpu().numpy().astype(int) if res.boxes.id is not None else [-1] * len(boxes_xyxy)
                    for box, conf, tid in zip(boxes_xyxy, confs, tids):
                        if tid == -1:
                            continue
                        x1, y1, x2, y2 = map(float, box)
                        if y2 < 65 or y1 > 890:
                            continue
                        area_ratio = ((x2 - x1) * (y2 - y1)) / frame_area
                        max_area_ratio = max(max_area_ratio, area_ratio)
                        if not _is_on_pitch_person(x1, y1, x2, y2):
                            continue
                        tracked_bodies.append({"tid": int(tid), "bbox": [x1, y1, x2, y2], "conf": float(conf)})

            # Scene-Cut & Non-Tactical Replay Guard (multi-minute / 90-min broadcast safety)
            shot_dec = scene_guard.evaluate_frame(
                frame_idx=f_idx,
                frame_bgr=frame,
                detected_players=len(tracked_bodies),
                turf_ratio=turf_ratio_eval,
                mask_top=mask_top,
                mask_bottom=mask_bottom,
            )
            if shot_dec.is_cut:
                prev_small_gray = None
                pan_x, pan_y = 0.0, 0.0
                if boxmot_inst is not None:
                    boxmot_inst = BoxMOTPlayerTracker(
                        stride=stride, method=bm_method_active, cmc_method="sparseOptFlow", det_thresh=0.15, fps=fps
                    )
                logger.info(
                    "[SceneCutGuard] Camera cut @ f=%d (%.1fs) -> shot=%d, ball_seg=%d (%s)",
                    f_idx, f_idx / fps, shot_dec.shot_id, shot_dec.ball_segment_id, shot_dec.reason,
                )
            if shot_dec.skip_frame:
                continue

            # Isolated-frame center-torso kit & Lab/HSV histogram extraction (max_peer_iou < 0.10)
            iso_obs = extract_isolated_torso_obs(
                frame, turf_mask, tracked_bodies, iou_thresh=0.10, pitch_top_profile=cached_p1_top_profile
            )
            for tb in tracked_bodies:
                tid = int(tb["tid"])
                bbox = tb["bbox"]
                obs = iso_obs.get(tid, {})
                kb = str(obs.get("kit", "DARK"))
                raw_track_history[tid].append((f_idx, bbox, kb))
                isolated_obs_by_tid[tid][f_idx] = {
                    "kit": kb,
                    "is_isolated": bool(obs.get("is_isolated", False)),
                    "max_peer_iou": float(obs.get("max_peer_iou", 0.0)),
                    "lab": obs.get("lab"),
                }
                if obs.get("hist") is not None:
                    raw_track_hists[tid][f_idx] = obs["hist"]
                if tid in emb_by_tid:
                    raw_track_embs[tid][f_idx] = emb_by_tid[tid]

            if max_area_ratio > 0.08:
                cut_frame = f_idx
                logger.info(f"Detected close-up cut at frame {f_idx} ({f_idx/fps:.1f}s)")
                break

        cap.release()
        scene_cut_telemetry = scene_guard.finalize(max(0, total_frames - 1))
        scene_cut_frames = list(scene_cut_telemetry.get("cut_frames", []))
        if scene_cut_frames or scene_cut_telemetry.get("skipped_non_tactical_count", 0) > 0:
            logger.info("[SceneCutGuard] Summary: %s", scene_cut_telemetry)

    # Post-Pass-1 Step A: GSI (Gaussian-Smoothed Interpolation) in video_frame units (<=6f flicker gaps only; hide longer gaps!)
    gsi_history, gsi_stats = apply_gsi_interpolation(
        raw_track_history,
        stride=stride,
        max_gap_frames=6,
        tau=6.0,
        min_track_hits=4,
    )

    # Post-Pass-1 Step B: Isolated-Frame Cross-Team Flip Splitter + Immutable Per-Track Kit Stamping
    if isolated_obs_by_tid:
        clean_history, clean_hists, clean_embs, _, cross_team_flip_splits = split_cross_team_flips_and_assign_roles(
            track_history=gsi_history,
            isolated_obs_by_tid=isolated_obs_by_tid,
            track_hists=raw_track_hists,
            track_embs=raw_track_embs,
            confirm_window=3,
        )
    else:
        clean_history = gsi_history
        clean_hists = raw_track_hists
        clean_embs = raw_track_embs
        cross_team_flip_splits = 0

    # Post-Pass-1 Step C: Offline Pan-Compensated OSNet ReID Stitcher (when OSNet embeddings available)
    #                     or tightened velocity+torso stitcher (legacy BoT-SORT fallback).
    stitched_embs: Dict[int, Dict[int, np.ndarray]] = {}
    osnet_stitch_stats: Dict[str, int] = {"absorbed_dups": 0, "osnet_merges": 0, "rejected_ambiguous": 0, "rejected_osnet": 0}
    if clean_embs:
        imm_roles_pre = {
            tid: Counter(item[2] for item in h).most_common(1)[0][0]
            for tid, h in clean_history.items() if h
        }
        stitched_history, stitched_kit, stitched_embs, stitch_boundaries, osnet_stitch_stats = stitch_tracklets_osnet(
            track_history=clean_history,
            track_roles=imm_roles_pre,
            cum_pan=cum_pan,
            track_embs=clean_embs,
            isolated_obs_by_tid=isolated_obs_by_tid,
            stride=stride,
            max_gap_frames=75,
            min_osnet_cos=0.76,
            unambiguity_radius_px=36.0,
            max_iterations=5,
            max_fill_gap_frames=6,
        )
    else:
        stitch_max_gap_f = max(1, int(round(1.0 * fps)))
        stitched_history, stitched_kit, stitch_boundaries = stitch_tracklets(
            clean_history,
            cum_pan,
            fps=fps,
            max_gap_frames=stitch_max_gap_f,
            max_sprint_px_per_sec=240.0,
            track_hists=clean_hists,
            min_torso_cosine=0.75,
            track_embs=None,
            out_merged_embs=stitched_embs,
        )
    # Re-run GSI once more on stitched tracks so <=6f stitch seams have zero flicker gaps (keep >6f gaps hidden!)
    stitched_history, post_stitch_gsi = apply_gsi_interpolation(
        stitched_history,
        stride=stride,
        max_gap_frames=6,
        tau=6.0,
        min_track_hits=10 if clean_embs else 4,
    )
    # Re-stamp single immutable kit on any newly interpolated stitched boxes
    for stid in list(stitched_history.keys()):
        imm_kb = stitched_kit.get(stid, "DARK")
        stitched_history[stid] = [(f, bbox, imm_kb) for f, bbox, _ in stitched_history[stid]]
    stitched_kit = {stid: stitched_kit[stid] for stid in stitched_history.keys()}

    per_track_team_flashes = sum(
        1 for hist in stitched_history.values() if len({item[2] for item in hist}) > 1
    )
    avg_track_duration_sec = (
        float(np.mean([(hist[-1][0] - hist[0][0]) / fps for hist in stitched_history.values() if hist]))
        if stitched_history else 0.0
    )
    logger.info(
        f"[Pass 1 Summary ({player_tracker_used})] Raw: {len(raw_track_history)} -> GSI: {len(gsi_history)} "
        f"(gaps {gsi_stats['flicker_gaps_before']}->{post_stitch_gsi['flicker_gaps_after']}, "
        f"interp={gsi_stats['gsi_interpolated_boxes'] + post_stitch_gsi['gsi_interpolated_boxes']}) "
        f"-> FlipSplits: {cross_team_flip_splits} -> OSNetMerges: {osnet_stitch_stats['osnet_merges']} "
        f"(dupAbsorb={osnet_stitch_stats['absorbed_dups']}, ambRej={osnet_stitch_stats['rejected_ambiguous']}) "
        f"-> Stitched ST<id>: {len(stitched_history)} | Avg dur: {avg_track_duration_sec:.2f}s "
        f"| TeamFlashes: {per_track_team_flashes} (cut @ f={cut_frame})"
    )

    frame_bodies: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for stid, hist in stitched_history.items():
        kb = stitched_kit[stid]
        for f_idx, bbox, _ in hist:
            cx_b = (bbox[0] + bbox[2]) / 2.0
            bh_b = max(1.0, bbox[3] - bbox[1])
            frame_bodies[f_idx].append({
                "tid": stid,
                "bbox": bbox,
                "foot": [cx_b, bbox[3]],
                "head": [cx_b, bbox[1] + 0.12 * bh_b],
                "hands": [cx_b, bbox[1]],
                "height": bh_b,
                "kit_bucket": kb,
            })

    # =========================================================================
    # PASS 2A: WASB-SBDT (3-Frame Temporal) / YOLO / Hybrid / External JSON + Physics DAG
    # =========================================================================
    sorted_f_keys = sorted(frame_bodies.keys())
    restart_frames = [
        int(round((w["t_sec"] - clip_start_sec) * fps))
        for w in touches
        if w.get("is_restart") and 0 <= int(round((w["t_sec"] - clip_start_sec) * fps)) < cut_frame
    ]
    throw_in_frames: Set[int] = set()
    for w in touches:
        if not w.get("is_throw_in"):
            continue
        cf = int(round((w["t_sec"] - clip_start_sec) * fps))
        lo = max(0, cf - int(round(2.5 * fps)))
        hi = min(cut_frame - 1, cf + int(round(1.8 * fps)))
        for f_k in sorted_f_keys:
            if lo <= f_k <= hi:
                throw_in_frames.add(f_k)

    ball_backend_used = ball_backend
    if ball_json is not None and Path(ball_json).is_file():
        logger.info("Pass 2A: Force-loading external 3-frame WASB ball detections from %s (overriding cached ball detections, aligning +-1f)...", ball_json)
        raw_ball_candidates = load_external_ball_json(
            Path(ball_json),
            video_w=w_img,
            video_h=h_img,
            frame_order=sorted_f_keys,
        )
        if cache_data is not None and "pitch_top_profiles" in cache_data:
            pitch_top_profiles = cache_data["pitch_top_profiles"]
        else:
            pitch_top_profiles = {}
            cap_p = cv2.VideoCapture(video_path)
            target_set_p = set(sorted_f_keys)
            max_fp = max(target_set_p) if target_set_p else 0
            cached_prof = None
            cnt_p = 0
            for fp in range(max_fp + 1):
                ok_p, fr_p = cap_p.read()
                if not ok_p:
                    break
                if fp in target_set_p:
                    if cached_prof is None or (cnt_p % 8 == 0):
                        cached_prof = compute_pitch_top_profile(fr_p, mask_top=mask_top, mask_bottom=mask_bottom)
                    pitch_top_profiles[fp] = cached_prof
                    cnt_p += 1
            cap_p.release()
        ext_stats = {"roi320_hits": 0, "full_searches": len(raw_ball_candidates), "hand_crops": 0, "w_img": w_img, "h_img": h_img, "backend": "external_wasb_json"}
        ball_backend_used = "external_wasb_json"
        cache_out = out_dir / "pass12_cache.pkl"
        with open(cache_out, "wb") as fh:
            pickle.dump(
                {
                    "fps": fps,
                    "w_img": w_img,
                    "h_img": h_img,
                    "stride": stride,
                    "cut_frame": cut_frame,
                    "player_tracker": player_tracker_used,
                    "ball_backend": ball_backend_used,
                    "raw_track_history": dict(raw_track_history),
                    "raw_track_hists": {k: dict(v) for k, v in raw_track_hists.items()},
                    "raw_track_embs": {k: dict(v) for k, v in raw_track_embs.items()},
                    "isolated_obs_by_tid": {k: dict(v) for k, v in isolated_obs_by_tid.items()},
                    "cum_pan": cum_pan,
                    "raw_ball_candidates": raw_ball_candidates,
                    "pitch_top_profiles": pitch_top_profiles,
                    "ext_stats": ext_stats,
                },
                fh,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        logger.info("Saved --ball-json Pass 1 + Pass 2A cache -> %s", cache_out)
    elif reuse_ball_cache is not None and Path(reuse_ball_cache).is_file():
        logger.info("Pass 2A: Reusing precomputed ball candidates from %s ...", reuse_ball_cache)
        with open(reuse_ball_cache, "rb") as fh_b:
            b_cache = pickle.load(fh_b)
        raw_ball_candidates = b_cache["raw_ball_candidates"]
        pitch_top_profiles = b_cache.get("pitch_top_profiles", {})
        ext_stats = dict(b_cache.get("ext_stats", {"roi320_hits": 0, "full_searches": 0, "hand_crops": 0, "w_img": w_img, "h_img": h_img}))
        ball_backend_used = str(ext_stats.get("backend", b_cache.get("ball_backend", ball_backend)))
        if fuse_ball_cache is not None and Path(fuse_ball_cache).is_file():
            logger.info("Pass 2A: Fusing secondary ball cache %s -> HYBRID (WASB + YOLO)...", fuse_ball_cache)
            with open(fuse_ball_cache, "rb") as fh_f:
                f_cache = pickle.load(fh_f)
            raw_ball_candidates = _merge_hybrid_ball_candidates(
                raw_ball_candidates, f_cache["raw_ball_candidates"], sorted_f_keys
            )
            if not pitch_top_profiles:
                pitch_top_profiles = f_cache.get("pitch_top_profiles", {})
            ext_stats["backend"] = f"hybrid_{ball_backend_used}_yolo"
            ball_backend_used = ext_stats["backend"]
        # Save combined v9 cache to out_dir for <3s future tuning
        cache_out = out_dir / "pass12_cache.pkl"
        with open(cache_out, "wb") as fh:
            pickle.dump(
                {
                    "fps": fps,
                    "w_img": w_img,
                    "h_img": h_img,
                    "stride": stride,
                    "cut_frame": cut_frame,
                    "player_tracker": player_tracker_used,
                    "ball_backend": ball_backend_used,
                    "raw_track_history": dict(raw_track_history),
                    "raw_track_hists": {k: dict(v) for k, v in raw_track_hists.items()},
                    "raw_track_embs": {k: dict(v) for k, v in raw_track_embs.items()},
                    "isolated_obs_by_tid": {k: dict(v) for k, v in isolated_obs_by_tid.items()},
                    "cum_pan": cum_pan,
                    "raw_ball_candidates": raw_ball_candidates,
                    "pitch_top_profiles": pitch_top_profiles,
                    "ext_stats": ext_stats,
                },
                fh,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        logger.info("Saved combined v9 Pass 1 + Pass 2A cache -> %s", cache_out)
    elif cache_data is not None and "raw_ball_candidates" in cache_data:
        raw_ball_candidates = cache_data["raw_ball_candidates"]
        pitch_top_profiles = cache_data.get("pitch_top_profiles", {})
        ext_stats = cache_data.get("ext_stats", {"roi320_hits": 0, "full_searches": 0, "hand_crops": 0, "w_img": w_img, "h_img": h_img})
        ball_backend_used = str(ext_stats.get("backend", cache_data.get("ball_backend", ball_backend)))
        logger.info("Pass 2A: Reusing cached raw ball candidates (%d frames, backend=%s) -> running offline physics DAG solver...", len(raw_ball_candidates), ball_backend_used)
    else:
        if ball_backend == "wasb":
            wasb_det = WASBBallDetector(conf_thresh=0.12)
            logger.info(
                f"Pass 2A: Running 3-frame temporal WASB-SBDT ({Path(wasb_det.model_path).name}) "
                f"sequentially across {len(sorted_f_keys)} strided frames..."
            )
            raw_ball_candidates, pitch_top_profiles, ext_stats = wasb_det.extract_ball_candidates_clip(
                video_path=video_path,
                frame_order=sorted_f_keys,
                player_data_by_frame=frame_bodies,
                cum_pan=cum_pan,
                stride=stride,
                mask_top=45,
                mask_bottom=880,
                throw_in_frames=throw_in_frames,
            )
            ball_backend_used = str(ext_stats.get("backend", "wasb_openvino"))
        elif ball_backend == "hybrid":
            wasb_det = WASBBallDetector(conf_thresh=0.12)
            yolo_det = TiledBallCarrierDetector(ball_conf=0.12)
            logger.info(
                f"Pass 2A: Running HYBRID (3-frame WASB-SBDT + native-res YOLO {Path(yolo_det.model_path).name}) "
                f"across {len(sorted_f_keys)} strided frames..."
            )
            wasb_cands, pitch_top_profiles, w_stats = wasb_det.extract_ball_candidates_clip(
                video_path=video_path,
                frame_order=sorted_f_keys,
                player_data_by_frame=frame_bodies,
                cum_pan=cum_pan,
                stride=stride,
                mask_top=45,
                mask_bottom=880,
                throw_in_frames=throw_in_frames,
            )
            yolo_cands, y_profiles, y_stats = yolo_det.extract_ball_candidates_clip(
                video_path=video_path,
                frame_order=sorted_f_keys,
                player_data_by_frame=frame_bodies,
                cum_pan=cum_pan,
                stride=stride,
                mask_top=45,
                mask_bottom=880,
                reacquire_miss_frames=6,
                full_sweep_interval=8,
                restart_frames=restart_frames,
                throw_in_frames=throw_in_frames,
            )
            raw_ball_candidates = _merge_hybrid_ball_candidates(wasb_cands, yolo_cands, sorted_f_keys)
            if not pitch_top_profiles:
                pitch_top_profiles = y_profiles
            ext_stats = {
                **y_stats,
                "wasb_triplets": w_stats.get("wasb_triplets", 0),
                "backend": f"hybrid_{w_stats.get('backend', 'wasb')}_yolo",
            }
            ball_backend_used = ext_stats["backend"]
        else:
            ball_det = TiledBallCarrierDetector(ball_conf=0.12)
            logger.info(
                f"Pass 2A: Extracting ball candidates across {len(sorted_f_keys)} strided frames "
                f"using {Path(ball_det.model_path).name} (periodic full-1280 + top-2 ROI320 + throw-in hand crops)..."
            )
            raw_ball_candidates, pitch_top_profiles, ext_stats = ball_det.extract_ball_candidates_clip(
                video_path=video_path,
                frame_order=sorted_f_keys,
                player_data_by_frame=frame_bodies,
                cum_pan=cum_pan,
                stride=stride,
                mask_top=45,
                mask_bottom=880,
                reacquire_miss_frames=6,
                full_sweep_interval=8,
                restart_frames=restart_frames,
                throw_in_frames=throw_in_frames,
            )
            ext_stats["backend"] = "yolo_openvino"
            ball_backend_used = "yolo_openvino"

        cache_out = out_dir / "pass12_cache.pkl"
        with open(cache_out, "wb") as fh:
            pickle.dump(
                {
                    "fps": fps,
                    "w_img": w_img,
                    "h_img": h_img,
                    "stride": stride,
                    "cut_frame": cut_frame,
                    "player_tracker": player_tracker_used,
                    "ball_backend": ball_backend_used,
                    "raw_track_history": dict(raw_track_history),
                    "raw_track_hists": {k: dict(v) for k, v in raw_track_hists.items()},
                    "raw_track_embs": {k: dict(v) for k, v in raw_track_embs.items()},
                    "isolated_obs_by_tid": {k: dict(v) for k, v in isolated_obs_by_tid.items()},
                    "cum_pan": cum_pan,
                    "raw_ball_candidates": raw_ball_candidates,
                    "pitch_top_profiles": pitch_top_profiles,
                    "ext_stats": ext_stats,
                },
                fh,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        logger.info("Saved v9 Pass 1 + Pass 2A raw-candidate cache -> %s", cache_out)

    from vision_pipeline.scene_cut_guard import apply_cut_segment_breaks
    ball_physics_source = "wasb" if ("wasb" in str(ball_backend_used).lower() and "hybrid" not in str(ball_backend_used).lower()) else "yolo"
    ball_cache, ball_stats = solve_ball_trajectory(
        frame_order=sorted_f_keys,
        raw_candidates=raw_ball_candidates,
        player_data_by_frame=frame_bodies,
        cum_pan=cum_pan,
        pitch_top_profiles=pitch_top_profiles,
        w_img=w_img,
        h_img=h_img,
        restart_frames=restart_frames,
        throw_in_frames=throw_in_frames,
        source=ball_physics_source,
    )
    if scene_cut_frames:
        ball_cache = apply_cut_segment_breaks(ball_cache, scene_cut_frames)
        ball_stats["scene_cuts_applied"] = len(scene_cut_frames)
    ball_stats["roi320_hits"] = ext_stats.get("roi320_hits", 0)
    ball_stats["full_searches"] = ext_stats.get("full_searches", 0)
    ball_stats["hand_crops"] = ext_stats.get("hand_crops", 0)

    # v12 Post-Pass-2A Ball-Carrier Continuity Stitch Pass:
    # Links opponent-crossed ball carriers (e.g. Yan Diomande ST290 -> ST392) when both endpoints sit within
    # 40px of the active ball across <=24f, same team/role, OSNet cos >= 0.70 (without filling >6f ghost boxes!).
    if stitched_embs and ball_cache:
        stitched_history, stitched_kit, stitched_embs, post_ball_seams, ball_stitch_stats = stitch_tracklets_osnet(
            track_history=stitched_history,
            track_roles=stitched_kit,
            cum_pan=cum_pan,
            track_embs=stitched_embs,
            isolated_obs_by_tid=isolated_obs_by_tid,
            stride=stride,
            max_gap_frames=75,
            min_osnet_cos=0.76,
            unambiguity_radius_px=36.0,
            max_iterations=3,
            max_fill_gap_frames=6,
            ball_positions=ball_cache,
            ball_boost_radius_px=40.0,
            ball_boost_max_gap=24,
            ball_boost_min_cos=0.70,
        )
        if ball_stitch_stats.get("osnet_merges", 0) > 0:
            for tid_s, s_set in post_ball_seams.items():
                stitch_boundaries.setdefault(tid_s, set()).update(s_set)
            osnet_stitch_stats["osnet_merges"] = int(osnet_stitch_stats.get("osnet_merges", 0)) + int(ball_stitch_stats["osnet_merges"])
            osnet_stitch_stats["ball_boost_merges"] = int(ball_stitch_stats.get("ball_boost_merges", 0))
            osnet_stitch_stats["unfilled_long_gaps"] = int(osnet_stitch_stats.get("unfilled_long_gaps", 0)) + int(ball_stitch_stats.get("unfilled_long_gaps", 0))
            stitched_history, extra_gsi = apply_gsi_interpolation(
                stitched_history, stride=stride, max_gap_frames=6, tau=6.0, min_track_hits=10
            )
            post_stitch_gsi["gsi_interpolated_boxes"] += int(extra_gsi["gsi_interpolated_boxes"])
            for stid in list(stitched_history.keys()):
                imm_kb = stitched_kit.get(stid, "DARK")
                stitched_history[stid] = [(f, bbox, imm_kb) for f, bbox, _ in stitched_history[stid]]
            stitched_kit = {stid: stitched_kit[stid] for stid in stitched_history.keys()}
            avg_track_duration_sec = (
                float(np.mean([(hist[-1][0] - hist[0][0]) / fps for hist in stitched_history.values() if hist]))
                if stitched_history else 0.0
            )
            frame_bodies = defaultdict(list)
            for stid, hist in stitched_history.items():
                kb = stitched_kit[stid]
                for f_idx, bbox, _ in hist:
                    cx_b = (bbox[0] + bbox[2]) / 2.0
                    bh_b = max(1.0, bbox[3] - bbox[1])
                    frame_bodies[f_idx].append({
                        "tid": stid,
                        "bbox": bbox,
                        "foot": [cx_b, bbox[3]],
                        "head": [cx_b, bbox[1] + 0.12 * bh_b],
                        "hands": [cx_b, bbox[1]],
                        "height": bh_b,
                        "kit_bucket": kb,
                    })
            sorted_f_keys = sorted(frame_bodies.keys())
            logger.info(
                "[v12 Ball-Carrier Stitch] +%d merges (ball_boost=%d) -> Stitched ST<id>: %d | Avg dur: %.2fs",
                ball_stitch_stats["osnet_merges"],
                ball_stitch_stats.get("ball_boost_merges", 0),
                len(stitched_history),
                avg_track_duration_sec,
            )

    # Slice continuous ball trajectory into [-1.8s, +1.6s] WhoScored touch windows (ignoring visual-only off-camera arcs)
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
            win_map = {
                f: (ball_cache.get(f) if (ball_cache.get(f) is not None and not ball_cache[f].get("predicted_only")) else None)
                for f in win_frames
            }
            window_tracked_balls.append((w, win_frames, win_map))
            total_win_frames += len(win_frames)
            total_win_covered += sum(1 for f in win_frames if win_map[f] is not None)

    ball_coverage_pct = round(100.0 * total_win_covered / max(1, total_win_frames), 1)
    total_interpolated = int(ball_stats["interpolated_frames"])
    total_rejected_teleports = int(ball_stats.get("newton_rejects", ball_stats.get("rejected_teleports", 0)))
    total_spike_rejects = int(ball_stats.get("static_tracklets_killed", ball_stats.get("spike_rejects", 0)))
    total_sock_rejects = int(ball_stats.get("cleat_tracklets_killed", ball_stats.get("sock_rejects", 0)))
    total_ref_rejects = int(ball_stats.get("ref_rejects", 0))
    logger.info(
        f"[Pass 2A Physics Summary] Coverage (clip={ball_stats['coverage_pct']:.1f}%, windows={ball_coverage_pct:.1f}%) "
        f"| Tracklets: {ball_stats.get('tracklets_total', 0)} -> DAG selected: {ball_stats.get('dag_selected_tracklets', 0)} "
        f"| Apron/Spare rejects: {ball_stats.get('apron_rejects', 0)}/{ball_stats.get('spare_ball_rejects', 0)} "
        f"| Isolated cleats killed: {total_sock_rejects} | Parabolas: {ball_stats.get('parabola_links', 0)} "
        f"| BallChange resets: {ball_stats.get('ball_change_resets', 0)} | Max step jump: {ball_stats.get('max_step_world_jump_px', 0.0):.1f}px"
    )

    # =========================================================================
    # PASS 2B: Kit Lock -> Qualifier-Aware Body-Part Kick Kinematics -> Monotonic DP Alignment
    # =========================================================================
    unambiguous_votes: List[Tuple[str, str]] = []
    for w, win_frames, tracked_balls in window_tracked_balls:
        if w.get("is_gk"):
            continue
        for f_idx in win_frames:
            ball = tracked_balls.get(f_idx)
            if ball is None:
                continue
            bx, by = ball["center"]
            near_players = []
            for b in frame_bodies.get(f_idx, []):
                if b["kit_bucket"] in ("REF", "GK"):
                    continue
                d_foot = math.hypot(b["foot"][0] - bx, b["foot"][1] - by)
                if w.get("is_throw_in") or w.get("is_hands"):
                    d_foot = min(d_foot, math.hypot(b["hands"][0] - bx, b["hands"][1] - by))
                elif w.get("is_header"):
                    d_foot = min(d_foot, math.hypot(b["head"][0] - bx, b["head"][1] - by))
                if d_foot <= max(35.0, 0.45 * b["height"]):
                    near_players.append(b)
            if len(near_players) == 1:
                unambiguous_votes.append((w["team_short"], near_players[0]["kit_bucket"]))

    kit_to_team, kit_confidence = infer_team_kit_mapping(unambiguous_votes, home_short, away_short)

    # Promote spatially/temporally contiguous GK box fragments (prevents a split GK track
    # like BAR green GK T56 from being misclassified as an outfield attacker in Pass 2B!)
    promoted_gk_tids = promote_contiguous_gk_fragments(
        stitched_kit=stitched_kit,
        stitched_history=stitched_history,
        fps=fps,
        w_img=w_img,
    )
    if promoted_gk_tids:
        prom_set = set(promoted_gk_tids)
        for f_k, bodies_k in frame_bodies.items():
            for b_k in bodies_k:
                if int(b_k["tid"]) in prom_set:
                    b_k["kit_bucket"] = "GK"
        logger.info("[Pass 2B GK Guard] Promoted contiguous GK fragment track(s) to GK: %s", promoted_gk_tids)

    tid_team_short: Dict[int, str] = {
        stid: ("GK" if kb == "GK" else kit_to_team.get(kb, kb))
        for stid, kb in stitched_kit.items()
    }

    # Pre-index player contact anchors (foot, head, hands) for directional radial kinematics
    tid_feet_by_frame: Dict[int, Dict[int, Tuple[float, float]]] = defaultdict(dict)
    tid_head_by_frame: Dict[int, Dict[int, Tuple[float, float]]] = defaultdict(dict)
    tid_hands_by_frame: Dict[int, Dict[int, Tuple[float, float]]] = defaultdict(dict)
    for f_idx, bodies in frame_bodies.items():
        for b in bodies:
            tid_feet_by_frame[b["tid"]][f_idx] = (float(b["foot"][0]), float(b["foot"][1]))
            tid_head_by_frame[b["tid"]][f_idx] = (float(b["head"][0]), float(b["head"][1]))
            tid_hands_by_frame[b["tid"]][f_idx] = (float(b["hands"][0]), float(b["hands"][1]))

    KICK_REQUIRED_TYPES = {
        "Pass", "Clearance", "Shot", "SavedShot", "MissedShots", "Goal", "CornerAwarded", "Punch", "Cross",
    }
    DRIBBLE_CARRY_TYPES = {"TakeOn", "GoodSkill"}

    def _ball_entered_from_edge(f_idx: int) -> bool:
        b_now = ball_cache.get(f_idx)
        if b_now is None or b_now.get("predicted_only"):
            return True
        bx_now = float(b_now["center"][0])
        if bx_now < 0.05 * w_img or bx_now > 0.95 * w_img:
            return True
        lookback = int(round(0.45 * fps))
        prior_fs = [
            f for f in range(max(0, f_idx - lookback), f_idx + 1, stride)
            if ball_cache.get(f) is not None and not ball_cache[f].get("predicted_only")
        ]
        if prior_fs:
            first_f = prior_fs[0]
            first_b = ball_cache.get(first_f)
            if first_b is not None:
                fx0 = float(first_b["center"][0])
                had_earlier = any(
                    ball_cache.get(f) is not None and not ball_cache[f].get("predicted_only")
                    for f in range(max(0, first_f - stride * 4), first_f, stride)
                )
                if (not had_earlier) and (fx0 < 0.08 * w_img or fx0 > 0.92 * w_img):
                    return True
        return False

    # Step 1: Extract raw kinematically valid candidates per WhoScored event (body-part qualifier aware
    #         + hard same-team crowded-cluster ambiguity gate fixing Mbappé -> Jude Bellingham #5!)
    events_in_clip: List[Dict[str, Any]] = []
    raw_candidates_by_event: List[List[Dict[str, Any]]] = []
    event_cluster_rejects: List[int] = []
    event_unambig_total: List[int] = []

    def _ball_after_long_blackout(f_idx: int, blackout_sec: float = 1.0) -> bool:
        b_now = ball_cache.get(f_idx)
        if b_now is None:
            return False
        cur_seg = b_now.get("segment_id")
        lb = int(round(blackout_sec * fps))
        prior_same_seg = sum(
            1 for f_p in range(max(0, f_idx - lb), f_idx, stride)
            if ball_cache.get(f_p) is not None and not ball_cache[f_p].get("predicted_only") and ball_cache[f_p].get("segment_id") == cur_seg
        )
        return prior_same_seg <= 1

    for w, win_frames, tracked_balls in window_tracked_balls:
        events_in_clip.append(w)
        ev_type = str(w.get("type", ""))
        is_gk_ev = bool(w.get("is_gk"))
        is_throw_ev = bool(w.get("is_throw_in") or w.get("is_hands"))
        is_header_ev = bool(w.get("is_header"))
        require_kick = ev_type in KICK_REQUIRED_TYPES
        allow_zero_imp_dribble = ev_type in DRIBBLE_CARRY_TYPES

        consec_by_tid: Dict[int, int] = defaultdict(int)
        prev_contact_tid: Optional[int] = None
        ev_cands: List[Dict[str, Any]] = []
        cluster_rej_f = 0
        near_same_team_f = 0

        for f_idx in win_frames:
            ball = tracked_balls.get(f_idx)
            if ball is None or ball.get("predicted_only"):
                prev_contact_tid = None
                continue
            bx, by = float(ball["center"][0]), float(ball["center"][1])

            if is_gk_ev and _ball_entered_from_edge(f_idx):
                prev_contact_tid = None
                continue

            same_team_bodies_f = [
                b for b in frame_bodies.get(f_idx, [])
                if (b["kit_bucket"] == "GK" if is_gk_ev else tid_team_short.get(b["tid"]) == w["team_short"])
            ]

            frame_matches: List[Tuple[float, str, Dict[str, Any]]] = []
            for b in frame_bodies.get(f_idx, []):
                tid = b["tid"]
                kb = b["kit_bucket"]
                cx = (b["bbox"][0] + b["bbox"][2]) / 2.0

                if is_gk_ev:
                    is_gk_kit = (kb == "GK")
                    in_pen_box = (cx < 0.14 * w_img or cx > 0.86 * w_img)
                    if not (is_gk_kit or (in_pen_box and tid_team_short.get(tid) == w["team_short"])):
                        continue
                else:
                    # Hard-block GK tracks from EVER receiving outfield player locks!
                    if kb == "GK" or str(tid_team_short.get(tid, "")).startswith("GK"):
                        continue
                    if tid_team_short.get(tid) != w["team_short"]:
                        continue

                d_foot = math.hypot(b["foot"][0] - bx, b["foot"][1] - by)
                d_best = d_foot
                body_part = "foot"
                contact_radius = max(44.0, 0.52 * b["height"])

                if is_throw_ev:
                    d_hands = math.hypot(b["hands"][0] - bx, b["hands"][1] - by)
                    d_head = math.hypot(b["head"][0] - bx, b["head"][1] - by)
                    contact_radius = max(58.0, 0.60 * b["height"])
                    if min(d_hands, d_head) <= d_best:
                        d_best = min(d_hands, d_head)
                        body_part = "hands"
                elif is_header_ev:
                    d_head = math.hypot(b["head"][0] - bx, b["head"][1] - by)
                    contact_radius = max(48.0, 0.52 * b["height"])
                    if d_head < d_best:
                        d_best = d_head
                        body_part = "head"
                elif (not is_gk_ev) and b["bbox"][1] < 260 and d_best > contact_radius:
                    d_hand = math.hypot(b["hands"][0] - bx, b["hands"][1] - by)
                    if d_hand < d_best:
                        d_best = d_hand
                        body_part = "hands"

                if d_best > contact_radius:
                    continue
                if is_gk_ev and kb != "GK" and d_best > 22.0:
                    continue

                frame_matches.append((d_best, body_part, b))

            if not frame_matches:
                prev_contact_tid = None
                continue

            near_same_team_f += 1
            frame_matches.sort(key=lambda item: item[0])
            top_d, top_part, top_b = frame_matches[0]
            top_tid = top_b["tid"]

            # Hard Same-Team Crowded-Cluster Ambiguity Gate (d2 <= 45px AND d2 - d1 < 18px -> ABSTAIN)
            if not is_gk_ev and not is_throw_ev:
                is_ambig, _, _ = check_same_team_cluster_ambiguity(
                    bx, by, same_team_bodies_f, body_part=top_part, d2_thresh_px=45.0, margin_thresh_px=18.0
                )
                # Also guard post-blackout low-conf (<0.25) foot blips inside multi-player clusters (f=554!)
                n_all_near60 = sum(
                    1 for p in frame_bodies.get(f_idx, [])
                    if p.get("kit_bucket") != "REF"
                    and math.hypot(bx - max(p["bbox"][0], min(p["bbox"][2], bx)), by - max(p["bbox"][1], min(p["bbox"][3], by))) <= 60.0
                )
                post_blackout_low_conf = (
                    float(ball.get("conf", 0.5)) < 0.25
                    and n_all_near60 >= 2
                    and _ball_after_long_blackout(f_idx, blackout_sec=1.0)
                )
                if is_ambig or post_blackout_low_conf:
                    cluster_rej_f += 1
                    prev_contact_tid = None
                    continue

            consec_by_tid[top_tid] = (consec_by_tid[top_tid] + 1) if top_tid == prev_contact_tid else 1
            prev_contact_tid = top_tid

            for d_contact, body_part, b in frame_matches[:2]:
                tid = b["tid"]
                c_count = consec_by_tid[tid] if tid == top_tid else 1
                anchor_map = (
                    tid_hands_by_frame if body_part == "hands"
                    else (tid_head_by_frame if body_part == "head" else tid_feet_by_frame)
                )
                kin = classify_touch_kinematics(
                    f_idx=f_idx,
                    tid=tid,
                    ball_map=ball_cache,
                    tid_feet_by_frame=anchor_map,
                    cum_pan=cum_pan,
                    stride=stride,
                )

                # Throw-in release relaxation: ball held/launched from hands onto pitch
                is_throw_release = (
                    is_throw_ev
                    and (kin["dr_after"] > 3.5 or kin.get("dr_far", 0.0) > 10.0)
                    and kin["v_after"] >= 2.2
                    and kin["impulse"] >= 0.5
                )
                effective_is_kick = bool(kin["is_kick"] or is_throw_release)

                # Strict anchor quality gates (zero impulse < 0.5 locks, zero weak/flyby c=1 locks)
                if kin["impulse"] < 0.5 and not (allow_zero_imp_dribble and c_count >= 2):
                    continue
                if c_count == 1 and (not is_throw_release) and (d_contact > 16.0 or kin["v_before"] > 14.0):
                    continue

                if require_kick and not effective_is_kick:
                    continue
                if (not require_kick) and kin["is_trap"] and not effective_is_kick:
                    continue
                if is_gk_ev and not effective_is_kick:
                    continue

                ev_cands.append({
                    "touch": w,
                    "frame": f_idx,
                    "dist": float(d_contact),
                    "body_part": body_part,
                    "tid": tid,
                    "bbox": b["bbox"],
                    "ball": ball,
                    "consec": int(c_count),
                    "impulse": float(kin["impulse"]),
                    "is_kick": effective_is_kick,
                    "is_trap": bool(kin["is_trap"]),
                    "out_vx": float(kin["out_vx"]),
                    "out_vy": float(kin["out_vy"]),
                    "dir_penalty": 0.0,
                })

        raw_candidates_by_event.append(ev_cands)
        event_cluster_rejects.append(cluster_rej_f)
        event_unambig_total.append(near_same_team_f - cluster_rej_f)

    # Step 2 & 3: Jointly select optimal screen attack direction (+1 vs -1) via Global Monotonic DP cost
    # (100% dynamic for any match/half: picks the attack orientation yielding the globally consistent kick sequence)
    def _build_dir_filtered_candidates(candidate_home_sign: int) -> List[List[Dict[str, Any]]]:
        out_lists: List[List[Dict[str, Any]]] = []
        for w, cands in zip(events_in_clip, raw_candidates_by_event):
            filtered: List[Dict[str, Any]] = []
            wx, wex = w.get("x"), w.get("endX")
            dx_ws = (float(wex) - float(wx)) if (wx is not None and wex is not None) else 0.0
            team_sign = candidate_home_sign if w["team_short"] == home_short else -candidate_home_sign

            for c in cands:
                c_copy = dict(c)
                c_copy["dir_penalty"] = 0.0
                if abs(dx_ws) >= 10.0 and abs(c_copy["out_vx"]) >= 4.0:
                    expected_vx_sign = team_sign * (1 if dx_ws > 0 else -1)
                    actual_vx_sign = 1 if c_copy["out_vx"] > 0 else -1
                    if actual_vx_sign != expected_vx_sign:
                        if abs(dx_ws) >= 20.0 and abs(c_copy["out_vx"]) >= 8.0:
                            continue  # Hard reject blatant opposite-direction long pass mismatch
                        c_copy["dir_penalty"] = 28.0
                filtered.append(c_copy)

            filtered.sort(key=lambda c: c["dist"] - 0.30 * c["impulse"] + c["dir_penalty"])
            out_lists.append(filtered[:30])
        return out_lists

    ws_prior_sign = infer_home_attack_sign_from_events(
        events_in_clip=events_in_clip,
        ball_cache=ball_cache,
        home_short=home_short,
        away_short=away_short,
        clip_start_sec=clip_start_sec,
        fps=fps,
        w_img=w_img,
    )
    best_dp_tuple = None
    for cand_sign in (+1, -1):
        cand_lists = _build_dir_filtered_candidates(cand_sign)
        ch, off_g, total_cost = align_events_monotonic_dp(
            events=events_in_clip,
            candidates_by_event=cand_lists,
            clip_start_sec=clip_start_sec,
            fps=fps,
            max_offset_drift_sec=0.6,
            max_global_offset_dev_sec=0.80,
            skip_cost=68.0,
            return_cost=True,
        )
        # Penalize sign contradicting WhoScored pitch-X vs broadcast screen-X half votes (critical for 2nd-half swaps!)
        sign_prior_pen = 240.0 if (ws_prior_sign != 0 and cand_sign != ws_prior_sign) else 0.0
        eff_cost = float(total_cost) + sign_prior_pen
        n_locked = sum(1 for x in ch if x is not None)
        if best_dp_tuple is None or (eff_cost, -n_locked) < (best_dp_tuple[0], -best_dp_tuple[1]):
            best_dp_tuple = (eff_cost, n_locked, cand_sign, ch, off_g)

    assert best_dp_tuple is not None
    _, _, home_attack_sign, aligned_choices, baseline_offset_sec = best_dp_tuple

    # Assign distinct GK_<TEAM> roles now that home_attack_sign is resolved (never merged into outfield BAR/REA!)
    tid_team_short = assign_gk_team_roles(
        stitched_kit=stitched_kit,
        stitched_history=stitched_history,
        kit_to_team=kit_to_team,
        home_short=home_short,
        away_short=away_short,
        home_attack_sign=home_attack_sign,
        w_img=w_img,
        events_in_clip=events_in_clip,
        ball_cache=ball_cache,
        clip_start_sec=clip_start_sec,
        fps=fps,
    )
    gk_tracks_list = [
        {"tid": int(tid_k), "role": role_k}
        for tid_k, role_k in sorted(tid_team_short.items())
        if str(role_k).startswith("GK")
    ]

    anchors_by_tid: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    anchor_events_log: List[str] = []
    anchor_records: List[Dict[str, Any]] = []
    abstained_count = 0
    ambiguous_cluster_abstentions = 0

    for ev_idx, (w, chosen) in enumerate(zip(events_in_clip, aligned_choices), 1):
        if chosen is None:
            abstained_count += 1
            cl_rej = event_cluster_rejects[ev_idx - 1]
            c_left = len(raw_candidates_by_event[ev_idx - 1])
            st_label = "AMBIGUOUS_CLUSTER" if (cl_rej > 0 and c_left == 0) else "ABSTAIN"
            if st_label == "AMBIGUOUS_CLUSTER":
                ambiguous_cluster_abstentions += 1
            anchor_records.append({
                "event_index": ev_idx,
                "status": st_label,
                "clock": w["clock"],
                "t_ws": w["t_sec"],
                "player": w["player"],
                "team_short": w["team_short"],
                "is_gk": bool(w.get("is_gk")),
                "type": w.get("type", ""),
                "cluster_reject_frames": int(cl_rej),
            })
            anchor_events_log.append(
                f"{w['clock']} ({st_label}) -> NONE: {w['player']} ({w['team_short']}, type={w.get('type','')}, gk={w.get('is_gk', False)}, cluster_rej={cl_rej})"
            )
            continue

        chosen["event_index"] = ev_idx
        anchors_by_tid[chosen["tid"]].append(chosen)
        t_vid = clip_start_sec + chosen["frame"] / fps
        offset_s = t_vid - float(w["t_sec"])
        anchor_records.append({
            "event_index": ev_idx,
            "status": "LOCKED",
            "clock": w["clock"],
            "t_ws": w["t_sec"],
            "t_vid": round(t_vid, 3),
            "offset_sec": round(offset_s, 3),
            "frame": int(chosen["frame"]),
            "orig_tid": int(chosen["tid"]),
            "tid": int(chosen["tid"]),
            "player": w["player"],
            "team_short": w["team_short"],
            "is_gk": bool(w.get("is_gk")),
            "type": w.get("type", ""),
            "dist": round(float(chosen["dist"]), 2),
            "consec": int(chosen["consec"]),
            "impulse": round(float(chosen["impulse"]), 2),
            "is_kick": bool(chosen["is_kick"]),
        })

    shirt_lookup = {}
    for side in ("home", "away"):
        for p in rosters[side]["active_players"]:
            shirt_lookup[p["name"]] = p.get("shirtNo")

    use_v9_reid_prop = bool(stitched_embs)
    certain_tid_info, conflict_splits, quarantined_tracks = split_conflicting_tracks(
        anchors_by_tid=anchors_by_tid,
        stitched_history=stitched_history,
        stitched_kit=stitched_kit,
        tid_team_short=tid_team_short,
        frame_bodies=frame_bodies,
        shirt_lookup=shirt_lookup,
        stitch_boundaries=stitch_boundaries,
        fps=fps,
        track_embs=stitched_embs if use_v9_reid_prop else None,
        prop_max_gap_sec=2.5 if use_v9_reid_prop else 0.5,
        halt_at_stitch_seams=not use_v9_reid_prop,
        crossing_iou_thresh=0.35,
        min_crossing_osnet_cos=0.65,
    )

    # Audit cross-team CERTAIN mismatches (must be strictly 0)
    cross_team_certain_mismatches = 0
    for tid_k, info_k in certain_tid_info.items():
        role_k = str(tid_team_short.get(tid_k, "REF"))
        ev_t = str(info_k["team_short"])
        ok_match = (role_k == ev_t) or (bool(info_k.get("is_gk")) and role_k in (f"GK_{ev_t}", "GK"))
        if not ok_match:
            cross_team_certain_mismatches += 1

    # Sync post-split / post-quarantine track IDs back onto anchor_records and anchor_events_log
    final_anchor_lines: List[str] = []
    # Map (frame, player) -> final tid in certain_tid_info
    frame_bodies_tid_lookup: Dict[Tuple[int, str], int] = {}
    for tid_k, info_k in certain_tid_info.items():
        s0, s1 = info_k["span_frames"]
        for rec in anchor_records:
            if rec["status"] == "LOCKED" and rec["player"] == info_k["name"] and s0 <= rec["frame"] <= s1:
                frame_bodies_tid_lookup[(rec["frame"], rec["player"])] = tid_k

    for rec in anchor_records:
        if rec["status"] in ("ABSTAIN", "AMBIGUOUS_CLUSTER"):
            final_anchor_lines.append(
                f"{rec['clock']} ({rec['status']}) -> NONE: {rec['player']} ({rec['team_short']}, type={rec['type']})"
            )
            continue
        final_tid = frame_bodies_tid_lookup.get((rec["frame"], rec["player"]))
        if final_tid is None:
            rec["status"] = "QUARANTINED"
            final_anchor_lines.append(
                f"{rec['clock']} (QUARANTINED f={rec['frame']}) -> NONE: {rec['player']} ({rec['team_short']})"
            )
        else:
            rec["tid"] = int(final_tid)
            final_anchor_lines.append(
                f"{rec['clock']} (f={rec['frame']}) -> ST{final_tid}: {rec['player']} "
                f"({rec['team_short']}, foot_dist={rec['dist']:.1f}px, consec={rec['consec']}, impulse={rec['impulse']:.1f})"
            )
    anchor_events_log = final_anchor_lines

    logger.info(
        f"[Pass 2B Summary] CERTAIN tracks: {len(certain_tid_info)} | Locked events: "
        f"{sum(1 for r in anchor_records if r['status'] == 'LOCKED')}/{len(events_in_clip)} "
        f"| Abstained: {abstained_count} | Baseline offset: {baseline_offset_sec:+.2f}s | HomeAttackDir: {home_attack_sign:+d} "
        f"| Kit map: {kit_to_team} (conf={kit_confidence * 100:.1f}%, {len(unambiguous_votes)} votes) "
        f"| Splits: {conflict_splits} | Quarantined: {quarantined_tracks}"
    )
    for line in anchor_events_log:
        logger.info("  %s", line)

    # =========================================================================
    # PASS 3: Pass 3A GK 1-of-1 Auto-Lock + Wave-2 OSNet Bank + Pass 3B Vision/Hungarian
    # =========================================================================
    from vision_pipeline.pass3_identity_solver import (
        auto_lock_goalkeepers,
        compute_formation_priors,
        extract_track_contact_sheets,
        load_pass3_api_key,
        parse_active_xi_timeline,
        run_pass3b_identity,
    )
    from vision_pipeline.player_appearance_bank import PlayerAppearanceBank

    active_xi_timeline = parse_active_xi_timeline(ws_json_path)
    appearance_bank = PlayerAppearanceBank(ema_alpha=0.25)

    gk_locks, excluded_gks_by_team, gk_status = auto_lock_goalkeepers(
        tid_roles=tid_team_short,
        track_history=stitched_history,
        rosters=rosters,
        existing_certain=certain_tid_info,
    )
    certain_tid_info.update(gk_locks)
    if gk_locks:
        logger.info(
            "[Pass 3A GK Auto-Lock] Locked %d GK track(s): %s",
            len(gk_locks),
            [(v["tid"], v["name"], v["team_short"], v["conf"]) for v in gk_locks.values()],
        )

    sorted_f_keys = sorted(frame_bodies.keys())
    probable_tid_info: Dict[int, Dict[str, Any]] = {}
    gemini_guesses: Dict[int, Dict[str, Any]] = {}
    pass3b_summary: Dict[str, Any] = {"enabled": False}

    # Resolve Pass 3B Vision cache path (explicit flag or <out_dir>/pass3_vision_cache.json)
    eff_vision_cache = Path(pass3_vision_cache) if pass3_vision_cache is not None else (out_dir / "pass3_vision_cache.json")
    has_p3b_cache = eff_vision_cache.is_file()
    has_api_key = bool(load_pass3_api_key())

    if has_p3b_cache or has_api_key:
        strips_dir = Path(pass3_strips_dir) if pass3_strips_dir is not None else (out_dir / "pass3_strips")
        strips_dir.mkdir(parents=True, exist_ok=True)
        priors = compute_formation_priors(
            ws_json_path=ws_json_path,
            rosters=rosters,
            track_history=stitched_history,
            tid_roles=tid_team_short,
            certain_by_tid=certain_tid_info,
            home_attack_sign=home_attack_sign,
            w_img=w_img,
            h_img=h_img,
            min_hits=15,
            sigma=0.22,
            prior_weight=0.20,
            excluded_names_by_team=excluded_gks_by_team,
        )
        bar_strip = strips_dir / f"{home_short}_unknown_strips.jpg"
        rea_strip = strips_dir / f"{away_short}_unknown_strips.jpg"
        if bar_strip.is_file() and rea_strip.is_file():
            strip_files = {home_short: str(bar_strip), away_short: str(rea_strip)}
            logger.info("[Pass 3B] Reusing contact sheet strips from %s", strips_dir)
        else:
            sheets = extract_track_contact_sheets(
                video_path=video_path,
                track_history=stitched_history,
                tid_roles=tid_team_short,
                certain_by_tid=certain_tid_info,
                team_shorts=[home_short, away_short],
                out_dir=strips_dir,
                min_hits=15,
                top_k=5,
                iou_thresh=0.10,
                upscale=2.0,
                p_position_matrix=priors["p_position_matrix"],
                track_est_positions=priors["track_est_positions"],
                remaining_candidates=priors["remaining_candidates"],
            )
            strip_files = sheets["strip_files"]

        p3_manifest = {
            "home_short": home_short,
            "away_short": away_short,
            "remaining_candidates": priors["remaining_candidates"],
            "p_position_matrix": priors["p_position_matrix"],
            "strip_files": strip_files,
        }
        new_cert_3b, new_prob_3b, pass3b_summary = run_pass3b_identity(
            manifest=p3_manifest,
            track_history=stitched_history,
            certain_by_tid=certain_tid_info,
            vision_cache_path=eff_vision_cache,
            certain_thresh=0.85,
            probable_thresh=0.60,
            appearance_bank=appearance_bank,
            track_embs=stitched_embs,
            tid_roles=tid_team_short,
            isolated_obs_by_tid=isolated_obs_by_tid,
            active_xi_timeline=active_xi_timeline,
            clip_start_sec=clip_start_sec,
            fps=fps,
        )
        pass3b_summary["enabled"] = True
        if appearance_bank.entries:
            bank_out_p = out_dir / "match_appearance_bank.json"
            appearance_bank.save(bank_out_p)
            pass3b_summary["appearance_bank_path"] = str(bank_out_p)
        certain_tid_info.update(new_cert_3b)
        probable_tid_info.update(new_prob_3b)
        for tid_p, rec_p in new_prob_3b.items():
            gemini_guesses[tid_p] = {
                "tid": tid_p,
                "player_name": rec_p["name"],
                "shirtNo": rec_p.get("shirtNo"),
                "confidence": rec_p["confidence"],
                "tier": "PROBABLE",
                "reason": rec_p.get("observed_traits", ""),
            }
        logger.info(
            "[Pass 3B Complete] +%d CERTAIN, +%d PROBABLE | Total unique identified players: %d | Same-frame dups: %d",
            len(new_cert_3b),
            len(new_prob_3b),
            pass3b_summary["total_identified_players"],
            pass3b_summary["same_frame_duplicate_names"],
        )
    else:
        logger.info("[Pass 3B] Skipped (no pass3_vision_cache.json and PASS3_GEMINI_API_KEY unset).")

    # Global post-Pass-3 same-frame duplicate player-name audit across ALL CERTAIN + PROBABLE tracks
    same_frame_dup_count = 0
    for f_chk in sorted_f_keys:
        seen_names_f: Set[str] = set()
        for b in frame_bodies.get(f_chk, []):
            tid = b["tid"]
            p_name_f: Optional[str] = None
            if tid in certain_tid_info:
                p0, p1 = certain_tid_info[tid].get("prop_span", certain_tid_info[tid]["span_frames"])
                if p0 <= f_chk <= p1:
                    p_name_f = str(certain_tid_info[tid]["name"])
            elif tid in probable_tid_info:
                p0, p1 = probable_tid_info[tid].get("prop_span", probable_tid_info[tid]["span_frames"])
                if p0 <= f_chk <= p1:
                    p_name_f = str(probable_tid_info[tid]["name"])
            if p_name_f is not None:
                if p_name_f in seen_names_f:
                    same_frame_dup_count += 1
                seen_names_f.add(p_name_f)
    all_identified_names = sorted(
        {str(v["name"]) for v in certain_tid_info.values()} | {str(v["name"]) for v in probable_tid_info.values()}
    )
    logger.info(
        "Pass 3 complete: CERTAIN_tracks=%d, PROBABLE_tracks=%d, unique_players=%d, same_frame_dups=%d",
        len(certain_tid_info),
        len(probable_tid_info),
        len(all_identified_names),
        same_frame_dup_count,
    )

    # =========================================================================
    # PASS 4: Render Tracked Video + Screenshots (Segment-Safe Trail + Cyan Ballistic Arcs)
    # =========================================================================
    out_video_path = out_dir / "tracked_el_clasico.mp4"
    preview_video_path: Optional[Path] = None
    if not skip_video:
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

        recent_ball_pts: List[Tuple[int, int, str]] = []
        last_ball_seg_id: Optional[int] = None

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
                    draw_head_badge(frame, b["bbox"], "REF", (120, 235, 255), 1)
                elif tid in certain_tid_info and (
                    certain_tid_info[tid].get("prop_span", certain_tid_info[tid]["span_frames"])[0]
                    <= nearest_f
                    <= certain_tid_info[tid].get("prop_span", certain_tid_info[tid]["span_frames"])[1]
                ):
                    info = certain_tid_info[tid]
                    no_str = f" #{info['shirtNo']}" if info.get("shirtNo") else ""
                    role_tag = tshort if str(tshort).startswith("GK_") else info["team_short"]
                    draw_head_badge(frame, b["bbox"], f"CERTAIN: {info['name']}{no_str} ({role_tag})", (0, 230, 0), 3)
                elif tid in probable_tid_info and (
                    probable_tid_info[tid].get("prop_span", probable_tid_info[tid]["span_frames"])[0]
                    <= nearest_f
                    <= probable_tid_info[tid].get("prop_span", probable_tid_info[tid]["span_frames"])[1]
                ):
                    pinfo = probable_tid_info[tid]
                    short_name = str(pinfo["name"]).split()[-1]
                    no_str = f" #{pinfo['shirtNo']}" if pinfo.get("shirtNo") else ""
                    pct = int(round(float(pinfo.get("confidence", pinfo.get("score", 0.0))) * 100.0))
                    draw_head_badge(frame, b["bbox"], f"PROB: {short_name}{no_str} ({pct}%)", (255, 195, 0), 2)
                elif str(tshort).startswith("GK"):
                    draw_head_badge(frame, b["bbox"], f"TRACK: ST{tid} ({tshort})", (180, 255, 80), 2)
                elif tid in gemini_guesses:
                    g = gemini_guesses[tid]
                    no_str = f" #{g['shirtNo']}" if g.get("shirtNo") else ""
                    pct = int(round(float(g.get("confidence", 0.0)) * 100.0))
                    draw_head_badge(frame, b["bbox"], f"PROB: {g['player_name'].split()[-1]}{no_str} ({pct}%)", (255, 195, 0), 2)
                else:
                    draw_head_badge(frame, b["bbox"], f"TRACK: ST{tid} ({tshort})", (0, 140, 220), 1)

            ball = ball_cache.get(nearest_f)
            if ball is not None:
                seg_id = ball.get("segment_id")
                b_state = str(ball.get("state", "DETECTED"))
                bx, by = map(int, ball["center"])
                if seg_id != last_ball_seg_id:
                    recent_ball_pts.clear()
                    last_ball_seg_id = seg_id

                if not recent_ball_pts or math.hypot(bx - recent_ball_pts[-1][0], by - recent_ball_pts[-1][1]) <= 140.0:
                    if not recent_ball_pts or (bx, by) != (recent_ball_pts[-1][0], recent_ball_pts[-1][1]):
                        recent_ball_pts.append((bx, by, b_state))
                        if len(recent_ball_pts) > 10:
                            recent_ball_pts.pop(0)
                else:
                    recent_ball_pts = [(bx, by, b_state)]

                for k in range(1, len(recent_ball_pts)):
                    p0 = (recent_ball_pts[k - 1][0], recent_ball_pts[k - 1][1])
                    p1 = (recent_ball_pts[k][0], recent_ball_pts[k][1])
                    st_k = recent_ball_pts[k][2]
                    if st_k in ("INTERP_PARABOLA", "PREDICTED_OFFCAMERA"):
                        if k % 2 == 1:
                            cv2.line(frame, p0, p1, (255, 220, 0), max(1, k // 3))
                    else:
                        cv2.line(frame, p0, p1, (0, 220, 255), max(1, k // 3))

                if b_state == "PREDICTED_OFFCAMERA":
                    # Cyan crosshair marker for predicted ballistic flight
                    cv2.circle(frame, (bx, by), 10, (255, 220, 0), 1)
                    cv2.line(frame, (bx - 14, by), (bx + 14, by), (255, 220, 0), 1)
                    cv2.line(frame, (bx, by - 14), (bx, by + 14), (255, 220, 0), 1)
                elif b_state == "INTERP_PARABOLA":
                    cv2.circle(frame, (bx, by), 11, (255, 220, 0), 2)
                else:
                    bcol = (0, 200, 255) if ball.get("interpolated") else (0, 255, 255)
                    cv2.circle(frame, (bx, by), 11, bcol, 2)
            else:
                recent_ball_pts.clear()
                last_ball_seg_id = None

            clk_s = int(clip_start_sec + f_idx / fps)
            cv2.putText(
                frame,
                f"Clock ~{clk_s//60:02d}:{clk_s%60:02d} | CERTAIN={len(certain_tid_info)} | PROB={len(probable_tid_info)} | IDs={len(all_identified_names)} | ST={len(stitched_history)}",
                (28, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2,
            )
            writer.write(frame)

            if f_idx in shot_set:
                cv2.imwrite(str(out_dir / f"shot_{f_idx:04d}_{clk_s//60:02d}{clk_s%60:02d}.jpg"), frame)

        cap.release()
        writer.release()
        preview_video_path = export_web_preview_mp4(out_video_path)

    report = {
        "elapsed_sec": round(time.time() - t_start, 1),
        "cut_frame": cut_frame,
        "stride": stride,
        "player_tracker_backend": player_tracker_used,
        "ball_backend": ball_backend_used,
        "raw_fragments": len(raw_track_history),
        "stitched_tracks": len(stitched_history),
        "osnet_stitch_stats": osnet_stitch_stats,
        "gsi_stats": {
            "flicker_gaps_before": int(gsi_stats["flicker_gaps_before"]),
            "flicker_gaps_after": int(post_stitch_gsi["flicker_gaps_after"]),
            "gsi_interpolated_boxes": int(gsi_stats["gsi_interpolated_boxes"] + post_stitch_gsi["gsi_interpolated_boxes"]),
            "pruned_short_tracks": int(gsi_stats["pruned_short_tracks"] + post_stitch_gsi["pruned_short_tracks"]),
        },
        "cross_team_flip_splits": int(cross_team_flip_splits),
        "per_track_team_flashes": int(per_track_team_flashes),
        "cross_team_certain_mismatches": int(cross_team_certain_mismatches),
        "gk_tracks": gk_tracks_list,
        "avg_track_duration_sec": round(avg_track_duration_sec, 2),
        "ball_coverage_pct": ball_coverage_pct,
        "ball_clip_coverage_pct": ball_stats.get("coverage_pct", 0.0),
        "ball_detected_frame_pct": float(ball_stats.get("ball_detected_frame_pct", ball_stats.get("coverage_pct", 0.0))),
        "raw_ball_detected_frame_pct": float(ball_stats.get("raw_ball_detected_frame_pct", 0.0)),
        "ambiguous_cluster_abstentions": int(ambiguous_cluster_abstentions),
        "wasb_triplets": int(ext_stats.get("wasb_triplets", 0)),
        "roi320_hits": ball_stats.get("roi320_hits", 0),
        "full_searches": ball_stats.get("full_searches", 0),
        "hand_crops": ball_stats.get("hand_crops", 0),
        "interpolated_ball_frames": total_interpolated,
        "rejected_teleports": total_rejected_teleports,
        "spike_rejects": total_spike_rejects,
        "sock_rejects": total_sock_rejects,
        "ref_rejects": total_ref_rejects,
        "apron_rejects": int(ball_stats.get("apron_rejects", 0)),
        "spare_ball_rejects": int(ball_stats.get("spare_ball_rejects", 0)),
        "tracklets_total": int(ball_stats.get("tracklets_total", 0)),
        "dag_selected_tracklets": int(ball_stats.get("dag_selected_tracklets", 0)),
        "parabola_links": int(ball_stats.get("parabola_links", 0)),
        "ball_change_resets": int(ball_stats.get("ball_change_resets", 0)),
        "boomerang_segments_dropped": int(ball_stats.get("boomerang_segments_dropped", 0)),
        "max_step_world_jump_px": float(ball_stats.get("max_step_world_jump_px", 0.0)),
        "kit_mapping": kit_to_team,
        "kit_mapping_confidence": round(kit_confidence, 3),
        "baseline_offset_sec": round(baseline_offset_sec, 3),
        "home_attack_sign": home_attack_sign,
        "abstained_events": abstained_count,
        "conflict_splits": conflict_splits,
        "quarantined_tracks": quarantined_tracks,
        "certain_tracks": list(certain_tid_info.values()),
        "probable_tracks": list(probable_tid_info.values()),
        "gk_auto_locks": list(gk_locks.values()),
        "gk_status": gk_status,
        "total_identified_players": len(all_identified_names),
        "identified_player_names": all_identified_names,
        "same_frame_duplicate_names": int(same_frame_dup_count),
        "pass3b_summary": pass3b_summary,
        "gemini_guesses": list(gemini_guesses.values()),
        "anchor_events": anchor_events_log,
        "anchor_records": anchor_records,
        "output_video": str(out_video_path),
        "output_preview_video": str(preview_video_path) if preview_video_path else None,
        "scene_cut_frames": scene_cut_frames,
        "scene_cut_telemetry": scene_cut_telemetry,
    }
    (out_dir / "tracking_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info(f"Pipeline finished in {report['elapsed_sec']}s -> {out_video_path}")
    return report


def export_web_preview_mp4(
    full_video_path: Path,
    preview_path: Optional[Path] = None,
) -> Optional[Path]:
    """Export a lightweight 720p/15fps H.264 web-ready preview copy via ffmpeg."""
    full_video_path = Path(full_video_path)
    preview_path = (
        Path(preview_path)
        if preview_path is not None
        else (full_video_path.parent / "tracked_preview_upload.mp4")
    )

    if not full_video_path.exists():
        logger.warning(f"[Pass 4] Preview export skipped: source video not found ({full_video_path})")
        return None

    full_mb = full_video_path.stat().st_size / (1024 * 1024)
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        logger.warning(
            f"[Pass 4] ffmpeg not found in PATH; skipping preview export. "
            f"{full_video_path.name}={full_mb:.2f} MB"
        )
        return None

    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(full_video_path),
        "-vf",
        "scale=1280:-2",
        "-r",
        "15",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "28",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-an",
        str(preview_path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except Exception as exc:
        logger.warning(
            f"[Pass 4] ffmpeg preview export failed ({exc}); continuing without preview. "
            f"{full_video_path.name}={full_mb:.2f} MB"
        )
        return None

    if proc.returncode != 0 or not preview_path.exists():
        err_tail = (proc.stderr or "").strip().splitlines()[-3:]
        logger.warning(
            f"[Pass 4] ffmpeg preview export failed (exit={proc.returncode}); continuing without preview. "
            f"{full_video_path.name}={full_mb:.2f} MB | stderr={' | '.join(err_tail)}"
        )
        return None

    preview_mb = preview_path.stat().st_size / (1024 * 1024)
    logger.info(
        f"[Pass 4] Preview exported: {full_video_path.name} ({full_mb:.2f} MB) -> "
        f"{preview_path.name} ({preview_mb:.2f} MB)"
    )
    return preview_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--whoscored", required=True)
    parser.add_argument("--out", default="output/screen_rec_171709_v9_wasb_boxmot")
    parser.add_argument("--start-sec", type=float, default=660.0)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--max-seconds", type=float, default=None)
    parser.add_argument("--tracker-cfg", default=None)
    parser.add_argument("--reuse-cache", default=None, help="Path to existing pass12_cache.pkl for <3s physics/DP re-runs")
    parser.add_argument("--skip-video", action="store_true", help="Skip MP4 encoding for rapid tuning iterations")
    parser.add_argument("--player-tracker", choices=["boxmot", "boxmot_botsort", "boxmot_deepocsort", "botsort"], default="boxmot", help="Pass 1 player tracker backend")
    parser.add_argument("--ball-backend", choices=["wasb", "yolo", "hybrid"], default="wasb", help="Pass 2A ball detector backend")
    parser.add_argument("--ball-json", default=None, help="Optional precomputed external ball detections JSON path")
    parser.add_argument("--reuse-ball-cache", default=None, help="Reuse raw_ball_candidates from an existing pass12_cache.pkl")
    parser.add_argument("--fuse-ball-cache", default=None, help="Optional second pass12_cache.pkl to fuse into HYBRID (WASB+YOLO)")
    parser.add_argument("--pass3-vision-cache", default=None, help="Optional path to pass3_vision_cache.json for zero-API Pass 3B")
    parser.add_argument("--pass3-strips-dir", default=None, help="Optional directory containing pre-built <TEAM>_unknown_strips.jpg")
    parser.add_argument("--allow-rendered", action="store_true", help="Override Raw-Frame Integrity Guard")
    args = parser.parse_args()
    run_full_pipeline(
        args.video,
        Path(args.whoscored),
        Path(args.out),
        args.start_sec,
        args.stride,
        args.max_seconds,
        Path(args.tracker_cfg) if args.tracker_cfg else None,
        Path(args.reuse_cache) if args.reuse_cache else None,
        args.skip_video,
        player_tracker=args.player_tracker,
        ball_backend=args.ball_backend,
        ball_json=Path(args.ball_json) if args.ball_json else None,
        allow_rendered=args.allow_rendered,
        reuse_ball_cache=Path(args.reuse_ball_cache) if args.reuse_ball_cache else None,
        fuse_ball_cache=Path(args.fuse_ball_cache) if args.fuse_ball_cache else None,
        pass3_vision_cache=Path(args.pass3_vision_cache) if args.pass3_vision_cache else None,
        pass3_strips_dir=Path(args.pass3_strips_dir) if args.pass3_strips_dir else None,
    )
