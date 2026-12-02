"""
End-to-End Dynamic Football Clip Tracker + Camera-Compensated Tracklet Stitching
+ WhoScored Ball-Carrier Anchoring + Gemini VLM Elimination Guessing.
Zero hardcoded teams, players, or formations:
1. Dynamically loads Starting XI, shirt numbers, positions, and substitutions from WhoScored JSON.
2. Runs BoT-SORT body tracking + fast phase-correlation camera pan estimation.
3. Stitches broken tracklets across camera pans/occlusions into continuous full-clip tracks
   and applies majority-vote upper-torso kit classification (REA / BAR / REF).
4. Anchors CERTAIN ball-carriers using WhoScored touch timestamps [-1.8s, +1.6s] & propagates
   identities backward to frame 0 and forward to the end of the uninterrupted shot.
5. Eliminates CERTAIN players from active XI and runs batched Gemini Vision guessing on
   remaining unanchored tracks.
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import math
import os
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import requests
from PIL import Image, ImageDraw
from ultralytics import YOLO

from vision_pipeline.ball_carrier_detector import TiledBallCarrierDetector

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("vision_pipeline.full_clip_tracker_sync")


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
    # Downscaled by 4x in caller -> scale back by 4
    return float(shift[0] * 4.0), float(shift[1] * 4.0)


def stitch_tracklets(
    track_history: Dict[int, List[Tuple[int, List[float], str]]],
    cum_pan: Dict[int, Tuple[float, float]],
    fps: float,
    max_gap_sec: float = 2.5,
    max_comp_dist_px: float = 95.0,
) -> Tuple[Dict[int, List[Tuple[int, List[float], str]]], Dict[int, str]]:
    """
    Stitches fragmented BoT-SORT tracklets of the same kit bucket across camera pans/occlusions
    using cumulative camera-pan-compensated coordinates.
    Returns (stitched_history, tid_to_majority_kit).
    """
    # Compute majority kit per raw tracklet
    raw_kit: Dict[int, str] = {}
    meta = []
    for tid, hist in track_history.items():
        if not hist:
            continue
        hist.sort(key=lambda x: x[0])
        maj_kb = Counter(item[2] for item in hist).most_common(1)[0][0]
        raw_kit[tid] = maj_kb

        f0, b0, _ = hist[0]
        f1, b1, _ = hist[-1]
        px0, py0 = cum_pan.get(f0, (0.0, 0.0))
        px1, py1 = cum_pan.get(f1, (0.0, 0.0))
        cx0 = (b0[0] + b0[2]) / 2.0 + px0
        cy0 = (b0[1] + b0[3]) / 2.0 + py0
        cx1 = (b1[0] + b1[2]) / 2.0 + px1
        cy1 = (b1[1] + b1[3]) / 2.0 + py1
        meta.append({
            "tid": tid,
            "kit": maj_kb,
            "f_start": f0,
            "f_end": f1,
            "world_start": (cx0, cy0),
            "world_end": (cx1, cy1),
        })

    # Sort by start frame and greedily link compatible non-overlapping tracklets
    meta.sort(key=lambda m: m["f_start"])
    parent = {m["tid"]: m["tid"] for m in meta}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    max_gap_frames = int(max_gap_sec * fps)
    active_tails: List[Dict[str, Any]] = []
    for m in meta:
        best_prev = None
        best_dist = max_comp_dist_px
        for prev in active_tails:
            if prev["kit"] != m["kit"]:
                continue
            gap = m["f_start"] - prev["f_end"]
            if not (1 <= gap <= max_gap_frames):
                continue
            d = math.hypot(m["world_start"][0] - prev["world_end"][0], m["world_start"][1] - prev["world_end"][1])
            if d < best_dist:
                best_dist = d
                best_prev = prev
        if best_prev is not None:
            root = find(best_prev["tid"])
            parent[m["tid"]] = root
            best_prev["f_end"] = m["f_end"]
            best_prev["world_end"] = m["world_end"]
        else:
            active_tails.append(dict(m))

    stitched: Dict[int, List[Tuple[int, List[float], str]]] = defaultdict(list)
    for tid, hist in track_history.items():
        stitched[find(tid)].extend(hist)

    stitched_kit: Dict[int, str] = {}
    for root_tid, hist in stitched.items():
        # Deduplicate same-frame collisions if any, keep sorted
        by_f: Dict[int, Tuple[int, List[float], str]] = {}
        for item in hist:
            by_f[item[0]] = item
        stitched[root_tid] = [by_f[f] for f in sorted(by_f.keys())]
        stitched_kit[root_tid] = Counter(item[2] for item in stitched[root_tid]).most_common(1)[0][0]

    return stitched, stitched_kit


def infer_team_kit_mapping(
    ball_matches: List[Dict[str, Any]],
    home_short: str,
    away_short: str,
) -> Dict[str, str]:
    votes: Dict[str, Counter] = {home_short: Counter(), away_short: Counter()}
    for m in ball_matches:
        tshort = m["touch"]["team_short"]
        kb = m.get("kit_bucket")
        if kb in ("LIGHT", "DARK") and tshort in votes:
            votes[tshort][kb] += 1

    light_team = home_short if votes[home_short]["LIGHT"] >= votes[away_short]["LIGHT"] else away_short
    dark_team = away_short if light_team == home_short else home_short
    return {"LIGHT": light_team, "DARK": dark_team, "REF": "REF"}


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
    stride: int = 4,
) -> Dict[str, Any]:
    t_start = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w_img = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h_img = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    clip_end_sec = clip_start_sec + total_frames / fps

    ctx = load_whoscored_context(ws_json_path, clip_start_sec, clip_end_sec)
    rosters = ctx["rosters"]
    touches = ctx["touches"]
    home_short, away_short = ctx["home_short"], ctx["away_short"]
    logger.info(f"Loaded dynamic rosters: {rosters['home']['name']} ({len(rosters['home']['active_players'])}) vs {rosters['away']['name']} ({len(rosters['away']['active_players'])}) | {len(touches)} touches")

    # Pass 1: Continuous BoT-SORT tracking + camera pan estimation
    logger.info("Pass 1: Running BoT-SORT body tracking + camera-pan estimation...")
    body_model = YOLO("yolov8n.pt")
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
            work, persist=True, tracker="botsort.yaml", classes=[0], conf=0.25, imgsz=960, verbose=False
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

    # Stitch fragmented tracklets across camera pans
    stitched_history, stitched_kit = stitch_tracklets(raw_track_history, cum_pan, fps=fps, max_gap_sec=2.5, max_comp_dist_px=95.0)
    logger.info(f"Tracklet stitching: {len(raw_track_history)} raw fragments -> {len(stitched_history)} continuous tracks")

    # Rebuild frame_bodies using stitched track IDs and majority-vote kit
    frame_bodies: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for stid, hist in stitched_history.items():
        kb = stitched_kit[stid]
        for f_idx, bbox, _ in hist:
            frame_bodies[f_idx].append({
                "tid": stid,
                "bbox": bbox,
                "foot": [(bbox[0] + bbox[2]) / 2.0, bbox[3]],
                "kit_bucket": kb,
            })

    # Pass 2: Ball-Carrier Anchoring across WhoScored touch windows (yolov8n fast + yolo11x fallback on missed balls)
    logger.info("Pass 2: Anchoring CERTAIN ball-carriers across WhoScored touch windows...")
    ball_fast = TiledBallCarrierDetector(model_path="yolov8n.pt", ball_conf=0.04)
    ball_hq = TiledBallCarrierDetector(model_path="yolo11x.pt", ball_conf=0.04)
    cap = cv2.VideoCapture(video_path)
    ball_cache: Dict[int, Optional[Dict[str, Any]]] = {}
    raw_matches: List[Dict[str, Any]] = []
    last_frame = -20
    last_player_name = None
    last_pos: Optional[Tuple[float, float]] = None

    for w in touches:
        rel_sec = w["t_sec"] - clip_start_sec
        center_f = int(rel_sec * fps)
        win_start = max(0, max(last_frame + 18, center_f - int(1.8 * fps)))
        win_end = min(cut_frame - 1, center_f + int(1.6 * fps))
        if win_start >= cut_frame:
            continue

        candidates = []
        for f_idx in range((win_start // stride) * stride, win_end + 1, stride):
            if f_idx < win_start or f_idx not in frame_bodies:
                continue
            if f_idx not in ball_cache:
                cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
                ok, frame = cap.read()
                if not ok:
                    break
                det_res = ball_fast.detect(frame)
                if det_res["ball"] is None:
                    det_res = ball_hq.detect(frame)
                ball_cache[f_idx] = det_res["ball"]
            ball = ball_cache[f_idx]
            if ball is None:
                continue
            bx, by = ball["center"]
            frame_best = None
            for b in frame_bodies[f_idx]:
                if b["kit_bucket"] == "REF":
                    continue
                d_foot = math.hypot(b["foot"][0] - bx, b["foot"][1] - by)
                cx = (b["bbox"][0] + b["bbox"][2]) / 2.0
                cy = (b["bbox"][1] + b["bbox"][3]) / 2.0
                d_body = min(d_foot, math.hypot(cx - bx, cy - by))
                if d_body > 45.0:
                    continue
                if (
                    last_player_name
                    and w["player"] != last_player_name
                    and last_pos is not None
                    and (f_idx - last_frame) < int(1.4 * fps)
                    and math.hypot(cx - last_pos[0], cy - last_pos[1]) < 75.0
                ):
                    continue
                if frame_best is None or d_body < frame_best["dist"]:
                    frame_best = {
                        "touch": w,
                        "frame": f_idx,
                        "dist": d_body,
                        "tid": b["tid"],
                        "bbox": b["bbox"],
                        "kit_bucket": b["kit_bucket"],
                        "ball": ball,
                    }
            if frame_best is not None:
                candidates.append(frame_best)
                if len(candidates) >= 2 and frame_best["dist"] > candidates[-2]["dist"] + 4.0:
                    break
            elif len(candidates) >= 1:
                break

        if candidates:
            best = candidates[0]
            for c in candidates[1:]:
                if c["frame"] - best["frame"] <= int(0.45 * fps) and c["dist"] < best["dist"]:
                    best = c
                else:
                    break
            last_frame = best["frame"]
            last_player_name = w["player"]
            pb = best["bbox"]
            last_pos = ((pb[0] + pb[2]) / 2.0, (pb[1] + pb[3]) / 2.0)
            raw_matches.append(best)

    cap.release()

    kit_to_team = infer_team_kit_mapping(raw_matches, home_short, away_short)
    logger.info(f"Dynamic kit-to-team mapping: {kit_to_team}")

    tid_team_short: Dict[int, str] = {
        stid: kit_to_team.get(kb, kb) for stid, kb in stitched_kit.items()
    }

    shirt_lookup = {}
    for side in ("home", "away"):
        for p in rosters[side]["active_players"]:
            shirt_lookup[p["name"]] = p.get("shirtNo")

    certain_tid_info: Dict[int, Dict[str, Any]] = {}
    anchor_events_log = []
    for m in raw_matches:
        tid = m["tid"]
        w = m["touch"]
        if tid_team_short.get(tid) != w["team_short"]:
            continue
        if tid not in certain_tid_info or m["dist"] < certain_tid_info[tid]["dist"]:
            certain_tid_info[tid] = {
                "tid": tid,
                "name": w["player"],
                "shirtNo": shirt_lookup.get(w["player"]),
                "team_short": w["team_short"],
                "dist": m["dist"],
                "anchor_frame": m["frame"],
                "clock": w["clock"],
                "span_frames": [stitched_history[tid][0][0], stitched_history[tid][-1][0]],
            }
        anchor_events_log.append(f"{w['clock']} (f={m['frame']}) -> ST{tid}: {w['player']} ({w['team_short']}, dist={m['dist']:.1f}px)")

    logger.info(f"CERTAIN stitched tracks (propagated backward & forward): {len(certain_tid_info)}")
    for l in anchor_events_log:
        logger.info("  %s", l)

    # Pass 3: Elimination + Gemini VLM guessing across 3 temporal chunks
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

    logger.info(f"Gemini VLM returned {len(gemini_guesses)} total player guesses across 3 clip chunks")

    # Pass 4: Render full tracked video + 6 screenshots (including frame 0!)
    out_video_path = out_dir / "tracked_el_clasico.mp4"
    writer = cv2.VideoWriter(str(out_video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w_img, h_img))
    cap = cv2.VideoCapture(video_path)

    shot_frames = [
        0,
        int(cut_frame * 0.18),
        int(cut_frame * 0.38),
        int(cut_frame * 0.58),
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

    for f_idx in range(cut_frame):
        ok, frame = cap.read()
        if not ok:
            break
        nearest_f = min((f_idx // stride) * stride, sorted_f_keys[-1])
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
                draw_head_badge(frame, b["bbox"], f"GUESS: ST{tid} ({tshort})", (0, 140, 220), 1)

        ball = ball_cache.get(nearest_f)
        if ball is not None:
            bx, by = map(int, ball["center"])
            cv2.circle(frame, (bx, by), 11, (0, 255, 255), 2)

        clk_s = int(clip_start_sec + f_idx / fps)
        cv2.putText(
            frame,
            f"Clock ~{clk_s//60:02d}:{clk_s%60:02d} | CERTAIN={len(certain_tid_info)} | GUESSED={len(gemini_guesses)} | StitchedTracks={len(stitched_history)}",
            (28, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2,
        )
        writer.write(frame)

        if f_idx in shot_set:
            cv2.imwrite(str(out_dir / f"shot_{f_idx:04d}_{clk_s//60:02d}{clk_s%60:02d}.jpg"), frame)

    cap.release()
    writer.release()

    report = {
        "elapsed_sec": round(time.time() - t_start, 1),
        "cut_frame": cut_frame,
        "raw_fragments": len(raw_track_history),
        "stitched_tracks": len(stitched_history),
        "kit_mapping": kit_to_team,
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
    parser.add_argument("--out", default="output/screen_rec_171709_v2")
    parser.add_argument("--start-sec", type=float, default=660.0)
    parser.add_argument("--stride", type=int, default=4)
    args = parser.parse_args()
    run_full_pipeline(args.video, Path(args.whoscored), Path(args.out), args.start_sec, args.stride)
