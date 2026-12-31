"""
Seamless Integration Bridge: v13_prod tactical_timeline.json -> Kokoro TTS + Remotion TacticalMasterclass.

Connects our verified v13_prod tracking/identity outputs (`tactical_timeline.json` +
`tracking_report.json` + `pass12_cache.pkl` + `whoscored_raw_*.json`) into the repository's
existing downstream broadcast engine (`TacticalNarrator`, local CPU `AudioEngine`/Kokoro TTS,
and Remotion `TacticalMasterclass.tsx`) WITHOUT rebuilding downstream components:
  - Enforces clean raw broadcast video input ONLY (never debug `tracked_*.mp4`).
  - Maps `[x1, y1, x2, y2]` (`1920x1040`) accurately into Remotion's `objectFit: 'cover'`
    `[ymin, xmin, ymax, xmax]` (`1920x1080`) pixel space.
  - Highlights ONLY the 2-5 players & ball cue actively discussed in each beat.
  - Preserves 21/22 authentic WhoScored identities (`CERTAIN` + `PROBABLE`) and safe
    role fallbacks for `UNKNOWN` tracks (zero hallucinated names).
  - Caches generated 3-beat commentary scripts in `breakdown_scripts_cache.json` (0 tokens
    on re-renders) and synthesizes audio locally via CPU Kokoro TTS (`:8880`).
"""

from __future__ import annotations

from collections import defaultdict
import json
import logging
import math
import os
import pickle
from pathlib import Path
import re
import subprocess
import shutil
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

from vision_pipeline.ball_physics_engine import solve_ball_trajectory
from vision_pipeline.full_clip_tracker_sync import (
    load_whoscored_context,
    validate_raw_video_input,
)
from vision_pipeline.pass3_identity_solver import (
    _reconstruct_v12_tracks,
    auto_lock_goalkeepers,
    load_pass3_api_key,
)

logger = logging.getLogger("vision_pipeline.timeline_to_remotion_adapter")

REMOTION_W = 1920
REMOTION_H = 1080
_REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR") or (_REPO_ROOT / "output"))
DEFAULT_DOCKER_RENDERS_DIR = Path(
    os.environ.get("DOCKER_RENDER_DIR")
    or os.environ.get("DOCKER_RENDERS_DIR")
    or (DEFAULT_OUTPUT_DIR / "docker_renders")
)
DEFAULT_ASSET_BASE_URL = "http://127.0.0.1:3000/assets"


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(v)))


def map_point_to_remotion_cover(
    x: float,
    y: float,
    src_w: int,
    src_h: int,
    dst_w: int = REMOTION_W,
    dst_h: int = REMOTION_H,
) -> Tuple[float, float]:
    """
    Maps a point `(x, y)` from clean raw frame space `(src_w, src_h)` into Remotion's
    `objectFit: 'cover'` canvas `(dst_w, dst_h)` identically to Chromium CSS layout.
    """
    scale = max(float(dst_w) / max(1.0, float(src_w)), float(dst_h) / max(1.0, float(src_h)))
    off_x = (float(dst_w) - float(src_w) * scale) * 0.5
    off_y = (float(dst_h) - float(src_h) * scale) * 0.5
    dx = _clamp(float(x) * scale + off_x, 0.0, float(dst_w))
    dy = _clamp(float(y) * scale + off_y, 0.0, float(dst_h))
    return dx, dy


def map_bbox_to_remotion_cover(
    bbox_xyxy: List[float],
    src_w: int,
    src_h: int,
    dst_w: int = REMOTION_W,
    dst_h: int = REMOTION_H,
) -> Tuple[List[int], float, float]:
    """
    Converts v13 `[x1, y1, x2, y2]` (`src_w x src_h`) into Remotion `TrackItem.bbox`:
    `[ymin, xmin, ymax, xmax]` in `dst_w x dst_h` `cover` pixels, plus foot-center
    `(x_pct, y_pct)` percentages in `[0, 100]`.
    """
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy[:4]]
    cx1, cy1 = map_point_to_remotion_cover(x1, y1, src_w, src_h, dst_w, dst_h)
    cx2, cy2 = map_point_to_remotion_cover(x2, y2, src_w, src_h, dst_w, dst_h)
    xmin, xmax = min(cx1, cx2), max(cx1, cx2)
    ymin, ymax = min(cy1, cy2), max(cy1, cy2)
    x_pct = round(_clamp(100.0 * (0.5 * (xmin + xmax)) / max(1.0, float(dst_w)), 0.0, 100.0), 2)
    y_pct = round(_clamp(100.0 * ymax / max(1.0, float(dst_h)), 0.0, 100.0), 2)
    return [int(round(ymin)), int(round(xmin)), int(round(ymax)), int(round(xmax))], x_pct, y_pct


def _cue_score(cue: Dict[str, Any]) -> float:
    ctype = str(cue.get("cue_type", "")).lower()
    metric = cue.get("metric") or {}
    # Strongly penalize cues without an on-screen tracked primary actor (e.g., off-screen GK kick)
    has_primary = cue.get("primary_track_id") is not None
    penalty = 0.0 if has_primary else -80.0
    if ctype == "box_entry":
        return 120.0 + penalty
    if ctype == "switch_of_play":
        return 105.0 + float(metric.get("lateral_y_span", 0.0)) * 0.2 + penalty
    if ctype == "line_breaking_pass":
        return 98.0 + float(metric.get("forward_x_gain", 0.0)) * 0.15 + penalty
    if ctype == "high_press":
        return 72.0 + float(metric.get("peak_defenders_within_120px", 3)) * 6.0 + penalty
    return 50.0 + penalty


def select_breakdown_beats(
    timeline: Dict[str, Any],
    max_beats: int = 4,
    min_gap_sec: float = 12.0,
    pre_sec: float = 3.0,
    post_sec: float = 4.6,
) -> List[Dict[str, Any]]:
    """
    Selects up to `max_beats` non-overlapping tactical beat windows from `tactical_timeline.json`,
    prioritizing highest-value `telestration_cues` (`switch_of_play`, `line_breaking_pass`,
    `high_press`, `box_entry`) spaced >= `min_gap_sec` apart.
    """
    meta = timeline.get("metadata", {})
    fps = float(meta.get("fps", 30.0))
    cut_frame = int(meta.get("cut_frame", 2500))
    start_sec = float(meta.get("match_clock_range", {}).get("start_sec", 0.0))
    cues = list(timeline.get("telestration_cues", []) or [])
    chain = list(timeline.get("possession_chain", []) or [])

    if not cues and chain:
        # Fallback: pick evenly spaced pass events
        step = max(1, len(chain) // max(1, max_beats))
        cues = [
            {
                "cue_type": "line_breaking_pass",
                "team": ev.get("team", ""),
                "frame_range": [int(ev.get("start_frame", 0)), int(ev.get("end_frame", 0))],
                "time_range_sec": [float(ev.get("start_sec", start_sec)), float(ev.get("end_sec", start_sec))],
                "clock": ev.get("clock", "00:00"),
                "primary_track_id": (ev.get("passer") or {}).get("track_id"),
                "track_ids": [t for t in [(ev.get("passer") or {}).get("track_id"), (ev.get("receiver") or {}).get("track_id")] if t is not None],
                "metric": {},
                "description": f"{ev.get('team', '')} progression pass",
                "tts_hint": f"{(ev.get('passer') or {}).get('tts_label', 'The ball carrier')} moves the ball forward.",
            }
            for ev in chain[::step][:max_beats]
        ]

    # Rank descending by tactical richness, enforce minimum temporal separation
    ranked = sorted(cues, key=_cue_score, reverse=True)
    chosen: List[Dict[str, Any]] = []
    for cue in ranked:
        if len(chosen) >= int(max_beats):
            break
        t_rng = cue.get("time_range_sec") or [start_sec, start_sec]
        t_mid = 0.5 * (float(t_rng[0]) + float(t_rng[1]))
        if any(abs(t_mid - prev["_t_mid"]) < float(min_gap_sec) for prev in chosen):
            continue
        chosen.append({**cue, "_t_mid": t_mid})

    chosen.sort(key=lambda c: float(c.get("frame_range", [0, 0])[0]))

    beats: List[Dict[str, Any]] = []
    for idx, cue in enumerate(chosen, 1):
        fr = cue.get("frame_range") or [0, 0]
        f0, f1 = int(fr[0]), int(fr[1])
        # Anchor freeze cleanly right on the decision frame (near cue start, inside clip bounds)
        min_pre_f = int(round(pre_sec * fps))
        post_f = int(round(post_sec * fps))
        cause_abs_f = max(int(round(1.8 * fps)), min(cut_frame - int(round(2.5 * fps)), f0))
        clip_start_f = max(0, cause_abs_f - min_pre_f)
        clip_end_f = min(cut_frame - 1, cause_abs_f + post_f)
        if clip_end_f - clip_start_f < int(round(4.5 * fps)):
            clip_start_f = max(0, clip_end_f - int(round(6.5 * fps)))
        local_cause_f = cause_abs_f - clip_start_f

        # Attach nearest possession_chain event for verified passer/receiver names & safe UNKNOWN fallbacks
        best_ev = None
        best_dist = 10**9
        for ev in chain:
            ef0 = int(ev.get("start_frame", 0))
            d = abs(ef0 - f0)
            if d < best_dist:
                best_dist = d
                best_ev = ev
        linked_ev = best_ev if (best_ev is not None and best_dist <= int(round(3.5 * fps))) else None

        ctype = str(cue.get("cue_type", "tactical")).lower()
        cid = f"v13_beat_{idx:02d}_{ctype}"
        beats.append({
            "clip_id": cid,
            "beat_index": idx,
            "cue": {k: v for k, v in cue.items() if not k.startswith("_")},
            "cue_type": ctype,
            "team_short": str(cue.get("team", "")),
            "clock": str(cue.get("clock", "00:00")),
            "cause_abs_frame": cause_abs_f,
            "cue_end_abs_frame": min(clip_end_f, max(cause_abs_f + 10, f1)),
            "clip_start_frame": clip_start_f,
            "clip_end_frame": clip_end_f,
            "clip_start_sec_in_video": round(clip_start_f / fps, 3),
            "clip_duration_sec": round((clip_end_f - clip_start_f + 1) / fps, 3),
            "local_cause_frame": local_cause_f,
            "linked_event": linked_ev,
        })
    return beats


def select_sharpest_freeze_frame(
    video_path: Path | str,
    target_frame: int,
    window: int = 6,
) -> Tuple[int, float, Optional[np.ndarray]]:
    """
    Scans `[target_frame - window, target_frame + window]` sequentially and selects the
    frame with the highest Laplacian variance so freeze frames are never motion-blurred.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return int(target_frame), 0.0, None
    total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    lo = max(0, int(target_frame) - int(window))
    hi = min(max(0, total_f - 1), int(target_frame) + int(window))
    best_f = max(0, min(max(0, total_f - 1), int(target_frame)))
    best_var = -1.0
    best_img: Optional[np.ndarray] = None

    cap.set(cv2.CAP_PROP_POS_FRAMES, lo)
    for fi in range(lo, hi + 1):
        ok, img = cap.read()
        if not ok or img is None:
            break
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        if var > best_var:
            best_var = var
            best_f = fi
            best_img = img
    cap.release()
    return best_f, max(0.0, best_var), best_img


def compute_audio_locked_segment_timing(
    b1_sec: float,
    b2_sec: float,
    b3_sec: float,
    cause_frame_idx: int,
    has_active_graphic: bool,
    fps: float = 30.0,
    max_freeze_sec: float = 4.5,
    tail_pad_sec: float = 0.45,
) -> Dict[str, Any]:
    """
    Locks every beat & segment duration strictly to actual Kokoro `.wav` durations + `0.45s`
    tail padding, caps static freezes to `<= 4.5s`, disables freezing when no graphic is
    active, and asserts `video_segment_sec >= audio_wav_sec + 0.30`.
    """
    b1_s = max(0.0, float(b1_sec))
    b2_s = max(0.0, float(b2_sec))
    b3_s = max(0.0, float(b3_sec))
    total_wav_sec = b1_s + b2_s + b3_s

    k_frames = max(int(math.ceil((b1_s + 0.15) * fps)), int(cause_frame_idx))
    if has_active_graphic and b2_s > 0.0:
        max_freeze_f = int(math.floor(float(max_freeze_sec) * fps))
        desired_freeze_f = int(math.ceil((b2_s + tail_pad_sec) * fps))
        freeze_frames = min(max_freeze_f, desired_freeze_f)
        # If beat_2 audio exceeds the 4.5s freeze cap, overflow plays cleanly over 0.40x active slow-mo!
        b2_overflow_sec = max(0.0, (b2_s + tail_pad_sec) - (freeze_frames / fps))
    else:
        freeze_frames = 0
        b2_overflow_sec = b2_s

    post_roll_frames = int(math.ceil((b3_s + b2_overflow_sec + tail_pad_sec) * fps))
    total_comp_frames = k_frames + freeze_frames + post_roll_frames
    seg_dur_sec = total_comp_frames / float(fps)

    # Automated hard safety assertions (Bug #1: never truncate Kokoro TTS mid-sentence!)
    assert seg_dur_sec >= total_wav_sec + 0.30, (
        f"Audio cutoff prevented: seg_dur={seg_dur_sec:.2f}s < wav_total={total_wav_sec:.2f}s + 0.30s"
    )
    assert (freeze_frames / float(fps)) <= float(max_freeze_sec) + 1e-6, (
        f"Freeze cap exceeded: {freeze_frames / fps:.2f}s > {max_freeze_sec:.2f}s"
    )

    # Speed regimes: 1.35x routine build-up, 0.00x crisp freeze (<=4.5s), 0.40x slow-mo active play
    k_sec = round(k_frames / fps, 3)
    fr_sec = round(freeze_frames / fps, 3)
    pr_sec = round(post_roll_frames / fps, 3)
    speed_segments = [
        {"segment_type": "FAST_TRANSIT", "rate": 1.35, "source_start_sec": 0.0, "source_end_sec": k_sec, "start_frame": 0, "end_frame": k_frames, "reason": "Routine build-up transit"},
    ]
    if freeze_frames > 0:
        speed_segments.append({"segment_type": "FREEZE_HOLD", "rate": 0.0, "source_start_sec": k_sec, "source_end_sec": k_sec, "duration_sec": fr_sec, "start_frame": k_frames, "end_frame": k_frames + freeze_frames, "reason": "Sharp active tactical freeze"})
    speed_segments.append({"segment_type": "SLOW_FOCUS", "rate": 0.40, "source_start_sec": k_sec, "source_end_sec": round(k_sec + pr_sec, 3), "start_frame": k_frames + freeze_frames, "end_frame": total_comp_frames, "reason": "Slow-motion active execution"})

    return {
        "cause_frame_idx": k_frames,
        "freeze_frames": freeze_frames,
        "post_roll_frames": post_roll_frames,
        "total_composition_frames": total_comp_frames,
        "duration_sec": round(seg_dur_sec, 4),
        "b2_overflow_sec": round(b2_overflow_sec, 4),
        "speed_segments": speed_segments,
    }


def _extract_clean_raw_subclip_and_freeze(
    raw_video_path: Path,
    clip_start_sec: float,
    clip_duration_sec: float,
    local_cause_frame: int,
    out_clip_mp4: Path,
    out_freeze_jpg: Path,
    fps: float = 30.0,
    sharp_window: int = 6,
) -> Tuple[int, int, float]:
    """Slices a clean raw H.264 sub-clip and extracts the SHARPEST freeze JPEG within `+-6` frames."""
    out_clip_mp4.parent.mkdir(parents=True, exist_ok=True)
    out_freeze_jpg.parent.mkdir(parents=True, exist_ok=True)

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg is required on PATH to slice clean raw sub-clips for Remotion.")

    cmd = [
        ffmpeg_bin, "-y",
        "-ss", f"{clip_start_sec:.3f}",
        "-i", str(raw_video_path),
        "-t", f"{clip_duration_sec:.3f}",
        "-r", f"{int(round(fps))}",
        "-c:v", "libx264", "-preset", "fast", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an",
        str(out_clip_mp4),
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0 or not out_clip_mp4.is_file():
        raise RuntimeError(f"ffmpeg failed slicing {out_clip_mp4.name}: {res.stderr[-400:]}")

    cap = cv2.VideoCapture(str(out_clip_mp4))
    total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    best_local_f, best_lap_var, best_img = select_sharpest_freeze_frame(out_clip_mp4, local_cause_frame, window=sharp_window)
    if best_img is not None:
        cv2.imwrite(str(out_freeze_jpg), best_img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return total_f, best_local_f, best_lap_var


def _build_dense_track_lookup(
    st_h: Dict[int, List[Tuple[int, List[float], str]]],
    start_f: int,
    end_f: int,
    max_interp_gap: int = 6,
) -> Dict[int, Dict[int, List[float]]]:
    """Interpolates strided track boxes smoothly across <= 6 video-frame gaps (zero >6f ghosts)."""
    by_frame: Dict[int, Dict[int, List[float]]] = defaultdict(dict)
    for tid, hist in st_h.items():
        if not hist:
            continue
        pts = [(int(f), [float(v) for v in bb]) for f, bb, _ in hist if start_f - 6 <= int(f) <= end_f + 6]
        if not pts:
            continue
        pts.sort(key=lambda x: x[0])
        for i in range(len(pts)):
            fa, ba = pts[i]
            if start_f <= fa <= end_f:
                by_frame[fa][int(tid)] = ba
            if i + 1 < len(pts):
                fb, bb = pts[i + 1]
                df = fb - fa
                if 1 < df <= max_interp_gap:
                    for fm in range(fa + 1, fb):
                        if start_f <= fm <= end_f:
                            alpha = float(fm - fa) / float(df)
                            by_frame[fm][int(tid)] = [
                                ba[k] + alpha * (bb[k] - ba[k]) for k in range(4)
                            ]
    return by_frame


def _build_identity_lookup(report: Dict[str, Any]) -> Tuple[Dict[int, Dict[str, Any]], Dict[int, Dict[str, Any]]]:
    certain = {int(c["tid"]): dict(c) for c in report.get("certain_tracks", []) if c.get("tid") is not None}
    probable = {int(p["tid"]): dict(p) for p in report.get("probable_tracks", []) if p.get("tid") is not None}
    return certain, probable


def _resolve_track_label_honest(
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
    """Resolves calibrated identity; UNKNOWN entities ALWAYS keep `name: None` + safe role phrase."""
    if tid in certain_by_tid:
        c = certain_by_tid[tid]
        s0, s1 = c.get("prop_span", c.get("span_frames", [0, 10**9]))
        if int(s0) <= int(frame_idx) <= int(s1):
            nm = str(c["name"])
            sno = c.get("shirtNo", c.get("shirt_no"))
            pos = str(c.get("position", ""))
            short = nm.split()[-1]
            return {
                "name": nm,
                "short_name": short,
                "shirt_no": int(sno) if sno is not None else None,
                "role": pos,
                "tier": "CERTAIN",
                "tts_label": nm,
                "badge_label": f"{short} ({pos})" if pos and pos != "?" else short,
            }
    if tid in probable_by_tid:
        p = probable_by_tid[tid]
        s0, s1 = p.get("prop_span", p.get("span_frames", [0, 10**9]))
        if int(s0) <= int(frame_idx) <= int(s1):
            nm = str(p["name"])
            sno = p.get("shirtNo", p.get("shirt_no"))
            pos = str(p.get("position", ""))
            short = nm.split()[-1]
            return {
                "name": nm,
                "short_name": short,
                "shirt_no": int(sno) if sno is not None else None,
                "role": pos,
                "tier": "PROBABLE",
                "tts_label": nm,
                "badge_label": f"{short} ({pos})" if pos and pos != "?" else short,
            }
    depth = float(norm_x) if int(team_attack_sign) >= 0 else (1.0 - float(norm_x))
    role_word = "goalkeeper" if is_gk else ("defender" if depth < 0.36 else ("midfielder" if depth <= 0.66 else "forward"))
    return {
        "name": None,
        "short_name": "",
        "shirt_no": None,
        "role": role_word.upper(),
        "tier": "UNKNOWN",
        "tts_label": f"the {team_name} {role_word}" if is_gk else f"a {team_name} {role_word}",
        "badge_label": f"{team_short} {role_word.title()}",
    }


def _pct_from_cover_xy(cx: float, cy: float) -> Tuple[float, float]:
    return (
        round(_clamp(100.0 * cx / float(REMOTION_W), 0.0, 100.0), 2),
        round(_clamp(100.0 * cy / float(REMOTION_H), 0.0, 100.0), 2),
    )


def _norm_color_pair(kit_mapping: Dict[str, str], home_short: str, away_short: str) -> Dict[str, str]:
    inv = {str(v): str(k) for k, v in (kit_mapping or {}).items()}
    home_hex = "#8a1529" if inv.get(home_short, "DARK") == "DARK" else "#f8fafc"
    away_hex = "#f8fafc" if inv.get(away_short, "LIGHT") == "LIGHT" else "#1e3a8a"
    return {"home_hex": home_hex, "away_hex": away_hex}


def build_clip_tracks_and_telestration(
    beat: Dict[str, Any],
    dense_tracks: Dict[int, Dict[int, List[float]]],
    tid_roles: Dict[int, str],
    ball_cache: Dict[int, Optional[Dict[str, Any]]],
    certain_by_tid: Dict[int, Dict[str, Any]],
    probable_by_tid: Dict[int, Dict[str, Any]],
    home_short: str,
    away_short: str,
    team_name_by_short: Dict[str, str],
    attack_sign_by_short: Dict[str, int],
    src_w: int,
    src_h: int,
    kit_mapping: Dict[str, str],
) -> Dict[str, Any]:
    """
    Constructs Remotion-compatible 30fps `tracks_per_frame`, focused `cause_telestration`,
    and `minimap_radar` strictly highlighting the 2-5 players & ball vector of this beat.
    """
    clip_start_f = int(beat["clip_start_frame"])
    clip_end_f = int(beat["clip_end_frame"])
    cause_abs_f = int(beat["cause_abs_frame"])
    cue_end_abs_f = int(beat["cue_end_abs_frame"])
    local_cause_f = int(beat["local_cause_frame"])
    cue = beat["cue"]
    ctype = str(beat["cue_type"])
    linked_ev = beat.get("linked_event") or {}

    def _side_of_role(role_str: str) -> Optional[str]:
        if role_str == home_short or role_str == f"GK_{home_short}":
            return "home"
        if role_str == away_short or role_str == f"GK_{away_short}":
            return "away"
        return None

    def _short_of_role(role_str: str) -> Tuple[str, bool]:
        if role_str.startswith("GK_"):
            return role_str[3:], True
        return role_str, False

    # 1) Determine focused actors (strictly 2-5 active cue actors — ZERO full-pitch clutter!)
    at_cause = dense_tracks.get(cause_abs_f, {})
    if not at_cause:
        # Snap to nearest populated frame within +-4f
        for off in (1, -1, 2, -2, 3, -3, 4, -4):
            cand = dense_tracks.get(cause_abs_f + off)
            if cand:
                at_cause = cand
                break

    raw_cue_tids = [int(t) for t in (cue.get("track_ids") or []) if t is not None and int(t) in at_cause]
    prim_tid_raw = cue.get("primary_track_id")
    prim_tid = int(prim_tid_raw) if (prim_tid_raw is not None and int(prim_tid_raw) in at_cause) else None

    # Fallback: closest player to the ball at cause_abs_f
    ball_at_cause = ball_cache.get(cause_abs_f) or next(
        (ball_cache.get(cause_abs_f + d) for d in (-1, 1, -2, 2, -3, 3) if ball_cache.get(cause_abs_f + d)),
        None,
    )
    if prim_tid is None and ball_at_cause is not None and at_cause:
        bx_raw, by_raw = ball_at_cause["center"]
        prim_tid = min(
            (t for t in at_cause if _side_of_role(tid_roles.get(t, "")) is not None),
            key=lambda t: math.hypot(0.5 * (at_cause[t][0] + at_cause[t][2]) - bx_raw, at_cause[t][3] - by_raw),
            default=None,
        )
    if prim_tid is None and raw_cue_tids:
        prim_tid = raw_cue_tids[0]

    focal_tids: List[int] = []
    if prim_tid is not None:
        focal_tids.append(prim_tid)
    for t in raw_cue_tids:
        if t not in focal_tids and len(focal_tids) < 5:
            focal_tids.append(t)

    # Ensure at least 2 players for passes/switches if available
    ev_rec_tid = (linked_ev.get("receiver") or {}).get("track_id")
    if ev_rec_tid is not None and int(ev_rec_tid) in at_cause and int(ev_rec_tid) not in focal_tids and len(focal_tids) < 5:
        focal_tids.append(int(ev_rec_tid))

    focal_set = set(focal_tids)
    team_colors = _norm_color_pair(kit_mapping, home_short, away_short)

    # 2) Build clip-local 30fps `tracks_per_frame` with exact cover-space [ymin, xmin, ymax, xmax]
    tracks_per_frame: Dict[str, List[Dict[str, Any]]] = {}
    ball_carrier_per_frame: Dict[str, int] = {}

    for abs_f in range(clip_start_f, clip_end_f + 1):
        loc_f = abs_f - clip_start_f
        fmap = dense_tracks.get(abs_f, {})
        items: List[Dict[str, Any]] = []
        for tid, bb in fmap.items():
            role_s = str(tid_roles.get(tid, ""))
            side = _side_of_role(role_s)
            if side is None:
                continue
            tshort, is_gk = _short_of_role(role_s)
            tname = team_name_by_short.get(tshort, tshort)
            bb_rem, xp, yp = map_bbox_to_remotion_cover(bb, src_w, src_h, REMOTION_W, REMOTION_H)
            ident = _resolve_track_label_honest(
                tid=tid,
                frame_idx=abs_f,
                team_short=tshort,
                team_name=tname,
                norm_x=xp / 100.0,
                team_attack_sign=attack_sign_by_short.get(tshort, 1),
                certain_by_tid=certain_by_tid,
                probable_by_tid=probable_by_tid,
                is_gk=is_gk,
            )
            is_foc = tid in focal_set
            raw_num = ident["shirt_no"]
            safe_num = int(raw_num) if (raw_num is not None and str(raw_num).isdigit() and int(raw_num) > 0) else ""
            items.append({
                "track_id": int(tid),
                "team": side,
                "team_short": tshort,
                "x_pct": xp,
                "y_pct": yp,
                "bbox": bb_rem,  # [ymin, xmin, ymax, xmax] in 1920x1080 cover space!
                "name": ident["name"] or "",  # Never hallucinate UNKNOWN player names!
                "short_name": ident["short_name"],
                "number": safe_num,
                "shirt_no": safe_num if safe_num != "" else None,
                "role": ident["role"],
                "label": ident["badge_label"] if is_foc else "",
                "name_pos": ident["badge_label"] if is_foc else "",
                "tier": ident["tier"],
                "tts_label": ident["tts_label"],
                "is_ball_carrier": bool(tid == prim_tid),
                "showBeam": bool(tid == prim_tid),
                "showRing": is_foc,
                "showBadge": is_foc,
                "color": "#facc15" if tid == prim_tid else ("#ef4444" if (ctype == "high_press" and is_foc and tshort == cue.get("team")) else "#22c55e"),
            })
        tracks_per_frame[str(loc_f)] = items

        b_now = ball_cache.get(abs_f)
        if b_now is not None and items:
            bx_r, by_r = map_point_to_remotion_cover(b_now["center"][0], b_now["center"][1], src_w, src_h)
            bx_p, by_p = _pct_from_cover_xy(bx_r, by_r)
            closest = min(items, key=lambda it: math.hypot(it["x_pct"] - bx_p, it["y_pct"] - by_p))
            if math.hypot(closest["x_pct"] - bx_p, closest["y_pct"] - by_p) <= 6.5:
                ball_carrier_per_frame[str(loc_f)] = int(closest["track_id"])

    # 3) Focused cause-frame telestration data (`catalyst`, `runner`, `structural_network`, `vectors`, `exploit_zone`)
    cause_items = {
        int(it["track_id"]): it
        for it in tracks_per_frame.get(str(local_cause_f), [])
        if str(it.get("team_short", "")).upper() != "REF" and str(it.get("role", "")).upper() != "REF"
    }
    cat_item = cause_items.get(prim_tid) if prim_tid is not None else None
    other_focal = [cause_items[t] for t in focal_tids if t in cause_items and t != prim_tid]

    # Hard B1 Invariant #3 & #4: Pressing defenders MUST be opposing team (!= carrier) and NEVER REF!
    if ctype == "high_press" and cat_item is not None:
        cat_team_id = cat_item["team"]
        pressing_defenders = [
            it for it in cause_items.values()
            if it["track_id"] != cat_item["track_id"]
            and it["team"] != cat_team_id
            and str(it.get("team_short", "")).upper() != "REF"
            and str(it.get("role", "")).upper() != "REF"
            and math.hypot(it["x_pct"] - cat_item["x_pct"], it["y_pct"] - cat_item["y_pct"]) <= 18.0
        ]
        pressing_defenders.sort(key=lambda it: math.hypot(it["x_pct"] - cat_item["x_pct"], it["y_pct"] - cat_item["y_pct"]))
        other_focal = pressing_defenders[:4]
        pressing_tids = [int(it["track_id"]) for it in other_focal]
        focal_tids = [int(cat_item["track_id"])] + pressing_tids
        assert all(d["team"] != cat_team_id and str(d.get("team_short", "")).upper() != "REF" for d in other_focal)
    else:
        pressing_tids = []

    runner_item = other_focal[0] if other_focal else None
    # B1 Invariant #5: On pass/switch arrows, ALWAYS enable Dual Passer + Receiver badges & rings!
    if ctype != "high_press" and cat_item is not None:
        cat_item["showRing"] = True
        cat_item["showBeam"] = True
        cat_item["showBadge"] = True
        if runner_item is not None:
            runner_item["showRing"] = True
            runner_item["showBeam"] = False
            runner_item["showBadge"] = True
            runner_item["is_receiver"] = True

    vectors: List[Dict[str, Any]] = []
    structural_network: Optional[Dict[str, Any]] = None
    exploit_zone: Optional[Dict[str, Any]] = None
    vacated_label = "EXPLOIT SPACE"

    # Trace real WASB ball trajectory endpoint for pass / switch cues
    ball_end = ball_cache.get(cue_end_abs_f) or next(
        (ball_cache.get(f_p) for f_p in range(cue_end_abs_f, cause_abs_f, -2) if ball_cache.get(f_p) and ball_cache[f_p].get("segment_id") == (ball_at_cause or {}).get("segment_id")),
        None,
    )

    if ctype == "high_press" and cat_item is not None and other_focal:
        press_team_lbl = other_focal[0]["team_short"]
        press_pts = [[it["x_pct"], it["y_pct"]] for it in other_focal[:4]]
        if len(press_pts) >= 3:
            structural_network = {
                "type": "PRESSING_TRAP",
                "track_ids": [int(it["track_id"]) for it in other_focal[:4]],
                "closed_polygon": True,
                "unit_label": f"{press_team_lbl} PRESS ({len(other_focal[:4])})",
                "vertices_pct": press_pts,
            }
        for p_it in other_focal[:4]:
            vectors.append({
                "type": "PLAYER_RUN_DASHED",
                "from_track_id": int(p_it["track_id"]),
                "to_track_id": int(cat_item["track_id"]),
                "name_pos": p_it["label"],
                "from_pct": [p_it["x_pct"], p_it["y_pct"]],
                "to_pct": [cat_item["x_pct"], cat_item["y_pct"]],
                "color": "#ef4444",
                "was_taken": True,
                "label": "PRESS",
            })
        vacated_label = f"{press_team_lbl} PRESS ZONE"
        exploit_zone = {
            "label": vacated_label,
            "vertices_pct": [
                [_clamp(cat_item["x_pct"] - 6.0, 2.0, 98.0), _clamp(cat_item["y_pct"] - 7.0, 2.0, 98.0)],
                [_clamp(cat_item["x_pct"] + 6.0, 2.0, 98.0), _clamp(cat_item["y_pct"] - 7.0, 2.0, 98.0)],
                [_clamp(cat_item["x_pct"] + 7.5, 2.0, 98.0), _clamp(cat_item["y_pct"] + 6.0, 2.0, 98.0)],
                [_clamp(cat_item["x_pct"] - 7.5, 2.0, 98.0), _clamp(cat_item["y_pct"] + 6.0, 2.0, 98.0)],
            ],
        }
    elif cat_item is not None:
        from_xy = [cat_item["x_pct"], cat_item["y_pct"]]
        if runner_item is not None:
            to_xy = [runner_item["x_pct"], runner_item["y_pct"]]
        elif ball_end is not None:
            ex, ey = map_point_to_remotion_cover(ball_end["center"][0], ball_end["center"][1], src_w, src_h)
            to_xy = list(_pct_from_cover_xy(ex, ey))
        else:
            to_xy = [_clamp(from_xy[0] + 18.0, 5.0, 95.0), _clamp(from_xy[1], 8.0, 92.0)]

        is_aerial = ctype == "switch_of_play"
        vectors.append({
            "type": "AERIAL_BALL_ARC" if is_aerial else "GROUND_PASS_SOLID",
            "from_track_id": int(cat_item["track_id"]),
            "to_track_id": int(runner_item["track_id"]) if runner_item is not None else None,
            "from_label": cat_item["label"],
            "to_label": runner_item["label"] if runner_item is not None else "",
            "name_pos": cat_item["label"],
            "from_pct": from_xy,
            "to_pct": to_xy,
            "landing_target_pct": to_xy,
            "arc_height_pct": 14.0 if is_aerial else 0.0,
            "color": "#38bdf8" if is_aerial else "#facc15",
            "was_taken": True,
            "label": "SWITCH OF PLAY" if is_aerial else "LINE-BREAKING PASS",
        })
        vacated_label = "FAR-SIDE SPACE" if is_aerial else "BROKEN LINE"
        exploit_zone = {
            "label": vacated_label,
            "vertices_pct": [
                [_clamp(to_xy[0] - 7.0, 2.0, 98.0), _clamp(to_xy[1] - 7.0, 2.0, 98.0)],
                [_clamp(to_xy[0] + 7.0, 2.0, 98.0), _clamp(to_xy[1] - 7.0, 2.0, 98.0)],
                [_clamp(to_xy[0] + 8.0, 2.0, 98.0), _clamp(to_xy[1] + 6.0, 2.0, 98.0)],
                [_clamp(to_xy[0] - 8.0, 2.0, 98.0), _clamp(to_xy[1] + 6.0, 2.0, 98.0)],
            ],
        }

    focused_players_list = [cause_items[t] for t in focal_tids if t in cause_items]
    cat_team_short = cat_item["team_short"] if cat_item else str(cue.get("team", home_short))
    def_team_short = away_short if cat_team_short == home_short else home_short

    # Build 2D Minimap Radar snapshot at cause_abs_f
    radar_players = [
        {
            "id": str(it["track_id"]),
            "x": it["x_pct"],
            "y": it["y_pct"],
            "team": it["team"],
            "color": team_colors["home_hex"] if it["team"] == "home" else team_colors["away_hex"],
            "label": it["short_name"] if it["showBadge"] else "",
            "highlight": bool(it["showRing"]),
        }
        for it in cause_items.values()
    ]
    radar_ball = None
    if ball_at_cause is not None:
        bx_r, by_r = map_point_to_remotion_cover(ball_at_cause["center"][0], ball_at_cause["center"][1], src_w, src_h)
        bx_p, by_p = _pct_from_cover_xy(bx_r, by_r)
        radar_ball = {"x": bx_p, "y": by_p}
    passing_lane = None
    if vectors:
        v0 = vectors[0]
        passing_lane = {
            "fromX": v0["from_pct"][0],
            "fromY": v0["from_pct"][1],
            "toX": v0["to_pct"][0],
            "toY": v0["to_pct"][1],
            "color": v0.get("color", "#facc15"),
        }

    cause_telestration: Dict[str, Any] = {
        "clip_id": beat["clip_id"],
        "play_type": ctype.upper(),
        "is_tactical": True,
        "is_close_up": False,
        "video_freeze_frame": local_cause_f,
        "videoFreezeFrame": local_cause_f,
        "pre_roll_duration_frames": local_cause_f,
        "preRollDurationFrames": local_cause_f,
        "cause_frame_idx": local_cause_f,
        "causeFrameIdx": local_cause_f,
        "focal_track_ids": focal_tids,
        "ball_handler_track_id": prim_tid,
        "runner_track_id": int(runner_item["track_id"]) if runner_item else None,
        "pressing_track_ids": pressing_tids,
        "catalyst_player": {
            "track_id": int(cat_item["track_id"]),
            "name": cat_item["name"] or "",
            "name_pos": cat_item["label"],
            "role": cat_item["role"],
            "team": cat_item["team"],
            "tts_label": cat_item["tts_label"],
        } if cat_item else None,
        "runner_player": {
            "track_id": int(runner_item["track_id"]),
            "name": runner_item["name"] or "",
            "name_pos": runner_item["label"],
            "role": runner_item["role"],
            "team": runner_item["team"],
            "tts_label": runner_item["tts_label"],
        } if runner_item else None,
        "structural_network": structural_network,
        "exploit_zone": exploit_zone,
        "vacated_label": vacated_label,
        "vectors": vectors,
        "players": focused_players_list,
        "attacking_team": _side_of_role(cat_team_short) or "home",
        "defending_team": _side_of_role(def_team_short) or "away",
        "ball_carrier_per_frame": ball_carrier_per_frame,
        "show_score_badge": False,
        "is_actual_goal_scored_in_clip": False,
    }

    return {
        "tracks_per_frame": tracks_per_frame,
        "cause_telestration": cause_telestration,
        "team_colors": team_colors,
        "minimap_radar": {
            "players": radar_players,
            "ball": radar_ball,
            "passing_lane": passing_lane,
            "passingLane": passing_lane,
        },
        "catalyst_tts": cat_item["tts_label"] if cat_item else f"a {team_name_by_short.get(cat_team_short, 'team')} player",
        "runner_tts": runner_item["tts_label"] if runner_item else "a teammate in space",
    }


def _build_grounded_offline_3beat_script(
    beat: Dict[str, Any],
    cause_tel: Dict[str, Any],
    catalyst_tts: str,
    runner_tts: str,
    team_name_by_short: Dict[str, str],
) -> Dict[str, Any]:
    """Deterministic zero-hallucination 3-beat commentary grounded strictly in v13 facts."""
    cue = beat["cue"]
    ctype = beat["cue_type"]
    clock = beat["clock"]
    cue_tname = team_name_by_short.get(beat["team_short"], beat["team_short"])
    metric = cue.get("metric") or {}
    linked_ev = beat.get("linked_event") or {}
    ev_passer_lbl = (linked_ev.get("passer") or {}).get("tts_label") or catalyst_tts
    ev_rec_lbl = (linked_ev.get("receiver") or {}).get("tts_label") or runner_tts

    # Keep spoken text safe: strip any bracket noise and never invent names
    cat_spoken = str(catalyst_tts).strip()
    rec_spoken = str(ev_rec_lbl).strip()
    passer_spoken = str(ev_passer_lbl).strip()

    if ctype == "high_press":
        n_def = int(metric.get("peak_defenders_within_120px", 3))
        b1 = f"Minute {clock}, {cue_tname} presses high."
        s1 = f"{cat_spoken} is under pressure."
        s2 = f"{n_def} {cue_tname} defenders close in."
        s3 = f"Passing lanes tighten fast."
        s4 = f"Quick release required."
        b2 = f"[highlight:{cat_spoken}] {s1} {s2}"
        b3 = f"Play bursts out as {cue_tname} hunts the ball."
    elif ctype == "switch_of_play":
        span = int(round(float(metric.get("lateral_y_span", 35.0))))
        b1 = f"Minute {clock}, wide space opens."
        s1 = f"{passer_spoken} spots {rec_spoken}."
        s2 = f"Defenders narrow too far."
        s3 = f"{span} units open across."
        s4 = f"Switch played to {rec_spoken}."
        b2 = f"[highlight:{passer_spoken}] {s1} {s4} [run_vectors]"
        b3 = f"{rec_spoken} attacks the open grass ahead."
    else:
        gain = int(round(float(metric.get("forward_x_gain", 40.0))))
        b1 = f"Minute {clock}, vertical lane opens."
        s1 = f"{passer_spoken} drives forward."
        s2 = f"Midfield line stays flat."
        s3 = f"{gain} units gained ahead."
        s4 = f"Ball played to {rec_spoken}."
        b2 = f"[highlight:{passer_spoken}] {s1} {s4} [candidate_passes]"
        b3 = f"That line-breaking pass speeds up the attack."

    return {
        "beat_1_setup": b1,
        "beat_2_cause": b2,
        "beat_2_steps": {"step_1": s1, "step_2": s2, "step_3": s3, "step_4": s4},
        "beat_3_effect": b3,
        "source": "v13_grounded_offline",
    }


def _build_authoritative_roster(rosters: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "authoritative": True,
        "home_name": rosters["home"]["name"],
        "away_name": rosters["away"]["name"],
        "home": list(rosters["home"]["active_players"]),
        "away": list(rosters["away"]["active_players"]),
    }


def _clamp_audio_tempo_to_max_frames(wav_path: Path, max_frames: int, fps: float = 30.0) -> Tuple[float, int]:
    """Slightly speeds up post-roll WAV via ffmpeg atempo if needed so zero black frames appear."""
    from src.rendering.audio_engine import AudioEngine
    dur_sec = AudioEngine.get_audio_duration(wav_path)
    max_sec = max(0.6, (float(max_frames) / float(fps)) - 0.15)
    if dur_sec <= max_sec:
        return dur_sec, int(round(dur_sec * 1000))
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return dur_sec, int(round(dur_sec * 1000))
    ratio = min(1.30, max(1.05, dur_sec / max_sec))
    tmp = wav_path.with_name(f"_tmp_atempo_{wav_path.name}")
    res = subprocess.run(
        [ffmpeg, "-y", "-i", str(wav_path), "-filter:a", f"atempo={ratio:.3f}", str(tmp)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    if res.returncode == 0 and tmp.is_file() and tmp.stat().st_size > 0:
        tmp.replace(wav_path)
        new_dur = AudioEngine.get_audio_duration(wav_path)
        return new_dur, int(round(new_dur * 1000))
    if tmp.exists():
        tmp.unlink(missing_ok=True)
    return dur_sec, int(round(dur_sec * 1000))


def build_remotion_masterclass_payload(
    run_dir: Path,
    raw_video_path: Path,
    ws_json_path: Path,
    docker_renders_dir: Path = DEFAULT_DOCKER_RENDERS_DIR,
    max_beats: int = 4,
    min_gap_sec: float = 12.0,
    asset_base_url: str = DEFAULT_ASSET_BASE_URL,
    kokoro_endpoint: str = "http://127.0.0.1:8880/v1/audio/speech",
    voice: str = "bm_george",
    force_rescript: bool = False,
    skip_tts: bool = False,
) -> Dict[str, Any]:
    """
    Master adapter turning `v13_prod` (`tactical_timeline.json` + `tracking_report.json` +
    `pass12_cache.pkl`) + clean raw video into a complete Remotion `TacticalMasterclass`
    render payload with cached 3-beat scripts and local CPU Kokoro TTS audio.
    """
    validate_raw_video_input(str(raw_video_path))
    run_dir = Path(run_dir)
    raw_video_path = Path(raw_video_path)
    ws_json_path = Path(ws_json_path)
    docker_renders_dir = Path(docker_renders_dir)

    timeline = json.loads((run_dir / "tactical_timeline.json").read_text(encoding="utf-8"))
    report = json.loads((run_dir / "tracking_report.json").read_text(encoding="utf-8"))
    cache_path = run_dir / "pass12_cache.pkl"

    meta = timeline["metadata"]
    fps = float(meta["fps"])
    src_w = int(meta["resolution"]["width"])
    src_h = int(meta["resolution"]["height"])
    start_sec = float(meta["match_clock_range"]["start_sec"])
    end_sec = float(meta["match_clock_range"]["end_sec"])
    home_short = str(meta["home_team"]["short"])
    away_short = str(meta["away_team"]["short"])
    home_name = str(meta["home_team"]["name"])
    away_name = str(meta["away_team"]["name"])
    home_atk = int(meta.get("home_attack_sign", 1))
    team_name_by_short = {home_short: home_name, away_short: away_name}
    attack_sign_by_short = {home_short: home_atk, away_short: -home_atk}

    ws_ctx = load_whoscored_context(ws_json_path, start_sec, end_sec)
    auth_roster = _build_authoritative_roster(ws_ctx["rosters"])

    # Reconstruct full stitched v13 tracks + solved WASB ball trajectory
    st_h, tid_roles, base_certain = _reconstruct_v12_tracks(cache_path, report, home_short, away_short)
    gk_locks, _, _ = auto_lock_goalkeepers(tid_roles, st_h, ws_ctx["rosters"], existing_certain=base_certain)
    rep_certain, rep_probable = _build_identity_lookup(report)
    certain_by_tid = {**base_certain, **gk_locks, **rep_certain}
    probable_by_tid = dict(rep_probable)

    with open(cache_path, "rb") as fh:
        c = pickle.load(fh)
    frame_bodies: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for stid, hist in st_h.items():
        r_str = tid_roles.get(stid, home_short)
        for f_idx, bbox, kb in hist:
            frame_bodies[int(f_idx)].append({
                "tid": int(stid),
                "bbox": bbox,
                "foot": [0.5 * (bbox[0] + bbox[2]), bbox[3]],
                "kit_bucket": kb,
                "role": r_str,
            })
    ball_backend = str(c.get("ball_backend", report.get("ball_backend", "wasb"))).lower()
    b_src = "wasb" if ("wasb" in ball_backend and "hybrid" not in ball_backend) else "yolo"
    ball_cache, _ = solve_ball_trajectory(
        frame_order=sorted(frame_bodies.keys()),
        raw_candidates=c.get("raw_ball_candidates", {}),
        player_data_by_frame=frame_bodies,
        cum_pan=c.get("cum_pan", {}),
        pitch_top_profiles=c.get("pitch_top_profiles", {}),
        w_img=src_w,
        h_img=src_h,
        source=b_src,
    )

    beats = select_breakdown_beats(timeline, max_beats=max_beats, min_gap_sec=min_gap_sec)
    if not beats:
        raise RuntimeError(f"No breakdown beats could be selected from {run_dir / 'tactical_timeline.json'}")

    clips_dir = docker_renders_dir / "assets" / "clips"
    frames_dir = docker_renders_dir / "assets" / "frames"
    audio_root = docker_renders_dir / "assets" / "audio"
    for d in (clips_dir, frames_dir, audio_root):
        d.mkdir(parents=True, exist_ok=True)

    # Cached 3-beat commentary scripts (0 tokens on Remotion re-render!)
    script_cache_path = run_dir / "breakdown_scripts_cache.json"
    script_cache: Dict[str, Any] = {}
    if script_cache_path.is_file() and not force_rescript:
        try:
            script_cache = json.loads(script_cache_path.read_text(encoding="utf-8"))
        except Exception:
            script_cache = {}

    from src.rendering.audio_engine import AudioEngine
    from src.rendering.tactical_narrator import TacticalNarrator

    narrator_key = load_pass3_api_key()
    narrator = TacticalNarrator(api_key=narrator_key)
    audio_engine = AudioEngine(endpoint=kokoro_endpoint, voice=voice)

    segments: List[Dict[str, Any]] = []
    timeline_commentaries: List[Dict[str, Any]] = []
    current_time = 0.0
    script_api_calls = 0

    for beat in beats:
        cid = beat["clip_id"]
        out_clip_mp4 = clips_dir / f"{cid}.mp4"
        out_freeze_jpg = frames_dir / f"{cid}_cause.jpg"
        actual_clip_frames, best_local_f, best_lap_var = _extract_clean_raw_subclip_and_freeze(
            raw_video_path=raw_video_path,
            clip_start_sec=beat["clip_start_sec_in_video"],
            clip_duration_sec=beat["clip_duration_sec"],
            local_cause_frame=beat["local_cause_frame"],
            out_clip_mp4=out_clip_mp4,
            out_freeze_jpg=out_freeze_jpg,
            fps=fps,
            sharp_window=6,
        )
        beat = {**beat, "local_cause_frame": best_local_f, "cause_abs_frame": beat["clip_start_frame"] + best_local_f, "freeze_laplacian_var": round(best_lap_var, 1)}
        logger.info("[Adapter] %s sharpest freeze selected: local_f=%d (Laplacian=%.1f)", cid, best_local_f, best_lap_var)

        dense_tracks = _build_dense_track_lookup(st_h, beat["clip_start_frame"], beat["clip_end_frame"], max_interp_gap=6)
        built = build_clip_tracks_and_telestration(
            beat=beat,
            dense_tracks=dense_tracks,
            tid_roles=tid_roles,
            ball_cache=ball_cache,
            certain_by_tid=certain_by_tid,
            probable_by_tid=probable_by_tid,
            home_short=home_short,
            away_short=away_short,
            team_name_by_short=team_name_by_short,
            attack_sign_by_short=attack_sign_by_short,
            src_w=src_w,
            src_h=src_h,
            kit_mapping=report.get("kit_mapping", {}),
        )
        cause_tel = built["cause_telestration"]

        # Load cached script or generate via standalone PASS3_GEMINI_API_KEY (or grounded offline fallback)
        if cid in script_cache and all(k in script_cache[cid] for k in ("beat_1_setup", "beat_2_cause", "beat_3_effect")):
            script_beats = script_cache[cid]
            logger.info("[Adapter] Reusing cached script for %s (0 API tokens)", cid)
        else:
            if narrator_key:
                ev_win = {
                    "clip_id": cid,
                    "home_team": home_name,
                    "away_team": away_name,
                    "clock": beat["clock"],
                    "t_cause_clock": beat["clock"],
                    "thesis": beat["cue"].get("description", ""),
                    "narrative_tone": "TACTICAL_MASTERCLASS",
                    "tactical_zone": "central" if beat["cue_type"] == "high_press" else "zone_14",
                    "active_roster": auth_roster,
                }
                script_beats = narrator.generate_3beat_script(
                    event_window=ev_win,
                    cause_telestration=cause_tel,
                    freeze_frame_path=str(out_freeze_jpg) if out_freeze_jpg.is_file() else None,
                )
                script_api_calls += 1
            else:
                script_beats = _build_grounded_offline_3beat_script(
                    beat=beat,
                    cause_tel=cause_tel,
                    catalyst_tts=built["catalyst_tts"],
                    runner_tts=built["runner_tts"],
                    team_name_by_short=team_name_by_short,
                )
            script_cache[cid] = script_beats
            script_cache_path.write_text(json.dumps(script_cache, indent=2, ensure_ascii=False), encoding="utf-8")

        K = max(30, min(max(30, actual_clip_frames - 45), int(beat["local_cause_frame"])))
        clip_audio_dir = audio_root / cid
        if not skip_tts:
            locked_beats = audio_engine.synthesize_3beat_commentary(
                beats=script_beats,
                output_dir=clip_audio_dir,
                fps=int(round(fps)),
                cause_frame_idx=K,
                actual_clip_video_frames=actual_clip_frames,
            )
            b1_ms = int(locked_beats["beat_1_setup"]["duration_ms"])
            b2_ms = int(locked_beats["beat_2_cause"]["duration_ms"])
            b3_wav = Path(locked_beats["beat_3_effect"]["wav_path"])
            max_post_f = max(30, actual_clip_frames - K - 2)
            b3_sec, b3_ms = _clamp_audio_tempo_to_max_frames(b3_wav, max_post_f, fps=fps)
            locked_beats["beat_3_effect"]["duration_sec"] = b3_sec
            locked_beats["beat_3_effect"]["duration_ms"] = b3_ms
        else:
            locked_beats = {
                "beat_1_setup": {"text": script_beats["beat_1_setup"], "duration_ms": 2200, "duration_sec": 2.2},
                "beat_2_cause": {"text": script_beats["beat_2_cause"], "duration_ms": 6200, "duration_sec": 6.2, "freeze_frames": 195},
                "beat_3_effect": {"text": script_beats["beat_3_effect"], "duration_ms": 2600, "duration_sec": 2.6},
            }
            b1_ms, b2_ms, b3_ms = 2200, 6200, 2600

        # Strip non-roster false-positive cue tags (e.g. English words like 'collapse'/'trap' or generic UNKNOWN roles)
        valid_roster_norms = {
            re.sub(r"[^a-z]", "", str(p.get("name", "")).lower())
            for side in ("home", "away")
            for p in ws_ctx["rosters"][side]["active_players"]
        }
        valid_roster_last = {
            re.sub(r"[^a-z]", "", str(p.get("name", "")).split()[-1].lower())
            for side in ("home", "away")
            for p in ws_ctx["rosters"][side]["active_players"]
            if p.get("name")
        }

        def _is_valid_cue_tag(tag: Dict[str, Any]) -> bool:
            ttype = str(tag.get("type", "")).lower()
            tgt = str(tag.get("target", "")).strip()
            if not tgt:
                return ttype in ("candidate_passes", "pass_options", "run_vectors", "vectors", "player_runs")
            t_norm = re.sub(r"[^a-z]", "", tgt.lower())
            if t_norm in valid_roster_norms or t_norm in valid_roster_last:
                return True
            return any(last and len(last) >= 4 and last in t_norm for last in valid_roster_last)

        if isinstance(locked_beats.get("visual_cue_tags"), list):
            locked_beats["visual_cue_tags"] = [tg for tg in locked_beats["visual_cue_tags"] if _is_valid_cue_tag(tg)]
        for b_key_f in ("beat_1_setup", "beat_2_cause", "beat_3_effect"):
            if isinstance(locked_beats.get(b_key_f), dict) and isinstance(locked_beats[b_key_f].get("visual_cue_tags"), list):
                locked_beats[b_key_f]["visual_cue_tags"] = [
                    tg for tg in locked_beats[b_key_f]["visual_cue_tags"] if _is_valid_cue_tag(tg)
                ]

        # Exact audio-locked timing: NEVER cut off Kokoro TTS mid-sentence + cap freeze <= 4.5s!
        has_active_graphic = bool(
            cause_tel.get("focal_track_ids")
            or cause_tel.get("vectors")
            or cause_tel.get("structural_network")
        )
        b1_sec_val = float(locked_beats.get("beat_1_setup", {}).get("duration_sec", b1_ms / 1000.0))
        b2_sec_val = float(locked_beats.get("beat_2_cause", {}).get("duration_sec", b2_ms / 1000.0))
        b3_sec_val = float(locked_beats.get("beat_3_effect", {}).get("duration_sec", b3_ms / 1000.0))
        timing = compute_audio_locked_segment_timing(
            b1_sec=b1_sec_val,
            b2_sec=b2_sec_val,
            b3_sec=b3_sec_val,
            cause_frame_idx=K,
            has_active_graphic=has_active_graphic,
            fps=fps,
            max_freeze_sec=4.5,
            tail_pad_sec=0.45,
        )
        K = int(timing["cause_frame_idx"])
        freeze_frames = int(timing["freeze_frames"])
        post_roll_frames = int(timing["post_roll_frames"])
        total_comp_frames = int(timing["total_composition_frames"])
        seg_dur = float(timing["duration_sec"])
        speed_segments = timing["speed_segments"]

        b1_info = locked_beats.get("beat_1_setup", {})
        b2_info = locked_beats.get("beat_2_cause", {})
        b3_info = locked_beats.get("beat_3_effect", {})

        # Ensure step boundaries exist
        s1_ms = int(b2_info.get("step_1_ms") or round(b2_ms * 0.25))
        s2_ms = int(b2_info.get("step_2_ms") or round(b2_ms * 0.25))
        s3_ms = int(b2_info.get("step_3_ms") or round(b2_ms * 0.25))
        s4_ms = max(0, b2_ms - (s1_ms + s2_ms + s3_ms))
        s1_f = max(1, int(round((s1_ms / max(1, b2_ms)) * freeze_frames)))
        s2_f = max(1, int(round((s2_ms / max(1, b2_ms)) * freeze_frames)))
        s3_f = max(1, int(round((s3_ms / max(1, b2_ms)) * freeze_frames)))
        s4_f = max(0, freeze_frames - (s1_f + s2_f + s3_f))
        step_bounds_ms = [0, s1_ms, s1_ms + s2_ms, s1_ms + s2_ms + s3_ms, b2_ms]
        step_bounds_f = [0, s1_f, s1_f + s2_f, s1_f + s2_f + s3_f, freeze_frames]

        clip_url = f"{asset_base_url}/clips/{out_clip_mp4.name}"
        freeze_url = f"{asset_base_url}/frames/{out_freeze_jpg.name}"

        # Make sure audio beat URLs match the Remotion container's static route
        if not skip_tts:
            for b_key, b_num in (("beat_1_setup", 1), ("beat_2_cause", 2), ("beat_3_effect", 3)):
                if isinstance(locked_beats.get(b_key), dict):
                    locked_beats[b_key]["url"] = f"{asset_base_url}/audio/{cid}/beat_{b_num}.wav"
            locked_beats["cause_frame_idx"] = K
            locked_beats["video_freeze_frame"] = K
            locked_beats["pre_roll_duration_frames"] = K
            locked_beats["freeze_frame"] = K
            locked_beats["beat_2_cause"]["freeze_frames"] = freeze_frames
            locked_beats["beat_3_effect"]["start_frame"] = K + freeze_frames
            locked_beats["step_boundaries_frames"] = step_bounds_f
            locked_beats["step_boundaries_ms"] = step_bounds_ms

        cause_tel.update({
            "video_freeze_frame": K,
            "videoFreezeFrame": K,
            "pre_roll_duration_frames": K,
            "preRollDurationFrames": K,
            "cause_frame_idx": K,
            "causeFrameIdx": K,
            "freeze_frame": K,
            "freeze_frames": freeze_frames,
            "freezeFrameUrl": freeze_url,
            "freeze_frame_url": freeze_url,
            "step_1_ms": s1_ms, "step_2_ms": s2_ms, "step_3_ms": s3_ms, "step_4_ms": s4_ms,
            "step_1_start_ms": 0, "step_2_start_ms": s1_ms, "step_3_start_ms": s1_ms + s2_ms, "step_4_start_ms": s1_ms + s2_ms + s3_ms,
            "step_boundaries_ms": step_bounds_ms,
            "step_1_frames": s1_f, "step_2_frames": s2_f, "step_3_frames": s3_f, "step_4_frames": s4_f,
            "step_boundaries_frames": step_bounds_f,
            "beat_2_steps": script_beats.get("beat_2_steps", {}),
            "speed_segments": speed_segments,
            "speedSegments": speed_segments,
            "freeze_laplacian_var": beat.get("freeze_laplacian_var", 0.0),
        })

        cue_title = beat["cue_type"].replace("_", " ").upper()
        seg = {
            "id": f"seg_{cid}",
            "type": "clip",
            "url": clip_url,
            "videoUrl": clip_url,
            "is_tactical": True,
            "isTactical": True,
            "is_close_up": False,
            "isCloseUp": False,
            "is_warped": True,
            "isWarped": True,
            "warped_video_url": clip_url,
            "warpedVideoUrl": clip_url,
            "freezeFrameUrl": freeze_url,
            "freeze_frame_url": freeze_url,
            "startTime": round(current_time, 4),
            "duration": seg_dur,
            "total_composition_frames": total_comp_frames,
            "durationInFrames": total_comp_frames,
            "duration_frames": total_comp_frames,
            "actual_clip_video_frames": actual_clip_frames,
            "actual_video_frames": actual_clip_frames,
            "actualVideoFrames": actual_clip_frames,
            "total_video_frames": actual_clip_frames,
            "totalVideoFrames": actual_clip_frames,
            "post_roll_frames": post_roll_frames,
            "postRollFrames": post_roll_frames,
            "title": f"{beat['clock']} // {cue_title}",
            "subtitle": beat["cue"].get("description", ""),
            "video_freeze_frame": K,
            "videoFreezeFrame": K,
            "pre_roll_duration_frames": K,
            "preRollDurationFrames": K,
            "cause_frame_idx": K,
            "causeFrameIdx": K,
            "effect_frame_idx": min(actual_clip_frames - 1, K + 60),
            "freeze_frames": freeze_frames,
            "freezeFrames": freeze_frames,
            "tracks_per_frame": built["tracks_per_frame"],
            "cause_telestration": cause_tel,
            "telestration": {
                "is_tactical": True,
                "isTactical": True,
                "freezeFrameUrl": freeze_url,
                "freeze_frame_url": freeze_url,
            },
            "team_colors": built["team_colors"],
            "beats": locked_beats,
            "minimap_radar": built["minimap_radar"],
            "minimapRadar": built["minimap_radar"],
            "show_score_badge": False,
            "is_actual_goal_scored_in_clip": False,
            "step_1_ms": s1_ms, "step_2_ms": s2_ms, "step_3_ms": s3_ms, "step_4_ms": s4_ms,
            "step_boundaries_ms": step_bounds_ms,
            "step_1_frames": s1_f, "step_2_frames": s2_f, "step_3_frames": s3_f, "step_4_frames": s4_f,
            "step_boundaries_frames": step_bounds_f,
            "beat_2_steps": script_beats.get("beat_2_steps", {}),
            "speed_segments": speed_segments,
            "speedSegments": speed_segments,
            "freeze_laplacian_var": beat.get("freeze_laplacian_var", 0.0),
        }
        segments.append(seg)

        # Queue aligned voiceover timestamps for word-level subtitles
        timeline_commentaries.extend([
            {"text": str(b1_info.get("text", "")), "startTime": round(current_time, 4), "duration": b1_ms / 1000.0},
            {"text": str(b2_info.get("text", "")), "startTime": round(current_time + (K / fps), 4), "duration": b2_ms / 1000.0},
            {"text": str(b3_info.get("text", "")), "startTime": round(current_time + ((K + freeze_frames) / fps), 4), "duration": b3_ms / 1000.0},
        ])
        current_time += seg_dur

    # Word-level dynamic subtitles synchronized to exact Kokoro WAV durations
    highlight_words = {
        "PRESS", "TRAP", "SWITCH", "CHANNEL", "SPACE", "PASS", "LINE", "FORWARD", "BREAKS", "MOMENTUM",
    }
    for side in ("home", "away"):
        for p in ws_ctx["rosters"][side]["active_players"]:
            for part in str(p.get("name", "")).upper().split():
                if len(part) >= 4:
                    highlight_words.add(part)

    subtitles: List[Dict[str, Any]] = []
    for comm in timeline_commentaries:
        clean_t = re.sub(r"\[[^\]]+\]", "", comm["text"]).strip()
        words = clean_t.split()
        if not words:
            continue
        w_dur = comm["duration"] / float(len(words))
        for w_idx, w in enumerate(words):
            cw = w.strip(".,!?:;\"'()[]").upper()
            subtitles.append({
                "word": w.upper(),
                "startMs": int(round((comm["startTime"] + w_idx * w_dur) * 1000.0)),
                "endMs": int(round((comm["startTime"] + (w_idx + 1) * w_dur) * 1000.0)),
                "highlight": cw in highlight_words,
            })

    payload = {
        "title": f"{home_name.upper()} vs {away_name.upper()} // v13 TACTICAL BREAKDOWN",
        "homeTeam": home_name,
        "awayTeam": away_name,
        "score": "LIVE",
        "segments": segments,
        "subtitles": subtitles,
        "durationInSeconds": round(current_time, 2),
        "compositionId": "TacticalMasterclass",
        "metadata": {
            "source_run_dir": str(run_dir),
            "raw_video_path": str(raw_video_path),
            "beats_count": len(segments),
            "script_api_calls": script_api_calls,
            "script_cache_path": str(script_cache_path),
            "kokoro_endpoint": kokoro_endpoint,
            "voice": voice,
        },
    }
    payload_out = run_dir / "remotion_breakdown_payload.json"
    payload_out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(
        "[Adapter] Built Remotion payload (%d beats, %.1fs total, script_api_calls=%d) -> %s",
        len(segments),
        current_time,
        script_api_calls,
        payload_out,
    )
    return payload
