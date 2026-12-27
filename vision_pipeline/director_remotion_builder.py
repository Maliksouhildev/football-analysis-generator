"""
Milestone B5 Builder: Converts `director_storyboard.json` + `tactical_analysis_enriched.json` +
`match_dossier.json` + `tactical_timeline.json` into a Remotion `TacticalMasterclass`
`director_mode` render payload with:
  - Clean raw broadcast video sub-clips pre-warped to exact beat speed (`1.4x`, `1.0x`, `0.4x`).
  - Sharpest Laplacian freeze-frame extraction for `freeze` beats (`<= 4.5s`, zero dead freezes).
  - Exact `objectFit: 'cover'` (`1920x1040 -> 1920x1080`) foot-anchored coordinates.
  - Hard invariants: `seg_dur >= wav_dur + 0.30s`, `0` `"0"` shirt badges, `0` `REF` pressers,
    `0` jargon violations, `defender.team != carrier.team`.
  - Synced bottom-center landscape captions aligned to exact Kokoro TTS durations.
"""

from __future__ import annotations

import json
import logging
import math
import pickle
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from vision_pipeline.full_clip_tracker_sync import validate_raw_video_input
from vision_pipeline.tactical_director import find_jargon_violations
from vision_pipeline.timeline_to_remotion_adapter import (
    DEFAULT_ASSET_BASE_URL,
    DEFAULT_DOCKER_RENDERS_DIR,
    REMOTION_H,
    REMOTION_W,
    map_point_to_remotion_cover,
    select_sharpest_freeze_frame,
)

logger = logging.getLogger("vision_pipeline.director_remotion_builder")


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(v)))


def _cover_pct(x: float, y: float, src_w: int, src_h: int) -> Tuple[float, float]:
    cx, cy = map_point_to_remotion_cover(x, y, src_w, src_h, REMOTION_W, REMOTION_H)
    return (
        round(_clamp(100.0 * cx / float(REMOTION_W), 1.0, 99.0), 2),
        round(_clamp(100.0 * cy / float(REMOTION_H), 1.0, 99.0), 2),
    )


def _foot_xy_from_player(player: Dict[str, Any], src_w: int, src_h: int) -> Tuple[float, float]:
    bbox = player.get("bbox")
    if isinstance(bbox, list) and len(bbox) == 4:
        return 0.5 * (float(bbox[0]) + float(bbox[2])), float(bbox[3])
    nxy = player.get("norm_xy") or [0.5, 0.5]
    return float(nxy[0]) * float(src_w), float(nxy[1]) * float(src_h)


def _safe_shirt_no(val: Any) -> Optional[int]:
    if val is None or isinstance(val, bool):
        return None
    try:
        iv = int(val)
        return iv if iv > 0 else None
    except Exception:
        return None


GENERIC_ROLE_RE = re.compile(
    r"^\s*(?:a|an|the)?\s*.*?\b(midfielder|forward|defender|goalkeeper|keeper|winger|striker|fullback|wingback|player|teammate|carrier|unknown)\b\s*$",
    re.IGNORECASE,
)


def is_generic_role_label(label: Any) -> bool:
    """Returns True for generic fallback strings like 'a Barcelona midfielder' or 'Player'."""
    s = str(label or "").strip()
    if not s:
        return True
    if s.lower() in ("player", "teammate", "carrier", "defender", "unknown", "none", "null"):
        return True
    if re.match(r"^(?:a|an|the)\s+", s, re.IGNORECASE):
        return True
    if re.match(r"^track\s*[:#]?\s*\w+$", s, re.IGNORECASE):
        return True
    return bool(GENERIC_ROLE_RE.match(s))


def _compact_last_name_label(player: Dict[str, Any]) -> str:
    """
    Returns compact UPPERCASE LAST NAME ONLY for identified players (e.g. 'VALVERDE',
    'CANCELO', 'TCHOUAMÉNI'). Returns '' for UNKNOWN/generic roles so only a clean
    ground ring is rendered with ZERO cluttered text pill.
    """
    raw_name = str(player.get("name") or "").strip()
    if not raw_name or is_generic_role_label(raw_name):
        return ""
    # Strip trailing shirt numbers or parenthetical hints if present
    cleaned = re.sub(r"#\d+|\([^)]*\)", "", raw_name).strip()
    parts = [p for p in cleaned.split() if p]
    if not parts:
        return ""
    # Preserve common compound surnames if last token is tiny (e.g., Jr./II)
    last = parts[-1]
    if last.upper().rstrip(".") in ("JR", "SR", "II", "III") and len(parts) >= 2:
        last = f"{parts[-2]} {last}"
    return last.upper()


def _compact_last_name_str(raw_name: Any) -> str:
    return _compact_last_name_label({"name": raw_name})


def _player_display_label(player: Dict[str, Any]) -> str:
    return _compact_last_name_label(player)


def apply_pill_cap_and_repulsion(
    actors: List[Dict[str, Any]],
    max_pills: int = 3,
    min_dy_px: float = 34.0,
    min_dx_px: float = 190.0,
    canvas_w: int = REMOTION_W,
    canvas_h: int = REMOTION_H,
) -> List[Dict[str, Any]]:
    """
    Enforces:
      - `0` generic role strings (`showPill=False` when label is empty/generic).
      - Hard cap of `<= max_pills` simultaneous text pills (carrier > receiver > presser).
      - Automatic vertical anti-overlap repulsion (`min_dy >= min_dy_px`) among visible pills.
    """
    role_priority = {"carrier": 0, "receiver": 1, "defender": 2, "presser": 3}
    indexed = list(enumerate(actors))
    indexed.sort(key=lambda pair: (role_priority.get(str(pair[1].get("role", "")), 4), pair[0]))

    pills_used = 0
    pill_boxes: List[Tuple[int, float, float]] = []  # (actor_idx, x_px, y_px)
    out = [dict(a) for a in actors]

    for orig_idx, a in indexed:
        lbl = _compact_last_name_str(a.get("label", ""))
        out[orig_idx]["label"] = lbl
        if lbl and pills_used < int(max_pills):
            out[orig_idx]["showPill"] = True
            pills_used += 1
            x_px = float(a.get("xPct", 50.0)) * 0.01 * canvas_w
            y_px = float(a.get("yPct", 50.0)) * 0.01 * canvas_h
            # Default badge anchor sits below feet for carrier, above feet for others
            anchor_y = y_px + (24.0 if str(a.get("role", "")) == "carrier" else -42.0)
            pill_boxes.append((orig_idx, x_px, anchor_y))
        else:
            out[orig_idx]["showPill"] = False
            out[orig_idx]["label"] = ""

    # Sort visible pills top-to-bottom and push overlapping pills apart vertically
    pill_boxes.sort(key=lambda t: t[2])
    placed: List[Tuple[float, float]] = []
    for orig_idx, x_px, ay in pill_boxes:
        cur_y = max(86.0, min(canvas_h - 150.0, ay))
        for px, py in placed:
            if abs(x_px - px) < min_dx_px and abs(cur_y - py) < min_dy_px:
                cur_y = min(canvas_h - 150.0, py + min_dy_px)
        # Re-check upward push if clamped at bottom
        if any(abs(x_px - px) < min_dx_px and abs(cur_y - py) < min_dy_px for px, py in placed):
            for px, py in reversed(placed):
                if abs(x_px - px) < min_dx_px and abs(cur_y - py) < min_dy_px:
                    cur_y = max(86.0, py - min_dy_px)
        placed.append((x_px, cur_y))
        base_y = float(out[orig_idx].get("yPct", 50.0)) * 0.01 * canvas_h
        out[orig_idx]["pillOffsetY"] = round(cur_y - base_y, 1)

    return out


def detect_bottom_chrome_skip_sec(
    raw_video_path: Path,
    min_skip_sec: float = 2.2,
    max_scan_sec: float = 8.0,
    step_sec: float = 0.5,
) -> float:
    """
    Auto-detects Windows Media Player / browser bottom control-bar UI chrome at the
    start of a screen-recorded clip and returns the first clean timestamp >= `min_skip_sec`.
    """
    if not raw_video_path.is_file():
        return max(min_skip_sec, 4.2)
    try:
        import cv2
    except Exception:
        return max(min_skip_sec, 4.2)

    cap = cv2.VideoCapture(str(raw_video_path))
    if not cap.isOpened():
        return max(min_skip_sec, 4.2)

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    max_t = min(max_scan_sec, max(min_skip_sec, (total_f / max(1.0, fps)) - 1.0))

    chosen = max(min_skip_sec, 4.2)
    t = min_skip_sec
    found_clean = False
    while t <= max_t + 1e-6:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        h, w = frame.shape[:2]
        # Sample bottom 10% strip (excluding bottom-right watermark)
        strip = frame[int(h * 0.90):h, int(w * 0.05):int(w * 0.95)]
        gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
        mean_v = float(np.mean(gray))
        green_ratio = float(np.mean((hsv[:, :, 0] >= 30) & (hsv[:, :, 0] <= 88) & (hsv[:, :, 1] >= 40)))
        edges = cv2.Canny(gray, 80, 180)
        edge_density = float(np.mean(edges > 0))
        # Clean pitch grass bottom strip has green turf and low UI icon edge density
        if green_ratio >= 0.45 and mean_v >= 45.0 and edge_density <= 0.045:
            chosen = t
            found_clean = True
            break
        t += step_sec
    cap.release()
    return round(chosen if found_clean else max(min_skip_sec, 4.2), 2)


def _load_dense_track_samples(
    run_dir: Path,
    keyframes: List[Dict[str, Any]],
    clip_start_abs_sec: float,
    fps: float,
    src_w: int,
    src_h: int,
) -> Dict[int, List[Tuple[float, float, float]]]:
    """
    Loads per-track `(abs_sec, foot_x_pct, foot_y_pct)` samples in 1920x1080 cover space.
    Prefers high-rate `pass12_cache.pkl` stitched tracklets when available (15fps -> smooth 30fps
    linear interpolation), falling back to `tactical_timeline.json` `keyframes_1hz`.
    """
    samples: Dict[int, List[Tuple[float, float, float]]] = {}
    cache_path = run_dir / "pass12_cache.pkl"
    report_path = run_dir / "tracking_report.json"

    if cache_path.is_file() and report_path.is_file():
        try:
            from vision_pipeline.pass3_identity_solver import _reconstruct_v12_tracks
            report = json.loads(report_path.read_text(encoding="utf-8"))
            home_short = str(report.get("teams", {}).get("home", {}).get("short") or report.get("home_short") or "BAR")
            away_short = str(report.get("teams", {}).get("away", {}).get("short") or report.get("away_short") or "REA")
            st_h, _, _ = _reconstruct_v12_tracks(cache_path, report, home_short, away_short)
            for stid, hist in st_h.items():
                rows = []
                for f_idx, bbox, _kb in hist:
                    t_abs = clip_start_abs_sec + (float(f_idx) / max(1.0, fps))
                    fx = 0.5 * (float(bbox[0]) + float(bbox[2]))
                    fy = float(bbox[3])
                    xp, yp = _cover_pct(fx, fy, src_w, src_h)
                    rows.append((t_abs, xp, yp))
                if rows:
                    rows.sort(key=lambda r: r[0])
                    samples[int(stid)] = rows
            if samples:
                logger.info("[V1] Loaded dense trajectories for %d tracks from pass12_cache.pkl", len(samples))
                return samples
        except Exception as exc:
            logger.warning("[V1] Dense track cache fallback to keyframes_1hz: %s", exc)

    # Fallback: interpolate from 1Hz keyframes
    for k in keyframes:
        t_abs = float(k.get("abs_sec", clip_start_abs_sec))
        for p in k.get("players", []):
            tid = int(p["track_id"])
            fx, fy = _foot_xy_from_player(p, src_w, src_h)
            xp, yp = _cover_pct(fx, fy, src_w, src_h)
            samples.setdefault(tid, []).append((t_abs, xp, yp))
    for tid in samples:
        samples[tid].sort(key=lambda r: r[0])
    return samples


def _interpolate_track_pct(
    track_rows: Optional[List[Tuple[float, float, float]]],
    t_abs_sec: float,
    fallback_xy: Tuple[float, float],
    max_gap_sec: float = 2.0,
) -> Tuple[float, float]:
    """Linearly interpolates `(xPct, yPct)` at `t_abs_sec` (clamped at track ends within `max_gap_sec`)."""
    if not track_rows:
        return fallback_xy
    if t_abs_sec <= track_rows[0][0]:
        return (track_rows[0][1], track_rows[0][2])
    if t_abs_sec >= track_rows[-1][0]:
        return (track_rows[-1][1], track_rows[-1][2])
    lo, hi = 0, len(track_rows) - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if track_rows[mid][0] <= t_abs_sec:
            lo = mid
        else:
            hi = mid
    t0, x0, y0 = track_rows[lo]
    t1, x1, y1 = track_rows[hi]
    if (t1 - t0) > max_gap_sec or (t1 - t0) <= 1e-6:
        return (x0, y0) if abs(t_abs_sec - t0) <= abs(t1 - t_abs_sec) else (x1, y1)
    alpha = (t_abs_sec - t0) / (t1 - t0)
    return (
        round(x0 + (x1 - x0) * alpha, 2),
        round(y0 + (y1 - y0) * alpha, 2),
    )


def _build_per_frame_trajectory(
    track_rows: Optional[List[Tuple[float, float, float]]],
    fallback_xy: Tuple[float, float],
    clip_start_abs_sec: float,
    seg_frames: int,
    fps: float,
    playback_speed: float,
    freeze_frames: int = 0,
    freeze_abs_sec: Optional[float] = None,
) -> List[List[float]]:
    """
    Produces a per-composition-frame `[[xPct, yPct], ...]` trajectory array aligned 1:1
    with rendered video playback (`freeze_frames` hold followed by `playback_speed` progression).
    """
    traj: List[List[float]] = []
    anchor_t = float(freeze_abs_sec if freeze_abs_sec is not None else clip_start_abs_sec)
    anchor_xy = _interpolate_track_pct(track_rows, anchor_t, fallback_xy)
    for f_i in range(int(seg_frames)):
        if f_i < int(freeze_frames):
            traj.append([anchor_xy[0], anchor_xy[1]])
        else:
            # `<OffthreadVideo>` runs continuously from composition frame 0, so post-freeze
            # time matches `f_i / fps * playback_speed`.
            t_abs = clip_start_abs_sec + (float(f_i) / max(1.0, float(fps))) * float(playback_speed)
            xp, yp = _interpolate_track_pct(track_rows, t_abs, anchor_xy)
            traj.append([xp, yp])
    return traj


def _find_nearest_keyframe(keyframes: List[Dict[str, Any]], target_abs_sec: float) -> Optional[Dict[str, Any]]:
    if not keyframes:
        return None
    return min(keyframes, key=lambda k: abs(float(k.get("abs_sec", 0.0)) - float(target_abs_sec)))


def _find_best_in_clip_player_sec(
    keyframes: List[Dict[str, Any]],
    player_name: str,
    fallback_abs_sec: float,
) -> float:
    low = player_name.strip().lower()
    hits = []
    for k in keyframes:
        for p in k.get("players", []):
            if low and low in str(p.get("name", "")).lower():
                nxy = p.get("norm_xy") or [0.5, 0.5]
                # Prefer mid-frame unobstructed view
                center_pen = abs(float(nxy[0]) - 0.55)
                hits.append((center_pen, float(k.get("abs_sec", fallback_abs_sec))))
    if not hits:
        return float(fallback_abs_sec)
    hits.sort(key=lambda r: r[0])
    return hits[0][1]


def _extract_speed_ramped_subclip(
    raw_video_path: Path,
    clip_start_sec: float,
    raw_dur_sec: float,
    target_out_sec: float,
    playback_speed: float,
    out_mp4: Path,
    fps: int = 30,
) -> float:
    """
    Extracts clean raw match video starting at `clip_start_sec` and warps playback speed
    via FFmpeg `setpts` (`1.4x`, `1.0x`, `0.4x`), holding last frame softly if needed so
    the output sub-clip always covers `target_out_sec` with zero black frames.
    """
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required to extract speed-ramped sub-clips.")

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    speed = max(0.25, min(2.5, float(playback_speed)))
    warped_dur = raw_dur_sec / speed
    tpad_sec = max(0.0, target_out_sec - warped_dur + 0.5)
    vf_parts = [f"setpts=PTS/{speed:.4f}", f"fps={int(fps)}"]
    if tpad_sec > 0.05:
        vf_parts.append(f"tpad=stop_mode=clone:stop_duration={tpad_sec:.3f}")
    vf_parts.append("format=yuv420p")

    cmd = [
        ffmpeg, "-y",
        "-ss", f"{max(0.0, clip_start_sec):.3f}",
        "-i", str(raw_video_path),
        "-t", f"{max(1.0, raw_dur_sec):.3f}",
        "-vf", ",".join(vf_parts),
        "-t", f"{target_out_sec:.3f}",
        "-an",
        "-c:v", "libx264", "-preset", "fast", "-crf", "19",
        "-movflags", "+faststart",
        str(out_mp4),
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0 or not out_mp4.is_file():
        raise RuntimeError(f"FFmpeg subclip failed for {out_mp4.name}: {res.stderr[-400:]}")
    return float(target_out_sec)


def _extract_sharp_freeze_jpg(
    raw_video_path: Path,
    target_frame: int,
    out_jpg: Path,
    window: int = 6,
) -> Tuple[int, float]:
    import cv2

    best_f, lap_var, best_img = select_sharpest_freeze_frame(raw_video_path, target_frame, window=window)
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    if best_img is not None:
        cv2.imwrite(str(out_jpg), best_img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    return best_f, lap_var


def _build_subtitles_from_beats(segments_meta: List[Dict[str, Any]], highlight_vocab: set[str]) -> List[Dict[str, Any]]:
    words_out: List[Dict[str, Any]] = []
    for item in segments_meta:
        text = re.sub(r"\[[^\]]+\]", "", str(item["narration_text"])).strip()
        words = text.split()
        if not words:
            continue
        start_sec = float(item["timeline_start_sec"])
        dur_sec = max(0.2, float(item["audio_duration_sec"]))
        # Weighted slightly by token length for natural speech pacing
        weights = [max(2.0, len(w.strip(".,!?:;—-"))) for w in words]
        total_w = sum(weights)
        acc = 0.0
        for w, wt in zip(words, weights):
            t0 = start_sec + (acc / total_w) * dur_sec
            acc += wt
            t1 = start_sec + (acc / total_w) * dur_sec
            cw = w.strip(".,!?:;\"'()[]—-").upper()
            words_out.append({
                "word": w.upper(),
                "startMs": int(round(t0 * 1000.0)),
                "endMs": int(round(t1 * 1000.0)),
                "highlight": cw in highlight_vocab,
            })
    return words_out


def build_director_v2_remotion_payload(
    run_dir: Path,
    raw_video_path: Path,
    docker_renders_dir: Path = DEFAULT_DOCKER_RENDERS_DIR,
    asset_base_url: str = DEFAULT_ASSET_BASE_URL,
    extract_media: bool = True,
) -> Dict[str, Any]:
    """
    Generates the complete B5 `director_mode` Remotion payload + clean speed-ramped
    sub-clips, sharpest freeze images, and copied Kokoro WAV assets in `docker_renders_dir`.
    """
    validate_raw_video_input(str(raw_video_path))
    run_dir = Path(run_dir)
    raw_video_path = Path(raw_video_path)
    docker_renders_dir = Path(docker_renders_dir)

    storyboard = json.loads((run_dir / "director_storyboard.json").read_text(encoding="utf-8"))
    enriched = json.loads((run_dir / "tactical_analysis_enriched.json").read_text(encoding="utf-8"))
    dossier = json.loads((run_dir / "match_dossier.json").read_text(encoding="utf-8"))
    timeline = json.loads((run_dir / "tactical_timeline.json").read_text(encoding="utf-8"))

    meta = timeline["metadata"]
    fps = int(round(float(meta.get("fps", 30.0))))
    src_w = int(meta["resolution"]["width"])
    src_h = int(meta["resolution"]["height"])
    clip_start_abs_sec = float(meta["match_clock_range"]["start_sec"])
    clip_end_abs_sec = float(meta["match_clock_range"]["end_sec"])
    clip_total_sec = max(1.0, clip_end_abs_sec - clip_start_abs_sec)

    keyframes = timeline.get("keyframes_1hz", []) or []
    pressing_list = enriched.get("pressing_analysis", []) or []
    pass_nets = enriched.get("passing_networks", []) or []
    ghosts = enriched.get("counterfactual_ghosts", []) or []
    profiles = dossier.get("player_profiles", {}) or {}

    # Load dense per-frame player trajectories (pass12_cache.pkl -> fallback keyframes_1hz)
    dense_samples = _load_dense_track_samples(run_dir, keyframes, clip_start_abs_sec, float(fps), src_w, src_h)
    clean_start_local_sec = (
        detect_bottom_chrome_skip_sec(raw_video_path, min_skip_sec=2.2)
        if extract_media
        else 4.2
    )
    logger.info("[V1] Bottom chrome skip timestamp: %.2fs", clean_start_local_sec)

    assets_clips = docker_renders_dir / "assets" / "clips"
    assets_frames = docker_renders_dir / "assets" / "frames"
    assets_audio = docker_renders_dir / "assets" / "audio" / "director_v2"
    if extract_media:
        for d in (assets_clips, assets_frames, assets_audio):
            d.mkdir(parents=True, exist_ok=True)

    beats = storyboard.get("beats", [])
    total_beats = len(beats)
    segments: List[Dict[str, Any]] = []
    sub_meta: List[Dict[str, Any]] = []
    timeline_cursor_sec = 0.0

    # Vocabulary for highlighted caption keywords
    highlight_vocab = {
        "PRESS", "COUNTER-PRESS", "TRIGGER", "SPACE", "LANE", "OPEN", "GHOST", "SHIFT",
        "99", "99%", "0%", "86", "86%", "PERCENT", "LONG", "BALL", "METERS", "COLLAPSES",
        "BARCELONA", "MADRID", "VALVERDE", "TCHOUAMÉNI", "DIOMANDE", "CANCELO", "HUIJSEN",
    }

    preflight_issues: List[str] = []

    for idx, beat in enumerate(beats, 1):
        bid = str(beat["beat_id"])
        mode = str(beat.get("playback_mode", "normal_1.0x"))
        layers = list(beat.get("visual_layers", []) or [])
        narr = str(beat.get("narration_text", ""))
        focus = beat.get("focus_entities") or {}
        clock = str(beat.get("clock", "11:00"))
        t_abs_sec = float(beat.get("t_sec", clip_start_abs_sec))

        # Check jargon invariant upfront
        j_hits = find_jargon_violations(narr)
        if j_hits:
            preflight_issues.append(f"{bid}: jargon={j_hits}")

        # Exact audio-locked duration (never truncate Kokoro TTS!)
        wav_src = Path(str(beat.get("audio_wav_path", "")))
        aud_sec = float(beat.get("audio_duration_sec", 0.0))
        seg_sec = float(beat.get("segment_duration_sec", 0.0))
        if seg_sec < aud_sec + 0.30:
            seg_sec = aud_sec + 0.45
        seg_frames = int(math.ceil(seg_sec * fps))
        seg_sec_exact = seg_frames / float(fps)

        if seg_sec_exact < aud_sec + 0.30:
            preflight_issues.append(f"{bid}: seg_dur {seg_sec_exact:.3f} < wav {aud_sec:.3f} + 0.30")

        # Resolve playback speed & freeze cap (<= 4.5s ONLY with active graphic)
        if mode == "speed_1.4x":
            video_speed = 1.4
            freeze_frames = 0
        elif mode == "slowmo_0.4x":
            video_speed = 0.40
            # Brief <= 4.4s anchor freeze for pass_network so rings lock pixel-exact onto cleats before slow-mo rolls
            freeze_frames = int(round(4.4 * fps)) if "pass_network" in layers else 0
        elif mode == "freeze":
            video_speed = 0.40
            f_cap = min(4.5, float(beat.get("freeze_max_sec", 4.2)))
            freeze_frames = int(round(f_cap * fps)) if layers else 0
            if freeze_frames > int(round(4.5 * fps)):
                preflight_issues.append(f"{bid}: freeze exceeds 4.5s")
        else:
            video_speed = 1.0
            freeze_frames = 0

        # Map beat timestamp safely inside our clean raw video [clip_start_abs_sec, clip_end_abs_sec]
        if t_abs_sec < clip_start_abs_sec or t_abs_sec > clip_end_abs_sec - 2.0:
            p_name = str(focus.get("player_name", ""))
            if p_name:
                t_abs_sec = _find_best_in_clip_player_sec(keyframes, p_name, clip_start_abs_sec + 60.0)
            else:
                t_abs_sec = clip_start_abs_sec + 5.0

        local_target_sec = max(0.0, min(clip_total_sec - 3.0, t_abs_sec - clip_start_abs_sec))
        raw_need_sec = min(clip_total_sec - local_target_sec, max(4.0, seg_sec_exact * video_speed + 0.6))
        if mode == "speed_1.4x":
            # Skip raw Media Player overlay bar using auto-detected clean timestamp (>= 2.2s)
            clip_start_local = max(clean_start_local_sec, local_target_sec - 0.5)
            local_target_sec = clip_start_local + 1.0
            raw_need_sec = min(clip_total_sec - clip_start_local, max(8.0, seg_sec_exact * 1.4))
        elif mode == "normal_1.0x":
            # Frame player cleanly mid-shot
            clip_start_local = max(0.0, min(clip_total_sec - 12.0, local_target_sec - 2.0))
            raw_need_sec = min(clip_total_sec - clip_start_local, seg_sec_exact)
        else:
            clip_start_local = local_target_sec
            raw_need_sec = min(clip_total_sec - clip_start_local, max(5.0, seg_sec_exact * video_speed + 0.8))

        kf = _find_nearest_keyframe(keyframes, clip_start_abs_sec + local_target_sec) or {"players": []}
        p_by_tid = {int(p["track_id"]): p for p in kf.get("players", [])}
        clip_abs_start = clip_start_abs_sec + clip_start_local
        anchor_abs_sec = clip_start_abs_sec + local_target_sec

        def _attach_actor(
            tid: int,
            xp: float,
            yp: float,
            raw_label: Any,
            shirt_no: Optional[int],
            color: str,
            role: str,
        ) -> Dict[str, Any]:
            lbl = _compact_last_name_str(raw_label)
            t_rows = dense_samples.get(int(tid))
            traj = _build_per_frame_trajectory(
                track_rows=t_rows,
                fallback_xy=(xp, yp),
                clip_start_abs_sec=clip_abs_start,
                seg_frames=seg_frames,
                fps=float(fps),
                playback_speed=video_speed,
                freeze_frames=freeze_frames,
                freeze_abs_sec=anchor_abs_sec,
            )
            return {
                "trackId": int(tid),
                "xPct": xp,
                "yPct": yp,
                "label": lbl,
                "showPill": bool(lbl),
                "shirtNo": shirt_no,
                "color": color,
                "role": role,
                "trajectory": traj,
            }

        # Build typed overlay specs strictly from enriched math + dossier
        spotlight_actors: List[Dict[str, Any]] = []
        press_zone: Optional[Dict[str, Any]] = None
        pass_network: Optional[Dict[str, Any]] = None
        ghost_sim: Optional[Dict[str, Any]] = None
        stat_card: Optional[Dict[str, Any]] = None
        zoom_target: Optional[Dict[str, Any]] = None

        if "spotlight" in layers and "pass_network" not in layers and "ghost_simulation" not in layers:
            # Beat 1 (setup) or Beat 2 (press)
            if "press_zone" in layers:
                press_ev = next((p for p in pressing_list if p.get("clock") == clock), pressing_list[0] if pressing_list else None)
                if press_ev:
                    c_tid = int(press_ev["carrier_track_id"])
                    c_team = str(press_ev["carrier_team"])
                    c_p = p_by_tid.get(c_tid)
                    if c_p:
                        cx, cy = _foot_xy_from_player(c_p, src_w, src_h)
                        cxp, cyp = _cover_pct(cx, cy, src_w, src_h)
                        c_lbl = _player_display_label(c_p)
                        c_sno = _safe_shirt_no(c_p.get("shirt_no"))
                        spotlight_actors.append(_attach_actor(c_tid, cxp, cyp, c_lbl, c_sno, "#38BDF8", "carrier"))
                        zoom_target = {"xPct": cxp, "yPct": cyp, "maxScale": 1.07}

                        # Strictly enforce pressing_team != carrier_team & ZERO REF
                        press_defs = []
                        for d_dyn in press_ev.get("defender_dynamics", [])[:4]:
                            dtid = int(d_dyn["track_id"])
                            dp = p_by_tid.get(dtid)
                            if not dp:
                                continue
                            dteam = str(dp.get("team", "")).upper()
                            if dteam == c_team.upper() or dteam in ("REF", "REFEREE", ""):
                                preflight_issues.append(f"{bid}: invalid presser team {dteam} vs {c_team}")
                                continue
                            dx, dy = _foot_xy_from_player(dp, src_w, src_h)
                            dxp, dyp = _cover_pct(dx, dy, src_w, src_h)
                            d_item = _attach_actor(
                                dtid,
                                dxp,
                                dyp,
                                _player_display_label(dp),
                                _safe_shirt_no(dp.get("shirt_no")),
                                "#EF4444",
                                "presser",
                            )
                            press_defs.append(d_item)
                            spotlight_actors.append(d_item)

                        spotlight_actors = apply_pill_cap_and_repulsion(spotlight_actors, max_pills=3, min_dy_px=34.0)
                        if press_defs:
                            poly = [[d["xPct"], d["yPct"]] for d in press_defs]
                            press_zone = {
                                "carrierXPct": cxp,
                                "carrierYPct": cyp,
                                "carrierLabel": c_lbl,
                                "carrierShirtNo": c_sno,
                                "defenders": apply_pill_cap_and_repulsion(press_defs, max_pills=2, min_dy_px=34.0),
                                "polygonPct": poly if len(poly) >= 3 else None,
                                "pressLabel": str(press_ev.get("press_label", "COUNTER-PRESS")),
                            }
            else:
                # Setup beat: spotlight active carrier + nearest named teammate (per-frame tracked!)
                cand_ball = kf.get("ball_xy")
                cands = [p for p in kf.get("players", []) if str(p.get("team", "")).upper() not in ("REF", "REFEREE", "")]
                # Prefer named players close to the ball for clean visual labels
                if cand_ball and cands:
                    cands.sort(key=lambda p: (
                        0 if _compact_last_name_label(p) else 1,
                        (float(p["norm_xy"][0]) * src_w - cand_ball[0]) ** 2 + (float(p["norm_xy"][1]) * src_h - cand_ball[1]) ** 2,
                    ))
                else:
                    cands.sort(key=lambda p: 0 if _compact_last_name_label(p) else 1)
                for p in cands[:2]:
                    px, py = _foot_xy_from_player(p, src_w, src_h)
                    pxp, pyp = _cover_pct(px, py, src_w, src_h)
                    role_str = "carrier" if len(spotlight_actors) == 0 else "receiver"
                    col_str = "#38BDF8" if role_str == "carrier" else "#F59E0B"
                    spotlight_actors.append(_attach_actor(
                        int(p["track_id"]), pxp, pyp, _player_display_label(p),
                        _safe_shirt_no(p.get("shirt_no")), col_str, role_str,
                    ))
                spotlight_actors = apply_pill_cap_and_repulsion(spotlight_actors, max_pills=3, min_dy_px=34.0)

        if "pass_network" in layers:
            pn = next((x for x in pass_nets if x.get("clock") == clock and x.get("moment_type") != "periodic_snapshot"), None)
            if not pn:
                pn = next((x for x in pass_nets if x.get("clock") == clock), pass_nets[0] if pass_nets else None)
            if pn:
                ctid = int(pn["carrier_track_id"])
                cp = p_by_tid.get(ctid)
                if cp:
                    cx, cy = _foot_xy_from_player(cp, src_w, src_h)
                else:
                    opt0 = (pn.get("top_options") or [{}])[0]
                    sc = opt0.get("from_screen_xy") or [src_w * 0.5, src_h * 0.5]
                    cx, cy = float(sc[0]), float(sc[1])
                cxp, cyp = _cover_pct(cx, cy, src_w, src_h)
                opts_out = []
                for opt in pn.get("top_options", [])[:3]:
                    rtid = int(opt["receiver_track_id"])
                    rp = p_by_tid.get(rtid)
                    if rp:
                        rx, ry = _foot_xy_from_player(rp, src_w, src_h)
                    else:
                        sc_to = opt.get("to_screen_xy") or [src_w * 0.6, src_h * 0.5]
                        rx, ry = float(sc_to[0]), float(sc_to[1])
                    rxp, ryp = _cover_pct(rx, ry, src_w, src_h)
                    opts_out.append({
                        "xPct": rxp,
                        "yPct": ryp,
                        "label": _compact_last_name_str(opt.get("receiver_label")),
                        "opennessPct": int(opt.get("openness_pct", 50)),
                        "distanceM": float(opt.get("pass_distance_m", 0.0)),
                        "shirtNo": _safe_shirt_no(opt.get("receiver_shirt_no")),
                        "tier": str(opt.get("receiver_tier", "")),
                    })
                pass_network = {
                    "carrier": {
                        "xPct": cxp,
                        "yPct": cyp,
                        "label": _compact_last_name_str(pn.get("carrier_label")),
                        "shirtNo": _safe_shirt_no(cp.get("shirt_no") if cp else None),
                    },
                    "options": opts_out,
                    "title": f"PASSING-LANE OPENNESS · {clock}",
                }

        if "ghost_simulation" in layers:
            gh = next((g for g in ghosts if g.get("clock") == clock), ghosts[0] if ghosts else None)
            if gh:
                dp = p_by_tid.get(int(gh["defender_track_id"]))
                cp = p_by_tid.get(int(gh["carrier_track_id"]))
                tp = p_by_tid.get(int(gh["target_track_id"]))

                s_raw = gh.get("start_screen_xy") or [src_w * 0.47, src_h * 0.48]
                g_raw = gh.get("ghost_screen_xy") or [src_w * 0.52, src_h * 0.51]
                dx_shift = float(g_raw[0]) - float(s_raw[0])
                dy_shift = float(g_raw[1]) - float(s_raw[1])

                if dp:
                    dsx, dsy = _foot_xy_from_player(dp, src_w, src_h)
                else:
                    dsx, dsy = float(s_raw[0]), float(s_raw[1])
                dgx, dgy = dsx + dx_shift, dsy + dy_shift

                if cp:
                    lx1, ly1 = _foot_xy_from_player(cp, src_w, src_h)
                else:
                    lx1, ly1 = float(src_w * 0.51), float(src_h * 0.54)
                if tp:
                    lx2, ly2 = _foot_xy_from_player(tp, src_w, src_h)
                else:
                    lx2, ly2 = float(src_w * 0.59), float(src_h * 0.61)

                sxp, syp = _cover_pct(dsx, dsy, src_w, src_h)
                gxp, gyp = _cover_pct(dgx, dgy, src_w, src_h)
                l1xp, l1yp = _cover_pct(lx1, ly1, src_w, src_h)
                l2xp, l2yp = _cover_pct(lx2, ly2, src_w, src_h)

                ghost_sim = {
                    "defender": {
                        "label": _compact_last_name_str(gh.get("defender_label")),
                        "shirtNo": _safe_shirt_no(gh.get("defender_shirt_no")),
                        "startXPct": sxp,
                        "startYPct": syp,
                        "ghostXPct": gxp,
                        "ghostYPct": gyp,
                        "shiftMeters": float(gh.get("shift_distance_m", 3.5)),
                    },
                    "lane": {
                        "fromXPct": l1xp,
                        "fromYPct": l1yp,
                        "toXPct": l2xp,
                        "toYPct": l2yp,
                        "carrierLabel": _compact_last_name_str(gh.get("carrier_label")),
                        "targetLabel": _compact_last_name_str(gh.get("target_label")),
                        "probBefore": int(gh.get("lane_prob_before", 90)),
                        "probAfter": int(gh.get("lane_prob_after", 10)),
                    },
                }
                zoom_target = {"xPct": round((l1xp + l2xp) * 0.5, 2), "yPct": round((l1yp + l2yp) * 0.5, 2), "maxScale": 1.08}

        if "stat_card" in layers or "heatmap_card" in layers:
            p_name = str(focus.get("player_name", ""))
            prof = next(
                (v for v in profiles.values() if p_name.lower() and p_name.lower() in str(v.get("name", "")).lower()),
                None,
            )
            if not prof and profiles:
                prof = max(profiles.values(), key=lambda v: int(v.get("long_balls_lost", 0)))
            if prof:
                lb_lost = int(prof.get("long_balls_lost", 0))
                lb_att = int(prof.get("long_balls_attempted", 0))
                lb_pct = int(round(float(prof.get("long_ball_loss_pct", 0.0))))
                stat_card = {
                    "playerName": str(prof.get("name", p_name)),
                    "teamName": str(prof.get("team_name", "")),
                    "shirtNo": _safe_shirt_no(prof.get("shirt_no")),
                    "position": str(prof.get("position", "")),
                    "headlineStatLabel": "LONG BALLS LOST",
                    "headlineStatValue": f"{lb_lost}/{lb_att} ({lb_pct}%)",
                    "secondaryStats": [
                        {"label": "PASS ACC", "value": f"{float(prof.get('pass_accuracy_pct', 0.0)):.0f}%"},
                        {"label": "TURNOVERS", "value": str(int(prof.get("turnovers", 0)))},
                        {"label": "RECOVERIES", "value": str(int(prof.get("pressing_recoveries", 0)))},
                    ],
                    "heatmap12x8": prof.get("heatmap_12x8"),
                    "passMap": [
                        {
                            "x": pm["x"],
                            "y": pm["y"],
                            "endX": pm["endX"],
                            "endY": pm["endY"],
                            "outcome": pm["outcome"],
                            "isLongBall": bool(pm.get("is_long_ball")),
                            "isProgressive": bool(pm.get("is_progressive")),
                        }
                        for pm in (prof.get("pass_map") or [])
                    ],
                    "mode": "both",
                    "accentColor": "#38BDF8",
                }
                # Subtle ring on the featured player inside the clean raw receipt shot
                hui_match = next(
                    (p for p in kf.get("players", []) if prof.get("name", "").lower() in str(p.get("name", "")).lower()),
                    None,
                )
                if hui_match:
                    hx, hy = _foot_xy_from_player(hui_match, src_w, src_h)
                    hxp, hyp = _cover_pct(hx, hy, src_w, src_h)
                    spotlight_actors.append(_attach_actor(
                        int(hui_match["track_id"]),
                        hxp,
                        hyp,
                        _compact_last_name_str(prof.get("name")),
                        _safe_shirt_no(prof.get("shirt_no")),
                        "#38BDF8",
                        "carrier",
                    ))
                    spotlight_actors = apply_pill_cap_and_repulsion(spotlight_actors, max_pills=3, min_dy_px=34.0)

        # Extract clean raw video media, sharpest freeze JPG, and copy Kokoro WAV
        clip_name = f"b5_{bid}.mp4"
        freeze_name = f"b5_{bid}_freeze.jpg"
        audio_name = f"b5_{bid}.wav"
        freeze_url = None
        if extract_media:
            _extract_speed_ramped_subclip(
                raw_video_path=raw_video_path,
                clip_start_sec=clip_start_local,
                raw_dur_sec=raw_need_sec,
                target_out_sec=seg_sec_exact + 0.35,
                playback_speed=video_speed,
                out_mp4=assets_clips / clip_name,
                fps=fps,
            )
            if mode == "freeze" or "pass_network" in layers:
                target_f = int(round(local_target_sec * fps))
                best_f, lap_v = _extract_sharp_freeze_jpg(raw_video_path, target_f, assets_frames / freeze_name, window=6)
                logger.info("[B5] %s sharpest freeze f=%d (Laplacian=%.1f)", bid, best_f, lap_v)
                freeze_url = f"{asset_base_url}/frames/{freeze_name}"
            if wav_src.is_file():
                shutil.copy2(wav_src, assets_audio / audio_name)
        elif mode == "freeze" or "pass_network" in layers:
            freeze_url = f"{asset_base_url}/frames/{freeze_name}"

        director_data: Dict[str, Any] = {
            "beatId": bid,
            "beatIndex": idx,
            "totalBeats": total_beats,
            "title": str(beat.get("title", "")),
            "clock": clock,
            "playbackMode": mode,
            "statBacking": str(beat.get("stat_backing", "")),
            "videoUrl": f"{asset_base_url}/clips/{clip_name}",
            "freezeFrameUrl": freeze_url,
            "freezeFrames": freeze_frames,
            "durationInFrames": seg_frames,
            "audioUrl": f"{asset_base_url}/audio/director_v2/{audio_name}",
            "visualLayers": layers,
            "chapterBannerPosition": "top-center",
            "chapterBannerDurationSec": 2.5,
            "zoomTarget": zoom_target,
            "spotlightActors": spotlight_actors,
            "pressZone": press_zone,
            "passNetwork": pass_network,
            "ghostSimulation": ghost_sim,
            "statAndMapCard": stat_card,
        }

        segments.append({
            "id": bid,
            "type": "clip",
            "url": f"{asset_base_url}/clips/{clip_name}",
            "videoUrl": f"{asset_base_url}/clips/{clip_name}",
            "startTime": round(timeline_cursor_sec, 4),
            "duration": round(seg_sec_exact, 4),
            "durationInFrames": seg_frames,
            "duration_frames": seg_frames,
            "freeze_frames": freeze_frames,
            "freezeFrames": freeze_frames,
            "title": str(beat.get("title", "")),
            "director_mode": True,
            "director_data": director_data,
        })
        sub_meta.append({
            "narration_text": narr,
            "timeline_start_sec": timeline_cursor_sec,
            "audio_duration_sec": aud_sec,
        })
        timeline_cursor_sec += seg_sec_exact

    subtitles = _build_subtitles_from_beats(sub_meta, highlight_vocab)

    payload = {
        "title": str(storyboard.get("headline", "TACTICAL BREAKDOWN")),
        "homeTeam": str(meta["home_team"]["name"]),
        "awayTeam": str(meta["away_team"]["name"]),
        "score": "LIVE",
        "segments": segments,
        "subtitles": subtitles,
        "durationInSeconds": round(timeline_cursor_sec, 2),
        "compositionId": "TacticalMasterclass",
        "metadata": {
            "engine": "director_b5_v2",
            "raw_video_path": str(raw_video_path),
            "beats_count": len(segments),
            "total_duration_sec": round(timeline_cursor_sec, 2),
            "preflight_issues": preflight_issues,
        },
    }

    out_json = run_dir / "remotion_director_v2_payload.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(
        "[B5] Saved %s (%d beats, %.2fs, %d captions, preflight_issues=%d)",
        out_json,
        len(segments),
        timeline_cursor_sec,
        len(subtitles),
        len(preflight_issues),
    )
    return payload
