#!/usr/bin/env python3
"""
Milestone L5: Zero-Touch Full-Match Daily Factory (`scripts/run_daily_match_factory.py`).

Single-command end-to-end LE COACH tactical documentary factory:
  1. `rich_dossier`: Mines full 90-min WhoScored JSON into `rich_match_dossier.json` (L1).
  2. `selective_slice`: Data-First selective slicing via `scene_cut_guard.py` — scans & slices
     ONLY the top 4–6 continuous cut-free tactical windows (~15x faster than tracking 90 mins).
  3. `tracking_and_math`: Runs Pass 1–4 tracking (or reuses cached `tactical_timeline.json`)
     and pure-NumPy 8-lens spatial math (`tactical_analysis_enriched.json`).
  4. `director_and_audio`: Runs LE COACH 4-Beat Pedagogical Director (`le_coach_documentary.json`),
     phonetic Kokoro TTS (`configs/pronunciation_overrides.json`), and programmatic SFX bank.
  5. `render_and_master`: Builds Remotion payload, enforces preflight audit, renders 1080p MP4,
     masters audio with timed SFX + `-14 LUFS` `loudnorm`, and exports `<= 12 MB` 720p preview.
  6. `publish_pack`: Generates `publish_pack.json` (SEO title, timestamped YouTube chapters,
     stat-backed description, binary debate CTA) + `thumbnail_best.jpg` (`1920x1080` sharpest
     zoomed freeze frame).

Crash-resumable via `checkpoint_state.json` inside `--out` (skips completed stages on re-run).
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_director_v2_breakdown import export_preview_with_audio, run_preflight_audit
from scripts.run_tactical_breakdown import _dispatch_and_poll_remotion, ensure_local_docker_services
from vision_pipeline.audio_mastering import (
    DEFAULT_SFX_DIR,
    ensure_tactical_sfx_bank,
    master_final_video_audio,
)
from vision_pipeline.director_remotion_builder import (
    build_director_v2_remotion_payload,
    clamp_zoom_centroid,
    compute_pacing_audit,
)
from vision_pipeline.fullmatch_documentary_builder import (
    build_fullmatch_remotion_payload,
    generate_fullmatch_documentary,
)
from vision_pipeline.match_story_finder import (
    export_match_tactical_dna,
    export_rich_match_dossier,
    scan_uncut_wide_shot,
)
from vision_pipeline.tactical_detectors import analyze_match_tactics
from vision_pipeline.tactical_director import generate_le_coach_documentary, synthesize_storyboard_audio
from vision_pipeline.tactical_event_timeline import export_tactical_event_timeline
from vision_pipeline.tactical_math_engine import enforce_non_overlapping_clip_windows, enrich_tactical_timeline
from vision_pipeline.timeline_to_remotion_adapter import DEFAULT_DOCKER_RENDERS_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("run_daily_match_factory")


def _fmt_yt_ts(sec: float) -> str:
    s = max(0, int(round(sec)))
    return f"{s // 60:02d}:{s % 60:02d}"


def load_checkpoint(out_dir: Path) -> Dict[str, Any]:
    cp_path = Path(out_dir) / "checkpoint_state.json"
    if cp_path.is_file():
        try:
            data = json.loads(cp_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {"completed_stages": [], "artifacts": {}, "updated_at": None}


def save_checkpoint(out_dir: Path, state: Dict[str, Any], stage: str, artifacts: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    completed = list(state.get("completed_stages") or [])
    if stage not in completed:
        completed.append(stage)
    state["completed_stages"] = completed
    if artifacts:
        state.setdefault("artifacts", {}).update(artifacts)
    state["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    cp_path = out_dir / "checkpoint_state.json"
    cp_path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    return state


def select_and_slice_tactical_windows(
    video_path: Path,
    rich_dossier: Dict[str, Any],
    slices_dir: Path,
    video_start_sec: float = 0.0,
    max_windows: int = 5,
    min_turf_ratio: float = 0.35,
    extract_files: bool = True,
    match_dna: Optional[Dict[str, Any]] = None,
    half1_offset_sec: Optional[float] = None,
    half2_offset_sec: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Data-First Selective Slicing: inspects candidate tactical story/climax windows
    (preferring `match_dna["climax_windows"]` when provided so goals & saves are selected!)
    with `scan_uncut_wide_shot()`, maps WhoScored match clocks via per-half broadcast offsets,
    enforces strict chronological non-overlapping frame bounds, and slices ONLY the verified
    continuous windows (~15x faster than tracking an entire 90-minute match on CPU).
    """
    video_path = Path(video_path)
    slices_dir = Path(slices_dir)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video for selective slicing: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    vid_dur_sec = total_f / max(1.0, fps)
    cap.release()

    def _to_video_sec(match_sec: float, period: int) -> float:
        if half1_offset_sec is not None or half2_offset_sec is not None:
            if int(period) >= 2 and half2_offset_sec is not None:
                return float(match_sec) + float(half2_offset_sec)
            if half1_offset_sec is not None:
                return float(match_sec) + float(half1_offset_sec)
        return float(match_sec) - float(video_start_sec)

    candidates: List[Dict[str, Any]] = []
    source_items = (
        list(match_dna.get("climax_windows") or [])
        if isinstance(match_dna, dict) and match_dna.get("climax_windows")
        else list(rich_dossier.get("top_stories") or [])
    )

    for st in source_items:
        is_dna = "t_setup" in st and "t_climax" in st
        period = int(st.get("period", 1) or 1)
        m0 = float(st["t_setup"] - 8.0) if is_dna else float(st.get("start_sec", 0.0))
        m1 = float(st["t_climax"] + 12.0) if is_dna else float(st.get("end_sec", 0.0))
        if m1 <= m0:
            continue
        rel0 = _to_video_sec(m0, period)
        rel1 = _to_video_sec(m1, period)
        if rel1 <= 2.0 or rel0 >= vid_dur_sec - 2.0:
            continue
        rel0 = max(0.0, rel0)
        rel1 = min(vid_dur_sec, rel1)
        if rel1 - rel0 < 5.0:
            continue
        chk = scan_uncut_wide_shot(video_path, rel0, rel1, min_turf_ratio=min_turf_ratio, sample_step=6, min_keep_sec=5.0)
        if not chk.get("is_clean_uncut"):
            continue
        ts0 = float(chk.get("trimmed_start_sec", rel0))
        ts1 = float(chk.get("trimmed_end_sec", rel1))
        candidates.append({
            "story_id": st.get("window_id") or st.get("story_id"),
            "arc_title": st.get("headline") or st.get("arc_title"),
            "consequence_type": st.get("consequence_type"),
            "period": period,
            "clock_range": st.get("clock_range"),
            "score": float(st.get("total_score", st.get("score", 0.0))),
            "start_frame": int(round(ts0 * fps)),
            "end_frame": int(round(ts1 * fps)),
            "abs_start_sec": round(m0, 2),
            "abs_end_sec": round(m1, 2),
            "shot_check": chk,
        })

    # Fallback when working with a short pre-clipped video that didn't hit multiple 90-min windows
    if not candidates and vid_dur_sec >= 5.0:
        chk = scan_uncut_wide_shot(video_path, 0.0, vid_dur_sec, min_turf_ratio=min_turf_ratio, sample_step=3, min_keep_sec=3.0)
        ts0 = float(chk.get("trimmed_start_sec", 0.0))
        ts1 = float(chk.get("trimmed_end_sec", vid_dur_sec))
        candidates.append({
            "story_id": "window_01_full_clip",
            "arc_title": "Primary Continuous Wide Shot",
            "score": 100.0,
            "start_frame": int(round(ts0 * fps)),
            "end_frame": int(round(ts1 * fps)),
            "abs_start_sec": round(float(video_start_sec) + ts0, 2),
            "abs_end_sec": round(float(video_start_sec) + ts1, 2),
            "shot_check": chk,
        })

    # Keep top-N ranked, then sort chronologically and enforce strict non-overlapping frame bounds
    candidates.sort(key=lambda c: -c["score"])
    selected = enforce_non_overlapping_clip_windows(
        candidates[: max(1, int(max_windows))],
        min_frame=0,
        max_frame=max(30, total_f - 1),
        min_window_frames=max(15, int(round(2.0 * fps))),
    )

    ffmpeg = shutil.which("ffmpeg")
    if extract_files and ffmpeg:
        slices_dir.mkdir(parents=True, exist_ok=True)

    total_sliced_sec = 0.0
    for idx, win in enumerate(selected, 1):
        s_sec = win["start_frame"] / max(1.0, fps)
        e_sec = win["end_frame"] / max(1.0, fps)
        dur = max(0.5, e_sec - s_sec)
        total_sliced_sec += dur
        win["rel_start_sec"] = round(s_sec, 2)
        win["rel_end_sec"] = round(e_sec, 2)
        win["duration_sec"] = round(dur, 2)
        slice_mp4 = slices_dir / f"slice_{idx:02d}_{win.get('story_id', 'win')}.mp4"
        if extract_files and ffmpeg:
            cmd = [
                ffmpeg, "-y",
                "-ss", f"{s_sec:.3f}",
                "-i", str(video_path),
                "-t", f"{dur:.3f}",
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18",
                "-an",
                str(slice_mp4),
            ]
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            win["slice_path"] = str(slice_mp4) if (res.returncode == 0 and slice_mp4.is_file()) else None
        else:
            win["slice_path"] = None

    speedup = round(vid_dur_sec / max(1.0, total_sliced_sec), 2)
    return {
        "video_duration_sec": round(vid_dur_sec, 2),
        "fps": round(fps, 2),
        "selected_count": len(selected),
        "total_sliced_sec": round(total_sliced_sec, 2),
        "estimated_cpu_speedup_x": speedup,
        "windows": selected,
    }


def track_sliced_climax_windows(
    slice_info: Dict[str, Any],
    events_json_path: Path,
    out_dir: Path,
    ball_json_path: Optional[Path] = None,
    stride: int = 2,
) -> Dict[str, Any]:
    """
    True Data-First, Track-Last Stage 3 runner:
    Executes `scripts/run_match_pipeline.py --skip-video` + 8-lens math + A1 event timeline
    + U1 5-detector engine ONLY on each pre-sliced clean climax `.mp4` window (never on the
    full 90-120 min broadcast). Crash-resumable per slice.
    """
    out_dir = Path(out_dir)
    tracks_root = out_dir / "slice_tracks"
    tracks_root.mkdir(parents=True, exist_ok=True)
    tracked_windows: List[Dict[str, Any]] = []

    for idx, win in enumerate(slice_info.get("windows") or [], 1):
        sp = win.get("slice_path")
        if not sp or not Path(sp).is_file():
            continue
        w_dir = tracks_root / f"slice_{idx:02d}_{win.get('story_id', 'win')}"
        w_dir.mkdir(parents=True, exist_ok=True)
        w_tl = w_dir / "tactical_timeline.json"
        w_en = w_dir / "tactical_analysis_enriched.json"
        w_et = w_dir / "tactical_event_timeline.json"
        w_det = w_dir / "universal_tactical_detections.json"

        if not w_tl.is_file():
            cmd = [
                sys.executable,
                str(REPO_ROOT / "scripts" / "run_match_pipeline.py"),
                "--video", str(sp),
                "--whoscored", str(events_json_path),
                "--out", str(w_dir),
                "--start-sec", str(float(win.get("abs_start_sec", 0.0))),
                "--stride", str(int(stride)),
                "--skip-video",
            ]
            if ball_json_path and Path(ball_json_path).is_file():
                cmd.extend(["--ball-json", str(ball_json_path)])
            logger.info("[Stage 3 Slice %d] Tracking %s (%.1fs, match %s)", idx, Path(sp).name, float(win.get("duration_sec", 0.0)), win.get("clock_range"))
            subprocess.run(cmd, check=True)
        if w_tl.is_file():
            if not w_en.is_file():
                enrich_tactical_timeline(w_tl, out_path=w_en)
            if not w_et.is_file():
                export_tactical_event_timeline(w_tl, out_path=w_et)
            if not w_det.is_file():
                analyze_match_tactics(json.loads(w_tl.read_text(encoding="utf-8")), out_path=w_det)
        tracked_windows.append({
            **win,
            "track_dir": str(w_dir),
            "tactical_timeline": str(w_tl) if w_tl.is_file() else None,
            "tactical_analysis_enriched": str(w_en) if w_en.is_file() else None,
            "tactical_event_timeline": str(w_et) if w_et.is_file() else None,
            "universal_tactical_detections": str(w_det) if w_det.is_file() else None,
        })

    manifest = {
        "tracked_count": len(tracked_windows),
        "total_tracked_sec": round(sum(float(w.get("duration_sec", 0.0)) for w in tracked_windows), 2),
        "estimated_cpu_speedup_x": slice_info.get("estimated_cpu_speedup_x"),
        "windows": tracked_windows,
    }
    manifest_p = out_dir / "slice_tracking_manifest.json"
    manifest_p.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def generate_publish_pack(
    rich_dossier: Dict[str, Any],
    storyboard: Dict[str, Any],
    payload: Dict[str, Any],
    out_path: Path,
) -> Dict[str, Any]:
    """
    Auto-generates `publish_pack.json`: SEO YouTube title, exact timestamped chapters,
    stat-grounded description, keywords, and the binary audience debate CTA.
    """
    ts = rich_dossier.get("team_summary") or storyboard.get("team_summary") or {}
    home = ts.get("home") or {}
    away = ts.get("away") or {}
    h_name = str(home.get("team_name") or payload.get("homeTeam") or "Home")
    a_name = str(away.get("team_name") or payload.get("awayTeam") or "Away")
    score = str(storyboard.get("scoreline") or f"{home.get('goals', 0)} - {away.get('goals', 0)}")
    hooks = list(rich_dossier.get("paradox_hooks") or [])
    top_hook = hooks[0]["headline"] if hooks else f"How {a_name} beat {h_name} tactically"

    seo_title = f"How {top_hook} | {h_name} vs {a_name} ({score}) Tactical Analysis"
    if len(seo_title) > 100:
        seo_title = f"{h_name} vs {a_name} ({score}): {top_hook[:62].rstrip()} | Tactical Breakdown"

    # Build exact timestamped YouTube chapters mapped from Remotion segment start times
    seg_by_id = {str(s.get("id")): s for s in (payload.get("segments") or [])}
    yt_chapters: List[Dict[str, Any]] = []
    for ch in (storyboard.get("chapters") or []):
        first_beat = (ch.get("beats") or [{}])[0]
        bid = str(first_beat.get("beat_id", ""))
        seg = seg_by_id.get(bid)
        start_s = float(seg.get("startTime", 0.0)) if seg else 0.0
        yt_chapters.append({
            "timestamp": _fmt_yt_ts(start_s),
            "start_sec": round(start_s, 2),
            "title": str(ch.get("title") or first_beat.get("title") or bid),
            "chapter_type": str(ch.get("chapter_type", "")),
        })
    if yt_chapters:
        yt_chapters[0]["timestamp"] = "00:00"
        yt_chapters[0]["start_sec"] = 0.0

    # Extract Binary Debate CTA directly from debate_cta beat
    cta_beat = next(
        (b for b in reversed(storyboard.get("beats") or []) if b.get("beat_role") == "debate_cta" or "?" in str(b.get("narration_text", ""))),
        None,
    )
    binary_cta = str(cta_beat["narration_text"]) if cta_beat else f"Did {h_name}'s press break or did {a_name}'s switches decide it? Drop your verdict below!"

    chapters_block = "\n".join(f"{c['timestamp']} {c['title']}" for c in yt_chapters)
    description = (
        f"{top_hook}.\n\n"
        f"MATCH TELEMETRY ({h_name} {score} {a_name}):\n"
        f"- Possession: {home.get('possession_pct', 50):.0f}% vs {away.get('possession_pct', 50):.0f}%\n"
        f"- Shots (On Target): {home.get('shots', 0)} ({home.get('shots_on_target', 0)}) vs {away.get('shots', 0)} ({away.get('shots_on_target', 0)})\n"
        f"- GK Saves: {home.get('gk_saves', 0)} vs {away.get('gk_saves', 0)}\n"
        f"- Pass Accuracy: {home.get('pass_accuracy_pct', 0):.0f}% vs {away.get('pass_accuracy_pct', 0):.0f}%\n"
        f"- Pressing Recoveries: {home.get('pressing_recoveries', 0)} vs {away.get('pressing_recoveries', 0)}\n\n"
        f"CHAPTERS:\n{chapters_block}\n\n"
        f"DEBATE:\n{binary_cta}"
    )

    pack = {
        "schema_version": "1.0",
        "seo_title": seo_title,
        "match": f"{h_name} vs {a_name}",
        "scoreline": score,
        "total_duration_sec": float(payload.get("durationInSeconds", 0.0)),
        "youtube_chapters": yt_chapters,
        "binary_debate_cta": binary_cta,
        "description": description,
        "tags": [
            h_name,
            a_name,
            "football tactics",
            "tactical analysis",
            "counter-press",
            "match breakdown",
        ],
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(pack, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("[Publish Pack] Saved %s (%d YT chapters)", out_path, len(yt_chapters))
    return pack


def generate_best_thumbnail(
    raw_video_path: Path,
    payload: Dict[str, Any],
    out_jpg: Path,
    target_size: Tuple[int, int] = (1920, 1080),
) -> Dict[str, Any]:
    """
    Generates `thumbnail_best.jpg` (`1920x1080`): picks the sharpest freeze frame across all
    causal/board-state freeze beats (highest Laplacian variance) and applies a clean `1.32x`
    broadcast zoom anchored to its clamped `zoomTarget` centroid with zero black bars.
    """
    raw_video_path = Path(raw_video_path)
    out_jpg = Path(out_jpg)
    out_jpg.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(raw_video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video for thumbnail extraction: {raw_video_path}")
    total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    candidates: List[Tuple[int, float, float]] = []
    for seg in (payload.get("segments") or []):
        dd = seg.get("director_data") or {}
        ct = dd.get("chapterTimeline") or {}
        fz = ct.get("freezeFrame")
        if fz is not None:
            zt = dd.get("zoomTarget") or {"xPct": 50.0, "yPct": 50.0}
            cx, cy = clamp_zoom_centroid(float(zt.get("xPct", 50.0)), float(zt.get("yPct", 50.0)))
            candidates.append((max(0, min(max(0, total_f - 1), int(fz))), cx, cy))
    if not candidates:
        candidates.append((min(max(0, total_f - 1), max(0, total_f // 2)), 50.0, 50.0))

    best_img = None
    best_lap = -1.0
    best_meta = (candidates[0][0], 50.0, 50.0)
    for f_idx, cx, cy in candidates:
        for delta in (-2, 0, 2):
            fi = max(0, min(max(0, total_f - 1), f_idx + delta))
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            lap = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            if lap > best_lap:
                best_lap = lap
                best_img = frame.copy()
                best_meta = (fi, cx, cy)
    cap.release()

    if best_img is None:
        raise RuntimeError("No readable frames for thumbnail_best.jpg")

    h, w = best_img.shape[:2]
    zoom = 1.32
    crop_w = max(64, int(round(w / zoom)))
    crop_h = max(36, int(round(h / zoom)))
    cx_px = int(round((best_meta[1] / 100.0) * w))
    cy_px = int(round((best_meta[2] / 100.0) * h))
    x0 = max(0, min(w - crop_w, cx_px - crop_w // 2))
    y0 = max(0, min(h - crop_h, cy_px - crop_h // 2))
    cropped = best_img[y0:y0 + crop_h, x0:x0 + crop_w]
    thumb = cv2.resize(cropped, (int(target_size[0]), int(target_size[1])), interpolation=cv2.INTER_CUBIC)
    cv2.imwrite(str(out_jpg), thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    logger.info("[Thumbnail] Saved %s (%dx%d, frame=%d, laplacian=%.1f)", out_jpg, target_size[0], target_size[1], best_meta[0], best_lap)
    return {
        "thumbnail_path": str(out_jpg),
        "width": int(target_size[0]),
        "height": int(target_size[1]),
        "source_frame": int(best_meta[0]),
        "laplacian_variance": round(best_lap, 2),
    }


def run_daily_match_factory(
    video_path: Path,
    whoscored_path: Optional[Path] = None,
    out_dir: Path = Path("output/daily_match"),
    ball_json_path: Optional[Path] = None,
    video_start_sec: float = 0.0,
    max_windows: int = 5,
    target_chapters: int = 6,
    min_duration_sec: float = 420.0,
    output_mp4: Optional[Path] = None,
    half1_offset_sec: Optional[float] = None,
    half2_offset_sec: Optional[float] = None,
    remotion_host: str = "http://127.0.0.1:3008",
    docker_renders_dir: Path = DEFAULT_DOCKER_RENDERS_DIR,
    sfx_dir: Path = DEFAULT_SFX_DIR,
    skip_render: bool = False,
    skip_tts: bool = False,
    force: bool = False,
    allow_offline_fallback: bool = False,
    match_url: Optional[str] = None,
    teams: Optional[str] = None,
    match_date: Optional[str] = None,
) -> Dict[str, Any]:
    """Executes the full crash-resumable LE COACH Daily Match Factory (JSON or video-only)."""
    from vision_pipeline.pass3_identity_solver import diagnose_pass3_api_key

    # Fail fast BEFORE wasting CPU slicing/tracking if strict live LLM gate is enabled and key is missing!
    if not allow_offline_fallback:
        diag = diagnose_pass3_api_key()
        if not diag["found"]:
            raise RuntimeError(
                f"Live LLM gate BLOCKED (allow_offline_fallback=False): PASS3_GEMINI_API_KEY not found "
                f"(source={diag['source']}, dotenv={diag['dotenv_path']}, exists={diag['dotenv_exists']}). "
                f"Add PASS3_GEMINI_API_KEY=<your_key> to {diag['dotenv_path']} or pass --allow-offline-fallback explicitly."
            )

    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    video_path = Path(video_path)
    events_p = Path(whoscored_path) if whoscored_path is not None else None
    eff_max_windows = max(int(max_windows), int(target_chapters))

    state = {"completed_stages": [], "artifacts": {}} if force else load_checkpoint(out_dir)
    done = set(state.get("completed_stages") or [])

    rich_dossier_p = out_dir / "rich_match_dossier.json"
    slices_manifest_p = out_dir / "selective_slices.json"
    timeline_p = out_dir / "tactical_timeline.json"
    enriched_p = out_dir / "tactical_analysis_enriched.json"
    storyboard_p = out_dir / "le_coach_documentary.json"
    audio_dir = out_dir / "director_audio_le_coach"
    publish_pack_p = out_dir / "publish_pack.json"
    thumbnail_p = out_dir / "thumbnail_best.jpg"

    # STAGE 1: Rich Match Dossier (L1 + Universal Mode A/B Match Data Fetcher)
    if "rich_dossier" not in done or not rich_dossier_p.is_file():
        cap = cv2.VideoCapture(str(video_path))
        fps_v = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        dur_v = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) / max(1.0, fps_v)
        cap.release()
        rich_dossier = export_rich_match_dossier(
            ws_json_path=events_p,
            out_path=rich_dossier_p,
            video_path=video_path,
            clip_start_sec=video_start_sec,
            clip_end_sec=video_start_sec + dur_v,
            max_stories=max(6, max_windows + 2),
            match_url=match_url,
            teams=teams,
            match_date=match_date,
        )
        state = save_checkpoint(out_dir, state, "rich_dossier", {"rich_dossier": str(rich_dossier_p)})
    else:
        rich_dossier = json.loads(rich_dossier_p.read_text(encoding="utf-8"))
    resolved_events_p = events_p if (events_p and events_p.is_file()) else (out_dir / "match_events.json")

    # STAGE 2: Data-First Selective Slicing (scene_cut_guard.py + Match DNA climax priority)
    dna_p = out_dir / "match_tactical_dna.json"
    if not dna_p.is_file() and resolved_events_p.is_file():
        export_match_tactical_dna(ws_json_path=resolved_events_p, out_path=dna_p)
    match_dna_obj = json.loads(dna_p.read_text(encoding="utf-8")) if dna_p.is_file() else None
    if "selective_slice" not in done or not slices_manifest_p.is_file():
        slice_info = select_and_slice_tactical_windows(
            video_path=video_path,
            rich_dossier=rich_dossier,
            slices_dir=out_dir / "sliced_windows",
            video_start_sec=video_start_sec,
            max_windows=eff_max_windows,
            extract_files=not skip_render,
            match_dna=match_dna_obj,
            half1_offset_sec=half1_offset_sec,
            half2_offset_sec=half2_offset_sec,
        )
        slices_manifest_p.write_text(json.dumps(slice_info, indent=2, ensure_ascii=False), encoding="utf-8")
        state = save_checkpoint(out_dir, state, "selective_slice", {"selective_slices": str(slices_manifest_p)})
    else:
        slice_info = json.loads(slices_manifest_p.read_text(encoding="utf-8"))

    # STAGE 3: Data-First Tracking + 8-Lens Math (tracks ONLY sliced climax windows when >= 2 slices exist!)
    slice_files = [w for w in (slice_info.get("windows") or []) if w.get("slice_path") and Path(str(w["slice_path"])).is_file()]
    if "tracking_and_math" not in done or (not enriched_p.is_file() and not (out_dir / "slice_tracking_manifest.json").is_file()):
        if not timeline_p.is_file() and len(slice_files) >= 2:
            slice_track_manifest = track_sliced_climax_windows(
                slice_info=slice_info,
                events_json_path=resolved_events_p,
                out_dir=out_dir,
                ball_json_path=ball_json_path,
                stride=2,
            )
            state = save_checkpoint(
                out_dir,
                state,
                "tracking_and_math",
                {"slice_tracking_manifest": str(out_dir / "slice_tracking_manifest.json"), "tracked_slices": slice_track_manifest["tracked_count"]},
            )
        else:
            if not timeline_p.is_file():
                cmd = [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "run_match_pipeline.py"),
                    "--video", str(video_path),
                    "--whoscored", str(resolved_events_p),
                    "--out", str(out_dir),
                    "--start-sec", str(video_start_sec),
                    "--stride", "2",
                ]
                if ball_json_path and Path(ball_json_path).is_file():
                    cmd.extend(["--ball-json", str(ball_json_path)])
                subprocess.run(cmd, check=True)
            enrich_tactical_timeline(timeline_p, out_path=enriched_p)
            et_p = out_dir / "tactical_event_timeline.json"
            det_p = out_dir / "universal_tactical_detections.json"
            dna_p = out_dir / "match_tactical_dna.json"
            if timeline_p.is_file():
                export_tactical_event_timeline(timeline_p, out_path=et_p)
                tl_obj = json.loads(timeline_p.read_text(encoding="utf-8"))
                analyze_match_tactics(tl_obj, out_path=det_p)
            if resolved_events_p.is_file():
                export_match_tactical_dna(
                    ws_json_path=resolved_events_p,
                    out_path=dna_p,
                    tactical_detections_path=det_p if det_p.is_file() else None,
                )
            state = save_checkpoint(
                out_dir,
                state,
                "tracking_and_math",
                {
                    "enriched": str(enriched_p),
                    "event_timeline": str(et_p),
                    "tactical_detections": str(det_p),
                    "match_tactical_dna": str(dna_p),
                },
            )

    # STAGE 4: Director + Phonetic Kokoro TTS + Tactical SFX Bank
    # Full-match 5–6 chapter mode (>= 420s) activates when >= 2 sliced climax windows exist and target_chapters >= 3.
    is_fullmatch_multislice = (
        int(target_chapters) >= 3
        and len(slice_files) >= 2
        and (not timeline_p.is_file())
    )
    et_p = out_dir / "tactical_event_timeline.json"
    det_p = out_dir / "universal_tactical_detections.json"
    dna_p = out_dir / "match_tactical_dna.json"
    if not is_fullmatch_multislice:
        if not et_p.is_file() and timeline_p.is_file():
            export_tactical_event_timeline(timeline_p, out_path=et_p)
        if not det_p.is_file() and timeline_p.is_file():
            analyze_match_tactics(json.loads(timeline_p.read_text(encoding="utf-8")), out_path=det_p)
        if not dna_p.is_file() and resolved_events_p.is_file():
            export_match_tactical_dna(ws_json_path=resolved_events_p, out_path=dna_p, tactical_detections_path=det_p if det_p.is_file() else None)

    if "director_and_audio" not in done or not storyboard_p.is_file():
        if is_fullmatch_multislice:
            slice_manifest_src = (
                out_dir / "slice_tracking_manifest.json"
                if (out_dir / "slice_tracking_manifest.json").is_file()
                else slices_manifest_p
            )
            storyboard = generate_fullmatch_documentary(
                rich_dossier_path=rich_dossier_p,
                slice_manifest_path=slice_manifest_src,
                out_path=storyboard_p,
                target_chapters=int(target_chapters),
                min_duration_sec=float(min_duration_sec),
                allow_offline_fallback=bool(allow_offline_fallback),
                force_regenerate=force,
            )
        else:
            storyboard = generate_le_coach_documentary(
                rich_dossier_path=rich_dossier_p,
                enriched_path=enriched_p,
                out_path=storyboard_p,
                force_regenerate=force,
                event_timeline_path=et_p if et_p.is_file() else None,
                match_dna_path=dna_p if dna_p.is_file() else None,
                tactical_detections_path=det_p if det_p.is_file() else None,
                allow_offline_fallback=bool(allow_offline_fallback),
            )
        ensure_tactical_sfx_bank(sfx_dir)
        if not skip_tts:
            ensure_local_docker_services(remotion_url=remotion_host)
            storyboard = synthesize_storyboard_audio(storyboard_p, audio_dir, voice="bm_george")
        state = save_checkpoint(out_dir, state, "director_and_audio", {"storyboard": str(storyboard_p)})
    else:
        storyboard = json.loads(storyboard_p.read_text(encoding="utf-8"))

    # STAGE 5: Remotion Payload + Preflight + Render + -14 LUFS Mastering
    payload_p = out_dir / ("remotion_fullmatch_payload.json" if is_fullmatch_multislice else "remotion_director_v2_payload.json")
    if "render_and_master" not in done or not payload_p.is_file():
        if is_fullmatch_multislice:
            payload = build_fullmatch_remotion_payload(
                storyboard_path=storyboard_p,
                run_dir=out_dir,
                docker_renders_dir=docker_renders_dir,
                extract_media=not skip_render,
            )
            pa = compute_pacing_audit(payload, fps=30.0)
            if not pa["passed_pacing_gate"]:
                raise RuntimeError(f"Full-match pacing gate failed: {pa}")
        else:
            payload = build_director_v2_remotion_payload(
                run_dir=out_dir,
                raw_video_path=video_path,
                docker_renders_dir=docker_renders_dir,
                extract_media=not skip_render,
                storyboard_path=storyboard_p,
            )
            audit = run_preflight_audit(payload)
            if not audit["passed"]:
                raise RuntimeError(f"Factory preflight failed: {audit['issues']}")

        render_artifacts: Dict[str, Any] = {"payload": str(payload_p)}
        if not skip_render:
            ensure_local_docker_services(remotion_url=remotion_host)
            job = _dispatch_and_poll_remotion(payload, remotion_host=remotion_host, poll_interval_sec=5.0, timeout_sec=1800.0)
            out_container = str(job.get("outputPath", ""))
            host_mp4 = None
            if out_container.startswith("/app/out/"):
                host_mp4 = docker_renders_dir / "out" / out_container[len("/app/out/"):]
            elif out_container.startswith("/tmp/renders/"):
                host_mp4 = docker_renders_dir / out_container[len("/tmp/renders/"):]
            elif Path(out_container).is_file():
                host_mp4 = Path(out_container)
            if not host_mp4 or not host_mp4.is_file():
                raise RuntimeError(f"Could not locate rendered MP4: {out_container}")
            final_mp4 = out_dir / "final_breakdown_daily.mp4"
            master_final_video_audio(host_mp4, final_mp4, payload=payload, sfx_dir=sfx_dir)
            if output_mp4 is not None:
                out_mp4_p = Path(output_mp4)
                out_mp4_p.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(final_mp4, out_mp4_p)
                render_artifacts["output_mp4"] = str(out_mp4_p)
            preview_mp4 = out_dir / "breakdown_daily_preview.mp4"
            export_preview_with_audio(final_mp4, preview_mp4, target_max_mb=12.0)
            render_artifacts["final_mp4"] = str(final_mp4)
            render_artifacts["preview_mp4"] = str(preview_mp4)
        state = save_checkpoint(out_dir, state, "render_and_master", render_artifacts)
    else:
        payload = json.loads(payload_p.read_text(encoding="utf-8"))

    # STAGE 6: Publish Pack + Best 1920x1080 Thumbnail
    if "publish_pack" not in done or not publish_pack_p.is_file() or not thumbnail_p.is_file():
        pub = generate_publish_pack(rich_dossier, storyboard, payload, publish_pack_p)
        thumb = generate_best_thumbnail(video_path, payload, thumbnail_p, target_size=(1920, 1080))
        state = save_checkpoint(out_dir, state, "publish_pack", {"publish_pack": str(publish_pack_p), "thumbnail": str(thumbnail_p)})
    else:
        pub = json.loads(publish_pack_p.read_text(encoding="utf-8"))
        thumb = {"thumbnail_path": str(thumbnail_p), "width": 1920, "height": 1080}

    logger.info(
        "[Daily Factory DONE] %.1fs | slices=%d (%.1fx speedup) | chapters=%d | thumb=%s",
        time.time() - t0,
        slice_info["selected_count"],
        slice_info["estimated_cpu_speedup_x"],
        len(pub["youtube_chapters"]),
        thumbnail_p.name,
    )
    return {
        "checkpoint": state,
        "slice_info": slice_info,
        "publish_pack": pub,
        "thumbnail": thumb,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Zero-Touch Full-Match LE COACH Daily Factory (JSON or Video-Only)")
    ap.add_argument("--video", required=True, help="Clean raw match video MP4")
    ap.add_argument("--events-json", "--whoscored", dest="whoscored", default=None, help="Optional WhoScored / FotMob / Sofascore JSON (auto-fetched or video-mined if omitted)")
    ap.add_argument("--match-url", default=None, help="Optional FotMob / Sofascore match URL")
    ap.add_argument("--teams", default=None, help='Optional teams query, e.g. "Home vs Away"')
    ap.add_argument("--date", default=None, help="Optional match date YYYY-MM-DD")
    ap.add_argument("--out", default=None, help="Output run directory")
    ap.add_argument("--ball-json", default=None, help="Optional pre-extracted WASB ball JSON")
    ap.add_argument("--video-start-sec", type=float, default=0.0)
    ap.add_argument("--half1-offset-sec", type=float, default=None, help="Broadcast video_sec offset at 1H 00:00 kickoff (e.g. 261.0)")
    ap.add_argument("--half2-offset-sec", type=float, default=None, help="Broadcast video_sec offset relative to match 00:00 for 2H (e.g. 651.0)")
    ap.add_argument("--max-windows", type=int, default=5)
    ap.add_argument("--target-chapters", type=int, default=6, help="Target tactical chapters for full-match documentary (default: 6)")
    ap.add_argument("--min-duration-sec", type=float, default=420.0, help="Target minimum video duration in seconds (default: 420.0 / 7 min)")
    ap.add_argument("--output-mp4", default=None, help="Optional explicit final MP4 output path (e.g. output/breakdown_v10_fullmatch.mp4)")
    ap.add_argument("--remotion-host", default="http://127.0.0.1:3008")
    ap.add_argument("--allow-offline-fallback", action="store_true", default=False, help="Explicitly allow offline fallback narration if PASS3_GEMINI_API_KEY is missing or Gemini fails (default: False)")
    ap.add_argument("--skip-render", action="store_true")
    ap.add_argument("--skip-tts", action="store_true")
    ap.add_argument("--force", action="store_true", help="Ignore checkpoint_state.json and recompute all stages")
    args = ap.parse_args()

    stem = Path(args.whoscored).stem if args.whoscored else Path(args.video).stem
    out_dir = Path(args.out) if args.out else (REPO_ROOT / "output" / f"daily_{stem}")
    run_daily_match_factory(
        video_path=Path(args.video),
        whoscored_path=Path(args.whoscored) if args.whoscored else None,
        out_dir=out_dir,
        ball_json_path=Path(args.ball_json) if args.ball_json else None,
        video_start_sec=args.video_start_sec,
        max_windows=args.max_windows,
        target_chapters=args.target_chapters,
        min_duration_sec=args.min_duration_sec,
        output_mp4=Path(args.output_mp4) if args.output_mp4 else None,
        half1_offset_sec=args.half1_offset_sec,
        half2_offset_sec=args.half2_offset_sec,
        remotion_host=args.remotion_host,
        skip_render=args.skip_render,
        skip_tts=args.skip_tts,
        force=args.force,
        allow_offline_fallback=bool(args.allow_offline_fallback),
        match_url=args.match_url,
        teams=args.teams,
        match_date=args.date,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
