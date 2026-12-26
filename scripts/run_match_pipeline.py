#!/usr/bin/env python3
"""
One-Command Universal Football Match Pipeline Runner (Milestone P3).

Runs the full end-to-end pipeline in a single standalone command:
  Scene-Cut Guard -> Pass 1 (BoxMOT + OSNet + GSI) -> Pass 2A/2B (Physics DAG + WhoScored DP)
  -> Pass 3 (GK 1-of-1 + Wave-2 OSNet Bank + Constrained Vision + Hungarian Solver)
  -> Pass 4 (Rendered Video + Web Preview MP4 + Remotion/TTS Tactical Timeline JSON)

Supports memory-safe rolling chunks (`--chunk-sec`, default 180s) for long multi-minute
or full 90-minute broadcasts, carrying `match_appearance_bank.json` and Active-XI state
across chunks. Auto-reuses `pass12_cache.pkl` and `pass3_vision_cache.json` unless
`--force-recompute` is passed.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional

import cv2

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vision_pipeline.export_tactical_timeline import export_tactical_timeline
from vision_pipeline.full_clip_tracker_sync import run_full_pipeline
from vision_pipeline.pass3_identity_solver import (
    load_pass3_api_key,
    parse_active_xi_timeline,
    sync_bank_with_timeline,
)
from vision_pipeline.player_appearance_bank import PlayerAppearanceBank

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("run_match_pipeline")


def _count_vision_api_calls(pass3b_summary: Dict[str, Any]) -> int:
    """Estimates live Vision API calls made (0 when served from cache, Wave-2, or no-key fallback)."""
    teams = pass3b_summary.get("teams", {}) if isinstance(pass3b_summary, dict) else {}
    live_calls = 0
    for info in teams.values():
        if not isinstance(info, dict):
            continue
        src = str(info.get("vision_source", ""))
        if src.startswith("gemini:"):
            # Each team is 1-2 batched calls (15 tracks/batch)
            tracks_in = int(info.get("tracks_in", 0))
            if tracks_in > 0:
                live_calls += max(1, int(math.ceil(tracks_in / 15.0)))
    return live_calls


def _print_summary_table(
    elapsed_sec: float,
    chunks_run: int,
    report: Dict[str, Any],
    timeline: Dict[str, Any],
    out_dir: Path,
    timeline_path: Path,
    preview_path: Optional[Path],
    vision_api_calls: int,
    cache_used: bool,
    vision_cache_used: bool,
) -> None:
    sc = report.get("scene_cut_telemetry", {}) or {}
    cuts = int(sc.get("camera_cuts", len(report.get("scene_cut_frames", []) or [])))
    skipped = int(sc.get("skipped_non_tactical_count", 0))

    raw_frags = int(report.get("raw_fragments", 0))
    st_count = int(report.get("stitched_tracks", 0))
    cert_tracks = len(report.get("certain_tracks", []) or [])
    prob_tracks = len(report.get("probable_tracks", []) or [])
    unk_tracks = max(0, st_count - cert_tracks - prob_tracks)
    unique_ids = int(report.get("total_identified_players", 0))

    p3b = report.get("pass3b_summary", {}) or {}
    w2 = p3b.get("wave2_bank_rescue", {}) or {}
    w2_total = int(w2.get("rescued_total", 0))
    w2_cert = int(w2.get("rescued_certain", 0))
    w2_prob = int(w2.get("rescued_probable", 0))

    ball_pct = float(report.get("ball_detected_frame_pct", report.get("ball_clip_coverage_pct", 0.0)))
    max_jump = float(report.get("max_step_world_jump_px", 0.0))
    dups = int(report.get("same_frame_duplicate_names", 0))
    cross_swaps = int(report.get("cross_team_certain_mismatches", 0))

    meta = timeline.get("metadata", {}) if isinstance(timeline, dict) else {}
    n_chain = len(timeline.get("possession_chain", []) or []) if isinstance(timeline, dict) else 0
    n_cues = len(timeline.get("telestration_cues", []) or []) if isinstance(timeline, dict) else 0

    prev_str = f"{preview_path} ({preview_path.stat().st_size / (1024*1024):.2f} MB)" if (preview_path and preview_path.is_file()) else "N/A"
    tl_str = f"{timeline_path} ({timeline_path.stat().st_size / 1024.0:.1f} KB)" if timeline_path.is_file() else "N/A"

    sep = "=" * 76
    print(f"\n{sep}")
    print("  MATCH PIPELINE RUN SUMMARY")
    print(sep)
    print(f"  Output dir              : {out_dir}")
    print(f"  Runtime                 : {elapsed_sec:.1f} s (chunks={chunks_run})")
    print(f"  Camera cuts / skipped   : {cuts} cuts | {skipped} non-tactical frames skipped")
    print(f"  Caches reused           : pass12={cache_used} | vision={vision_cache_used}")
    print(f"  Tracks (raw -> ST)      : {raw_frags} -> {st_count} stitched (avg {report.get('avg_track_duration_sec', 0.0):.2f}s)")
    print(f"  Track tiers             : CERTAIN={cert_tracks} | PROBABLE={prob_tracks} | UNKNOWN={unk_tracks}")
    print(f"  Unique players ID'd     : {unique_ids} | same-frame dups={dups} | cross-team swaps={cross_swaps}")
    print(f"  Wave-2 OSNet rescues    : {w2_total} (CERTAIN={w2_cert}, PROBABLE={w2_prob}, 0 API tokens)")
    print(f"  Vision API calls made   : {vision_api_calls} (live estimated; cached=0)")
    print(f"  Ball detection          : {ball_pct:.1f}% | max_step_world_jump={max_jump:.1f} px")
    print(f"  Tactical timeline       : {n_chain} events | {n_cues} cues | clock {meta.get('match_clock_range', {}).get('start_clock', '?')}->{meta.get('match_clock_range', {}).get('end_clock', '?')}")
    print(f"  tactical_timeline.json  : {tl_str}")
    print(f"  tracked_preview_upload  : {prev_str}")
    print(f"{sep}\n")


def _extract_chunk_video(src_video: Path, start_offset_sec: float, duration_sec: float, dst_video: Path) -> bool:
    """Extracts a clean stream-copy or fast-reencode sub-clip via ffmpeg for rolling chunk execution."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False
    cmd = [
        ffmpeg, "-y",
        "-ss", f"{start_offset_sec:.3f}",
        "-i", str(src_video),
        "-t", f"{duration_sec:.3f}",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18", "-an",
        str(dst_video),
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return res.returncode == 0 and dst_video.is_file()


def _slice_ball_json_for_chunk(
    src_ball_json: Path,
    frame_offset: int,
    chunk_frames: int,
    dst_ball_json: Path,
) -> Path:
    """Slices a global `--ball-json` file into chunk-relative frame indices."""
    raw = json.loads(src_ball_json.read_text(encoding="utf-8"))
    src_frames = raw.get("frames", {})
    out_frames: Dict[str, Any] = {}
    for k, v in src_frames.items():
        try:
            fi = int(k)
        except ValueError:
            continue
        if frame_offset <= fi < frame_offset + chunk_frames:
            out_frames[str(fi - frame_offset)] = v
    payload = {k: v for k, v in raw.items() if k != "frames"}
    payload["frames"] = out_frames
    dst_ball_json.write_text(json.dumps(payload), encoding="utf-8")
    return dst_ball_json


def run_match_pipeline(
    video_path: Path,
    ws_json_path: Path,
    out_dir: Path,
    ball_json: Optional[Path] = None,
    start_sec: float = 0.0,
    stride: int = 2,
    chunk_sec: float = 180.0,
    force_recompute: bool = False,
    skip_video: bool = False,
    max_seconds: Optional[float] = None,
    player_tracker: str = "boxmot",
    ball_backend: str = "wasb",
    vision_cache: Optional[Path] = None,
    strips_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Executes the universal match pipeline (single-chunk fast path or rolling chunks)."""
    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    video_path = Path(video_path)
    ws_json_path = Path(ws_json_path)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open input video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    video_dur_sec = total_frames / max(1.0, fps)
    if max_seconds is not None and max_seconds > 0:
        video_dur_sec = min(video_dur_sec, float(max_seconds))

    bank_path = out_dir / "match_appearance_bank.json"
    active_xi_timeline = parse_active_xi_timeline(ws_json_path)
    match_bank = PlayerAppearanceBank.load(bank_path) if (bank_path.is_file() and not force_recompute) else PlayerAppearanceBank(ema_alpha=0.25)
    sync_bank_with_timeline(match_bank, active_xi_timeline)

    if ball_backend == "wasb" and ball_json is None:
        logger.info("No --ball-json supplied; Pass 2A will use local %s backend.", ball_backend)

    # Single-chunk fast path (clips <= chunk_sec)
    eff_chunk_sec = max(10.0, float(chunk_sec))
    num_chunks = max(1, int(math.ceil(video_dur_sec / eff_chunk_sec)))
    if num_chunks == 1:
        local_p12_cache = out_dir / "pass12_cache.pkl"
        reuse_cache_arg = local_p12_cache if (local_p12_cache.is_file() and not force_recompute) else None

        eff_vision_cache = Path(vision_cache) if vision_cache is not None else (out_dir / "pass3_vision_cache.json")
        if force_recompute and eff_vision_cache == (out_dir / "pass3_vision_cache.json") and eff_vision_cache.is_file():
            logger.info("--force-recompute set: ignoring cached Vision scores at %s", eff_vision_cache)
            eff_vision_cache = out_dir / "pass3_vision_cache_fresh.json"

        had_vision_cache_before = eff_vision_cache.is_file() and not force_recompute
        if not had_vision_cache_before and not load_pass3_api_key():
            logger.warning("PASS3_GEMINI_API_KEY not set and no pass3_vision_cache.json found; Pass 3B will fall back cleanly to P_position.")

        report = run_full_pipeline(
            video_path=str(video_path),
            ws_json_path=ws_json_path,
            out_dir=out_dir,
            clip_start_sec=float(start_sec),
            stride=int(stride),
            max_seconds=max_seconds,
            reuse_cache=reuse_cache_arg,
            skip_video=skip_video,
            player_tracker=player_tracker,
            ball_backend=ball_backend,
            ball_json=Path(ball_json) if ball_json else None,
            pass3_vision_cache=eff_vision_cache,
            pass3_strips_dir=Path(strips_dir) if strips_dir else None,
        )

        # Save match-wide appearance bank state (if populated) for future chunk continuation
        if match_bank.entries:
            match_bank.save(bank_path)

        timeline_path = out_dir / "tactical_timeline.json"
        timeline = export_tactical_timeline(
            run_dir=out_dir,
            ws_json_path=ws_json_path,
            start_sec=float(start_sec),
            out_path=timeline_path,
        )
        preview_p = Path(report["output_preview_video"]) if report.get("output_preview_video") else (out_dir / "tracked_preview_upload.mp4")
        vis_calls = 0 if had_vision_cache_before else _count_vision_api_calls(report.get("pass3b_summary", {}))
        elapsed = time.time() - t0
        _print_summary_table(
            elapsed_sec=elapsed,
            chunks_run=1,
            report=report,
            timeline=timeline,
            out_dir=out_dir,
            timeline_path=timeline_path,
            preview_path=preview_p if preview_p.is_file() else None,
            vision_api_calls=vis_calls,
            cache_used=reuse_cache_arg is not None,
            vision_cache_used=had_vision_cache_before,
        )
        return {"report": report, "timeline_path": str(timeline_path), "chunks": 1, "elapsed_sec": round(elapsed, 2)}

    # Rolling multi-chunk path for long multi-minute / 90-minute broadcasts (16 GB RAM safe)
    chunk_reports: List[Dict[str, Any]] = []
    total_vis_calls = 0
    last_timeline: Dict[str, Any] = {}
    last_timeline_path = out_dir / "tactical_timeline.json"
    last_preview: Optional[Path] = None

    for c_idx in range(num_chunks):
        c_off_sec = c_idx * eff_chunk_sec
        c_dur_sec = min(eff_chunk_sec, video_dur_sec - c_off_sec)
        c_match_start = float(start_sec) + c_off_sec
        c_dir = out_dir / f"chunk_{c_idx:03d}"
        c_dir.mkdir(parents=True, exist_ok=True)
        logger.info("=== Chunk %d/%d | match_clock %.1fs..%.1fs -> %s ===", c_idx + 1, num_chunks, c_match_start, c_match_start + c_dur_sec, c_dir)

        c_video = c_dir / "raw_chunk.mp4"
        if not _extract_chunk_video(video_path, c_off_sec, c_dur_sec, c_video):
            raise RuntimeError(f"ffmpeg failed to extract chunk {c_idx} ({c_off_sec:.1f}s + {c_dur_sec:.1f}s)")

        c_ball_json: Optional[Path] = None
        if ball_json is not None and Path(ball_json).is_file():
            c_ball_json = _slice_ball_json_for_chunk(
                Path(ball_json),
                frame_offset=int(round(c_off_sec * fps)),
                chunk_frames=int(round(c_dur_sec * fps)),
                dst_ball_json=c_dir / "wasb_chunk.json",
            )

        c_cache = c_dir / "pass12_cache.pkl"
        c_reuse = c_cache if (c_cache.is_file() and not force_recompute) else None
        c_vis_cache = c_dir / "pass3_vision_cache.json"
        had_c_vis = c_vis_cache.is_file() and not force_recompute

        c_rep = run_full_pipeline(
            video_path=str(c_video),
            ws_json_path=ws_json_path,
            out_dir=c_dir,
            clip_start_sec=c_match_start,
            stride=int(stride),
            reuse_cache=c_reuse,
            skip_video=skip_video,
            player_tracker=player_tracker,
            ball_backend=ball_backend,
            ball_json=c_ball_json,
            pass3_vision_cache=c_vis_cache,
        )
        c_tl_path = c_dir / "tactical_timeline.json"
        last_timeline = export_tactical_timeline(run_dir=c_dir, ws_json_path=ws_json_path, start_sec=c_match_start, out_path=c_tl_path)
        last_timeline_path = c_tl_path
        if c_rep.get("output_preview_video"):
            last_preview = Path(c_rep["output_preview_video"])
        if not had_c_vis:
            total_vis_calls += _count_vision_api_calls(c_rep.get("pass3b_summary", {}))
        chunk_reports.append(c_rep)
        sync_bank_with_timeline(match_bank, active_xi_timeline)
        match_bank.save(bank_path)

    # Write combined multi-chunk index report
    combined = {
        "chunks": num_chunks,
        "chunk_sec": eff_chunk_sec,
        "elapsed_sec": round(time.time() - t0, 2),
        "chunk_dirs": [str(out_dir / f"chunk_{i:03d}") for i in range(num_chunks)],
        "total_vision_api_calls": total_vis_calls,
    }
    (out_dir / "match_pipeline_summary.json").write_text(json.dumps(combined, indent=2), encoding="utf-8")
    _print_summary_table(
        elapsed_sec=time.time() - t0,
        chunks_run=num_chunks,
        report=chunk_reports[-1],
        timeline=last_timeline,
        out_dir=out_dir,
        timeline_path=last_timeline_path,
        preview_path=last_preview,
        vision_api_calls=total_vis_calls,
        cache_used=False,
        vision_cache_used=False,
    )
    return combined


def main() -> None:
    ap = argparse.ArgumentParser(description="One-command universal football tracking & tactical timeline runner.")
    ap.add_argument("--video", required=True, help="Path to clean raw broadcast video (.mp4)")
    ap.add_argument("--whoscored", required=True, help="Path to WhoScored raw match JSON")
    ap.add_argument("--out", required=True, help="Output directory")
    ap.add_argument("--ball-json", default=None, help="Optional precomputed 3-frame WASB-SBDT JSON")
    ap.add_argument("--start-sec", type=float, default=0.0, help="Match clock timestamp (s) at video start")
    ap.add_argument("--stride", type=int, default=2, help="Pass 1 frame stride (default: 2)")
    ap.add_argument("--chunk-sec", type=float, default=180.0, help="Rolling chunk size in seconds (default: 180)")
    ap.add_argument("--max-seconds", type=float, default=None, help="Optional duration cap in seconds")
    ap.add_argument("--force-recompute", action="store_true", help="Ignore existing pass12_cache.pkl and Vision caches")
    ap.add_argument("--skip-video", action="store_true", help="Skip Pass 4 MP4 rendering")
    ap.add_argument("--player-tracker", default="boxmot", choices=["boxmot", "boxmot_botsort", "boxmot_deepocsort", "botsort"])
    ap.add_argument("--ball-backend", default="wasb", choices=["wasb", "yolo", "hybrid"])
    ap.add_argument("--vision-cache", default=None, help="Optional explicit pass3_vision_cache.json path")
    ap.add_argument("--strips-dir", default=None, help="Optional explicit pass3_strips directory")
    args = ap.parse_args()

    run_match_pipeline(
        video_path=Path(args.video),
        ws_json_path=Path(args.whoscored),
        out_dir=Path(args.out),
        ball_json=Path(args.ball_json) if args.ball_json else None,
        start_sec=args.start_sec,
        stride=args.stride,
        chunk_sec=args.chunk_sec,
        force_recompute=args.force_recompute,
        skip_video=args.skip_video,
        max_seconds=args.max_seconds,
        player_tracker=args.player_tracker,
        ball_backend=args.ball_backend,
        vision_cache=Path(args.vision_cache) if args.vision_cache else None,
        strips_dir=Path(args.strips_dir) if args.strips_dir else None,
    )


if __name__ == "__main__":
    main()
