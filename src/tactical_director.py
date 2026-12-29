#!/usr/bin/env python3
"""
Strict Live LLM Tactical Director Entry Point (`src/tactical_director.py`).

Re-exports the evidence-locked `gemini-2.5-flash` tactical director API from
`vision_pipeline.tactical_director` with the strict live LLM gate enabled by default:
  - Loads `PASS3_GEMINI_API_KEY` strictly from repo-root `.env` (never machine `GEMINI_API_KEY`).
  - `--allow-offline-fallback` defaults to `False` (fails fast with exact `.env` path and HTTP/API error).
  - Prints `director_mode=gemini_2.5_flash` and token usage to stdout on every live run.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from vision_pipeline.pass3_identity_solver import diagnose_pass3_api_key, load_pass3_api_key
from vision_pipeline.tactical_director import (  # noqa: F401
    DEFAULT_TAIL_PAD_SEC,
    DEFAULT_TTS_SPEED,
    FREEZE_BEAT_MAX_SEC,
    FULL_MATCH_ARC_ROLES,
    FULL_MATCH_TARGET_MAX_SEC,
    FULL_MATCH_TARGET_MIN_SEC,
    INTRO_MAX_SEC,
    OUTRO_MAX_SEC,
    TEACH_AS_YOU_GO_GLOSSARY,
    build_chapter_contact_sheet,
    build_full_match_chapter_arc,
    build_timestamped_1fps_strip,
    emit_spoken_player_tags,
    ensure_teach_as_you_go_first_use,
    extract_chapter_verified_concepts,
    find_bias_violations,
    find_climax_spoiler_violations,
    find_jargon_violations,
    find_meta_narration_violations,
    find_outcome_contradictions,
    find_textbook_definition_violations,
    generate_chronological_clip_documentary,
    generate_director_storyboard,
    generate_golden_plate_director_script,
    generate_le_coach_documentary,
    synthesize_storyboard_audio,
    validate_concept_grounding,
    validate_entity_stat_alignment,
    validate_golden_plate_director_script,
    validate_le_coach_documentary,
    validate_teach_as_you_go,
)


def main() -> int:
    ap = argparse.ArgumentParser(description="Strict Live LLM Tactical Director (gemini-2.5-flash via .env PASS3_GEMINI_API_KEY)")
    ap.add_argument("--dossier", required=False, default=None, help="Path to rich_match_dossier.json / match_dossier.json")
    ap.add_argument("--enriched", required=False, default=None, help="Path to tactical_analysis_enriched.json")
    ap.add_argument("--golden-plate", default=None, help="Path to golden_plate.json for strict 1.0x mode")
    ap.add_argument("--timeline", default=None, help="Path to tactical_timeline.json for strict 1.0x mode")
    ap.add_argument("--out", default=None, help="Output storyboard JSON path")
    ap.add_argument("--mode", choices=("golden_plate", "le_coach", "v3_storyboard"), default="le_coach")
    ap.add_argument("--event-timeline", default=None)
    ap.add_argument("--match-dna", default=None)
    ap.add_argument("--tactical-detections", default=None)
    ap.add_argument("--video", default=None)
    ap.add_argument("--dotenv", default=None, help="Optional explicit path to .env file")
    ap.add_argument("--min-minutes", type=float, default=None)
    ap.add_argument("--max-minutes", type=float, default=None)
    ap.add_argument(
        "--allow-offline-fallback",
        action="store_true",
        default=False,
        help="Explicitly allow offline fallback narration if PASS3_GEMINI_API_KEY is missing or Gemini fails (default: False)",
    )
    ap.add_argument("--synth-tts", action="store_true")
    ap.add_argument("--audio-dir", default=None)
    ap.add_argument("--voice", default="bm_george")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_p = Path(args.out) if args.out else (
        Path(args.enriched).parent / ("le_coach_documentary.json" if args.mode == "le_coach" else "director_storyboard.json")
    )
    dotenv_p = Path(args.dotenv) if args.dotenv else None

    if args.mode == "golden_plate":
        if not args.golden_plate or not args.timeline or not args.video:
            raise SystemExit("--mode golden_plate requires --golden-plate, --timeline, and --video")
        out_p = Path(args.out) if args.out else (Path(args.golden_plate).parent / "golden_plate_director_script.json")
        generate_golden_plate_director_script(
            golden_plate_path=args.golden_plate,
            timeline_path=args.timeline,
            video_path=args.video,
            out_path=out_p,
            dotenv_path=dotenv_p,
            allow_offline_fallback=bool(args.allow_offline_fallback),
        )
    elif args.mode == "le_coach":
        generate_le_coach_documentary(
            rich_dossier_path=args.dossier,
            enriched_path=args.enriched,
            out_path=out_p,
            dotenv_path=dotenv_p,
            force_regenerate=args.force,
            event_timeline_path=args.event_timeline,
            raw_video_path=args.video,
            match_dna_path=args.match_dna,
            tactical_detections_path=args.tactical_detections,
            allow_offline_fallback=bool(args.allow_offline_fallback),
        )
    else:
        generate_director_storyboard(
            dossier_path=args.dossier,
            enriched_path=args.enriched,
            out_path=out_p,
            dotenv_path=dotenv_p,
            force_regenerate=args.force,
            min_minutes=args.min_minutes,
            max_minutes=args.max_minutes,
            allow_offline_fallback=bool(args.allow_offline_fallback),
        )

    if args.synth_tts:
        audio_dir = Path(args.audio_dir) if args.audio_dir else (out_p.parent / "director_audio")
        synthesize_storyboard_audio(out_p, audio_dir, voice=args.voice)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
