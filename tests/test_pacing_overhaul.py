"""Tests for documentary pacing overhaul, voice speed, screen-time ratios, and textbook ban."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from scripts.run_director_v2_breakdown import run_preflight_audit
from src.rendering.audio_engine import AudioEngine, DEFAULT_KOKORO_SPEED
from vision_pipeline.director_remotion_builder import (
    build_director_v2_remotion_payload,
    compute_pacing_audit,
)
from vision_pipeline.tactical_director import (
    DEFAULT_TAIL_PAD_SEC,
    DEFAULT_TTS_SPEED,
    FREEZE_BEAT_MAX_SEC,
    INTRO_MAX_SEC,
    OUTRO_MAX_SEC,
    build_full_match_chapter_arc,
    find_textbook_definition_violations,
    generate_le_coach_documentary,
    validate_le_coach_documentary,
)

V13_DIR = Path("output/screen_rec_171709_v13_prod")
RAW_VIDEO = Path(r"F:\screenshots\Screen Recording 2026-12-01 171709.mp4")


class TestPacingOverhaul(unittest.TestCase):
    def test_audio_engine_speed_and_pad_defaults(self) -> None:
        self.assertAlmostEqual(DEFAULT_KOKORO_SPEED, 1.15, places=2)
        self.assertAlmostEqual(DEFAULT_TTS_SPEED, 1.15, places=2)
        self.assertGreaterEqual(DEFAULT_TAIL_PAD_SEC, 0.15)
        self.assertLessEqual(DEFAULT_TAIL_PAD_SEC, 0.25)
        eng = AudioEngine()
        self.assertAlmostEqual(eng.speed, 1.15, places=2)

    def test_textbook_definition_and_detector_name_ban(self) -> None:
        bad_samples = [
            "Notice the pinning: holding a defender wide so a teammate stays free inside.",
            "That is overload to isolate — crowding one side of the pitch to free a runner on the far flank.",
            "He steps between the lines, meaning the open pocket behind midfield.",
            "Detector 1 fired here with two man_marking_pairs in universal_tactical_detections.",
        ]
        for sample in bad_samples:
            hits = find_textbook_definition_violations(sample)
            self.assertGreaterEqual(len(hits), 1, f"Expected violation on: {sample}")

        clean_sample = (
            "Valverde pulls the fullback wide, opening a clean central channel straight to Mbappé."
        )
        self.assertEqual(find_textbook_definition_violations(clean_sample), [])

    def test_full_match_varied_chapter_arc_targets_7_to_9_minutes(self) -> None:
        dna = {
            "mode": "full_match_90m",
            "climax_windows": [
                {"headline": f"Climax {i}", "clock_range": f"{i*12}:00-{i*12+1}:00", "verified_concepts": ["PRESSING_TRIGGER"]}
                for i in range(1, 7)
            ],
        }
        arc = build_full_match_chapter_arc(dna, "Home FC", "Away FC", target_total_sec=480.0)
        self.assertGreaterEqual(len(arc), 6)
        self.assertLessEqual(len(arc), 7)
        total = sum(c["duration_sec"] for c in arc)
        moving = sum(c["moving_sec"] for c in arc)
        frozen = sum(c["frozen_sec"] for c in arc)
        max_fz = max(c["max_single_freeze_sec"] for c in arc)
        self.assertGreaterEqual(total, 420.0)
        self.assertLessEqual(total, 540.0)
        self.assertGreaterEqual((moving / total) * 100.0, 58.0)
        self.assertLessEqual((frozen / total) * 100.0, 42.0)
        self.assertLessEqual(max_fz, 7.5)
        self.assertLessEqual(arc[0]["duration_sec"], INTRO_MAX_SEC)
        self.assertLessEqual(arc[-1]["duration_sec"], OUTRO_MAX_SEC)

    def test_compute_pacing_audit_fails_slow_slideshow(self) -> None:
        slow_payload = {
            "metadata": {"director_mode": "offline_tactical_analyst"},
            "segments": [
                {"director_data": {"beatRole": "paradox_hook", "durationInFrames": 540, "freezeFrames": 540, "preRollFrames": 0, "resumeFrames": 0}},
                {"director_data": {"beatRole": "causal_freeze", "durationInFrames": 360, "freezeFrames": 360, "preRollFrames": 0, "resumeFrames": 0}},
                {"director_data": {"beatRole": "unfrozen_payoff", "durationInFrames": 180, "freezeFrames": 0, "preRollFrames": 0, "resumeFrames": 180}},
                {"director_data": {"beatRole": "stats_proof_outro", "durationInFrames": 900, "freezeFrames": 0, "preRollFrames": 0, "resumeFrames": 900}},
            ],
        }
        pa = compute_pacing_audit(slow_payload, fps=30.0)
        self.assertGreater(pa["frozen_pct"], 45.0)
        self.assertGreater(pa["max_single_freeze_sec"], 8.0)
        self.assertFalse(pa["passed_pacing_gate"])

    @unittest.skipUnless(
        (V13_DIR / "rich_match_dossier.json").is_file()
        and (V13_DIR / "tactical_analysis_enriched.json").is_file()
        and (V13_DIR / "tactical_timeline.json").is_file()
        and RAW_VIDEO.is_file(),
        "v13_prod or raw clip not present",
    )
    def test_real_clip_storyboard_and_payload_pass_pacing_gates(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            sb_path = td_p / "le_coach_paced.json"
            sb = generate_le_coach_documentary(
                rich_dossier_path=V13_DIR / "rich_match_dossier.json",
                enriched_path=V13_DIR / "tactical_analysis_enriched.json",
                out_path=sb_path,
                api_key="",
                force_regenerate=True,
                event_timeline_path=V13_DIR / "tactical_event_timeline.json",
                match_dna_path=V13_DIR / "match_tactical_dna.json",
                tactical_detections_path=V13_DIR / "universal_tactical_detections.json",
                allow_offline_fallback=True,
            )
            self.assertEqual(validate_le_coach_documentary(sb), [])
            for b in sb["beats"]:
                self.assertEqual(find_textbook_definition_violations(b["narration_text"]), [])
                if b["beat_role"] in ("board_state_freeze", "causal_freeze"):
                    self.assertLessEqual(float(b["freeze_max_sec"]), FREEZE_BEAT_MAX_SEC)

            payload = build_director_v2_remotion_payload(
                run_dir=V13_DIR,
                raw_video_path=RAW_VIDEO,
                docker_renders_dir=td_p / "renders",
                extract_media=False,
                storyboard_path=sb_path,
            )
            pa = compute_pacing_audit(payload, fps=30.0)
            self.assertTrue(pa["passed_pacing_gate"], f"Pacing gate failed: {pa}")
            self.assertGreaterEqual(pa["moving_pct"], 58.0, f"Moving % too low: {pa}")
            self.assertLessEqual(pa["frozen_pct"], 42.0, f"Frozen % too high: {pa}")
            self.assertLessEqual(pa["max_single_freeze_sec"], FREEZE_BEAT_MAX_SEC)
            self.assertLessEqual(pa["intro_duration_sec"], INTRO_MAX_SEC)
            self.assertLessEqual(pa["outro_duration_sec"], OUTRO_MAX_SEC)

            intro_seg = payload["segments"][0]["director_data"]
            self.assertTrue(intro_seg["paradoxHookIntro"]["backgroundVideoUrl"])
            self.assertEqual(intro_seg["freezeFrames"], 0)

            audit = run_preflight_audit(payload)
            self.assertEqual(audit["textbook_definition_violations"], 0)
            self.assertTrue(audit["pacing_audit"]["passed_pacing_gate"])
            # Make sure saved JSON carries pacing_audit
            saved_p = json.loads((V13_DIR / "remotion_director_v2_payload.json").read_text(encoding="utf-8"))
            self.assertIn("pacing_audit", saved_p["metadata"])


if __name__ == "__main__":
    unittest.main()
