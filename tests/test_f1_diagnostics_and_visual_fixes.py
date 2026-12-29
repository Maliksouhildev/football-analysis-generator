"""Milestone F1 Unit Tests: loud Gemini diagnostics, screening-trap visuals, pill deduplication, HSV referee guard, and payoffs."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from scripts.run_director_v2_breakdown import run_preflight_audit
from vision_pipeline.director_remotion_builder import (
    _read_active_pill_count_by_player,
    build_director_v2_remotion_payload,
    build_screening_trap_geometry,
    count_progressive_visual_reveals,
)
from vision_pipeline.pass3_identity_solver import diagnose_pass3_api_key
from vision_pipeline.tactical_director import generate_le_coach_documentary
from vision_pipeline.tactical_math_engine import (
    classify_hsv_kit_outlier_referees,
    compute_formation_and_subunit_geometry,
)

V13_DIR = Path("output/screen_rec_171709_v13_prod")
RAW_VIDEO = Path(r"F:\screenshots\Screen Recording 2026-12-01 171709.mp4")


class TestF1DiagnosticsAndVisualFixes(unittest.TestCase):
    def test_loud_gemini_diagnostics_and_require_live_ai_gate(self) -> None:
        # 1) Secret-free .env diagnostic helper works even when missing
        with tempfile.TemporaryDirectory() as td:
            fake_env = Path(td) / ".env"
            diag = diagnose_pass3_api_key(dotenv_path=fake_env)
            self.assertFalse(diag["found"])
            self.assertEqual(diag["source"], "dotenv_missing")
            self.assertEqual(diag["dotenv_path"], str(fake_env))

            # 2) --require-live-ai fails loudly with full diagnostic reason when key is missing
            if (V13_DIR / "rich_match_dossier.json").is_file() and (V13_DIR / "tactical_analysis_enriched.json").is_file():
                with self.assertRaises(RuntimeError) as ctx:
                    generate_le_coach_documentary(
                        rich_dossier_path=V13_DIR / "rich_match_dossier.json",
                        enriched_path=V13_DIR / "tactical_analysis_enriched.json",
                        out_path=Path(td) / "live_fail.json",
                        api_key="",
                        dotenv_path=fake_env,
                        force_regenerate=True,
                        require_live_ai=True,
                    )
                self.assertIn("require-live-ai", str(ctx.exception))

            # 3) --require-live-ai fails loudly on HTTP 403/500 with HTTP status in message
            if (V13_DIR / "rich_match_dossier.json").is_file() and (V13_DIR / "tactical_analysis_enriched.json").is_file():
                bad_resp = mock.MagicMock()
                bad_resp.status_code = 403
                bad_resp.text = "API_KEY_INVALID"
                with mock.patch("vision_pipeline.tactical_director.requests.post", return_value=bad_resp):
                    with self.assertRaises(RuntimeError) as ctx2:
                        generate_le_coach_documentary(
                            rich_dossier_path=V13_DIR / "rich_match_dossier.json",
                            enriched_path=V13_DIR / "tactical_analysis_enriched.json",
                            out_path=Path(td) / "live_http_fail.json",
                            api_key="fake-bad-key",
                            force_regenerate=True,
                            require_live_ai=True,
                        )
                self.assertIn("403", str(ctx2.exception))
                self.assertIn("API_KEY_INVALID", str(ctx2.exception))

    def test_hsv_kit_outlier_referee_guard_excludes_mislabeled_cyan_ref(self) -> None:
        # Realistic 12:04 scene: 3 white REA players, 3 purple BAR players, 1 mislabeled cyan referee tagged as REA!
        players = [
            {"track_id": 1, "team": "REA", "role": "REA", "name": "Huijsen", "norm_xy": [0.75, 0.30], "torso_hsv": [114, 20, 235], "torso_rgb": [215, 220, 235], "cyan_frac": 0.0},
            {"track_id": 2, "team": "REA", "role": "REA", "name": "Konaté", "norm_xy": [0.72, 0.50], "torso_hsv": [112, 22, 230], "torso_rgb": [210, 218, 230], "cyan_frac": 0.0},
            {"track_id": 3, "team": "REA", "role": "REA", "name": "Cucurella", "norm_xy": [0.68, 0.70], "torso_hsv": [110, 18, 240], "torso_rgb": [224, 232, 240], "cyan_frac": 0.0},
            {"track_id": 4, "team": "REA", "role": "REA", "name": "Mislabeled Ref", "norm_xy": [0.55, 0.45], "torso_hsv": [96, 175, 210], "torso_rgb": [65, 195, 220], "cyan_frac": 0.85},
            {"track_id": 5, "team": "BAR", "role": "BAR", "name": "Pedri", "norm_xy": [0.40, 0.30], "torso_hsv": [142, 72, 96], "torso_rgb": [88, 66, 94], "cyan_frac": 0.0},
            {"track_id": 6, "team": "BAR", "role": "BAR", "name": "Cancelo", "norm_xy": [0.42, 0.52], "torso_hsv": [145, 76, 92], "torso_rgb": [85, 62, 90], "cyan_frac": 0.0},
            {"track_id": 7, "team": "BAR", "role": "BAR", "name": "Martín", "norm_xy": [0.38, 0.68], "torso_hsv": [139, 68, 102], "torso_rgb": [92, 72, 100], "cyan_frac": 0.0},
        ]
        flagged = {p["track_id"]: p["is_hsv_ref_outlier"] for p in classify_hsv_kit_outlier_referees(players)}
        self.assertTrue(flagged[4])
        self.assertFalse(flagged[1])
        self.assertFalse(flagged[5])

        fg = compute_formation_and_subunit_geometry(players, {"REA": -1, "BAR": 1})
        for tm, lines in fg["team_lines"].items():
            for lkey in ("back_line", "midfield_line"):
                self.assertNotIn(4, lines[lkey]["track_ids"])
        for tm, sunits in fg["sub_units"].items():
            for su in sunits:
                self.assertNotIn(4, su["track_ids"])
        if fg["pressing_cage_polygon"]:
            self.assertNotIn(4, fg["pressing_cage_polygon"]["track_ids"])

    def test_duplicate_pill_dedup_across_loupe_actor_and_ghost_layers(self) -> None:
        dd_loupe = {
            "durationInFrames": 180,
            "visualLayers": ["spotlight_loupe"],
            "spotlightLoupe": {"targets": [{"trackId": 249, "label": "VALVERDE", "appearAtFrame": 0}]},
            "spokenTags": [{"trackId": 249, "label": "VALVERDE", "startFrame": 10, "endFrame": 80}],
        }
        self.assertEqual(_read_active_pill_count_by_player(dd_loupe, 25)["VALVERDE"], 1)

        dd_actor = {
            "durationInFrames": 180,
            "visualLayers": ["spotlight"],
            "spotlightActors": [{"trackId": 249, "label": "VALVERDE", "showPill": True}],
            "spokenTags": [{"trackId": 249, "label": "VALVERDE", "startFrame": 10, "endFrame": 80}],
        }
        self.assertEqual(_read_active_pill_count_by_player(dd_actor, 25)["VALVERDE"], 1)

        dd_ghost = {
            "durationInFrames": 240,
            "freezeFrames": 240,
            "visualLayers": ["ghost_simulation"],
            "ghostSimulation": {"defender": {"label": "CANCELO"}, "lane": {"carrierLabel": "TCHOUAMÉNI", "targetLabel": "CUCURELLA"}},
            "spokenTags": [{"trackId": 14, "label": "CANCELO", "startFrame": 50, "endFrame": 160}],
        }
        self.assertEqual(_read_active_pill_count_by_player(dd_ghost, 80)["CANCELO"], 1)

    @unittest.skipUnless(
        (V13_DIR / "rich_match_dossier.json").is_file()
        and (V13_DIR / "tactical_analysis_enriched.json").is_file()
        and (V13_DIR / "tactical_event_timeline.json").is_file()
        and RAW_VIDEO.is_file(),
        "v13_prod F1 artifacts not present",
    )
    def test_f1_full_el_clasico_documentary_and_payload_gates(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sb_p = Path(td) / "le_coach_f1.json"
            sb = generate_le_coach_documentary(
                rich_dossier_path=V13_DIR / "rich_match_dossier.json",
                enriched_path=V13_DIR / "tactical_analysis_enriched.json",
                out_path=sb_p,
                api_key="",
                force_regenerate=True,
                event_timeline_path=V13_DIR / "tactical_event_timeline.json",
                raw_video_path=RAW_VIDEO,
                allow_offline_fallback=True,
            )
            # 1) Zero "0 active pressers" robotic strings anywhere
            for b in sb["beats"]:
                self.assertNotIn("0 active pressers", b["narration_text"].lower())

            # 2) Build payload & verify all F1 gates
            payload = build_director_v2_remotion_payload(
                run_dir=V13_DIR,
                raw_video_path=RAW_VIDEO,
                extract_media=False,
                storyboard_path=sb_p,
            )
            audit = run_preflight_audit(payload)
            self.assertTrue(audit["passed"], f"F1 preflight failed: {audit['issues']}")
            self.assertEqual(audit["duplicate_pill_violations"], 0)
            self.assertEqual(audit["robotic_zero_presser_strings"], 0)
            self.assertEqual(audit["thin_long_freezes"], 0)
            self.assertEqual(audit["ref_connector_violations"], 0)

            # 3) Screening freeze (lc_ch1_c_causal) has >= 2 progressive graphics (lightBeam + barrier + steering arrow)
            ch1_c = next(s["director_data"] for s in payload["segments"] if s["director_data"]["beatId"] == "lc_ch1_c_causal")
            self.assertGreaterEqual(count_progressive_visual_reveals(ch1_c), 2)
            self.assertGreaterEqual(len((ch1_c.get("structureGeometry") or {}).get("screeningBarriers") or []), 1)
            self.assertGreaterEqual(len((ch1_c.get("structureGeometry") or {}).get("arrows") or []), 1)

            # 4) TURNOVER_LOST payoff beat carries pulsing red turnoverMarker
            ch1_d = next(s["director_data"] for s in payload["segments"] if s["director_data"]["beatId"] == "lc_ch1_d_payoff")
            self.assertIsNotNone(ch1_d.get("turnoverMarker"))

            # 5) Switch payoff beat (lc_ch2_d_payoff) runs >= 4.5s!
            ch2_d = next(s for s in payload["segments"] if s["director_data"]["beatId"] == "lc_ch2_d_payoff")
            self.assertGreaterEqual(float(ch2_d["duration"]), 4.5)


if __name__ == "__main__":
    unittest.main()
