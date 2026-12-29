"""Milestone U3 Unit Tests: Evidence-Locked 'Teach-As-You-Go' Live & Offline AI Analyst."""

from __future__ import annotations

import json
import logging
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from vision_pipeline.match_story_finder import export_match_tactical_dna, export_rich_match_dossier
from vision_pipeline.tactical_director import (
    TEACH_AS_YOU_GO_GLOSSARY,
    ensure_teach_as_you_go_first_use,
    generate_le_coach_documentary,
    validate_concept_grounding,
    validate_le_coach_documentary,
    validate_teach_as_you_go,
)

V13_DIR = Path("output/screen_rec_171709_v13_prod")


def _build_second_match_bundle(td_path: Path) -> dict[str, Path]:
    """Builds a completely independent Arsenal FC 3-0 Inter Milan fixture bundle."""
    from tests.test_match_tactical_dna import _build_second_match_synthetic_whoscored

    ws = _build_second_match_synthetic_whoscored()
    ws_p = td_path / "ws_ars_int.json"
    ws_p.write_text(json.dumps(ws, indent=2), encoding="utf-8")

    det_data = {
        "schema_version": "1.0_universal_detectors",
        "elapsed_ms": 42.0,
        "api_tokens_used": 0,
        "detector_1_marking_and_compactness": {
            "teams": {"ARS": {"defensive_scheme": "MAN_MARKING"}, "INT": {"defensive_scheme": "ZONAL_BLOCK"}},
            "man_marking_pairs": [{"defender_track_id": 1003, "attacker_track_id": 2003, "follow_pct": 0.85}],
        },
        "detector_2_rotations_drops_and_pinning": {
            "pivot_drops": [],
            "positional_permutations": [],
            "pinnings": [{"t_sec": 1882.0, "type": "PINNING", "team": "ARS"}],
        },
        "detector_3_lanes_superiorities_and_line_breaks": {
            "between_the_lines": [{"t_sec": 1456.0, "type": "BETWEEN_THE_LINES", "team": "ARS", "lane": "right_half_space"}],
            "line_breaking_passes": [{"t_sec": 1461.0, "type": "LINE_BREAKING_PASS", "team": "ARS"}],
            "numerical_superiorities": [],
            "overload_to_isolates": [{"t_sec": 1882.0, "type": "OVERLOAD_TO_ISOLATE", "team": "ARS"}],
        },
        "detector_4_pressing_triggers_shadows_and_third_man": {
            "pressing_triggers": [{"t_sec": 1458.0, "type": "PRESSING_TRIGGER", "team": "ARS"}],
            "cover_shadows": [{"t_sec": 1458.0, "type": "COVER_SHADOW", "team": "ARS"}],
            "third_man_runs": [],
        },
        "detector_5_transitions_rest_defense_and_box": {
            "rest_defenses": [],
            "high_line_offside_traps": [],
            "second_ball_battles": [],
            "cut_backs": [],
        },
        "summary_counts": {
            "man_marking_pairs": 1,
            "pivot_drops": 0,
            "positional_permutations": 0,
            "pinnings": 1,
            "between_the_lines": 1,
            "line_breaking_passes": 1,
            "numerical_superiorities": 0,
            "overload_to_isolates": 1,
            "pressing_triggers": 1,
            "cover_shadows": 1,
            "third_man_runs": 0,
            "rest_defenses": 0,
            "high_line_offside_traps": 0,
            "second_ball_battles": 0,
            "cut_backs": 0,
        },
    }
    det_p = td_path / "universal_tactical_detections.json"
    det_p.write_text(json.dumps(det_data, indent=2), encoding="utf-8")

    dossier_p = td_path / "rich_match_dossier.json"
    export_rich_match_dossier(ws_p, dossier_p)

    dna_p = td_path / "match_tactical_dna.json"
    export_match_tactical_dna(ws_p, out_path=dna_p, tactical_detections_path=det_p)

    enriched = {
        "metadata": {
            "home_team": {"name": "Arsenal FC", "short": "ARS"},
            "away_team": {"name": "Inter Milan", "short": "INT"},
            "match_clock_range": {"start_sec": 1440.0, "end_sec": 1920.0},
        },
        "pressing_analysis": [
            {
                "t_sec": 1458.0,
                "clock": "24:18",
                "pressing_team": "INT",
                "carrier_team": "ARS",
                "carrier_track_id": 1004,
                "carrier_label": "Martin Odegaard",
                "press_class": "COUNTER_PRESS",
                "press_outcome": "BROKEN",
                "counter_press_closers": 2,
                "defenders_within_12m": 4,
                "passive_defender": {"track_id": 2004, "name": "Hakan Calhanoglu", "dist_to_action_m": 4.8},
            }
        ],
        "passing_networks": [
            {
                "abs_sec": 1882.0,
                "clock": "31:22",
                "carrier_team": "ARS",
                "carrier_track_id": 1003,
                "carrier_label": "Declan Rice",
                "top_options": [
                    {
                        "receiver_track_id": 1005,
                        "receiver_label": "Bukayo Saka",
                        "openness_pct": 92,
                        "forward_gain": 14.5,
                        "pass_trajectory_style": "curved",
                    }
                ],
            }
        ],
        "counterfactual_ghosts": [
            {
                "abs_sec": 1882.0,
                "clock": "31:22",
                "is_actual_pass": True,
                "forward_gain": 14.5,
                "defender_track_id": 2002,
                "defender_label": "Alessandro Bastoni",
                "shift_distance_m": 3.4,
                "lane_prob_before": 92,
                "lane_prob_after": 11,
            }
        ],
        "spatial_geometry": [],
    }
    enriched_p = td_path / "tactical_analysis_enriched.json"
    enriched_p.write_text(json.dumps(enriched, indent=2), encoding="utf-8")

    event_timeline = {
        "sequences": [
            {
                "sequence_id": "seq_01",
                "team": "ARS",
                "start_sec": 1450.0,
                "end_sec": 1470.0,
                "start_clock": "24:10",
                "end_clock": "24:30",
                "peak_active_pressers": 2,
                "peak_retreating_screeners": 2,
                "verified_outcome": "PROGRESSION_SUCCESS",
                "outcome_reason": "Martin Odegaard splits the midfield line to set up Bukayo Saka.",
                "events": [{"t_sec": 1458.0, "active_pressers": 2, "retreating_screeners": 2}],
            },
            {
                "sequence_id": "seq_02",
                "team": "ARS",
                "start_sec": 1874.0,
                "end_sec": 1892.0,
                "start_clock": "31:14",
                "end_clock": "31:32",
                "peak_active_pressers": 3,
                "peak_retreating_screeners": 1,
                "verified_outcome": "PROGRESSION_SUCCESS",
                "outcome_reason": "Declan Rice switches wide to an isolated Bukayo Saka.",
                "events": [{"t_sec": 1882.0, "active_pressers": 3, "retreating_screeners": 1}],
            },
        ]
    }
    et_p = td_path / "tactical_event_timeline.json"
    et_p.write_text(json.dumps(event_timeline, indent=2), encoding="utf-8")

    return {
        "dossier": dossier_p,
        "enriched": enriched_p,
        "dna": dna_p,
        "det": det_p,
        "et": et_p,
    }


class TestEvidenceLockedAnalystU3(unittest.TestCase):
    def test_validate_concept_grounding_blocks_unverified_claims(self) -> None:
        # 1) Unverified concept in cited_concepts -> MUST be blocked
        bad_cite_sb = {
            "chapters": [
                {
                    "chapter_id": "ch_1",
                    "chapter_type": "tactical_4beat",
                    "verified_concepts": ["ZONAL_BLOCK", "BETWEEN_THE_LINES"],
                    "cited_concepts": ["ZONAL_BLOCK", "THIRD_MAN_RUN"],
                    "beats": [{"beat_id": "b1", "narration_text": "They sit in a compact zonal block."}],
                }
            ]
        }
        errs = validate_concept_grounding(bad_cite_sb)
        self.assertTrue(any("THIRD_MAN_RUN" in e for e in errs), f"Expected THIRD_MAN_RUN violation, got: {errs}")

        # 2) Hallucinated concept mentioned in narration text (even if omitted from cited_concepts) -> MUST be blocked
        bad_text_sb = {
            "chapters": [
                {
                    "chapter_id": "ch_1",
                    "chapter_type": "tactical_4beat",
                    "verified_concepts": ["ZONAL_BLOCK"],
                    "cited_concepts": ["ZONAL_BLOCK"],
                    "beats": [{"beat_id": "b1", "narration_text": "Look at that pinning — holding the fullback wide so a teammate is free inside."}],
                }
            ]
        }
        errs2 = validate_concept_grounding(bad_text_sb)
        self.assertTrue(any("PINNING" in e for e in errs2), f"Expected PINNING violation, got: {errs2}")

        # 3) Clean evidence-locked chapter -> 0 violations
        good_sb = {
            "chapters": [
                {
                    "chapter_id": "ch_1",
                    "chapter_type": "tactical_4beat",
                    "verified_concepts": ["PINNING", "OVERLOAD_TO_ISOLATE"],
                    "cited_concepts": ["PINNING"],
                    "beats": [
                        {
                            "beat_id": "b1",
                            "narration_text": "That is pinning — holding a defender wide so a teammate stays free inside.",
                        }
                    ],
                }
            ]
        }
        self.assertEqual(validate_concept_grounding(good_sb), [])

    def test_teach_as_you_go_validator_and_first_use_auto_glossary(self) -> None:
        # Verify all 9 required terms are covered in TEACH_AS_YOU_GO_GLOSSARY
        required_terms = [
            "cover shadow",
            "pinning",
            "half-space",
            "between the lines",
            "third-man run",
            "rest defense",
            "overload to isolate",
            "line-breaking pass",
            "man-marking",
        ]
        for term in required_terms:
            self.assertIn(term, TEACH_AS_YOU_GO_GLOSSARY)
            # Bare first use WITHOUT explanation -> MUST fail validator
            bare_errs = validate_teach_as_you_go(f"Watch how they use {term} to win territory.")
            self.assertGreaterEqual(len(bare_errs), 1, f"Bare first use of '{term}' should fail teach-as-you-go check")

            # After ensure_teach_as_you_go_first_use(), first use passes AND second bare mention also passes!
            beats = [
                {"beat_id": "b1", "narration_text": f"Watch how they use {term} to win territory."},
                {"beat_id": "b2", "narration_text": f"Moments later that same {term} decides the move."},
            ]
            ensure_teach_as_you_go_first_use(beats)
            self.assertEqual(validate_teach_as_you_go(beats), [], f"Auto-glossed '{term}' failed validation: {beats}")
            # Second beat must NOT have redundant definition injected
            self.assertNotIn("—", beats[1]["narration_text"])

    def test_live_gemini_evidence_lock_rejects_unverified_concepts_and_logs_traceback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            paths = _build_second_match_bundle(td_p)

            # 1) Mock Gemini returning hallucinated THIRD_MAN_RUN in cited_concepts and beat text -> rejected!
            captured_payload: dict = {}
            fake_resp = mock.MagicMock()
            fake_resp.status_code = 200
            fake_resp.json.return_value = {
                "candidates": [{
                    "content": {
                        "parts": [{
                            "text": json.dumps({
                                "chapters": {
                                    "chapter_1": {"cited_concepts": ["PRESSING_TRIGGER", "THIRD_MAN_RUN"]},
                                    "chapter_2": {"cited_concepts": ["OVERLOAD_TO_ISOLATE", "PINNING"]},
                                },
                                "narrations": {
                                    "lc_00_paradox": "Arsenal FC won three nil by carving open Inter Milan's midfield shape.",
                                    "lc_ch1_a_board": "Look at how Martin Odegaard settles between the lines — the open pocket behind midfield and ahead of the back line.",
                                    "lc_ch1_b_loupe": "Watch Odegaard turn as two pressers arrive.",
                                    # Hallucinated THIRD_MAN_RUN (NOT in verified_concepts!) -> MUST be rejected back to safe fallback!
                                    "lc_ch1_c_causal": "Why does this break open? Because of a third-man run — a late runner sprinting onto the bounce pass.",
                                    "lc_ch1_d_payoff": "Odegaard drives straight forward into open space.",
                                    "lc_ch2_a_board": "Now compare that move to overload to isolate — crowding one side of the pitch to free a runner on the far flank.",
                                    "lc_ch2_b_loupe": "Declan Rice lifts his head while Bukayo Saka uses pinning — holding a defender wide so a teammate stays free inside.",
                                    "lc_ch2_c_causal": "When three defenders collapse centrally, Alessandro Bastoni must tuck inside to close that lane.",
                                    "lc_ch2_d_payoff": "Watch the switch land cleanly as Saka drives at the box.",
                                    "lc_98_stats_proof": "Across ninety minutes Arsenal FC controlled territory and kept Inter Milan scoreless.",
                                    "lc_99_debate_cta": "Did Arsenal's central pockets or wide switches decide this match?",
                                },
                            })
                        }]
                    }
                }]
            }

            def _fake_post(url, json=None, timeout=60):
                captured_payload["body"] = json
                return fake_resp

            with mock.patch("vision_pipeline.tactical_director.requests.post", side_effect=_fake_post):
                sb_live = generate_le_coach_documentary(
                    rich_dossier_path=paths["dossier"],
                    enriched_path=paths["enriched"],
                    out_path=td_p / "live_ars_int.json",
                    api_key="dummy-live-key",
                    force_regenerate=True,
                    event_timeline_path=paths["et"],
                    match_dna_path=paths["dna"],
                    tactical_detections_path=paths["det"],
                )

            self.assertEqual(sb_live["director_mode"], "gemini_2.5_flash")
            self.assertEqual(sb_live["source"], "gemini:gemini-2.5-flash")
            self.assertEqual(validate_le_coach_documentary(sb_live), [])
            # Verify prompt included Match DNA + 5-Detector Fact Sheet + chapter verified_concepts
            prompt_txt = captured_payload["body"]["contents"][0]["parts"][0]["text"]
            self.assertIn("match_dna_themes", prompt_txt)
            self.assertIn("five_detector_fact_sheet", prompt_txt)
            self.assertIn("chapter_1_verified_concepts", prompt_txt)
            # Verify hallucinated THIRD_MAN_RUN was stripped from chapter_1 cited_concepts AND rejected from lc_ch1_c_causal!
            ch1 = next(c for c in sb_live["chapters"] if c["chapter_id"] == "chapter_01_press_4beat")
            self.assertNotIn("THIRD_MAN_RUN", ch1["cited_concepts"])
            self.assertTrue(set(ch1["cited_concepts"]) <= set(ch1["verified_concepts"]))
            b1c = next(b for b in sb_live["beats"] if b["beat_id"] == "lc_ch1_c_causal")
            self.assertNotIn("third-man", b1c["narration_text"].lower())

            # 2) Exception path logs full traceback loudly and falls back cleanly to offline_tactical_analyst
            with mock.patch("vision_pipeline.tactical_director.requests.post", side_effect=RuntimeError("network_boom")):
                with self.assertLogs("vision_pipeline.tactical_director", level=logging.ERROR) as cm:
                    sb_err = generate_le_coach_documentary(
                        rich_dossier_path=paths["dossier"],
                        enriched_path=paths["enriched"],
                        out_path=td_p / "err_ars_int.json",
                        api_key="dummy-live-key",
                        force_regenerate=True,
                        max_retries=1,
                        event_timeline_path=paths["et"],
                        match_dna_path=paths["dna"],
                        tactical_detections_path=paths["det"],
                        allow_offline_fallback=True,
                    )
            self.assertEqual(sb_err["director_mode"], "offline_tactical_analyst")
            self.assertTrue(any("Traceback" in msg and "network_boom" in msg for msg in cm.output))

    def test_second_match_synthetic_fixture_universal_zero_clasico_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            paths = _build_second_match_bundle(td_p)
            sb = generate_le_coach_documentary(
                rich_dossier_path=paths["dossier"],
                enriched_path=paths["enriched"],
                out_path=td_p / "offline_ars_int.json",
                api_key="",
                force_regenerate=True,
                event_timeline_path=paths["et"],
                match_dna_path=paths["dna"],
                tactical_detections_path=paths["det"],
                allow_offline_fallback=True,
            )
            self.assertEqual(sb["director_mode"], "offline_tactical_analyst")
            self.assertTrue(sb["match_dna_grounded"])
            self.assertTrue(sb["tactical_detectors_grounded"])
            self.assertFalse(sb["api_diagnostic"]["key_detected"])
            self.assertEqual(validate_le_coach_documentary(sb), [])
            self.assertEqual(validate_concept_grounding(sb), [])
            self.assertEqual(validate_teach_as_you_go(sb), [])

            # Check every tactical chapter enforces cited_concepts <= verified_concepts
            tac_chs = [c for c in sb["chapters"] if c["chapter_type"] == "tactical_4beat"]
            self.assertEqual(len(tac_chs), 2)
            for ch in tac_chs:
                self.assertGreaterEqual(len(ch["verified_concepts"]), 1)
                self.assertGreaterEqual(len(ch["cited_concepts"]), 1)
                self.assertTrue(set(ch["cited_concepts"]) <= set(ch["verified_concepts"]))

            # Verify rich Arsenal vs Inter match script with ZERO El Clasico leakage & zero "0 active pressers"
            full_text = " ".join(b["narration_text"] for b in sb["beats"])
            self.assertIn("Arsenal FC", full_text)
            self.assertIn("Inter Milan", full_text)
            self.assertIn("Martin Odegaard", full_text)
            self.assertIn("Bukayo Saka", full_text)
            self.assertNotIn("0 active pressers", full_text.lower())

            # First-use Teach-As-You-Go explanations appear naturally inline
            self.assertIn("overload to isolate —", full_text.lower())
            self.assertIn("pinning —", full_text.lower())

            for forbidden in (
                "barcelona", "real madrid", "valverde", "tchouam", "cucurella",
                "cancelo", "lunin", "diomande", "huijsen", "mbapp", "pedri",
            ):
                self.assertNotIn(forbidden, full_text.lower(), f"El Clasico leakage '{forbidden}' in second-match script!")

    @unittest.skipUnless(
        (V13_DIR / "rich_match_dossier.json").is_file()
        and (V13_DIR / "tactical_analysis_enriched.json").is_file()
        and (V13_DIR / "match_tactical_dna.json").is_file()
        and (V13_DIR / "universal_tactical_detections.json").is_file(),
        "v13_prod U3 fixtures not present",
    )
    def test_real_match_with_dna_and_detectors_evidence_locked(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sb = generate_le_coach_documentary(
                rich_dossier_path=V13_DIR / "rich_match_dossier.json",
                enriched_path=V13_DIR / "tactical_analysis_enriched.json",
                out_path=Path(td) / "le_coach_u3.json",
                api_key="",
                force_regenerate=True,
                event_timeline_path=V13_DIR / "tactical_event_timeline.json",
                match_dna_path=V13_DIR / "match_tactical_dna.json",
                tactical_detections_path=V13_DIR / "universal_tactical_detections.json",
                allow_offline_fallback=True,
            )
            self.assertTrue(sb["match_dna_grounded"])
            self.assertTrue(sb["tactical_detectors_grounded"])
            self.assertEqual(validate_le_coach_documentary(sb), [])
            self.assertEqual(validate_concept_grounding(sb), [])
            self.assertEqual(validate_teach_as_you_go(sb), [])


if __name__ == "__main__":
    unittest.main()
