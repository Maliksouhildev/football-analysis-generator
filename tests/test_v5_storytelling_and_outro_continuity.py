"""
V5 Prompt 2 Unit & Continuity Gate Tests:
  1. Plain-English Explainer Voice (`find_stiff_jargon_violations`): bans dry textbook coaching phrases
     ('possession circulates', 'probe for an opening', 'commit to the carrier', 'central lane', 'structural cause')
     while accepting vivid everyday football storytelling.
  2. Strict Script-to-Outro Continuity (`build_verified_outro_chain` + `validate_outro_chain_continuity`):
     - Excludes off-screen/un-narrated players (e.g., Arda Güler when never mentioned in beats).
     - Includes credited passers ONLY when actually narrated.
     - Fails loudly if an Outro entity is absent from the narrated beats.
  3. End-to-End `StatsProofCard` & `ParadoxHookIntro` binding in `build_golden_plate_proof_payload()` +
     `validate_golden_plate_render_gate()` OutroContinuityGate enforcement.
  4. `generate_golden_plate_director_script` offline/live prompt produces zero stiff jargon & 100% Outro continuity.
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from vision_pipeline.fullmatch_documentary_builder import (
    build_golden_plate_proof_payload,
    validate_golden_plate_render_gate,
)
from vision_pipeline.tactical_director import (
    build_verified_outro_chain,
    find_stiff_jargon_violations,
    generate_golden_plate_director_script,
    validate_golden_plate_director_script,
    validate_outro_chain_continuity,
)


class TestV5StorytellingAndOutroContinuity(unittest.TestCase):
    def test_1_stiff_jargon_ban_vs_plain_english_storyteller(self) -> None:
        bad_samples = [
            "Possession circulates through midfield as both sides probe for an opening.",
            "The defender must commit to the carrier or protect the central lane.",
            "Freeze one shows the structural cause behind the goal.",
        ]
        for s in bad_samples:
            hits = find_stiff_jargon_violations(s)
            self.assertGreater(len(hits), 0, f"Expected stiff jargon violation in: {s}")

        good_samples = [
            "Barcelona pushed all the way up to the halfway line—leaving a massive empty highway behind them.",
            "If the defender steps out to stop Camavinga, Mbappé is left completely free in front of goal.",
            "If he stays with Mbappé, Camavinga walks straight in.",
        ]
        for s in good_samples:
            self.assertEqual(find_stiff_jargon_violations(s), [], f"False positive on plain English: {s}")

    def test_2_outro_chain_excludes_unnarrated_passer_and_validates_continuity(self) -> None:
        ws_sum = {
            "throughball": {"player": "Arda Güler", "dist_m": 28.0},
            "assist": {"player": "Eduardo Camavinga"},
            "goal": {"player": "Kylian Mbappé"},
        }
        # Beats NEVER mention Arda Güler (reproducing V4 bug!)
        beats_no_guler = [
            {
                "beat_id": "gp_01_live_buildup",
                "narration_text": "Jude Bellingham wins the loose ball and flips the counter instantly.",
                "playerTags": [{"track_id": 5, "name": "Jude Bellingham", "team": "REA"}],
            },
            {
                "beat_id": "gp_03_live_transition",
                "narration_text": "Eduardo Camavinga sprints straight into the empty box.",
                "playerTags": [{"track_id": 6, "name": "Eduardo Camavinga", "team": "REA"}],
            },
            {
                "beat_id": "gp_05_live_climax",
                "narration_text": "Camavinga squares it across and Kylian Mbappé taps it home.",
                "playerTags": [{"track_id": 10, "name": "Kylian Mbappé", "team": "REA"}],
            },
        ]
        chain = build_verified_outro_chain(beats_no_guler, ws_sum, {"name": "Kylian Mbappé"})
        self.assertNotIn("GÜLER", chain["display_text"].upper())
        self.assertNotIn("Arda Güler", chain["players"])
        self.assertIn("CAMAVINGA 1v1", chain["display_text"])
        self.assertIn("MBAPPÉ FINISH", chain["display_text"])
        self.assertEqual(validate_outro_chain_continuity({"beats": beats_no_guler, "outro_chain": chain}), [])

        # Tampered chain crediting off-screen Arda Güler MUST fail validation!
        bad_chain = {
            "steps": [{"player": "Arda Güler", "label": "GÜLER 28M PASS", "role": "pass"}],
            "players": ["Arda Güler"],
            "display_text": "GÜLER 28M PASS  →  CAMAVINGA 1v1  →  MBAPPÉ FINISH",
        }
        errs = validate_outro_chain_continuity({"beats": beats_no_guler, "outro_chain": bad_chain})
        self.assertEqual(errs, ["outro_chain_unmentioned_player:Arda Güler"])

        # When Güler IS narrated, GÜLER 28M PASS is legitimately included
        beats_with_guler = list(beats_no_guler)
        beats_with_guler[0] = {
            "beat_id": "gp_01_live_buildup",
            "narration_text": "Arda Güler clips a 28-meter pass straight over the high line.",
            "playerTags": [{"track_id": 15, "name": "Arda Güler", "team": "REA"}],
        }
        chain_ok = build_verified_outro_chain(beats_with_guler, ws_sum, {"name": "Kylian Mbappé"})
        self.assertIn("GÜLER 28M PASS", chain_ok["display_text"])
        self.assertEqual(validate_outro_chain_continuity({"beats": beats_with_guler, "outro_chain": chain_ok}), [])

    def test_3_stats_proof_card_and_render_gate_enforce_outro_continuity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            vid_p = td_p / "slice.mp4"
            vw = cv2.VideoWriter(str(vid_p), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 180))
            for _ in range(240):
                vw.write(np.full((180, 320, 3), (45, 130, 50), dtype=np.uint8))
            vw.release()

            gp_p = td_p / "gp.json"
            gp_p.write_text(
                json.dumps({
                    "attack_team": "REA",
                    "defend_team": "BAR",
                    "archetypes": [
                        {
                            "archetype_id": "LINE_BREAKING_PASS",
                            "peak_t_s": 12.0,
                            "score": 0.92,
                            "involved_players": [
                                {"track_id": 6, "name": "Eduardo Camavinga", "team": "REA", "px": [900, 620], "x_m": 64.0, "y_m": 32.0},
                                {"track_id": 10, "name": "Kylian Mbappé", "team": "REA", "px": [1320, 480], "x_m": 82.0, "y_m": 24.0},
                            ],
                            "overlay_spec": {"type": "line_breaking_pass", "coords_m": [[64.0, 32.0], [82.0, 24.0]]},
                        }
                    ],
                }),
                encoding="utf-8",
            )
            sc_p = td_p / "script.json"
            sc_p.write_text(
                json.dumps({
                    "director_mode": "gemini_2.5_flash",
                    "t_climax_s": 20.0,
                    "finish_type": "close-range tap-in",
                    "whoscored_chain_summary": {
                        "throughball": {"player": "Arda Güler", "dist_m": 28.0},
                        "assist": {"player": "Eduardo Camavinga"},
                        "goal": {"player": "Kylian Mbappé"},
                    },
                    "climax_scorer": {"name": "Kylian Mbappé", "team": "REA"},
                    "beats": [
                        {
                            "beat_id": "gp_01_live_buildup",
                            "beat_type": "live",
                            "play_start_s": 0.0,
                            "play_end_s": 12.0,
                            "playbackRate": 1.0,
                            "narration_text": "Barcelona pushed up to the halfway line, leaving huge grass behind them.",
                            "playerTags": [{"track_id": 6, "name": "Eduardo Camavinga", "team": "REA", "start_frame": 10, "end_frame": 100, "anchor_px": [900, 620]}],
                        },
                        {
                            "beat_id": "gp_02_freeze_cause1",
                            "beat_type": "freeze",
                            "freeze_at_s": 12.0,
                            "play_start_s": 12.0,
                            "play_end_s": 12.0,
                            "freeze_duration_s": 5.0,
                            "playbackRate": 0.0,
                            "archetype_id": "LINE_BREAKING_PASS",
                            "narration_text": "If the defender steps to Camavinga, Mbappé is completely free in front of goal.",
                            "playerTags": [{"track_id": 6, "name": "Eduardo Camavinga", "team": "REA", "start_frame": 0, "end_frame": 140, "anchor_px": [900, 620]}],
                        },
                        {
                            "beat_id": "gp_03_live_climax",
                            "beat_type": "live",
                            "play_start_s": 12.0,
                            "play_end_s": 24.0,
                            "playbackRate": 1.0,
                            "is_climax_beat": True,
                            "narration_text": "Camavinga squares it across and Mbappé taps it into the open net.",
                            "playerTags": [{"track_id": 10, "name": "Kylian Mbappé", "team": "REA", "start_frame": 20, "end_frame": 200, "anchor_px": [1320, 480]}],
                        },
                    ],
                }),
                encoding="utf-8",
            )
            tl_p = td_p / "tl.json"
            tl_p.write_text(
                json.dumps({
                    "metadata": {"fps": 30.0},
                    "keyframes_1hz": [
                        {
                            "sec": 12.0,
                            "players": [
                                {"track_id": 6, "name": "Eduardo Camavinga", "team": "REA", "bbox": [880, 540, 920, 620]},
                                {"track_id": 10, "name": "Kylian Mbappé", "team": "REA", "bbox": [1300, 400, 1340, 480]},
                                {"track_id": 21, "name": "Pau Cubarsí", "team": "BAR", "bbox": [1100, 460, 1140, 540]},
                                {"track_id": 22, "name": "Alejandro Balde", "team": "BAR", "bbox": [1130, 580, 1170, 660]},
                            ],
                        }
                    ],
                }),
                encoding="utf-8",
            )

            payload = build_golden_plate_proof_payload(
                director_script_path=sc_p,
                golden_plate_path=gp_p,
                slice_video_path=vid_p,
                run_dir=td_p,
                docker_renders_dir=td_p,
                include_intro_sec=2.4,
                include_outro_sec=3.0,
                extract_media=False,
                timeline_path=tl_p,
            )

            outro_dd = next(s["director_data"] for s in payload["segments"] if s["id"] == "gp_99_outro")
            intro_dd = next(s["director_data"] for s in payload["segments"] if s["id"] == "gp_00_intro")
            verdict_q = outro_dd["statsProofCard"]["debatePhase"]["question"]
            chip_vals = " ".join(c["value"] for c in intro_dd["paradoxHookIntro"]["statChips"])

            # Güler was NEVER narrated -> MUST NOT appear on StatsProofCard or ParadoxHookIntro!
            self.assertNotIn("GÜLER", verdict_q.upper())
            self.assertNotIn("GÜLER", chip_vals.upper())
            self.assertIn("CAMAVINGA 1v1", verdict_q)
            self.assertIn("MBAPPÉ FINISH", verdict_q)

            # Tampering outroChain to re-introduce off-screen Güler MUST trip the render gate!
            outro_dd["outroChain"]["players"].append("Arda Güler")
            with self.assertRaises(RuntimeError) as ctx:
                validate_golden_plate_render_gate(payload, fps=30.0)
            self.assertIn("OutroContinuityGate failed", str(ctx.exception))

    def test_4_offline_fallback_uses_plain_english_and_zero_stiff_jargon(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            gp_p = td_p / "gp.json"
            gp_p.write_text(
                json.dumps({
                    "attack_team": "REA",
                    "defend_team": "BAR",
                    "climax_anchor": {"climax": {"finish_type": "tap-in"}, "slice": {"slice_duration_sec": 24.0, "climax_local_sec": 20.0}},
                    "archetypes": [{"archetype_id": "RUN_IN_BEHIND", "peak_t_s": 12.0, "confidence": 92, "metrics": {}, "involved_players": []}],
                }),
                encoding="utf-8",
            )
            tl_p = td_p / "tl.json"
            tl_p.write_text(json.dumps({"metadata": {"fps": 30.0}, "keyframes_1hz": []}), encoding="utf-8")
            sc = generate_golden_plate_director_script(
                golden_plate_path=gp_p,
                timeline_path=tl_p,
                video_path=td_p / "missing.mp4",
                out_path=td_p / "out.json",
                api_key="",
                allow_offline_fallback=True,
            )
            errs = validate_golden_plate_director_script(sc, strict_why_gate=True, strict_storyteller_gate=True)
            self.assertEqual(errs, [], f"Expected zero storyteller/continuity errors, got: {errs}")
            self.assertIn("outro_chain", sc)


if __name__ == "__main__":
    unittest.main()
