"""Tests for Golden Plate overlay mapping and Hard Pre-Render Safety Gate."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from vision_pipeline.fullmatch_documentary_builder import (
    build_golden_plate_proof_payload,
    map_golden_plate_overlays_to_beat,
    validate_golden_plate_render_gate,
)


def _valid_base_payload() -> dict:
    return {
        "title": "TEST PROOF",
        "homeTeam": "BAR",
        "awayTeam": "REA",
        "score": "1.0x",
        "compositionId": "TacticalMasterclass",
        "segments": [
            {
                "id": "gp_00_intro",
                "durationInFrames": 225,
                "freezeFrames": 0,
                "director_data": {
                    "beatId": "gp_00_intro",
                    "beatRole": "paradox_hook",
                    "beatType": "live",
                    "playbackRate": 1.0,
                    "freezeFrames": 0,
                    "resumeFrames": 225,
                    "durationInFrames": 225,
                    "overlayCount": 1,
                },
            },
            {
                "id": "gp_01_live",
                "durationInFrames": 360,
                "freezeFrames": 0,
                "director_data": {
                    "beatId": "gp_01_live",
                    "beatRole": "unfrozen_payoff",
                    "beatType": "live",
                    "playbackRate": 1.0,
                    "freezeFrames": 0,
                    "resumeFrames": 360,
                    "durationInFrames": 360,
                    "overlayCount": 2,
                },
            },
            {
                "id": "gp_02_freeze",
                "durationInFrames": 150,
                "freezeFrames": 150,
                "director_data": {
                    "beatId": "gp_02_freeze",
                    "beatRole": "causal_freeze",
                    "beatType": "freeze",
                    "playbackRate": 0.0,
                    "freezeFrames": 150,
                    "resumeFrames": 0,
                    "durationInFrames": 150,
                    "overlayCount": 3,
                },
            },
        ],
        "metadata": {
            "director_mode": "gemini_2.5_flash",
            "t_climax_s": 20.0,
            "slice_duration_s": 24.0,
        },
    }


class TestGoldenPlateOverlaysAndGate(unittest.TestCase):
    def test_map_all_primitives_and_player_tags(self) -> None:
        player_tags = [
            {
                "track_id": 7,
                "name": "Arda Güler",
                "label": "GULER",
                "team": "REA",
                "start_sec": 0.0,
                "end_sec": 1.5,
                "anchor_px": [600.0, 700.0],
                "trajectory": [
                    {"t_s": 0.0, "px": [600.0, 700.0]},
                    {"t_s": 2.0, "px": [720.0, 680.0]},
                ],
            }
        ]

        cases = [
            (
                "pressing_cage",
                "freeze",
                [
                    {"name": "A", "px": [300, 400]},
                    {"name": "B", "px": [600, 380]},
                    {"name": "C", "px": [520, 620]},
                ],
                "webs",
            ),
            (
                "cover_shadow_cone",
                "freeze",
                [
                    {"name": "Bellingham", "px": [900, 650]},
                    {"name": "Def", "px": [1050, 670]},
                    {"name": "Rec", "px": [520, 620]},
                ],
                "radars",
            ),
            (
                "pass_vector",
                "live",
                [
                    {"name": "Passer", "px": [400, 500]},
                    {"name": "Receiver", "px": [900, 460]},
                ],
                "arrows",
            ),
            (
                "curved_arrow",
                "freeze",
                [{"name": "False Nine", "px": [800, 500]}],
                "arrows",
            ),
            (
                "hatched_zone",
                "freeze",
                [{"name": "Midfielder", "px": [850, 550]}],
                "zones",
            ),
            (
                "formation_line",
                "freeze",
                [
                    {"name": "CB1", "px": [600, 400]},
                    {"name": "CB2", "px": [620, 620]},
                ],
                "webs",
            ),
            (
                "spotlight_ring",
                "freeze",
                [{"name": "Pin", "px": [1100, 520]}],
                "zones",
            ),
        ]

        for prim, btype, players, expected_key in cases:
            with self.subTest(primitive=prim, beat_type=btype):
                arch = {
                    "archetype_id": f"TEST_{prim.upper()}",
                    "involved_players": players,
                    "overlay_spec": {"primitive": prim, "label": prim.upper(), "color": "#EEFF41"},
                }
                res = map_golden_plate_overlays_to_beat(
                    beat_type=btype,
                    player_tags=player_tags,
                    archetype=arch,
                    seg_frames=120,
                    beat_play_start_s=0.0,
                    beat_play_end_s=4.0,
                    fps=30.0,
                )
                self.assertGreater(res["overlayCount"], 0)
                self.assertEqual(len(res["spokenTags"]), 1)
                self.assertEqual(len(res["spokenTags"][0]["trajectory"]), 120)
                self.assertEqual(len(res["spokenTags"][0]["visibility"]), 120)
                # Zero tolerance: legacy beams and hatched structureGeometry never emitted!
                self.assertIsNone(res["structureGeometry"])
                self.assertIsNone(res["lightBeams"])
                if btype == "freeze":
                    self.assertIsNotNone(res["dkFalcon"])
                    self.assertGreater(len(res["dkFalcon"][expected_key]), 0)
                    self.assertGreaterEqual(len(res["dkFalcon"]["discs"]), 2)
                    self.assertIn("dk_falcon_pitch", res["visualLayers"])
                else:
                    # Live moving beats render ONLY per-frame tracked player ground discs + borderless tags
                    self.assertIsNone(res["dkFalcon"])
                    self.assertNotIn("dk_falcon_pitch", res["visualLayers"])

    def test_gate_passes_valid_payload(self) -> None:
        gate = validate_golden_plate_render_gate(_valid_base_payload(), fps=30.0)
        self.assertTrue(gate["passed"])
        self.assertEqual(gate["total_overlay_count"], 5)

    def test_gate_rejects_zero_overlays(self) -> None:
        p = _valid_base_payload()
        p["segments"][1]["director_data"]["overlayCount"] = 0
        with self.assertRaises(RuntimeError) as ctx:
            validate_golden_plate_render_gate(p, fps=30.0)
        self.assertIn("overlay_count == 0", str(ctx.exception))

    def test_gate_rejects_slow_live_playback_rate(self) -> None:
        p = _valid_base_payload()
        p["segments"][1]["director_data"]["playbackRate"] = 0.55
        with self.assertRaises(RuntimeError) as ctx:
            validate_golden_plate_render_gate(p, fps=30.0)
        self.assertIn("playbackRate", str(ctx.exception))

    def test_gate_rejects_climax_outside_slice(self) -> None:
        p = _valid_base_payload()
        p["metadata"]["t_climax_s"] = 28.0
        with self.assertRaises(RuntimeError) as ctx:
            validate_golden_plate_render_gate(p, fps=30.0)
        self.assertIn("t_climax_s", str(ctx.exception))

    def test_gate_rejects_non_gemini_director_mode(self) -> None:
        p = _valid_base_payload()
        p["metadata"]["director_mode"] = "offline_tactical_analyst"
        with self.assertRaises(RuntimeError) as ctx:
            validate_golden_plate_render_gate(p, fps=30.0)
        self.assertIn("director_mode", str(ctx.exception))

    def test_gate_rejects_long_freeze_and_excess_frozen_ratio(self) -> None:
        p = _valid_base_payload()
        p["segments"][2]["durationInFrames"] = 240
        p["segments"][2]["freezeFrames"] = 240
        p["segments"][2]["director_data"]["durationInFrames"] = 240
        p["segments"][2]["director_data"]["freezeFrames"] = 240
        with self.assertRaises(RuntimeError) as ctx:
            validate_golden_plate_render_gate(p, fps=30.0)
        self.assertIn("7.0s", str(ctx.exception))

        p2 = _valid_base_payload()
        p2["segments"][1]["durationInFrames"] = 60
        p2["segments"][1]["director_data"]["durationInFrames"] = 60
        p2["segments"][1]["director_data"]["resumeFrames"] = 60
        p2["segments"][0]["durationInFrames"] = 60
        p2["segments"][0]["director_data"]["durationInFrames"] = 60
        p2["segments"][0]["director_data"]["resumeFrames"] = 60
        # frozen = 150 / 270 = 55.6% > 45%
        with self.assertRaises(RuntimeError) as ctx2:
            validate_golden_plate_render_gate(p2, fps=30.0)
        self.assertIn("45.0%", str(ctx2.exception))

    def test_build_proof_payload_no_extract_passes_real_mbappe_cache(self) -> None:
        sc_p = Path("output/golden_plate_mbappe88/golden_plate_director_script.json")
        gp_p = Path("output/golden_plate_mbappe88/golden_plate.json")
        vid_p = Path("output/golden_plate_mbappe88/anchored_mbappe_88.mp4")
        if not (sc_p.is_file() and gp_p.is_file() and vid_p.is_file()):
            self.skipTest("Cached golden_plate_mbappe88 artifacts not present")
        with tempfile.TemporaryDirectory() as td:
            payload = build_golden_plate_proof_payload(
                director_script_path=sc_p,
                golden_plate_path=gp_p,
                slice_video_path=vid_p,
                run_dir=Path(td),
                docker_renders_dir=Path(td),
                extract_media=False,
            )
            self.assertTrue(payload["metadata"]["render_gate"]["passed"])
            self.assertGreater(payload["metadata"]["total_overlay_count"], 5)
            self.assertIsNotNone(payload["metadata"]["goal_rendered_video_ts_s"])
            clip_names = [Path(s["videoUrl"]).name for s in payload["segments"] if s.get("videoUrl")]
            self.assertEqual(len(clip_names), len(set(clip_names)), f"Duplicate segment URLs would be dropped by Remotion: {clip_names}")

            # Verify live moving beats have ZERO static floating arrows/beams; freeze beats retain them
            for seg in payload["segments"]:
                dd = seg["director_data"]
                if dd.get("beatRole") == "paradox_hook":
                    self.assertLessEqual(seg["duration"], 2.55)
                elif dd.get("beatRole") == "stats_proof_outro":
                    self.assertLessEqual(seg["duration"], 6.6)
                    self.assertEqual(dd["statsProofCard"]["comparisonRows"], [])
                elif dd.get("beatType") == "live":
                    self.assertIsNone(dd.get("structureGeometry"), f"{seg['id']} leaked static structureGeometry on live beat!")
                    self.assertIsNone(dd.get("lightBeams"), f"{seg['id']} leaked lightBeams on live beat!")
                    self.assertIsNone(dd.get("dkFalcon"), f"{seg['id']} leaked static dkFalcon on live beat!")
                elif dd.get("beatType") == "freeze":
                    self.assertIsNone(dd.get("structureGeometry"), f"{seg['id']} leaked legacy structureGeometry!")
                    self.assertIsNone(dd.get("lightBeams"), f"{seg['id']} leaked legacy lightBeams!")
                    self.assertIsNotNone(dd.get("dkFalcon"), f"{seg['id']} missing DK FALCON freeze scene!")
                    self.assertTrue(dd.get("freezeFgCutoutUrl"), f"{seg['id']} missing freezeFgCutoutUrl!")


if __name__ == "__main__":
    unittest.main()
