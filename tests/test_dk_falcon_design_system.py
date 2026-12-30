"""
Unit tests for the DK FALCON Pitch-Grounded Neon Editorial Design System & CPU Freeze Rotoscoping:
  1. Zero tolerance: NO vertical beams (`lightBeams`), NO hatched polygons (`hatchedPockets`),
     NO dark-bordered rectangular player pill boxes in TSX or payload builder.
  2. Strict 3-color semantic palette (`#EEFF41`, `#FFFFFF`, `#FF2E2E`) & all 6 perspective-projected
     components (`GroundDisc`, `FloatingTag`, `NeonZone`, `PitchWeb`, `TacticalArrow`, `VisionRadar`).
  3. Under-player 4-layer freeze compositing (`freezeFgCutoutUrl`) + mild grass dimming (`[0.25, 0.45]`).
  4. CPU freeze-frame player rotoscoping (`extract_freeze_player_cutout_png`) produces transparent RGBA PNG.
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from vision_pipeline.freeze_rotoscope import extract_freeze_player_cutout_png
from vision_pipeline.fullmatch_documentary_builder import (
    build_golden_plate_proof_payload,
    map_golden_plate_overlays_to_beat,
    validate_golden_plate_render_gate,
)


class TestDkFalconDesignSystem(unittest.TestCase):
    def test_1_tsx_zero_legacy_beams_hatches_and_has_4_layer_compositing(self) -> None:
        dbv = Path("src/rendering/remotion/components/DirectorBeatView.tsx").read_text(encoding="utf-8")
        dkf = Path("src/rendering/remotion/components/DkFalconPitchOverlay.tsx").read_text(encoding="utf-8")
        tm = Path("src/rendering/remotion/TacticalMasterclass.tsx").read_text(encoding="utf-8")

        # Zero tolerance: legacy vertical beams & hatched polygons completely discarded from DirectorBeatView
        self.assertNotIn("LightBeamOverlay", dbv)
        self.assertNotIn("StructureGeometryOverlay", dbv)
        self.assertNotIn("hatchedPockets", dbv)
        self.assertNotIn("spk-pill", dbv)
        self.assertNotIn("spot-bdg", dbv)

        # All 6 named perspective components + 4-layer freeze compositing present
        for sym in ("GroundDisc", "FloatingTag", "NeonZone", "PitchWeb", "TacticalArrow", "VisionRadar", "DkFalconFloorLayer", "DkFalconForegroundTagsLayer"):
            self.assertIn(sym, dkf)
        self.assertIn("freezeFgCutoutUrl", dbv)
        self.assertIn("DkFalconFloorLayer", dbv)
        self.assertIn("DkFalconForegroundTagsLayer", dbv)

        # Strict 3-color semantic palette
        self.assertIn("#EEFF41", dkf)
        self.assertIn("#FFFFFF", dkf)
        self.assertIn("#FF2E2E", dkf)
        self.assertIn('highlightColor="#EEFF41"', tm)

    def test_2_freeze_builder_emits_all_6_dk_falcon_primitives_and_zero_legacy(self) -> None:
        snap = [
            {"track_id": 13, "name": "Eduardo Camavinga", "team": "REA", "is_gk": False, "pct": [64.0, 52.0]},
            {"track_id": 27, "name": "Pau Cubarsí", "team": "BAR", "is_gk": False, "pct": [66.0, 60.0]},
            {"track_id": 28, "name": "Ronald Araújo", "team": "BAR", "is_gk": False, "pct": [61.0, 44.0]},
            {"track_id": 2, "name": "Kylian Mbappé", "team": "REA", "is_gk": False, "pct": [54.0, 34.0]},
        ]
        ov = map_golden_plate_overlays_to_beat(
            beat_type="freeze",
            player_tags=[],
            archetype=None,
            seg_frames=165,
            beat_play_start_s=15.8,
            beat_play_end_s=15.8,
            fps=30.0,
            freeze_snapshot_players=snap,
            causal_context={
                "phase": "throughball_splits_high_line",
                "runner": "Eduardo Camavinga",
                "beaten_defender": "Pau Cubarsí",
                "passer": "Arda Güler",
            },
            attack_team="REA",
            defend_team="BAR",
        )
        # Zero legacy beams or hatched polygons
        self.assertIsNone(ov["lightBeams"])
        self.assertIsNone(ov["structureGeometry"])
        # Mild 30-35% grass dim preserving zebra stripes
        self.assertGreaterEqual(ov["backdropDimOpacity"], 0.28)
        self.assertLessEqual(ov["backdropDimOpacity"], 0.36)

        dkf = ov["dkFalcon"]
        self.assertIsNotNone(dkf)
        self.assertGreaterEqual(len(dkf["discs"]), 3)
        self.assertGreaterEqual(len(dkf["zones"]), 1)
        self.assertGreaterEqual(len(dkf["webs"]), 2)  # threat_link + focus_web
        self.assertGreaterEqual(len(dkf["arrows"]), 1)  # grounded sprint arrow (no empty-grass arrow when passer off-screen!)
        self.assertGreaterEqual(len(dkf["radars"]), 1)  # VisionRadar on dilemma defender!
        self.assertGreaterEqual(len(dkf["tags"]), 3)
        self.assertTrue(any(t.get("variant") == "callout" for t in dkf["tags"]))

    def test_3_gate_rejects_legacy_lightbeams_or_hatched_pockets(self) -> None:
        base_payload = {
            "title": "TEST",
            "segments": [
                {
                    "id": "b1",
                    "durationInFrames": 300,
                    "director_data": {
                        "beatId": "b1",
                        "beatType": "live",
                        "playbackRate": 1.0,
                        "overlayCount": 1,
                        "freezeFrames": 0,
                        "resumeFrames": 300,
                        "durationInFrames": 300,
                    },
                },
                {
                    "id": "b2",
                    "durationInFrames": 150,
                    "freezeFrames": 150,
                    "director_data": {
                        "beatId": "b2",
                        "beatType": "freeze",
                        "overlayCount": 4,
                        "freezeFrames": 150,
                        "resumeFrames": 0,
                        "durationInFrames": 150,
                        "backdropDimOpacity": 0.33,
                        "zoomTarget": {"xPct": 55.0, "yPct": 50.0, "maxScale": 1.32},
                        "dkFalcon": {
                            "discs": [{"xPct": 50, "yPct": 50, "variant": "focus"}, {"xPct": 60, "yPct": 55, "variant": "threat"}],
                            "zones": [{"quadPct": [[52, 42], [68, 42], [70, 58], [50, 58]]}],
                            "arrows": [{"fromXPct": 40, "fromYPct": 60, "toXPct": 60, "toYPct": 48}],
                        },
                        "lightBeams": {"beams": [{"xPct": 50, "yPct": 50}]},  # FORBIDDEN!
                    },
                },
            ],
            "subtitles": [{"word": "TEST", "startMs": 0, "endMs": 400}],
            "metadata": {"engine": "broadcast_tactical_v2", "director_mode": "gemini_2.5_flash", "t_climax_s": 20.0, "slice_duration_s": 24.0},
        }
        with self.assertRaises(RuntimeError) as ctx:
            validate_golden_plate_render_gate(base_payload, fps=30.0)
        self.assertIn("lightBeams", str(ctx.exception))

        # Remove lightBeams, inject hatchedPockets -> MUST STILL FAIL!
        base_payload["segments"][1]["director_data"]["lightBeams"] = None
        base_payload["segments"][1]["director_data"]["structureGeometry"] = {"hatchedPockets": [{"polygonPct": [[10, 10], [20, 10], [20, 20]]}]}
        with self.assertRaises(RuntimeError) as ctx2:
            validate_golden_plate_render_gate(base_payload, fps=30.0)
        self.assertIn("hatchedPockets", str(ctx2.exception))

        # Remove hatchedPockets -> MUST PASS cleanly!
        base_payload["segments"][1]["director_data"]["structureGeometry"] = None
        res = validate_golden_plate_render_gate(base_payload, fps=30.0)
        self.assertTrue(res["passed"])

    def test_4_cpu_freeze_rotoscope_outputs_transparent_rgba_png(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            img = np.full((360, 640, 3), (42, 132, 48), dtype=np.uint8)  # Broadcast green turf
            # Draw a crisp synthetic white-kit player standing on the grass
            cv2.rectangle(img, (300, 140), (336, 235), (242, 242, 242), -1)  # white jersey/shorts
            cv2.circle(img, (318, 128), 11, (145, 175, 220), -1)  # head
            cv2.rectangle(img, (304, 235), (314, 255), (25, 25, 25), -1)  # left boot
            cv2.rectangle(img, (322, 235), (332, 255), (25, 25, 25), -1)  # right boot

            jpg_p = td_p / "freeze.jpg"
            png_p = td_p / "freeze_fg_cutout.png"
            cv2.imwrite(str(jpg_p), img)

            meta = extract_freeze_player_cutout_png(
                freeze_jpg_path=jpg_p,
                out_png_path=png_p,
                snapshot_players=[{"track_id": 1, "px": [318.0, 255.0]}],
            )
            self.assertTrue(png_p.is_file())
            self.assertGreaterEqual(meta["players_segmented"], 1)
            bgra = cv2.imread(str(png_p), cv2.IMREAD_UNCHANGED)
            self.assertEqual(bgra.shape, (360, 640, 4))
            # Player torso should be opaque, surrounding green grass should be fully transparent!
            self.assertGreater(int(bgra[185, 318, 3]), 180)
            self.assertEqual(int(bgra[185, 80, 3]), 0)

    def test_5_v4_zone_naming_pronunciation_repeller_and_non_repetitive_freezes(self) -> None:
        from vision_pipeline.audio_mastering import apply_pronunciation_overrides, normalize_football_tts_text
        from vision_pipeline.fullmatch_documentary_builder import derive_pitch_zone_label
        from vision_pipeline.tactical_director import find_repetitive_freeze_dilemma_violations

        # 1) Pitch-coordinate-driven zone naming (never fake '6-YARD' on 18-yard line!)
        self.assertEqual(derive_pitch_zone_label(101.0), "6-YARD POCKET")
        self.assertEqual(derive_pitch_zone_label(94.5), "PENALTY SPOT POCKET")
        self.assertEqual(derive_pitch_zone_label(97.5), "CENTRAL CUT-BACK ZONE")
        self.assertEqual(derive_pitch_zone_label(85.0), "EXPOSED CHANNEL")

        # 2) Deterministic TTS pronunciation normalizer
        self.assertEqual(normalize_football_tts_text("Minute 87, 1-1 in a 1v1 duel, 2-0 earlier."), "Minute 87, one-one in a one-v-one duel, two-nil earlier.")
        ph = apply_pronunciation_overrides("1-1 for Real Madrid as Mbappé finishes.")
        self.assertIn("one-one", ph)
        self.assertIn("Reh-al Mah-drid", ph)
        self.assertIn("Em-bah-pay", ph)
        self.assertNotIn("Um-bap-pay", ph)
        self.assertNotIn("Ray-ahl", ph)

        # 3) Non-repetitive freeze templates
        rep = find_repetitive_freeze_dilemma_violations([
            {"beat_id": "gp_02_freeze_cause1", "beat_type": "freeze", "narration_text": "Step up to intercept or hold deep against the run."},
            {"beat_id": "gp_04_freeze_cause2", "beat_type": "freeze", "narration_text": "Commit to the carrier or cover the central lane."},
        ])
        self.assertEqual(len(rep), 1)
        clean = find_repetitive_freeze_dilemma_violations([
            {"beat_id": "gp_02_freeze_cause1", "beat_type": "freeze", "narration_text": "The flat high line leaves the wide channel open behind the defender."},
            {"beat_id": "gp_04_freeze_cause2", "beat_type": "freeze", "narration_text": "Commit to the carrier or cover the central cut-back lane."},
        ])
        self.assertEqual(clean, [])

        # 4) 2D screen-space label collision repeller verified in TSX source
        dkf = Path("src/rendering/remotion/components/DkFalconPitchOverlay.tsx").read_text(encoding="utf-8")
        self.assertIn("computeRepelledTagPositions", dkf)
        self.assertIn("minDxPx: number = 90", dkf)
        self.assertIn("minDyPx: number = 52", dkf)


if __name__ == "__main__":
    unittest.main()
