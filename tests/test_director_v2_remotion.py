"""Unit tests for Milestone B5 director_mode Remotion builder and pre-flight audit."""

from __future__ import annotations

from pathlib import Path
import unittest

from scripts.run_director_v2_breakdown import run_preflight_audit
from vision_pipeline.director_remotion_builder import build_director_v2_remotion_payload


class TestDirectorV2RemotionBuilder(unittest.TestCase):
    def test_b5_payload_invariants_and_all_overlays(self) -> None:
        run_dir = Path("output/screen_rec_171709_v13_prod")
        raw_video = Path(r"F:\screenshots\Screen Recording 2026-12-01 171709.mp4")
        if not (run_dir / "director_storyboard.json").is_file():
            self.skipTest("v13_prod artifacts not present")

        payload = build_director_v2_remotion_payload(
            run_dir=run_dir,
            raw_video_path=raw_video,
            extract_media=False,
        )
        audit = run_preflight_audit(payload)
        self.assertTrue(audit["passed"], msg=f"Preflight issues: {audit['issues']}")
        self.assertEqual(audit["zero_badges"], 0)
        self.assertEqual(audit["dead_freezes"], 0)
        self.assertTrue(audit["overlays_seen"]["pass_network"])
        self.assertTrue(audit["overlays_seen"]["ghost_simulation"])
        self.assertTrue(audit["overlays_seen"]["stat_and_map_card"])
        self.assertGreaterEqual(len(payload["segments"]), 5)
        self.assertGreater(len(payload["subtitles"]), 40)

        # Verify Dean Huijsen receipt card carries real heatmap + pass map
        receipt = next(s for s in payload["segments"] if s["director_data"].get("statAndMapCard"))
        card = receipt["director_data"]["statAndMapCard"]
        self.assertIn("6/7", card["headlineStatValue"])
        self.assertEqual(len(card["heatmap12x8"]), 8)
        self.assertGreater(len(card["passMap"]), 10)

        # Verify ghost simulation probability drops sharply
        ghost_seg = next(s for s in payload["segments"] if s["director_data"].get("ghostSimulation"))
        lane = ghost_seg["director_data"]["ghostSimulation"]["lane"]
        self.assertGreater(lane["probBefore"] - lane["probAfter"], 50)


if __name__ == "__main__":
    unittest.main()
