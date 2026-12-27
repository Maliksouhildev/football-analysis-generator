"""Unit tests for Milestone B5 + V1 director_mode Remotion builder, UI hygiene, and pre-flight audit."""

from __future__ import annotations

from pathlib import Path
import unittest

from scripts.run_director_v2_breakdown import run_preflight_audit
from vision_pipeline.director_remotion_builder import (
    _compact_last_name_label,
    apply_pill_cap_and_repulsion,
    build_director_v2_remotion_payload,
    is_generic_role_label,
)


class TestDirectorV2RemotionBuilder(unittest.TestCase):
    def test_v1_generic_role_suppression_cap_and_repulsion(self) -> None:
        self.assertTrue(is_generic_role_label("a Barcelona midfielder"))
        self.assertTrue(is_generic_role_label("A REAL MADRID FORWARD"))
        self.assertTrue(is_generic_role_label("the Barcelona goalkeeper"))
        self.assertEqual(_compact_last_name_label({"name": "Federico Valverde"}), "VALVERDE")
        self.assertEqual(_compact_last_name_label({"name": "a Barcelona midfielder"}), "")

        actors = [
            {"xPct": 50.0, "yPct": 50.0, "label": "Federico Valverde", "role": "carrier"},
            {"xPct": 50.5, "yPct": 50.2, "label": "a Barcelona midfielder", "role": "presser"},
            {"xPct": 50.2, "yPct": 50.4, "label": "João Cancelo", "role": "presser"},
            {"xPct": 50.4, "yPct": 50.3, "label": "Pedri González", "role": "presser"},
            {"xPct": 50.6, "yPct": 50.1, "label": "Fermín López", "role": "presser"},
        ]
        cleaned = apply_pill_cap_and_repulsion(actors, max_pills=3, min_dy_px=34.0)
        shown = [a for a in cleaned if a.get("showPill")]
        self.assertLessEqual(len(shown), 3)
        self.assertEqual(len(shown), 3)
        # Generic midfielder must be ring-only (no pill, empty label)
        self.assertFalse(cleaned[1]["showPill"])
        self.assertEqual(cleaned[1]["label"], "")
        # All visible pills use compact LAST NAME ONLY and maintain min_dy >= 34px
        ys = sorted(a["yPct"] * 10.8 + a["pillOffsetY"] for a in shown)
        for i in range(1, len(ys)):
            self.assertGreaterEqual(ys[i] - ys[i - 1], 33.9)

    def test_v1_and_b5_payload_invariants_and_all_overlays(self) -> None:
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
        self.assertEqual(audit["generic_pills"], 0)
        self.assertLessEqual(audit["max_concurrent_pills"], 3)
        self.assertEqual(audit["missing_trajectories"], 0)
        self.assertEqual(audit["bad_banners"], 0)
        self.assertTrue(audit["overlays_seen"]["pass_network"])
        self.assertTrue(audit["overlays_seen"]["ghost_simulation"])
        self.assertTrue(audit["overlays_seen"]["stat_and_map_card"])
        self.assertGreaterEqual(len(payload["segments"]), 5)
        self.assertGreater(len(payload["subtitles"]), 40)

        # Verify moving setup beat carries real per-frame trajectory that moves over time
        setup_dd = payload["segments"][0]["director_data"]
        self.assertEqual(setup_dd["chapterBannerPosition"], "top-center")
        self.assertEqual(setup_dd["chapterBannerDurationSec"], 2.5)
        self.assertGreaterEqual(len(setup_dd["spotlightActors"]), 1)
        traj = setup_dd["spotlightActors"][0]["trajectory"]
        self.assertEqual(len(traj), setup_dd["durationInFrames"])
        dx_total = max(abs(pt[0] - traj[0][0]) + abs(pt[1] - traj[0][1]) for pt in traj)
        self.assertGreater(dx_total, 0.5, msg="Moving beat trajectory should actually track player motion")

        # Verify press beat hides generic midfielder pills and keeps <= 3 compact pills
        press_dd = next(s["director_data"] for s in payload["segments"] if s["director_data"].get("pressZone"))
        shown_press = [a for a in press_dd["spotlightActors"] if a.get("showPill")]
        self.assertLessEqual(len(shown_press), 3)
        for a in press_dd["spotlightActors"]:
            self.assertFalse(a["label"] and is_generic_role_label(a["label"]))

        # Verify TSX banner uses top-center (left: '50%')
        tsx = Path("src/rendering/remotion/components/DirectorBeatView.tsx").read_text(encoding="utf-8")
        self.assertIn("left: '50%'", tsx)
        self.assertIn("translate(-50%", tsx)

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
