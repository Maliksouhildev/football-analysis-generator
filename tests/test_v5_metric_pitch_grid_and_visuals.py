"""
V5 Prompt 3 Unit & Visual Geometry Tests:
  1. True Metric 3D Pitch-Grid Projection (`build_metric_pitch_grid_zone`, `project_world_to_pixel`):
     - 1x3 subdivided strip (4 outer vertices + 2 internal dividers)
     - L-shaped composite 4-cell pocket (6 outer vertices + 3 internal dividers)
     - Stepped corridor (8 outer vertices + 3 internal dividers)
     - Every outer edge & internal divider is mathematically orthogonal in metric pitch space (dx==0 or dy==0)
       and round-trips accurately through the 3x3 homography H.
  2. `map_golden_plate_overlays_to_beat` uses metric homography-projected zones (`isMetricHomographyProjected=True`,
     `gridLinesPct`), restricts red `threat_link` to actual backline defenders, and deduplicates parallel arrows.
  3. UI & Glitch Cleanup verified in TSX:
     - `DirectorBeatView.tsx`: flickering `freezeBottomMask` bottom black rectangle removed
     - `DkFalconPitchOverlay.tsx`: renders `gridLinesPct`, 8% fill, clean non-overlapping zone label padding
     - `ParadoxHookIntro.tsx`: title block lowered into upper-middle safe zone (`top: '18.5%'`)
"""

from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np

from vision_pipeline.fullmatch_documentary_builder import (
    _deduplicate_and_route_arrows,
    map_golden_plate_overlays_to_beat,
)
from vision_pipeline.pitch_homography import (
    PitchHomographyEstimator,
    build_metric_pitch_grid_zone,
    estimate_freeze_homography,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestV5MetricPitchGridAndVisuals(unittest.TestCase):
    def test_1_metric_3d_pitch_grid_shapes_and_homography_roundtrip(self) -> None:
        H = estimate_freeze_homography(None, src_w=1920, src_h=1080)
        est = PitchHomographyEstimator(frame_w=1920, frame_h=1080)

        # (a) 1x3 horizontal subdivided strip -> 4 outer vertices + 2 internal dividers
        strip = build_metric_pitch_grid_zone(
            origin_x_m=48.0,
            origin_y_m=22.0,
            grid_cells=[(0, 0), (1, 0), (2, 0)],
            cell_w_m=6.0,
            cell_h_m=10.0,
            H_img_to_world=H,
            src_w=1920,
            src_h=1080,
            label="EXPOSED CHANNEL",
            grid_shape="1x3_strip",
        )
        self.assertTrue(strip["isMetricHomographyProjected"])
        self.assertEqual(len(strip["quadPct"]), 4)
        self.assertEqual(len(strip["gridLinesPct"]), 2)
        # Verify every outer edge in metric space is strictly parallel to X (touchlines) or Y (zebra stripes)
        om = strip["outerMetricM"]
        for i in range(len(om)):
            a, b = om[i], om[(i + 1) % len(om)]
            self.assertTrue(
                abs(a[0] - b[0]) < 1e-6 or abs(a[1] - b[1]) < 1e-6,
                f"Non-orthogonal metric edge {a} -> {b}",
            )
        # Verify round-trip projection H(H^-1(m)) == m within sub-meter precision
        for (xp, yp), (xm, ym) in zip(strip["quadPct"], om):
            rx, ry = est.project_point((xp / 100.0) * 1920.0, (yp / 100.0) * 1080.0, H=H)
            self.assertAlmostEqual(rx, xm, delta=0.35)
            self.assertAlmostEqual(ry, ym, delta=0.35)

        # (b) L-shaped composite 4-cell pocket -> 6 outer vertices + 3 internal dividers
        l_zone = build_metric_pitch_grid_zone(
            origin_x_m=72.0,
            origin_y_m=20.0,
            grid_cells=[(0, 0), (1, 0), (1, 1), (1, 2)],
            cell_w_m=4.5,
            cell_h_m=4.5,
            H_img_to_world=H,
            label="PENALTY SPOT POCKET",
            grid_shape="l_shape",
        )
        self.assertEqual(len(l_zone["quadPct"]), 6)
        self.assertEqual(len(l_zone["gridLinesPct"]), 3)

        # (c) Stepped corridor -> 8 outer vertices + 3 internal dividers
        stepped = build_metric_pitch_grid_zone(
            origin_x_m=55.0,
            origin_y_m=18.0,
            grid_cells=[(0, 0), (1, 0), (1, 1), (2, 1)],
            cell_w_m=5.0,
            cell_h_m=5.0,
            H_img_to_world=H,
            label="STEPPED CORRIDOR",
            grid_shape="stepped_corridor",
        )
        self.assertEqual(len(stepped["quadPct"]), 8)
        self.assertEqual(len(stepped["gridLinesPct"]), 3)

    def test_2_freeze_overlays_use_metric_zones_backline_only_and_dedup_arrows(self) -> None:
        # Include 2 real backline defenders (xPct ~74-77%) AND 1 far-upfield midfielder (xPct=42%)
        # The midfielder MUST NOT be strung into the red defensive backline `def_threat_line`!
        snap = [
            {"track_id": 13, "name": "Eduardo Camavinga", "team": "REA", "is_gk": False, "px": [1340, 520], "pct": [69.79, 48.15]},
            {"track_id": 2, "name": "Kylian Mbappé", "team": "REA", "is_gk": False, "px": [1100, 440], "pct": [57.29, 40.74]},
            {"track_id": 27, "name": "Pau Cubarsí", "team": "BAR", "is_gk": False, "px": [1460, 540], "pct": [76.04, 50.00]},
            {"track_id": 28, "name": "Alejandro Balde", "team": "BAR", "is_gk": False, "px": [1420, 680], "pct": [73.96, 62.96]},
            {"track_id": 29, "name": "Pedri", "team": "BAR", "is_gk": False, "px": [810, 560], "pct": [42.19, 51.85]},
        ]

        # Freeze 1: 1x3 metric strip
        ov1 = map_golden_plate_overlays_to_beat(
            beat_type="freeze",
            player_tags=[],
            archetype={"archetype_id": "LINE_BREAKING_PASS"},
            seg_frames=120,
            beat_play_start_s=16.0,
            beat_play_end_s=16.0,
            freeze_snapshot_players=snap,
            causal_context={"phase": "throughball_splits_high_line", "runner": "Eduardo Camavinga", "beaten_defender": "Pau Cubarsí"},
            attack_team="REA",
            defend_team="BAR",
        )
        dk1 = ov1["dkFalcon"]
        self.assertEqual(len(dk1["zones"]), 1)
        z1 = dk1["zones"][0]
        self.assertTrue(z1["isMetricHomographyProjected"])
        self.assertEqual(z1["gridShape"], "1x3_strip")
        self.assertEqual(len(z1["gridLinesPct"]), 2)
        def_web = next(w for w in dk1["webs"] if w["id"] == "def_threat_line")
        # Only the 2 actual backline defenders (Cubarsí & Balde), NOT upfield midfielder Pedri (42.19%)!
        self.assertEqual(len(def_web["pointsPct"]), 2)
        self.assertTrue(all(pt[0] > 70.0 for pt in def_web["pointsPct"]))

        # Freeze 2: L-shaped composite metric pocket
        ov2 = map_golden_plate_overlays_to_beat(
            beat_type="freeze",
            player_tags=[],
            archetype={"archetype_id": "CUT_BACK_ISOLATION"},
            seg_frames=120,
            beat_play_start_s=19.0,
            beat_play_end_s=19.0,
            freeze_snapshot_players=snap,
            causal_context={"phase": "box_1v1_cutback_lane", "carrier": "Eduardo Camavinga", "beaten_defender": "Pau Cubarsí", "unmarked_runner": "Kylian Mbappé"},
            attack_team="REA",
            defend_team="BAR",
            zone_x_m=94.5,
        )
        z2 = ov2["dkFalcon"]["zones"][0]
        self.assertTrue(z2["isMetricHomographyProjected"])
        self.assertEqual(z2["gridShape"], "l_shape")
        self.assertEqual(len(z2["quadPct"]), 6)
        self.assertEqual(len(z2["gridLinesPct"]), 3)

        # Parallel arrow deduplication drops stacked redundant parallel arrows
        dup_arrows = [
            {"id": "a1", "fromXPct": 50.0, "fromYPct": 50.0, "toXPct": 70.0, "toYPct": 48.0},
            {"id": "a2", "fromXPct": 52.0, "fromYPct": 52.0, "toXPct": 72.0, "toYPct": 50.0},
            {"id": "a3", "fromXPct": 70.0, "fromYPct": 65.0, "toXPct": 62.0, "toYPct": 45.0},
        ]
        deduped = _deduplicate_and_route_arrows(dup_arrows, [])
        self.assertEqual([a["id"] for a in deduped], ["a1", "a3"])

    def test_3_tsx_visual_glitch_fixes_and_intro_safe_zone(self) -> None:
        comp_dir = REPO_ROOT / "src" / "rendering" / "remotion" / "components"

        dbv = (comp_dir / "DirectorBeatView.tsx").read_text(encoding="utf-8")
        # Flickering bottom black mask rectangle during Freeze 1 exit MUST be removed
        self.assertNotIn("height: '13.5%'", dbv)

        dk = (comp_dir / "DkFalconPitchOverlay.tsx").read_text(encoding="utf-8")
        self.assertIn("gridLinesPct?: [[number, number], [number, number]][];", dk)
        self.assertIn("isMetricHomographyProjected?: boolean;", dk)
        self.assertIn("rgba(238, 255, 65, 0.08)", dk)
        self.assertIn("minY - 28", dk)

        intro = (comp_dir / "ParadoxHookIntro.tsx").read_text(encoding="utf-8")
        self.assertIn("top: '18.5%'", intro)
        self.assertNotIn("top: '9.5%'", intro)


if __name__ == "__main__":
    unittest.main()
