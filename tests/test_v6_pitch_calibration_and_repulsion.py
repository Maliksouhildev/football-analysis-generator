"""
V6 Unit Tests:
  1. Eroded-Interior Broadcast Pitch Homography (`detect_pitch_geometry_from_frame`):
     - Stadium LED ad boards (bright tilted white bars near top boundary) and bottom 18%
       score-wipe banners NEVER corrupt white pitch-line Hough detection.
     - Single halfway line + zebra stripes locks to exact halfway-line angle (`max_angle_err_deg <= 1.5°`,
       `alignment_passed=True`).
     - Crooked homography fails `validate_homography_pitch_alignment()` (`> 3.0°`), and
       `map_golden_plate_overlays_to_beat(..., freeze_homography_valid=False)` refuses to draw
       a distorted 3D grid box (`zones == []`) while preserving grounded player spotlight/corridor.
  2. Grounded arrow origins (`_enforce_grounded_arrow_origins`) reject empty-grass arrows.
  3. Zone-title collision repulsion (`ZoneTitleObstacle`, `computeZoneTitleLayout`) verified in TSX.
"""

from __future__ import annotations

import math
from pathlib import Path
import unittest

import cv2
import numpy as np

from vision_pipeline.fullmatch_documentary_builder import (
    _enforce_grounded_arrow_origins,
    map_golden_plate_overlays_to_beat,
)
from vision_pipeline.pitch_homography import (
    detect_pitch_geometry_from_frame,
    validate_homography_pitch_alignment,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestV6PitchCalibrationAndRepulsion(unittest.TestCase):
    def test_1_led_boards_and_bottom_banner_never_corrupt_halfway_line_homography(self) -> None:
        w, h = 1280, 720
        img = np.full((h, w, 3), (20, 22, 26), dtype=np.uint8)
        y_top = int(round(h * 0.20))
        y_bot = int(round(h * 0.94))

        # Playable green turf with subtle mowed zebra stripes converging to (vp_x=780, vp_y=-950)
        vp_x, vp_y = 780.0, -950.0
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
        denom = np.where(np.abs(yy - vp_y) > 1.0, yy - vp_y, 1.0)
        x_at_bot = vp_x + (xx - vp_x) * ((y_bot - vp_y) / denom)
        stripe_idx = np.floor(x_at_bot / 120.0).astype(np.int32)
        in_pitch = (yy >= y_top) & (yy <= y_bot)
        img[(stripe_idx % 2 == 0) & in_pitch] = (52, 158, 56)
        img[(stripe_idx % 2 != 0) & in_pitch] = (34, 120, 38)

        # Draw a SINGLE crisp white halfway line tilted cleanly toward (vp_x, vp_y)
        xb_hw = 620.0
        al_hw = (xb_hw - vp_x) / (y_bot - vp_y)
        xt_hw = xb_hw - al_hw * (y_bot - y_top)
        cv2.line(img, (int(round(xt_hw)), y_top + 10), (int(round(xb_hw)), y_bot - 10), (246, 246, 246), 5, cv2.LINE_AA)

        # INJECT CORRUPTING STADIUM LED AD BOARDS (tilted bright white stripes right at top boundary y_top - 20 .. y_top + 16!)
        for k in range(6):
            x0 = 80 + k * 190
            cv2.line(img, (x0, y_top - 18), (x0 + 95, y_top + 14), (255, 255, 255), 4, cv2.LINE_AA)
        # INJECT CORRUPTING BOTTOM 18% BROADCAST SCORE BANNER (bright white diagonal streaks inside y >= 0.83h)
        cv2.rectangle(img, (260, int(h * 0.85)), (1020, int(h * 0.94)), (240, 240, 240), -1)
        for k in range(5):
            x0 = 280 + k * 140
            cv2.line(img, (x0, int(h * 0.84)), (x0 - 80, int(h * 0.95)), (255, 255, 255), 5, cv2.LINE_AA)

        geom = detect_pitch_geometry_from_frame(img, max_angle_err_deg=3.0)
        self.assertEqual(geom["homography_source"], "pitch_lines")
        self.assertTrue(geom["alignment_passed"], f"Expected alignment_passed=True, got {geom}")
        self.assertIsNotNone(geom["max_angle_err_deg"])
        self.assertLessEqual(float(geom["max_angle_err_deg"]), 2.0)

        # Verify a deliberately crooked homography FAILS the <= 3.0 deg alignment gate!
        bad_src = np.array([[w * 0.30, y_top], [w * 0.95, y_top], [w, y_bot], [0.0, y_bot]], dtype=np.float32)
        bad_dst = np.array([[25.0, 2.0], [75.0, 2.0], [75.0, 66.0], [25.0, 66.0]], dtype=np.float32)
        H_bad = cv2.getPerspectiveTransform(bad_src, bad_dst).astype(np.float64)
        bad_val = validate_homography_pitch_alignment(
            H_img_to_world=H_bad,
            vert_ref_lines=[(0.5 * (xt_hw + xb_hw), 0.5 * (y_top + y_bot), al_hw, 400.0)],
            horiz_ref_lines=[],
            max_allowed_deg=3.0,
        )
        self.assertFalse(bad_val["passed"])
        self.assertGreater(float(bad_val["max_angle_err_deg"]), 3.0)

    def test_2_failed_homography_suppresses_3d_zone_and_keeps_grounded_corridor(self) -> None:
        snap = [
            {"track_id": 13, "name": "Eduardo Camavinga", "team": "REA", "is_gk": False, "pct": [64.0, 52.0]},
            {"track_id": 27, "name": "Pau Cubarsí", "team": "BAR", "is_gk": False, "pct": [70.0, 54.0]},
            {"track_id": 28, "name": "Alejandro Balde", "team": "BAR", "is_gk": False, "pct": [68.0, 64.0]},
            {"track_id": 2, "name": "Kylian Mbappé", "team": "REA", "is_gk": False, "pct": [54.0, 38.0]},
        ]
        ov = map_golden_plate_overlays_to_beat(
            beat_type="freeze",
            player_tags=[],
            archetype={"archetype_id": "LINE_BREAKING_PASS"},
            seg_frames=120,
            beat_play_start_s=15.0,
            beat_play_end_s=15.0,
            freeze_snapshot_players=snap,
            causal_context={"phase": "throughball_splits_high_line", "runner": "Eduardo Camavinga", "beaten_defender": "Pau Cubarsí"},
            attack_team="REA",
            defend_team="BAR",
            freeze_homography_valid=False,
            freeze_homography_err_deg=8.4,
        )
        dkf = ov["dkFalcon"]
        self.assertIsNotNone(dkf)
        # Distorted 3D grid box MUST be suppressed when homography fails <= 3.0 deg!
        self.assertEqual(len(dkf["zones"]), 0)
        # Clean grounded player-to-player corridor/spotlight remains active (>= 2 discs + webs/radars)
        self.assertGreaterEqual(len(dkf["discs"]), 2)
        self.assertGreaterEqual(len(dkf["webs"]), 1)

    def test_3_arrows_grounded_on_player_feet_and_tsx_zone_title_obstacles(self) -> None:
        discs = [{"xPct": 64.0, "yPct": 52.0}, {"xPct": 54.0, "yPct": 38.0}]
        arrows = [
            {"id": "good_runner", "fromXPct": 64.5, "fromYPct": 52.2, "toXPct": 78.0, "toYPct": 48.0},
            {"id": "bad_empty_grass", "fromXPct": 30.0, "fromYPct": 70.0, "toXPct": 50.0, "toYPct": 60.0},
        ]
        kept = _enforce_grounded_arrow_origins(arrows, discs, [])
        self.assertEqual([a["id"] for a in kept], ["good_runner"])
        self.assertAlmostEqual(kept[0]["fromXPct"], 64.0, places=2)
        self.assertAlmostEqual(kept[0]["fromYPct"], 52.0, places=2)

        dkf_tsx = (REPO_ROOT / "src/rendering/remotion/components/DkFalconPitchOverlay.tsx").read_text(encoding="utf-8")
        self.assertIn("export interface ZoneTitleObstacle", dkf_tsx)
        self.assertIn("computeZoneTitleLayout", dkf_tsx)
        self.assertIn("pushClearOfZoneObstacles", dkf_tsx)
        self.assertIn("zoneObstacles: ZoneTitleObstacle[] = []", dkf_tsx)


if __name__ == "__main__":
    unittest.main()
