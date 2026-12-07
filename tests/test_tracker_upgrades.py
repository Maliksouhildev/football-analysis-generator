import unittest
from vision_pipeline.ball_carrier_detector import StatefulBallTracker
from vision_pipeline.full_clip_tracker_sync import (
    infer_team_kit_mapping,
    split_conflicting_tracks,
    stitch_tracklets,
)


class TestTrackerUpgrades(unittest.TestCase):
    def test_hungarian_velocity_stitching_and_height_gate(self):
        # Track 1 moves right at ~100 px/s from f=0..10 (x=100..133, h=100)
        # Track 2 continues at f=40..50 (1s gap -> pred x=233, actual x=235, h=102) -> SHOULD MERGE
        # Track 3 at f=40..50 has h=160 (diff 60/160=0.375 > 0.30) -> SHOULD NOT MERGE
        cum_pan = {f: (0.0, 0.0) for f in range(0, 100)}
        raw = {
            1: [(f, [100 + f * 3.33 - 15, 200, 100 + f * 3.33 + 15, 300], "DARK") for f in range(0, 12, 2)],
            2: [(f, [235 + (f - 40) * 3.33 - 15, 199, 235 + (f - 40) * 3.33 + 15, 301], "DARK") for f in range(40, 52, 2)],
            3: [(f, [235 - 20, 160, 235 + 20, 320], "DARK") for f in range(40, 52, 2)],
        }
        stitched, kits = stitch_tracklets(raw, cum_pan, fps=30.0)
        self.assertEqual(len(stitched), 2)
        self.assertIn(1, stitched)
        self.assertIn(3, stitched)
        self.assertEqual(stitched[1][-1][0], 50)
        self.assertEqual(kits[1], "DARK")

    def test_stateful_ball_tracker_sock_teleport_and_interpolation(self):
        tracker = StatefulBallTracker(stride=2, max_jump_per_step=110.0, max_interp_steps=3)
        frames = [0, 2, 4, 6, 8, 10]
        # Player box whose bottom 15% is y in [285, 300]
        pboxes = {f: [[490.0, 200.0, 520.0, 300.0]] for f in frames}
        raw_cands = {
            0: [{"cx": 100.0, "cy": 200.0, "conf": 0.5, "bw": 12.0, "bh": 12.0, "bbox": [94, 194, 106, 206]},
                {"cx": 505.0, "cy": 295.0, "conf": 0.6, "bw": 10.0, "bh": 10.0, "bbox": [500, 290, 510, 300]}],
            2: [{"cx": 120.0, "cy": 200.0, "conf": 0.5, "bw": 12.0, "bh": 12.0, "bbox": [114, 194, 126, 206]},
                # Stationary white sock at (506, 296) -> must be rejected
                {"cx": 506.0, "cy": 296.0, "conf": 0.9, "bw": 10.0, "bh": 10.0, "bbox": [501, 291, 511, 301]}],
            # Frame 4: dropout + teleport outlier at (900, 600)
            4: [{"cx": 900.0, "cy": 600.0, "conf": 0.9, "bw": 12.0, "bh": 12.0, "bbox": [894, 594, 906, 606]}],
            # Frame 6: genuine ball continues at x=160 -> frame 4 should be linearly interpolated at x=140
            6: [{"cx": 160.0, "cy": 200.0, "conf": 0.5, "bw": 12.0, "bh": 12.0, "bbox": [154, 194, 166, 206]}],
            8: [{"cx": 180.0, "cy": 200.0, "conf": 0.5, "bw": 12.0, "bh": 12.0, "bbox": [174, 194, 186, 206]}],
            10: [{"cx": 200.0, "cy": 200.0, "conf": 0.5, "bw": 12.0, "bh": 12.0, "bbox": [194, 194, 206, 206]}],
        }
        tracked, stats = tracker.track_sequence(frames, raw_cands, pboxes)
        self.assertGreaterEqual(stats["sock_rejects"], 1)
        self.assertGreaterEqual(stats["rejected_teleports"], 1)
        self.assertEqual(stats["interpolated_frames"], 1)
        self.assertIsNotNone(tracked[4])
        self.assertTrue(tracked[4]["interpolated"])
        self.assertAlmostEqual(tracked[4]["center"][0], 140.0, delta=1.0)

    def test_conflict_splitting_at_crossing(self):
        # ST10 has Player A at f=10 and Player B at f=50, crossing peer ST20 at f=34
        stitched_history = {
            10: [(f, [100.0, 200.0, 130.0, 280.0], "DARK") for f in range(0, 62, 2)],
            20: [(f, [300.0 if f != 34 else 110.0, 200.0, 330.0 if f != 34 else 140.0, 280.0], "DARK") for f in range(0, 62, 2)],
        }
        stitched_kit = {10: "DARK", 20: "DARK"}
        tid_team_short = {10: "BAR", 20: "BAR"}
        frame_bodies = {}
        for tid, hist in stitched_history.items():
            for f, bbox, kb in hist:
                frame_bodies.setdefault(f, []).append({"tid": tid, "bbox": bbox, "kit_bucket": kb})

        anchors_by_tid = {
            10: [
                {"frame": 10, "dist": 12.0, "touch": {"player": "Pedri", "team_short": "BAR", "clock": "11:02"}},
                {"frame": 50, "dist": 15.0, "touch": {"player": "Rodri", "team_short": "BAR", "clock": "11:04"}},
            ]
        }
        certain, splits = split_conflicting_tracks(
            anchors_by_tid, stitched_history, stitched_kit, tid_team_short, frame_bodies, {"Pedri": 8, "Rodri": 16}
        )
        self.assertEqual(splits, 1)
        self.assertEqual(len(certain), 2)
        self.assertEqual(certain[10]["name"], "Pedri")
        self.assertEqual(certain[10]["span_frames"][1], 34)
        new_tid = [t for t in certain if t != 10][0]
        self.assertEqual(certain[new_tid]["name"], "Rodri")
        self.assertEqual(certain[new_tid]["span_frames"][0], 36)

    def test_prepass_kit_mapping(self):
        votes = [("BAR", "DARK"), ("BAR", "DARK"), ("REA", "LIGHT"), ("REA", "LIGHT"), ("BAR", "LIGHT")]
        mapping, conf = infer_team_kit_mapping(votes, "BAR", "REA")
        self.assertEqual(mapping["LIGHT"], "REA")
        self.assertEqual(mapping["DARK"], "BAR")
        self.assertAlmostEqual(conf, 0.8)


if __name__ == "__main__":
    unittest.main()
