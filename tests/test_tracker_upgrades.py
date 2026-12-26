import unittest
import numpy as np

from vision_pipeline.ball_carrier_detector import StatefulBallTracker
from vision_pipeline.full_clip_tracker_sync import (
    align_events_monotonic_dp,
    classify_touch_kinematics,
    compute_bounded_span,
    estimate_camera_pan,
    infer_team_kit_mapping,
    split_conflicting_tracks,
    stitch_tracklets,
)


class TestTrackerUpgrades(unittest.TestCase):
    def test_hungarian_velocity_stitching_height_gap_and_appearance_gates(self):
        # Track 1 moves right at ~100 px/s from f=0..10 (x=100..133, h=100)
        # Track 2 continues at f=30..40 (gap=20f = 0.67s <= 1.0s -> pred x=200, actual x=205, h=102, same hist) -> SHOULD MERGE
        # Track 3 at f=30..40 has h=160 (diff 60/160=0.375 > 0.30) -> SHOULD NOT MERGE
        # Track 4 at f=80..90 has gap=40f = 1.33s from Track 2 (> 1.0s) -> SHOULD NOT MERGE
        # Track 5 at f=30..40 has orthogonal torso HSV histogram (cos_sim=0.0 < 0.75) -> SHOULD NOT MERGE
        cum_pan = {f: (0.0, 0.0) for f in range(0, 120)}
        raw = {
            1: [(f, [100 + f * 3.33 - 15, 200, 100 + f * 3.33 + 15, 300], "DARK") for f in range(0, 12, 2)],
            2: [(f, [205 + (f - 30) * 3.33 - 15, 199, 205 + (f - 30) * 3.33 + 15, 301], "DARK") for f in range(30, 42, 2)],
            3: [(f, [205 - 20, 160, 205 + 20, 320], "DARK") for f in range(30, 42, 2)],
            4: [(f, [367 + (f - 80) * 3.33 - 15, 200, 367 + (f - 80) * 3.33 + 15, 300], "DARK") for f in range(80, 92, 2)],
            5: [(f, [202 + (f - 30) * 3.33 - 15, 200, 202 + (f - 30) * 3.33 + 15, 300], "DARK") for f in range(30, 42, 2)],
        }
        h_a = np.zeros(128, dtype=np.float32)
        h_a[0] = 1.0
        h_diff = np.zeros(128, dtype=np.float32)
        h_diff[64] = 1.0
        track_hists = {
            1: {f: h_a for f in range(0, 12, 2)},
            2: {f: h_a for f in range(30, 42, 2)},
            3: {f: h_a for f in range(30, 42, 2)},
            4: {f: h_a for f in range(80, 92, 2)},
            5: {f: h_diff for f in range(30, 42, 2)},
        }
        stitched, kits, seams = stitch_tracklets(raw, cum_pan, fps=30.0, track_hists=track_hists, min_torso_cosine=0.75)
        self.assertEqual(len(stitched), 4)  # 1+2 merged; 3, 4, 5 kept separate
        self.assertIn(1, stitched)
        self.assertIn(3, stitched)
        self.assertIn(4, stitched)
        self.assertIn(5, stitched)
        self.assertEqual(stitched[1][-1][0], 40)
        self.assertEqual(kits[1], "DARK")
        self.assertIn(10, seams[1])
        self.assertIn(30, seams[1])

    def test_stateful_ball_tracker_sock_teleport_spike_and_interpolation(self):
        tracker = StatefulBallTracker(stride=2, max_jump_per_step=110.0, max_interp_steps=3)
        frames = [0, 2, 4, 6, 8, 10, 12, 14]
        pboxes = {f: [[490.0, 200.0, 520.0, 300.0]] for f in frames}
        raw_cands = {
            0: [{"cx": 100.0, "cy": 200.0, "conf": 0.5, "bw": 12.0, "bh": 12.0, "bbox": [94, 194, 106, 206]},
                {"cx": 505.0, "cy": 295.0, "conf": 0.6, "bw": 10.0, "bh": 10.0, "bbox": [500, 290, 510, 300]}],
            2: [{"cx": 120.0, "cy": 200.0, "conf": 0.5, "bw": 12.0, "bh": 12.0, "bbox": [114, 194, 126, 206]},
                {"cx": 506.0, "cy": 296.0, "conf": 0.9, "bw": 10.0, "bh": 10.0, "bbox": [501, 291, 511, 301]}],
            # Frame 4: dropout + teleport outlier at (900, 600)
            4: [{"cx": 900.0, "cy": 600.0, "conf": 0.9, "bw": 12.0, "bh": 12.0, "bbox": [894, 594, 906, 606]}],
            6: [{"cx": 160.0, "cy": 200.0, "conf": 0.5, "bw": 12.0, "bh": 12.0, "bbox": [154, 194, 166, 206]}],
            8: [{"cx": 180.0, "cy": 200.0, "conf": 0.5, "bw": 12.0, "bh": 12.0, "bbox": [174, 194, 186, 206]}],
            # Frame 10: single-frame spike (within Kalman gate ~65px off path, then snaps back to x=220, y=200)
            10: [{"cx": 200.0, "cy": 262.0, "conf": 0.6, "bw": 12.0, "bh": 12.0, "bbox": [194, 256, 206, 268]}],
            12: [{"cx": 220.0, "cy": 200.0, "conf": 0.5, "bw": 12.0, "bh": 12.0, "bbox": [214, 194, 226, 206]}],
            14: [{"cx": 240.0, "cy": 200.0, "conf": 0.5, "bw": 12.0, "bh": 12.0, "bbox": [234, 194, 246, 206]}],
        }
        tracked, stats = tracker.track_sequence(frames, raw_cands, pboxes)
        self.assertGreaterEqual(stats["sock_rejects"], 1)
        self.assertGreaterEqual(stats["rejected_teleports"], 1)
        self.assertGreaterEqual(stats["spike_rejects"], 1)
        self.assertEqual(stats["interpolated_frames"], 2)  # frames 4 and 10 interpolated cleanly
        self.assertAlmostEqual(tracked[4]["center"][0], 140.0, delta=1.0)
        self.assertAlmostEqual(tracked[10]["center"][0], 200.0, delta=1.0)
        self.assertAlmostEqual(tracked[10]["center"][1], 200.0, delta=1.0)
        self.assertAlmostEqual(tracked[10]["vx"], 10.0, delta=0.5)

    def test_signed_kick_vs_trap_kinematics(self):
        cum_pan = {f: (0.0, 0.0) for f in range(0, 30)}
        # Passer at (100, 300) kicks stationary ball at f=10 -> flies right at +20 px/frame
        feet_passer = {1: {f: (100.0, 300.0) for f in range(0, 20, 2)}}
        kick_balls = {
            6: {"center": [98.0, 300.0]},
            8: {"center": [100.0, 300.0]},
            10: {"center": [102.0, 300.0]},
            12: {"center": [142.0, 300.0]},
            14: {"center": [182.0, 300.0]},
        }
        kin_kick = classify_touch_kinematics(10, 1, kick_balls, feet_passer, cum_pan, stride=2)
        self.assertTrue(kin_kick["is_kick"])
        self.assertFalse(kin_kick["is_trap"])
        self.assertGreater(kin_kick["out_vx"], 15.0)

        # Receiver at (300, 300) traps fast incoming ball at f=10 -> stops dead at feet
        feet_recv = {2: {f: (300.0, 300.0) for f in range(0, 20, 2)}}
        trap_balls = {
            6: {"center": [220.0, 300.0]},
            8: {"center": [260.0, 300.0]},
            10: {"center": [300.0, 300.0]},
            12: {"center": [302.0, 300.0]},
            14: {"center": [303.0, 300.0]},
        }
        kin_trap = classify_touch_kinematics(10, 2, trap_balls, feet_recv, cum_pan, stride=2)
        self.assertTrue(kin_trap["is_trap"])
        self.assertFalse(kin_trap["is_kick"])

    def test_monotonic_dp_alignment_drift_and_abstain(self):
        # 3 ordered events at t=662, 665, 668 with true offset -0.5s (frames 45, 135, 225 @ 30fps, start=660)
        # Event 0 has both a true kick (f=45, dt=-0.5s) and a late trap/ghost (f=105, dt=+1.5s)
        # Event 1 has NO valid candidate (occluded) -> must ABSTAIN
        # Event 2 has true kick (f=228, dt=-0.4s, drift=0.1s <= 0.6s) and rogue early kick (f=180, dt=-2.0s)
        events = [
            {"t_sec": 662, "player": "Pedri", "team_short": "BAR", "type": "Pass"},
            {"t_sec": 665, "player": "Lunin", "team_short": "REA", "type": "Pass"},
            {"t_sec": 668, "player": "Rodri", "team_short": "BAR", "type": "Pass"},
        ]
        cands = [
            [
                {"frame": 45, "tid": 10, "dist": 12.0, "consec": 2, "impulse": 25.0, "is_kick": True, "dir_penalty": 0.0},
                {"frame": 105, "tid": 11, "dist": 10.0, "consec": 2, "impulse": 25.0, "is_kick": True, "dir_penalty": 0.0},
            ],
            [],  # occluded GK -> must abstain
            [
                {"frame": 180, "tid": 12, "dist": 8.0, "consec": 2, "impulse": 30.0, "is_kick": True, "dir_penalty": 0.0},
                {"frame": 228, "tid": 13, "dist": 14.0, "consec": 2, "impulse": 22.0, "is_kick": True, "dir_penalty": 0.0},
            ],
        ]
        aligned, _ = align_events_monotonic_dp(events, cands, clip_start_sec=660.0, fps=30.0, max_offset_drift_sec=0.6)
        self.assertIsNotNone(aligned[0])
        self.assertEqual(aligned[0]["frame"], 45)
        self.assertIsNone(aligned[1])  # clean abstain
        self.assertIsNotNone(aligned[2])
        self.assertEqual(aligned[2]["frame"], 228)

    def test_conflict_splitting_quarantine_and_bounded_propagation(self):
        # Case 1: ST10 has Player A at f=10 and Player B at f=50, crossing peer ST20 at f=34 -> CLEAN SPLIT
        # Also ST30 has Player C at f=10 and Player D at f=50 with NO crossing/gap/seam -> QUARANTINED (0 CERTAIN)
        stitched_history = {
            10: [(f, [100.0, 200.0, 130.0, 280.0], "DARK") for f in range(0, 62, 2)],
            20: [(f, [300.0 if f != 34 else 110.0, 200.0, 330.0 if f != 34 else 140.0, 280.0], "DARK") for f in range(0, 62, 2)],
            30: [(f, [600.0, 200.0, 630.0, 280.0], "DARK") for f in range(0, 62, 2)],
        }
        stitched_kit = {10: "DARK", 20: "DARK", 30: "DARK"}
        tid_team_short = {10: "BAR", 20: "BAR", 30: "BAR"}
        frame_bodies = {}
        for tid, hist in stitched_history.items():
            for f, bbox, kb in hist:
                frame_bodies.setdefault(f, []).append({"tid": tid, "bbox": bbox, "kit_bucket": kb})

        anchors_by_tid = {
            10: [
                {"frame": 10, "dist": 12.0, "consec": 2, "impulse": 20.0, "touch": {"player": "Pedri", "team_short": "BAR", "clock": "11:02"}},
                {"frame": 50, "dist": 15.0, "consec": 2, "impulse": 22.0, "touch": {"player": "Rodri", "team_short": "BAR", "clock": "11:04"}},
            ],
            30: [
                {"frame": 10, "dist": 12.0, "consec": 2, "impulse": 20.0, "touch": {"player": "Gavi", "team_short": "BAR", "clock": "11:02"}},
                {"frame": 50, "dist": 15.0, "consec": 2, "impulse": 22.0, "touch": {"player": "Cancelo", "team_short": "BAR", "clock": "11:04"}},
            ],
        }
        certain, splits, quarantined = split_conflicting_tracks(
            anchors_by_tid, stitched_history, stitched_kit, tid_team_short, frame_bodies,
            {"Pedri": 8, "Rodri": 16, "Gavi": 6, "Cancelo": 2},
            stitch_boundaries={10: set(), 20: set(), 30: set()},
            fps=30.0,
        )
        self.assertEqual(splits, 1)
        self.assertEqual(quarantined, 1)
        self.assertNotIn(30, certain)  # unresolvable conflict quarantined
        self.assertEqual(certain[10]["name"], "Pedri")
        # Bounded propagation must halt BEFORE the IoU > 0.25 crossing at f=34
        self.assertLess(certain[10]["prop_span"][1], 34)
        new_tid = [t for t in certain if t != 10][0]
        self.assertEqual(certain[new_tid]["name"], "Rodri")
        self.assertGreater(certain[new_tid]["prop_span"][0], 34)

    def test_bounded_span_stops_at_seam_and_gap(self):
        # Track 99 has seam at f=20 and occlusion gap f=40..60 (20f > 15f = 0.5s), anchor at f=30
        hist = {
            99: (
                [(f, [100.0, 200.0, 130.0, 280.0], "LIGHT") for f in range(0, 42, 2)]
                + [(f, [100.0, 200.0, 130.0, 280.0], "LIGHT") for f in range(60, 82, 2)]
            )
        }
        seams = {99: {20}}
        frame_bodies = {f: [{"tid": 99, "bbox": b, "kit_bucket": kb}] for f, b, kb in hist[99]}
        span = compute_bounded_span(99, 30, hist, seams, frame_bodies, {99: "LIGHT"}, fps=30.0)
        self.assertEqual(span, [22, 40])

    def test_camera_pan_sign_convention(self):
        # Camera pans RIGHT (+10px downsampled = +40px full-res) -> static feature shifts LEFT in curr
        prev_g = np.zeros((100, 100), dtype=np.uint8)
        curr_g = np.zeros((100, 100), dtype=np.uint8)
        prev_g[40:60, 40:60] = 255
        curr_g[40:60, 30:50] = 255
        cam_dx, cam_dy = estimate_camera_pan(prev_g, curr_g)
        self.assertAlmostEqual(cam_dx, 40.0, delta=1.0)
        self.assertAlmostEqual(cam_dy, 0.0, delta=1.0)

    def test_prepass_kit_mapping(self):
        votes = [("BAR", "DARK"), ("BAR", "DARK"), ("REA", "LIGHT"), ("REA", "LIGHT"), ("BAR", "LIGHT")]
        mapping, conf = infer_team_kit_mapping(votes, "BAR", "REA")
        self.assertEqual(mapping["LIGHT"], "REA")
        self.assertEqual(mapping["DARK"], "BAR")
        self.assertEqual(mapping["GK"], "GK")
        self.assertAlmostEqual(conf, 0.8)


if __name__ == "__main__":
    unittest.main()
