from pathlib import Path
from unittest import mock
import json
import subprocess
import tempfile
import unittest
import numpy as np

from vision_pipeline.ball_carrier_detector import StatefulBallTracker
from vision_pipeline.ball_detector_wasb import decode_wasb_heatmap_peaks, load_external_ball_json
from vision_pipeline.ball_physics_engine import (
    BallTracklet,
    compute_reacquire_cost,
    compute_tracklet_reward,
    filter_boomerang_segments,
    fit_ballistic_parabola,
    solve_ball_trajectory,
    solve_global_ball_dag,
    suppress_static_world_objects,
)
from vision_pipeline.full_clip_tracker_sync import (
    align_events_monotonic_dp,
    check_same_team_cluster_ambiguity,
    classify_touch_kinematics,
    compute_bounded_span,
    estimate_camera_pan,
    export_web_preview_mp4,
    infer_team_kit_mapping,
    load_whoscored_context,
    split_conflicting_tracks,
    stitch_tracklets,
    validate_raw_video_input,
)
from vision_pipeline.player_tracker_boxmot import (
    apply_gsi_interpolation,
    stitch_tracklets_osnet,
    suppress_duplicate_player_boxes,
)
from vision_pipeline.team_kit_classifier import (
    assign_gk_team_roles,
    split_cross_team_flips_and_assign_roles,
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

    def test_static_spare_ball_and_apron_suppression(self):
        # Playable pitch top edge is y=270 across width=1920.
        # 1) Spare ball on cone sits at (600, 250) above pitch -> hard rejected by apron rule.
        # 2) Motionless pitch object sits at (900, 400) with speed < 1.5 px/video_frame across 10 frames (even with pan drift!) -> suppressed.
        # 3) Throw-in ball held in Cancelo's hands at (1050, 240) inside throw-in upper-body crop -> PRESERVED.
        # 4) Moving match ball at x=300..500, y=500 -> PRESERVED.
        frames = list(range(0, 20, 2))
        profiles = {f: np.full(32, 270.0, dtype=np.float32) for f in frames}
        # Simulate steady camera pan +2 px/video_frame
        cum_pan = {f: (float(f * 2.0), 0.0) for f in frames}
        players = {
            f: [{"tid": 13, "bbox": [1030.0, 245.0, 1070.0, 345.0], "kit_bucket": "DARK"}]
            for f in frames
        }
        raw_cands = {}
        for f in frames:
            px = cum_pan[f][0]
            raw_cands[f] = [
                # Spare ball on cone above touchline
                {"cx": 600.0 - px, "cy": 250.0, "conf": 0.85, "bbox": [594 - px, 244, 606 - px, 256]},
                # Static pitch marker (speed = 0.25 px/video_frame < 1.5, plus pan)
                {"cx": 900.0 + 0.25 * f - px, "cy": 400.0, "conf": 0.70, "bbox": [894 - px, 394, 906 - px, 406]},
                # Cancelo throw-in ball above head (y=235 < 270, but inside ST13 throw-in upper-body crop!)
                {"cx": 1050.0, "cy": 235.0, "conf": 0.55, "bbox": [1044, 229, 1056, 241]},
                # Real moving match ball (+10 px/video_frame)
                {"cx": 300.0 + 10.0 * f - px, "cy": 500.0, "conf": 0.65, "bbox": [294, 494, 306, 506]},
            ]

        filtered, stats = suppress_static_world_objects(
            frame_order=frames,
            raw_candidates=raw_cands,
            player_data_by_frame=players,
            cum_pan=cum_pan,
            pitch_top_profiles=profiles,
            w_img=1920,
            throw_in_frames=set(frames),
        )
        self.assertEqual(stats["apron_rejects"], len(frames))
        self.assertGreaterEqual(stats["spare_ball_rejects"], len(frames))
        # Remaining detections per frame should ONLY be Cancelo's throw-in ball and the moving match ball
        for f in frames:
            ys = [round(c["cy"]) for c in filtered[f]]
            self.assertIn(235, ys)
            self.assertIn(500, ys)
            self.assertNotIn(250, ys)
            self.assertNotIn(400, ys)

    def test_cleat_tracklet_killer_and_no_700px_teleport(self):
        # Reproduce Image 2:
        # Frames 0..10: real ball moves smoothly toward Pedri (ST14 at x=1200, y=300)
        # Frames 12..20: ball occluded behind Pedri; meanwhile ST12 at (500, 600) has a white cleat 700px away!
        # Frames 22..32: real ball exits Pedri moving right at +12 px/video_frame
        frames = list(range(0, 34, 2))
        cum_pan = {f: (0.0, 0.0) for f in frames}
        profiles = {f: np.full(32, 200.0, dtype=np.float32) for f in frames}
        players = {
            f: [
                {"tid": 14, "bbox": [1185.0, 220.0, 1215.0, 310.0], "kit_bucket": "DARK"},
                {"tid": 12, "bbox": [485.0, 510.0, 515.0, 610.0], "kit_bucket": "DARK"},
            ]
            for f in frames
        }
        raw_cands = {}
        for f in frames:
            if f <= 10:
                bx = 1080.0 + 12.0 * f
                raw_cands[f] = [{"cx": bx, "cy": 300.0, "conf": 0.7, "bbox": [bx - 6, 294, bx + 6, 306]}]
            elif f <= 20:
                # White cleat on ST12 700px away (bottom 30% of ST12 bbox, slight jog jitter)
                bx = 500.0 + (f - 12) * 1.2
                raw_cands[f] = [{"cx": bx, "cy": 602.0, "conf": 0.8, "bbox": [bx - 6, 596, bx + 6, 608]}]
            else:
                bx = 1220.0 + 12.0 * (f - 22)
                raw_cands[f] = [{"cx": bx, "cy": 300.0, "conf": 0.7, "bbox": [bx - 6, 294, bx + 6, 306]}]

        tracked, stats = solve_ball_trajectory(
            frame_order=frames,
            raw_candidates=raw_cands,
            player_data_by_frame=players,
            cum_pan=cum_pan,
            pitch_top_profiles=profiles,
            w_img=1920,
            h_img=1040,
        )
        self.assertGreaterEqual(stats["cleat_tracklets_killed"], 1)
        self.assertLessEqual(stats["max_step_world_jump_px"], 140.0)
        # Ensure ST12's white cleat at x~500 was NEVER selected!
        for f in range(12, 22, 2):
            if tracked[f] is not None:
                self.assertGreater(tracked[f]["center"][0], 1000.0)

    def test_ballistic_parabola_bridge_and_45f_cap(self):
        # True 2D parabola with vx=+12 px/f, vy0=-8 px/f, g=0.40 px/f^2 over df=30 frames (<= 45)
        g_true = 0.40
        vx_true = 12.0
        vy0_true = -8.0
        df = 30
        w_end = (400.0, 300.0)
        w_start = (400.0 + vx_true * df, 300.0 + vy0_true * df + 0.5 * g_true * df * df)
        v_end = (vx_true, vy0_true)
        v_start = (vx_true, vy0_true + g_true * df)

        ok, g_fit, vx_fit, vy0_fit, _ = fit_ballistic_parabola(w_end, v_end, w_start, v_start, df)
        self.assertTrue(ok)
        self.assertAlmostEqual(g_fit, g_true, delta=0.05)
        self.assertAlmostEqual(vx_fit, vx_true, delta=0.5)

        # Must reject df > 45 (Amendment #4 cap)
        ok_long, *_ = fit_ballistic_parabola(w_end, v_end, w_start, v_start, df=60)
        self.assertFalse(ok_long)
        # Must reject unphysical gravity g > 0.70
        w_steep = (400.0 + vx_true * 20, 300.0 + vy0_true * 20 + 0.5 * 1.5 * 400)
        ok_steep, *_ = fit_ballistic_parabola(w_end, v_end, w_steep, (vx_true, vy0_true + 30.0), df=20)
        self.assertFalse(ok_steep)

    def test_player_mediated_launch_angle_35deg_gate(self):
        # Player at (500, 500) ends T1 at f=10.
        # T2_bad at f=20 is 400px away at (900, 500) (direction right: +1, 0),
        #   but T2_bad's velocity points UP-LEFT (-10, -10) -> angle=135 deg >= 35 deg -> MUST REJECT!
        # T2_good at f=20 is at (700, 500) with velocity pointing RIGHT (+15, +1) -> angle < 5 deg -> MUST ACCEPT!
        cum_pan = {f: (0.0, 0.0) for f in range(0, 40)}
        players = {f: [{"tid": 1, "bbox": [485.0, 420.0, 515.0, 505.0], "kit_bucket": "DARK"}] for f in range(0, 40)}

        t1 = BallTracklet(
            tid=1,
            points=[
                {"frame": 6, "cx": 480.0, "cy": 500.0, "wx": 480.0, "wy": 500.0, "conf": 0.7, "bbox": [474, 494, 486, 506], "open_turf": True},
                {"frame": 8, "cx": 490.0, "cy": 500.0, "wx": 490.0, "wy": 500.0, "conf": 0.7, "bbox": [484, 494, 496, 506], "open_turf": False},
                {"frame": 10, "cx": 500.0, "cy": 500.0, "wx": 500.0, "wy": 500.0, "conf": 0.7, "bbox": [494, 494, 506, 506], "open_turf": False},
            ],
            f_start=6, f_end=10, w_start=(480.0, 500.0), w_end=(500.0, 500.0),
            v_start=(5.0, 0.0), v_end=(5.0, 0.0), open_turf_ratio=0.5, mean_conf=0.7,
        )
        t2_bad = BallTracklet(
            tid=2,
            points=[
                {"frame": 20, "cx": 900.0, "cy": 500.0, "wx": 900.0, "wy": 500.0, "conf": 0.9, "bbox": [894, 494, 906, 506], "open_turf": True},
                {"frame": 22, "cx": 880.0, "cy": 480.0, "wx": 880.0, "wy": 480.0, "conf": 0.9, "bbox": [874, 474, 886, 486], "open_turf": True},
                {"frame": 24, "cx": 860.0, "cy": 460.0, "wx": 860.0, "wy": 460.0, "conf": 0.9, "bbox": [854, 454, 866, 466], "open_turf": True},
            ],
            f_start=20, f_end=24, w_start=(900.0, 500.0), w_end=(860.0, 460.0),
            v_start=(-10.0, -10.0), v_end=(-10.0, -10.0), open_turf_ratio=1.0, mean_conf=0.9,
        )
        t2_good = BallTracklet(
            tid=3,
            points=[
                {"frame": 20, "cx": 700.0, "cy": 500.0, "wx": 700.0, "wy": 500.0, "conf": 0.7, "bbox": [694, 494, 706, 506], "open_turf": True},
                {"frame": 22, "cx": 730.0, "cy": 502.0, "wx": 730.0, "wy": 502.0, "conf": 0.7, "bbox": [724, 496, 736, 508], "open_turf": True},
                {"frame": 24, "cx": 760.0, "cy": 504.0, "wx": 760.0, "wy": 504.0, "conf": 0.7, "bbox": [754, 498, 766, 510], "open_turf": True},
            ],
            f_start=20, f_end=24, w_start=(700.0, 500.0), w_end=(760.0, 504.0),
            v_start=(15.0, 1.0), v_end=(15.0, 1.0), open_turf_ratio=1.0, mean_conf=0.7,
        )

        # Only t1 -> t2_good should link via PLAYER_MEDIATED (t2_bad has no valid edge from t1!)
        sel, edges, _ = solve_global_ball_dag([t1, t2_bad, t2_good], players, cum_pan)
        self.assertEqual([t.tid for t in sel], [1, 3])
        self.assertEqual(edges[0]["type"], "PLAYER_MEDIATED")

    def test_dead_ball_change_reset_breaks_segment(self):
        # Ball #1 exits play at f=10; ThrowIn restart occurs at f=30 -> Ball #2 starts at f=34.
        # Verify DAG connects via BALL_CHANGE and reconstruct breaks segment_id cleanly (no bridge frames!).
        frames = list(range(0, 46, 2))
        cum_pan = {f: (0.0, 0.0) for f in frames}
        profiles = {f: np.full(32, 200.0, dtype=np.float32) for f in frames}
        players = {f: [{"tid": 13, "bbox": [1180.0, 210.0, 1220.0, 310.0], "kit_bucket": "DARK"}] for f in frames}
        raw_cands = {}
        for f in range(0, 12, 2):
            bx = 200.0 - 15.0 * f
            raw_cands[f] = [{"cx": max(20.0, bx), "cy": 400.0, "conf": 0.7, "bbox": [max(14.0, bx - 6), 394, max(26.0, bx + 6), 406]}]
        for f in range(34, 46, 2):
            by = 230.0 + 10.0 * (f - 34)
            raw_cands[f] = [{"cx": 1200.0, "cy": by, "conf": 0.7, "bbox": [1194, by - 6, 1206, by + 6]}]

        tracked, stats = solve_ball_trajectory(
            frame_order=frames,
            raw_candidates=raw_cands,
            player_data_by_frame=players,
            cum_pan=cum_pan,
            pitch_top_profiles=profiles,
            restart_frames=[30],
            throw_in_frames=set(range(24, 42, 2)),
        )
        self.assertGreaterEqual(stats["ball_change_resets"], 1)
        self.assertIsNotNone(tracked[0])
        self.assertIsNotNone(tracked[36])
        self.assertNotEqual(tracked[0]["segment_id"], tracked[36]["segment_id"])
        # Gap between Ball #1 and Ball #2 must remain empty (zero fake teleport bridge!)
        self.assertIsNone(tracked[20])

    def test_whoscored_qualifier_parsing(self):
        ws_path = Path("output/el_clasico_1993934/whoscored_raw_1993934.json")
        if not ws_path.is_file():
            self.skipTest("Sample WhoScored JSON not present")
        ctx = load_whoscored_context(ws_path, 660.0, 744.0)
        touches = ctx["touches"]
        self.assertTrue(touches[0]["is_throw_in"])   # #01 11:01 João Cancelo ThrowIn
        self.assertTrue(touches[0]["is_restart"])
        self.assertTrue(touches[3]["is_header"])     # #04 11:07 Bernardo Silva HeadPass
        self.assertTrue(touches[7]["is_gk"])         # #08 11:15 Andrii Lunin GK
        self.assertTrue(touches[8]["is_header"])     # #09 11:19 Gerard Martín Head Clearance

    def test_gsi_eliminates_flicker_gaps_and_prunes_ghosts(self):
        # Track 1 has an 8-video-frame gap (f=10 -> f=18) at stride=2 -> GSI must fill f=12,14,16 smoothly!
        # Track 2 has only 2 hits (< min_track_hits=4) -> pruned as ghost fragment.
        raw = {
            1: [
                (0, [100.0, 200.0, 130.0, 290.0], "LIGHT"),
                (2, [104.0, 200.0, 134.0, 290.0], "LIGHT"),
                (4, [108.0, 200.0, 138.0, 290.0], "LIGHT"),
                (6, [112.0, 200.0, 142.0, 290.0], "LIGHT"),
                (8, [116.0, 200.0, 146.0, 290.0], "LIGHT"),
                (10, [120.0, 200.0, 150.0, 290.0], "LIGHT"),
                (18, [136.0, 200.0, 166.0, 290.0], "LIGHT"),
                (20, [140.0, 200.0, 170.0, 290.0], "LIGHT"),
            ],
            2: [
                (0, [500.0, 300.0, 530.0, 390.0], "DARK"),
                (2, [502.0, 300.0, 532.0, 390.0], "DARK"),
            ],
        }
        out, stats = apply_gsi_interpolation(raw, stride=2, max_gap_frames=12, tau=6.0, min_track_hits=4)
        self.assertNotIn(2, out)
        self.assertEqual(stats["pruned_short_tracks"], 1)
        self.assertEqual(stats["flicker_gaps_before"], 1)
        self.assertEqual(stats["flicker_gaps_after"], 0)
        self.assertEqual(stats["gsi_interpolated_boxes"], 3)
        by_f = {f: bbox for f, bbox, _ in out[1]}
        self.assertIn(14, by_f)
        self.assertAlmostEqual(by_f[14][0], 128.0, delta=1.5)

    def test_isolated_frame_team_classifier_splits_cross_team_flip_and_gk_roles(self):
        # Track 7 starts as LIGHT (REA, f=0..10), overlaps at f=12 (max_peer_iou=0.45), then flips to DARK (BAR, f=14..24)
        # Must split at f=12 into 2 immutable tracks with 0 team flashes!
        hist = {
            7: [(f, [100.0 + f, 200.0, 130.0 + f, 290.0], "LIGHT" if f <= 12 else "DARK") for f in range(0, 26, 2)],
            99: [(f, [100.0, 300.0, 140.0, 400.0], "GK") for f in range(0, 12, 2)],
        }
        iso_obs = {
            7: {
                f: {
                    "kit": "LIGHT" if f <= 10 else ("DARK" if f >= 14 else "LIGHT"),
                    "is_isolated": f != 12,
                    "max_peer_iou": 0.45 if f == 12 else 0.0,
                }
                for f in range(0, 26, 2)
            },
            99: {f: {"kit": "GK", "is_isolated": True, "max_peer_iou": 0.0} for f in range(0, 12, 2)},
        }
        new_hist, _, _, new_kits, flip_splits = split_cross_team_flips_and_assign_roles(
            hist, iso_obs, confirm_window=3
        )
        self.assertEqual(flip_splits, 1)
        self.assertEqual(len(new_hist), 3)  # track 7 split into 2 + track 99 GK
        self.assertEqual(new_kits[7], "LIGHT")
        split_tids = [t for t in new_hist if t not in (7, 99)]
        self.assertEqual(len(split_tids), 1)
        self.assertEqual(new_kits[split_tids[0]], "DARK")
        # 0 per-track flashes
        for tid_k, h_k in new_hist.items():
            self.assertEqual(len({kb for _, _, kb in h_k}), 1)
        # GK role separation: home_attack_sign=+1 -> home defends left (x<960) so GK at x=120 is GK_BAR
        roles = assign_gk_team_roles(new_kits, new_hist, {"LIGHT": "REA", "DARK": "BAR"}, "BAR", "REA", home_attack_sign=+1, w_img=1920)
        self.assertEqual(roles[99], "GK_BAR")
        self.assertEqual(roles[7], "REA")
        self.assertEqual(roles[split_tids[0]], "BAR")

    def test_hard_cross_team_stitch_and_anchor_veto(self):
        # LIGHT track 1 ends at f=10, DARK track 2 starts at f=14 at exact same coords -> MUST NOT STITCH!
        cum_pan = {f: (0.0, 0.0) for f in range(0, 30)}
        raw = {
            1: [(f, [100.0, 200.0, 130.0, 290.0], "LIGHT") for f in range(0, 12, 2)],
            2: [(f, [100.0, 200.0, 130.0, 290.0], "DARK") for f in range(14, 24, 2)],
        }
        stitched, kits, _ = stitch_tracklets(raw, cum_pan, fps=30.0)
        self.assertEqual(len(stitched), 2)
        self.assertEqual(kits[1], "LIGHT")
        self.assertEqual(kits[2], "DARK")

        # Hard cross-team anchor veto: REA anchor targeting BAR track 2 must be rejected
        frame_bodies = {f: [{"tid": 2, "bbox": [100.0, 200.0, 130.0, 290.0], "kit_bucket": "DARK"}] for f in range(14, 24, 2)}
        certain, _, _ = split_conflicting_tracks(
            anchors_by_tid={2: [{"frame": 18, "dist": 8.0, "consec": 2, "impulse": 20.0, "touch": {"player": "Dean Huijsen", "team_short": "REA", "clock": "11:12"}}]},
            stitched_history=stitched,
            stitched_kit=kits,
            tid_team_short={1: "REA", 2: "BAR"},
            frame_bodies=frame_bodies,
            shirt_lookup={"Dean Huijsen": 24},
            fps=30.0,
        )
        self.assertNotIn(2, certain)

    def test_guard4_osnet_crossing_propagation_halt_vs_continue(self):
        # Track 50 anchored at f=10 crosses same-team peer 51 at f=20 (IoU > 0.35).
        # Case A: OSNet embedding stays identical across crossing (cos=1.0 >= 0.65) -> propagates unbroken to f=30!
        # Case B: OSNet embedding switches to orthogonal player after crossing (cos=0.0 < 0.65) -> halts before f=20!
        hist = {
            50: [(f, [100.0, 200.0, 140.0, 300.0], "DARK") for f in range(0, 32, 2)],
        }
        frame_bodies = {}
        for f in range(0, 32, 2):
            bodies = [{"tid": 50, "bbox": [100.0, 200.0, 140.0, 300.0], "kit_bucket": "DARK"}]
            if f == 20:
                # Overlapping same-team peer with IoU ~ 0.60 > 0.35
                bodies.append({"tid": 51, "bbox": [110.0, 200.0, 150.0, 300.0], "kit_bucket": "DARK"})
            frame_bodies[f] = bodies

        e_a = np.zeros(512, dtype=np.float32)
        e_a[0] = 1.0
        e_b = np.zeros(512, dtype=np.float32)
        e_b[1] = 1.0

        embs_same = {50: {f: e_a for f in range(0, 32, 2)}}
        span_same = compute_bounded_span(
            50, 10, hist, {50: set()}, frame_bodies, {50: "DARK"}, fps=30.0,
            max_gap_sec=1.5, track_embs=embs_same, crossing_iou_thresh=0.35, min_crossing_osnet_cos=0.65,
            halt_at_stitch_seams=False,
        )
        self.assertEqual(span_same, [0, 30])

        embs_swap = {50: {f: (e_a if f < 20 else e_b) for f in range(0, 32, 2)}}
        span_swap = compute_bounded_span(
            50, 10, hist, {50: set()}, frame_bodies, {50: "DARK"}, fps=30.0,
            max_gap_sec=1.5, track_embs=embs_swap, crossing_iou_thresh=0.35, min_crossing_osnet_cos=0.65,
            halt_at_stitch_seams=False,
        )
        self.assertEqual(span_swap, [0, 18])

    def test_wasb_heatmap_peak_decoding_and_external_json(self):
        # Create synthetic 288x512 heatmap with 2 peaks:
        #   - One ad-board peak at hm_y=10 (above pitch_top_profile y=260) -> MUST be filtered out!
        #   - One on-pitch peak at hm_y=144, hm_x=256 (center of crop [166..874] -> y=520, x=960) -> MUST be decoded!
        hm = np.zeros((288, 512), dtype=np.float32)
        hm[10, 200] = 0.92
        hm[144, 256] = 0.78
        prof = np.full(32, 260.0, dtype=np.float32)
        peaks = decode_wasb_heatmap_peaks(
            hm, orig_w=1920, orig_h=1040, conf_thresh=0.12, max_peaks=5,
            mask_top=45, mask_bottom=880, pitch_top_profile=prof, above_pitch_margin_px=18.0,
            crop_y0=166, crop_y1=874,
        )
        self.assertEqual(len(peaks), 1)
        self.assertAlmostEqual(peaks[0]["cx"], 960.0, delta=6.0)
        self.assertAlmostEqual(peaks[0]["cy"], 520.0, delta=6.0)
        self.assertAlmostEqual(peaks[0]["conf"], 0.78, delta=0.01)

        with tempfile.TemporaryDirectory() as td:
            jp = Path(td) / "balls.json"
            jp.write_text(json.dumps({"10": [{"cx": 500.0, "cy": 400.0, "conf": 0.85}]}), encoding="utf-8")
            loaded = load_external_ball_json(jp)
            self.assertIn(10, loaded)
            self.assertAlmostEqual(loaded[10][0]["cx"], 500.0)

    def test_raw_frame_integrity_guard(self):
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "tracked_el_clasico.mp4"
            bad.write_bytes(b"fake")
            with self.assertRaises(ValueError):
                validate_raw_video_input(str(bad), allow_rendered=False)
            # Explicit override allowed
            validate_raw_video_input(str(bad), allow_rendered=True)
            good = Path(td) / "raw_match.mp4"
            good.write_bytes(b"fake")
            validate_raw_video_input(str(good), allow_rendered=False)

    def test_duplicate_box_suppressor(self):
        # Box 0 (conf=0.90) and Box 1 (conf=0.55) stack on the same player: IoU > 0.55, center_dist < 15px -> drop Box 1!
        # Box 2 (conf=0.80) is a distinct overlapping duel player shifted +26px right -> MUST keep!
        dets = np.array([
            [100.0, 200.0, 140.0, 300.0, 0.90, 0.0],
            [104.0, 202.0, 142.0, 302.0, 0.55, 0.0],  # duplicate stacked box
            [126.0, 200.0, 166.0, 300.0, 0.80, 0.0],  # distinct overlapping duel player
        ], dtype=np.float32)
        kept = suppress_duplicate_player_boxes(dets, iou_thresh=0.55, center_dist_px=15.0)
        self.assertEqual(len(kept), 2)
        confs = sorted(round(float(r[4]), 2) for r in kept)
        self.assertEqual(confs, [0.80, 0.90])

    def test_offline_osnet_stitcher_pan_and_team_veto(self):
        # Track 1 (REA, f=0..10) pans fast right (+12 px/frame world? no: camera pans +15 px/frame!).
        # Track 2 (REA, f=30..40, gap=20f <= 36f) continues smoothly in WORLD coords with OSNet cos=1.0 -> MUST MERGE!
        # Track 3 (BAR, f=30..40) sits right next to Track 2 with OSNet cos=1.0 -> cross-team veto MUST REJECT!
        # Track 4 (REA, f=100..110) -> Track 5 (REA, f=130..140) with peer Track 6 (REA) active 30px away during gap -> UNAMBIGUITY VETO MUST REJECT!
        cum_pan = {f: (float(f * 15.0), 0.0) for f in range(0, 160)}
        e_same = np.zeros(512, dtype=np.float32)
        e_same[0] = 1.0
        e_other = np.zeros(512, dtype=np.float32)
        e_other[1] = 1.0

        def mk_world_box(wx, wy, px, py):
            sx, sy = wx - px, wy - py
            return [sx - 18.0, sy - 45.0, sx + 18.0, sy + 45.0]

        hist = {
            1: [(f, mk_world_box(500.0 + f * 3.0, 400.0, *cum_pan[f]), "LIGHT") for f in range(0, 12, 2)],
            2: [(f, mk_world_box(500.0 + f * 3.0, 400.0, *cum_pan[f]), "LIGHT") for f in range(30, 42, 2)],
            3: [(f, mk_world_box(500.0 + f * 3.0, 400.0, *cum_pan[f]), "DARK") for f in range(30, 42, 2)],
            # Ambiguous crowded duel pair
            4: [(f, mk_world_box(900.0, 500.0, *cum_pan[f]), "LIGHT") for f in range(100, 112, 2)],
            5: [(f, mk_world_box(900.0, 500.0, *cum_pan[f]), "LIGHT") for f in range(130, 142, 2)],
            6: [(f, mk_world_box(930.0, 500.0, *cum_pan[f]), "LIGHT") for f in range(108, 134, 2)],
        }
        roles = {1: "REA", 2: "REA", 3: "BAR", 4: "REA", 5: "REA", 6: "REA"}
        embs = {
            1: {f: e_same for f in range(0, 12, 2)},
            2: {f: e_same for f in range(30, 42, 2)},
            3: {f: e_same for f in range(30, 42, 2)},
            4: {f: e_same for f in range(100, 112, 2)},
            5: {f: e_same for f in range(130, 142, 2)},
            6: {f: e_other for f in range(108, 134, 2)},
        }
        iso = {tid: {f: {"is_isolated": True} for f, _, _ in h} for tid, h in hist.items()}

        out_hist, out_roles, _, _, stats = stitch_tracklets_osnet(
            hist, roles, cum_pan, track_embs=embs, isolated_obs_by_tid=iso,
            stride=2, max_gap_frames=36, min_osnet_cos=0.78, unambiguity_radius_px=70.0,
        )
        self.assertIn(1, out_hist)
        self.assertNotIn(2, out_hist)       # 1 + 2 merged cleanly!
        self.assertEqual(out_hist[1][-1][0], 40)
        self.assertIn(3, out_hist)          # BAR kept strictly separate!
        self.assertIn(4, out_hist)          # 4 & 5 NOT merged due to peer 6 inside 70px!
        self.assertIn(5, out_hist)
        self.assertEqual(stats["osnet_merges"], 1)
        self.assertGreaterEqual(stats["rejected_ambiguous"], 1)

    def test_same_team_ambiguity_gate(self):
        # Two teammates bunched around ball at (500, 400): d1=12px, d2=24px -> d2<=45 & (d2-d1)=12<18 -> AMBIGUOUS!
        crowded = [
            {"tid": 1, "bbox": [485.0, 310.0, 515.0, 390.0], "foot": [500.0, 390.0]},
            {"tid": 2, "bbox": [508.0, 310.0, 538.0, 390.0], "foot": [523.0, 390.0]},
        ]
        is_ambig, d1, d2 = check_same_team_cluster_ambiguity(500.0, 400.0, crowded, body_part="foot")
        self.assertTrue(is_ambig)
        self.assertLessEqual(d2, 45.0)
        self.assertLess(d2 - d1, 18.0)

        # Unambiguous isolated touch: teammate is 120px away -> NOT ambiguous!
        clear = [
            {"tid": 1, "bbox": [485.0, 310.0, 515.0, 390.0], "foot": [500.0, 390.0]},
            {"tid": 2, "bbox": [610.0, 310.0, 640.0, 390.0], "foot": [625.0, 390.0]},
        ]
        is_ambig_clear, _, d2_clear = check_same_team_cluster_ambiguity(500.0, 400.0, clear, body_part="foot")
        self.assertFalse(is_ambig_clear)
        self.assertGreater(d2_clear, 45.0)

    def test_wasb_ball_json_loader_and_dag_reacquire_reward_vs_cost(self):
        # 1) Canonical v10 wasb_ball.json schema (`{"video_fps": 30.0, "frames": {"0": [{"x": ..., "y": ..., "conf": ...}]}}`)
        frames = list(range(0, 82, 2))
        payload_frames = {}
        # Segment A: f=0..10 moving right
        for f in range(0, 12, 2):
            payload_frames[str(f)] = [{"x": 300.0 + f * 8.0, "y": 420.0, "conf": 0.85}]
        # Gap f=12..34 (24f <= 45f) with a 1-frame noise blip at f=22 (must NOT attract bounce!)
        payload_frames["22"] = [{"x": 1500.0, "y": 700.0, "conf": 0.40}]
        # Segment B: T363-like real mid-gap tracklet f=36..70 (18 frames @ 0.91 conf)
        for f in range(36, 72, 2):
            payload_frames[str(f)] = [{"x": 800.0 + (f - 36) * 5.0, "y": 550.0, "conf": 0.91}]

        with tempfile.TemporaryDirectory() as td:
            jp = Path(td) / "wasb_ball.json"
            jp.write_text(json.dumps({"video_fps": 30.0, "frames": payload_frames}), encoding="utf-8")
            loaded = load_external_ball_json(jp)
            self.assertIn(0, loaded)
            self.assertAlmostEqual(loaded[0][0]["cx"], 300.0)
            self.assertAlmostEqual(loaded[0][0]["cy"], 420.0)

            cum_pan = {f: (0.0, 0.0) for f in frames}
            profiles = {f: np.full(32, 200.0, dtype=np.float32) for f in frames}
            tracked, stats = solve_ball_trajectory(frames, loaded, {}, cum_pan, profiles, w_img=1920, h_img=1040)
            self.assertGreater(stats["ball_detected_frame_pct"], 55.0)
            # Segment B (f=36..70) MUST be recovered, 1-frame blip (f=22) MUST NOT be selected, and segment_id MUST break!
            self.assertIsNotNone(tracked[40])
            self.assertIsNone(tracked[22])
            self.assertNotEqual(tracked[6]["segment_id"], tracked[40]["segment_id"])

        # 2) Explicit DAG reward vs re-acquisition cost invariant check:
        #    T363 (18f @ 0.91 conf) & T285 (23f @ 0.77 conf) >> reacquire_cost, while 1-frame blip << reacquire_cost!
        reacq_cost_24 = compute_reacquire_cost(24)
        reacq_cost_60 = compute_reacquire_cost(60)
        t_noise = BallTracklet(tid=1, points=[{"frame": 22}], f_start=22, f_end=22, open_turf_ratio=1.0, mean_conf=1.0)
        t_363 = BallTracklet(tid=2, points=[{"frame": f} for f in range(36, 72, 2)], f_start=36, f_end=70, open_turf_ratio=0.5, mean_conf=0.91, median_speed=4.4)
        t_285 = BallTracklet(tid=3, points=[{"frame": f} for f in range(0, 46, 2)], f_start=0, f_end=44, open_turf_ratio=0.5, mean_conf=0.77, median_speed=1.5)
        self.assertLess(compute_tracklet_reward(t_noise), reacq_cost_24)
        self.assertGreater(compute_tracklet_reward(t_363), reacq_cost_60)
        self.assertGreater(compute_tracklet_reward(t_285), reacq_cost_60)

    def test_export_web_preview_mp4_graceful_fallback_and_args(self):
        with tempfile.TemporaryDirectory() as td:
            full_mp4 = Path(td) / "tracked_el_clasico.mp4"
            full_mp4.write_bytes(b"0" * (2 * 1024 * 1024))
            expected_preview = Path(td) / "tracked_preview_upload.mp4"

            # 1) Missing ffmpeg -> warning logged, returns None without crashing
            with mock.patch("vision_pipeline.full_clip_tracker_sync.shutil.which", return_value=None):
                with self.assertLogs("vision_pipeline.full_clip_tracker_sync", level="WARNING") as logs:
                    res = export_web_preview_mp4(full_mp4)
            self.assertIsNone(res)
            self.assertTrue(any("ffmpeg not found" in m for m in logs.output))

            # 2) Valid ffmpeg -> exact flags invoked, MB sizes logged, preview path returned
            captured_cmds = []

            def fake_run(cmd, **kwargs):
                captured_cmds.append(cmd)
                Path(cmd[-1]).write_bytes(b"1" * (512 * 1024))
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with mock.patch("vision_pipeline.full_clip_tracker_sync.shutil.which", return_value="ffmpeg"), \
                 mock.patch("vision_pipeline.full_clip_tracker_sync.subprocess.run", side_effect=fake_run):
                with self.assertLogs("vision_pipeline.full_clip_tracker_sync", level="INFO") as logs:
                    res = export_web_preview_mp4(full_mp4)

            self.assertEqual(res, expected_preview)
            self.assertEqual(
                captured_cmds[0],
                [
                    "ffmpeg", "-y",
                    "-i", str(full_mp4),
                    "-vf", "scale=1280:-2",
                    "-r", "15",
                    "-c:v", "libx264",
                    "-preset", "fast",
                    "-crf", "28",
                    "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart",
                    "-an",
                    str(expected_preview),
                ],
            )
            self.assertTrue(
                any("tracked_el_clasico.mp4 (2.00 MB)" in m and "tracked_preview_upload.mp4 (0.50 MB)" in m for m in logs.output)
            )

            # 3) Non-zero ffmpeg exit -> warning logged, returns None without crashing
            expected_preview.unlink()
            with mock.patch("vision_pipeline.full_clip_tracker_sync.shutil.which", return_value="ffmpeg"), \
                 mock.patch(
                     "vision_pipeline.full_clip_tracker_sync.subprocess.run",
                     return_value=subprocess.CompletedProcess(["ffmpeg"], 1, stdout="", stderr="encode error"),
                 ):
                with self.assertLogs("vision_pipeline.full_clip_tracker_sync", level="WARNING") as logs:
                    res_fail = export_web_preview_mp4(full_mp4)
            self.assertIsNone(res_fail)
            self.assertTrue(any("exit=1" in m for m in logs.output))

    def test_osnet_stitcher_no_ghost_boxes_over_6f_gap(self):
        # Track 1 (f=0..10), Track 2 (f=30..40, gap=20f in [13..36]), Track 3 (f=46..56, gap=6f <= 6f).
        # All 3 must merge into 1 track ID (identity survives across the 20f gap!),
        # short <=6f gap (f=42,44) IS filled, while >6f gap (f=12..28) has ZERO ghost boxes!
        cum_pan = {f: (float(f * 10.0), 0.0) for f in range(0, 70)}
        e_same = np.zeros(512, dtype=np.float32)
        e_same[0] = 1.0

        def mk_world_box(wx, wy, px, py):
            sx, sy = wx - px, wy - py
            return [sx - 18.0, sy - 45.0, sx + 18.0, sy + 45.0]

        hist = {
            1: [(f, mk_world_box(500.0 + f * 3.0, 400.0, *cum_pan[f]), "LIGHT") for f in range(0, 12, 2)],
            2: [(f, mk_world_box(500.0 + f * 3.0, 400.0, *cum_pan[f]), "LIGHT") for f in range(30, 42, 2)],
            3: [(f, mk_world_box(500.0 + f * 3.0, 400.0, *cum_pan[f]), "LIGHT") for f in range(46, 58, 2)],
        }
        roles = {1: "REA", 2: "REA", 3: "REA"}
        embs = {tid: {f: e_same for f, _, _ in h} for tid, h in hist.items()}
        iso = {tid: {f: {"is_isolated": True} for f, _, _ in h} for tid, h in hist.items()}

        out_hist, _, out_embs, seams, stats = stitch_tracklets_osnet(
            hist, roles, cum_pan, track_embs=embs, isolated_obs_by_tid=iso,
            stride=2, max_gap_frames=36, max_fill_gap_frames=6, min_osnet_cos=0.78, unambiguity_radius_px=70.0,
        )
        # Re-run GSI with max_gap_frames=6 -> must NOT fill the 20f gap!
        out_hist, gsi_st = apply_gsi_interpolation(out_hist, stride=2, max_gap_frames=6, tau=6.0, min_track_hits=4)
        self.assertEqual(list(out_hist.keys()), [1])
        self.assertEqual(stats["osnet_merges"], 2)
        self.assertEqual(stats["unfilled_long_gaps"], 1)
        fs_present = {f for f, _, _ in out_hist[1]}
        # Zero ghost boxes inside the 20f gap (f=12..28)
        for fg in range(12, 30, 2):
            self.assertNotIn(fg, fs_present)
        # Short <=6f gap (f=42, 44) IS filled cleanly
        self.assertIn(42, fs_present)
        self.assertIn(44, fs_present)
        # Identity propagation still bridges the 20f unfilled gap cleanly!
        frame_bodies = {f: [{"tid": 1, "bbox": b, "kit_bucket": kb}] for f, b, kb in out_hist[1]}
        span = compute_bounded_span(
            1, 4, out_hist, seams, frame_bodies, {1: "LIGHT"},
            fps=30.0, max_gap_sec=2.0, track_embs=out_embs, halt_at_stitch_seams=False,
        )
        self.assertEqual(span, [0, 56])

    def test_ball_dag_blocks_far_noisy_reacquire_and_drops_boomerang_segment(self):
        # Part A: Non-restart BALL_CHANGE (df >= 8) MUST block >300px world jump into
        #   - short tracklet (< 6 detections), OR
        #   - foot-heavy tracklet (foot_ratio > 0.5).
        cum_pan = {f: (0.0, 0.0) for f in range(0, 70)}
        players = {f: [] for f in range(0, 70)}

        def mk_tr(tid, fs, x0, vx, foot_ratio=0.0, conf=0.8):
            pts = [
                {
                    "frame": f, "cx": x0 + vx * (f - fs[0]), "cy": 500.0,
                    "wx": x0 + vx * (f - fs[0]), "wy": 500.0,
                    "conf": conf, "bbox": [x0 - 6, 494, x0 + 6, 506], "open_turf": (foot_ratio < 0.5),
                }
                for f in fs
            ]
            return BallTracklet(
                tid=tid, points=pts, f_start=fs[0], f_end=fs[-1],
                w_start=(pts[0]["wx"], 500.0), w_end=(pts[-1]["wx"], 500.0),
                v_start=(vx, 0.0), v_end=(vx, 0.0),
                median_speed=abs(vx), max_speed=abs(vx),
                open_turf_ratio=0.0 if foot_ratio > 0.5 else 1.0,
                foot_ratio=foot_ratio, mean_conf=conf,
            )

        t_a = mk_tr(1, [0, 2, 4, 6, 8, 10], x0=300.0, vx=4.0, foot_ratio=0.0)
        t_short_far = mk_tr(2, [20, 22, 24, 26], x0=1250.0, vx=3.0, foot_ratio=0.0)   # len=4 < 6, 910px away -> BLOCK!
        t_foot_far = mk_tr(3, [20, 22, 24, 26, 28, 30, 32], x0=1260.0, vx=3.0, foot_ratio=0.75)  # foot_ratio>0.5, 920px away -> BLOCK!
        t_real_next = mk_tr(4, [38, 40, 42, 44, 46, 48, 50], x0=420.0, vx=4.0, foot_ratio=0.0)   # real ball near A

        sel, _, _ = solve_global_ball_dag([t_a, t_short_far, t_foot_far, t_real_next], players, cum_pan)
        sel_ids = [t.tid for t in sel]
        self.assertNotIn(2, sel_ids)
        self.assertNotIn(3, sel_ids)
        self.assertEqual(sel_ids, [1, 4])

        # Part B: Post-DAG boomerang filter directly drops isolated <5-frame segment >350px away from both neighbors within <=30f
        s_prev = mk_tr(10, [0, 2, 4, 6, 8, 10], x0=300.0, vx=4.0)
        s_boom = mk_tr(11, [20, 22, 24], x0=1250.0, vx=2.0)  # 3 frames (<5), 910px from prev & next, gaps=10f & 10f <= 30f
        s_next = mk_tr(12, [34, 36, 38, 40, 42, 44], x0=390.0, vx=4.0)
        e_in = {"type": "BALL_CHANGE", "cost": 60.0, "df": 10}
        e_out = {"type": "BALL_CHANGE", "cost": 60.0, "df": 10}
        out_sel, out_edges, dropped = filter_boomerang_segments([s_prev, s_boom, s_next], [e_in, e_out])
        self.assertEqual(dropped, 1)
        self.assertEqual([t.tid for t in out_sel], [10, 12])
        self.assertEqual(len(out_edges), 1)

        # Non-boomerang >=5-frame segment MUST be kept
        s_long_far = mk_tr(13, [20, 22, 24, 26, 28], x0=1250.0, vx=2.0)  # 5 frames (>=5)
        out_sel2, _, dropped2 = filter_boomerang_segments([s_prev, s_long_far, s_next], [e_in, e_out])
        self.assertEqual(dropped2, 0)
        self.assertEqual([t.tid for t in out_sel2], [10, 13, 12])

    def test_wasb_source_mode_keeps_dribbles_and_aligns_pm1_frames(self):
        # 1) load_external_ball_json auto-rescales 512x288 coords & aligns odd +-1 frames onto strided even frame_order
        with tempfile.TemporaryDirectory() as td:
            jp = Path(td) / "unscaled_wasb.json"
            payload = {
                "video_fps": 30.0,
                "frames": {
                    str(f): [{"x": 256.0 + f, "y": 144.0, "conf": 0.85}]
                    for f in (1, 3, 5, 7, 9)
                },
            }
            jp.write_text(json.dumps(payload), encoding="utf-8")
            aligned = load_external_ball_json(jp, video_w=1920, video_h=1040, frame_order=[0, 2, 4, 6, 8])
            self.assertTrue(len(aligned[0]) >= 1)
            self.assertAlmostEqual(aligned[0][0]["cx"], (257.0 * 1920.0 / 512.0), delta=2.0)
            self.assertAlmostEqual(aligned[0][0]["cy"], (144.0 * 1040.0 / 288.0), delta=2.0)

        # 2) source="wasb" preserves a real foot-zone dribble (foot_ratio=1.0) AND top-touchline play inside top 12%
        #    (y=112 >= top_y=110, which YOLO's 12% top mask at 124.8px + top_y+4 rejects!) while STILL suppressing
        #    sideline spare balls above top_y!
        frames = list(range(0, 26, 2))
        cum_pan = {f: (0.0, 0.0) for f in frames}
        profiles = {f: np.full(32, 110.0, dtype=np.float32) for f in frames}  # pitch top inside top 12% (< 124.8px)!
        players = {
            f: [{"tid": 25, "bbox": [500.0 + f * 4.0 - 15.0, 25.0, 500.0 + f * 4.0 + 15.0, 114.0], "kit_bucket": "LIGHT"}]
            for f in frames
        }
        raw_cands = {
            f: [
                # Real ball right at player's feet at y=112 (top_y + 2px, inside top 12% < 124.8px!)
                {"cx": 500.0 + f * 4.0, "cy": 112.0, "conf": 0.72, "bbox": [493 + f * 4, 105, 507 + f * 4, 119]},
                # Sideline spare ball sitting static at y=70 (well above top_y) -> MUST be suppressed!
                {"cx": 200.0, "cy": 70.0, "conf": 0.90, "bbox": [193, 63, 207, 77]},
            ]
            for f in frames
        }
        tracked_yolo, stats_yolo = solve_ball_trajectory(frames, raw_cands, players, cum_pan, profiles, w_img=1920, h_img=1040, source="yolo")
        tracked_wasb, stats_wasb = solve_ball_trajectory(frames, raw_cands, players, cum_pan, profiles, w_img=1920, h_img=1040, source="wasb")
        self.assertEqual(stats_yolo["coverage_pct"], 0.0)
        self.assertGreaterEqual(stats_wasb["coverage_pct"], 90.0)
        self.assertEqual(stats_wasb["cleat_tracklets_killed"], 0)
        self.assertGreater(stats_wasb["apron_rejects"], 0)
        self.assertAlmostEqual(tracked_wasb[10]["center"][1], 112.0, delta=2.0)

    def test_opponent_crossing_stitch_and_ball_carrier_boost(self):
        # REA attacker Track 1 (f=0..16) -> Track 2 (f=24..40, gap=8f) while BAR opponent Track 99 crosses
        # directly across the exact handoff coordinate (dist=5px!) during f=14..28.
        # Same-team-only unambiguity MUST NOT block Track 1 -> Track 2!
        # Plus: Track 1 -> Track 2 has OSNet cos=0.72 (<0.78 default, >=0.70 ball boost) and both endpoints
        # sit within 40px of the active ball -> ball-carrier continuity boost MUST stitch them!
        cum_pan = {f: (0.0, 0.0) for f in range(0, 50)}
        e_a = np.zeros(512, dtype=np.float32)
        e_a[0] = 1.0
        e_b = np.zeros(512, dtype=np.float32)
        e_b[0] = 0.72
        e_b[1] = float(np.sqrt(1.0 - 0.72 * 0.72))  # cos(e_a, e_b) = 0.72
        e_opp = np.zeros(512, dtype=np.float32)
        e_opp[2] = 1.0

        hist = {
            1: [(f, [485.0 + f * 3.0, 310.0, 515.0 + f * 3.0, 400.0], "LIGHT") for f in range(0, 18, 2)],
            2: [(f, [560.0 + (f - 24) * 3.0, 310.0, 590.0 + (f - 24) * 3.0, 400.0], "LIGHT") for f in range(24, 42, 2)],
            99: [(f, [540.0, 310.0, 570.0, 400.0], "DARK") for f in range(10, 32, 2)],  # BAR opponent right on handoff!
        }
        roles = {1: "REA", 2: "REA", 99: "BAR"}
        embs = {
            1: {f: e_a for f in range(0, 18, 2)},
            2: {f: e_b for f in range(24, 42, 2)},
            99: {f: e_opp for f in range(10, 32, 2)},
        }
        iso = {tid: {f: {"is_isolated": True} for f, _, _ in h} for tid, h in hist.items()}
        ball_pos = {
            16: {"center": [552.0, 395.0], "predicted_only": False},
            24: {"center": [576.0, 395.0], "predicted_only": False},
        }

        out_hist, _, _, _, stats = stitch_tracklets_osnet(
            hist, roles, cum_pan, track_embs=embs, isolated_obs_by_tid=iso,
            stride=2, max_gap_frames=36, min_osnet_cos=0.78, unambiguity_radius_px=45.0,
            max_fill_gap_frames=6, ball_positions=ball_pos, ball_boost_radius_px=40.0,
            ball_boost_max_gap=24, ball_boost_min_cos=0.70,
        )
        self.assertIn(1, out_hist)
        self.assertNotIn(2, out_hist)  # Merged cleanly despite BAR opponent Track 99 sitting 5px away!
        self.assertIn(99, out_hist)    # BAR opponent kept strictly separate!
        self.assertEqual(stats["ball_boost_merges"], 1)
        # Gap=8f > 6f -> zero ghost boxes inside f=18..22!
        fs_1 = {f for f, _, _ in out_hist[1]}
        self.assertNotIn(20, fs_1)

    def test_wasb_bottom_12pct_mask_stray_outlier_and_10f_damped_interp(self):
        # 1) Bottom 12% UI bar (y >= 0.88 * 1040 = 915.2) and low-conf bottom-edge bleed (y=905, conf=0.20)
        #    MUST be rejected in source="wasb" mode!
        # 2) Isolated 1-frame stray dot jumping >120px away at f=16 with no neighbor within <=4f MUST be dropped!
        # 3) Short <=10f dribble occlusion (f=10 -> f=20, 10f gap, 110px) MUST be smoothly damped-interpolated!
        frames = list(range(0, 32, 2))
        cum_pan = {f: (0.0, 0.0) for f in frames}
        profiles = {f: np.full(32, 200.0, dtype=np.float32) for f in frames}
        players = {f: [] for f in frames}
        raw_cands = {}
        for f in (0, 2, 4, 6, 8, 10):
            raw_cands[f] = [
                {"cx": 400.0 + f * 10.0, "cy": 500.0, "conf": 0.80, "bbox": [393 + f * 10, 493, 407 + f * 10, 507]},
                {"cx": 990.0, "cy": 920.0, "conf": 0.90, "bbox": [983, 913, 997, 927]},   # inside bottom 12% UI bar!
                {"cx": 985.0, "cy": 905.0, "conf": 0.21, "bbox": [978, 898, 992, 912]},   # low-conf 00:04 UI bleed!
            ]
        # Stray 1-frame empty-grass dot at f=16 sitting 500px away with no confirming neighbor
        raw_cands[16] = [{"cx": 1200.0, "cy": 320.0, "conf": 0.65, "bbox": [1193, 313, 1207, 327]}]
        for f in (20, 22, 24, 26, 28, 30):
            raw_cands[f] = [
                {"cx": 610.0 + (f - 20) * 10.0, "cy": 510.0, "conf": 0.80, "bbox": [603 + (f - 20) * 10, 503, 617 + (f - 20) * 10, 517]}
            ]

        tracked, stats = solve_ball_trajectory(frames, raw_cands, players, cum_pan, profiles, w_img=1920, h_img=1040, source="wasb")
        # Zero blips in bottom 12% UI bar
        for f, b in tracked.items():
            if b is not None:
                self.assertLess(b["center"][1], 0.88 * 1040.0)
        # Stray 1-frame dot at f=16 rejected (not jumping to x=1200!), and f=12..18 smoothly bridged!
        self.assertGreaterEqual(stats["stray_outlier_rejects"], 1)
        self.assertIsNotNone(tracked[16])
        self.assertLess(abs(tracked[16]["center"][0] - 566.0), 40.0)
        self.assertEqual(stats["ball_detected_frame_pct"], 100.0)


if __name__ == "__main__":
    unittest.main()
