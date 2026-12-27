"""
Milestone R1 Unit & Integration Tests (`tests/test_trajectory_physics.py`):
  1. Constant-Velocity Kalman + Savitzky-Golay smoothness & physical velocity clamping.
  2. Track-loss (`gap > 6f`) & frame-edge (`xPct < 3` or `xPct > 97`) graceful 6-frame fade-out (`visibility == 0.0`).
  3. Strict `REF` exclusion across `DenseFrameIndex`, `snap_freeze_frame_players`, and `verify_freeze_foot_alignment`.
  4. Pixel-exact (`<= 10.0px`) freeze-frame foot grounding & `0` REF leaks on real `v13_prod`
     LE COACH (`le_coach_documentary.json`) and V3 (`director_storyboard.json`) Remotion payloads.
"""

from __future__ import annotations

import math
from pathlib import Path
import unittest

import numpy as np

from scripts.run_director_v2_breakdown import run_preflight_audit
from vision_pipeline.director_remotion_builder import build_director_v2_remotion_payload
from vision_pipeline.trajectory_physics import (
    DenseFrameIndex,
    load_dense_frame_index,
    map_native_to_cover_pct,
    sample_composition_trajectory,
    smooth_track_kinematics_kalman_sg,
    snap_freeze_frame_players,
    verify_freeze_foot_alignment,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
V13_DIR = REPO_ROOT / "output" / "screen_rec_171709_v13_prod"
RAW_VIDEO = Path(r"F:\screenshots\Screen Recording 2026-12-01 171709.mp4")


class TestTrajectoryPhysicsR1(unittest.TestCase):
    def test_kalman_sg_smooths_jitter_and_clamps_velocity_spikes(self):
        rng = np.random.default_rng(42)
        raw_xy = {}
        # Player running linearly right at 6 px/frame with ±10px detector jitter + 1 huge 220px spike at f=30
        for f in range(0, 60, 2):
            true_x = 400.0 + 6.0 * f
            true_y = 540.0 + 0.5 * f
            jx = float(rng.normal(0.0, 9.0))
            jy = float(rng.normal(0.0, 9.0))
            if f == 30:
                jx = 220.0  # Teleport spike that must be rejected
            raw_xy[f] = (true_x + jx, true_y + jy)

        sm = smooth_track_kinematics_kalman_sg(
            raw_frame_xy=raw_xy,
            start_src_f=0,
            end_src_f=58,
            max_speed_px_per_frame=28.0,
            max_gap_frames=6,
            src_w=1920,
            src_h=1040,
            fade_frames=6,
        )

        # Every single frame-to-frame jump must stay smoothly bounded (zero 220px teleport!)
        step_jumps = []
        errs = []
        for f in range(1, 59):
            x0, y0, v0 = sm[f - 1]
            x1, y1, v1 = sm[f]
            step_jumps.append(math.hypot(x1 - x0, y1 - y0))
            self.assertGreater(v1, 0.99, f"Expected full visibility mid-track at f={f}")
            errs.append(math.hypot(x1 - (400.0 + 6.0 * f), y1 - (540.0 + 0.5 * f)))

        self.assertLess(max(step_jumps), 22.0, f"Max step jump too large: {max(step_jumps):.2f}px")
        self.assertLess(float(np.mean(errs)), 12.0, f"Mean smoothed error too high: {np.mean(errs):.2f}px")

    def test_track_loss_and_edge_fade_out_zero_opacity_over_6f_gap(self):
        # Track present on frames 0..30, disappears completely on frames 31..80 (gap > 6f)
        raw_xy = {f: (800.0 + 3.0 * f, 500.0) for f in range(0, 31, 2)}
        sm = smooth_track_kinematics_kalman_sg(
            raw_frame_xy=raw_xy,
            start_src_f=0,
            end_src_f=80,
            max_gap_frames=6,
            src_w=1920,
            src_h=1040,
            fade_frames=6,
        )
        # Solid visibility mid-track
        self.assertEqual(sm[12][2], 1.0)
        # Smooth ramp down over final visible frames [31..36] before gap > 6f
        tail_vis = [sm[f][2] for f in range(31, 37)]
        self.assertTrue(all(0.0 < v < 1.0 for v in tail_vis), f"Expected smooth fade ramp, got {tail_vis}")
        self.assertTrue(all(tail_vis[i] >= tail_vis[i + 1] for i in range(len(tail_vis) - 1)), f"Fade not monotonic: {tail_vis}")
        # Strictly 0.0 opacity once gap > 6 frames (ZERO stranded empty-grass loupes!)
        for f in range(37, 81):
            self.assertEqual(sm[f][2], 0.0, f"Expected opacity == 0.0 at f={f}, got {sm[f][2]}")

        # Frame-edge fade-out test: player exits left edge (xPct < 3%)
        edge_xy = {f: (max(5.0, 200.0 - 10.0 * f), 520.0) for f in range(0, 30, 2)}
        sm_edge = smooth_track_kinematics_kalman_sg(
            raw_frame_xy=edge_xy,
            start_src_f=0,
            end_src_f=28,
            max_gap_frames=6,
            src_w=1920,
            src_h=1040,
            fade_frames=6,
            edge_margin_pct=3.0,
        )
        self.assertEqual(sm_edge[2][2], 1.0)
        self.assertEqual(sm_edge[26][2], 0.0, "Track exiting left frame edge (< 3%) must fade strictly to 0.0")

    def test_referee_exclusion_and_freeze_alignment_auditor(self):
        idx = DenseFrameIndex(fps=30.0, src_w=1920, src_h=1040)
        idx.track_meta[10] = {"track_id": 10, "team": "BAR", "role": "BAR", "is_ref": False}
        idx.track_meta[99] = {"track_id": 99, "team": "REF", "role": "REF", "is_ref": True}
        idx.frames_by_idx[100] = [{
            "track_id": 10,
            "team": "BAR",
            "role": "BAR",
            "is_gk": False,
            "name": "Pedri",
            "shirt_no": 8,
            "foot_xy": [960.0, 520.0],
            "norm_xy": [0.5, 0.5],
            "bbox": [940.0, 440.0, 980.0, 520.0],
        }]
        idx.ref_frames_by_idx[100] = [(1200.0, 600.0)]

        snapped = snap_freeze_frame_players(idx, 101, max_frame_delta=1)
        self.assertEqual(len(snapped), 1)
        self.assertEqual(snapped[0]["track_id"], 10)
        # Never snap > max_frame_delta away
        self.assertEqual(snap_freeze_frame_players(idx, 105, max_frame_delta=1), [])

        # Good exact alignment (<= 10px) passes
        gx, gy = map_native_to_cover_pct(960.0, 520.0, 1920, 1040)
        good_dd = {
            "freezeFrames": 60,
            "chapterTimeline": {"freezeFrame": 100, "freezeFrames": 60},
            "spotlightActors": [{"trackId": 10, "xPct": gx, "yPct": gy}],
        }
        rep_ok = verify_freeze_foot_alignment(good_dd, idx, max_error_px=10.0)
        self.assertTrue(rep_ok["passed"], rep_ok)
        self.assertLessEqual(rep_ok["max_error_px"], 2.0)
        self.assertEqual(rep_ok["ref_hits"], 0)

        # Drifted empty-grass ring (60px off) + REF hit must both fail
        rx, ry = map_native_to_cover_pct(1200.0, 600.0, 1920, 1040)
        ox, oy = map_native_to_cover_pct(960.0 + 60.0, 520.0, 1920, 1040)
        bad_dd = {
            "freezeFrames": 60,
            "chapterTimeline": {"freezeFrame": 100, "freezeFrames": 60},
            "spotlightActors": [
                {"trackId": 10, "xPct": ox, "yPct": oy},
                {"trackId": 99, "xPct": rx, "yPct": ry},
            ],
        }
        rep_bad = verify_freeze_foot_alignment(bad_dd, idx, max_error_px=10.0)
        self.assertFalse(rep_bad["passed"])
        self.assertGreaterEqual(rep_bad["ref_hits"], 1)
        self.assertGreaterEqual(len(rep_bad["violations"]), 2)

    @unittest.skipUnless((V13_DIR / "pass12_cache.pkl").is_file() and (V13_DIR / "le_coach_documentary.json").is_file(), "v13_prod cache not present")
    def test_real_v13_le_coach_and_v3_freeze_foot_alignment_under_10px(self):
        # Verify LE COACH 4-Beat payload on real El Clasico data
        payload_lc = build_director_v2_remotion_payload(
            run_dir=V13_DIR,
            raw_video_path=RAW_VIDEO,
            extract_media=False,
            storyboard_path=V13_DIR / "le_coach_documentary.json",
        )
        meta_lc = payload_lc["metadata"]
        self.assertEqual(meta_lc["freeze_alignment_violations"], 0, meta_lc.get("preflight_issues"))
        self.assertEqual(meta_lc["ref_overlay_violations"], 0, meta_lc.get("preflight_issues"))
        self.assertLessEqual(meta_lc["max_freeze_alignment_err_px"], 10.0)

        # Verify every moving spotlightLoupe target carries Kalman+SG trajectory AND visibility fade-out channel
        loupe_checked = 0
        for seg in payload_lc["segments"]:
            dd = seg["director_data"]
            sl = dd.get("spotlightLoupe")
            if sl:
                for tgt in sl.get("targets") or []:
                    self.assertIsInstance(tgt.get("trajectory"), list)
                    self.assertIsInstance(tgt.get("visibility"), list)
                    self.assertEqual(len(tgt["trajectory"]), len(tgt["visibility"]))
                    self.assertEqual(len(tgt["visibility"]), dd["durationInFrames"])
                    loupe_checked += 1
        self.assertGreaterEqual(loupe_checked, 2, "Expected tracked loupe targets with visibility arrays")

        audit_lc = run_preflight_audit(payload_lc)
        self.assertTrue(audit_lc["passed"], audit_lc["issues"])
        self.assertEqual(audit_lc["freeze_alignment_violations"], 0)
        self.assertEqual(audit_lc["ref_overlay_violations"], 0)

        # Also verify legacy director_storyboard.json freeze alignment <= 10px & 0 REF
        sb_legacy = V13_DIR / "director_storyboard.json"
        if sb_legacy.is_file():
            payload_v3 = build_director_v2_remotion_payload(
                run_dir=V13_DIR,
                raw_video_path=RAW_VIDEO,
                extract_media=False,
                storyboard_path=sb_legacy,
            )
            meta_v3 = payload_v3["metadata"]
            self.assertEqual(meta_v3["freeze_alignment_violations"], 0, meta_v3.get("preflight_issues"))
            self.assertEqual(meta_v3["ref_overlay_violations"], 0, meta_v3.get("preflight_issues"))
            self.assertLessEqual(meta_v3["max_freeze_alignment_err_px"], 10.0)


if __name__ == "__main__":
    unittest.main()
