"""Unit tests for Milestone B2: Data-First Match Intelligence, Story Finder, Heatmaps & Receipt Clips."""

from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from vision_pipeline.match_story_finder import (
    compute_match_player_profiles,
    export_match_dossier,
    find_tactical_stories,
    scan_uncut_wide_shot,
    select_verified_stories,
)

REAL_WS_JSON = Path("output/el_clasico_1993934/whoscored_raw_1993934.json")


def _synth_turf_frame() -> np.ndarray:
    return np.full((120, 160, 3), (45, 135, 50), dtype=np.uint8)


def _synth_cut_frame() -> np.ndarray:
    return np.full((120, 160, 3), (210, 40, 210), dtype=np.uint8)


class TestTacticalBrain(unittest.TestCase):
    def test_90min_player_profiles_heatmaps_and_pass_maps_on_clasico(self):
        if not REAL_WS_JSON.is_file():
            self.skipTest("whoscored_raw_1993934.json not present")
        res = compute_match_player_profiles(REAL_WS_JSON)
        self.assertGreaterEqual(res["players_count"], 22)
        self.assertGreater(res["total_events_parsed"], 1000)

        found_long_ball_player = False
        for prof in res["players"].values():
            # Pass accuracy bounds
            self.assertGreaterEqual(prof["pass_accuracy_pct"], 0.0)
            self.assertLessEqual(prof["pass_accuracy_pct"], 100.0)
            self.assertLessEqual(prof["passes_completed"], prof["passes_attempted"])
            self.assertLessEqual(prof["long_balls_lost"], prof["long_balls_attempted"])
            self.assertIn("long balls lost", prof["long_ball_summary"])
            if prof["long_balls_attempted"] > 0:
                found_long_ball_player = True
            # 12x8 normalized heatmap integrity
            hm = np.asarray(prof["heatmap_12x8"], dtype=np.float32)
            self.assertEqual(hm.shape, (8, 12))
            self.assertTrue(np.all(np.isfinite(hm)))
            self.assertGreaterEqual(float(hm.min()), 0.0)
            self.assertLessEqual(float(hm.max()), 1.0 + 1e-5)
            # Pass map vector schema
            for pv in prof["pass_map"][:5]:
                for k in ("x", "y", "endX", "endY", "outcome"):
                    self.assertIn(k, pv)

        self.assertTrue(found_long_ball_player)

    def test_story_ranking_narrative_arcs_and_receipt_clips(self):
        if not REAL_WS_JSON.is_file():
            self.skipTest("whoscored_raw_1993934.json not present")
        profiles = compute_match_player_profiles(REAL_WS_JSON)
        stories = find_tactical_stories(
            REAL_WS_JSON,
            profiles=profiles,
            focus_window_sec=(660.0, 743.4),
            max_stories=6,
        )
        self.assertGreaterEqual(len(stories), 3)
        self.assertTrue(stories[0]["overlaps_clip"])
        # Non-overlapping stories sorted descending by score inside each overlap group
        for st in stories:
            self.assertGreaterEqual(st["duration_sec"], 14.5)
            self.assertLessEqual(st["duration_sec"], 90.0)
            self.assertGreaterEqual(len(st["featured_players"]), 1)
            for rc in st["receipt_clips"]:
                self.assertEqual(rc["duration_sec"], 4.0)
                # Receipt MUST come from elsewhere in the match (outside the story window)
                rc_mid = 0.5 * (rc["start_sec"] + rc["end_sec"])
                self.assertFalse(st["start_sec"] - 2.0 <= rc_mid <= st["end_sec"] + 2.0)

        # Verify at least one story attached proof receipt clips
        self.assertTrue(any(len(st["receipt_clips"]) >= 1 for st in stories))

    def test_scene_cut_gate_trims_and_falls_back_to_rank2(self):
        with tempfile.TemporaryDirectory() as td:
            vp = Path(td) / "shots.mp4"
            wr = cv2.VideoWriter(str(vp), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
            # 0..10s: cut-heavy magenta non-turf (story #1 fails!)
            for _ in range(100):
                wr.write(_synth_cut_frame())
            # 10..28s: clean unbroken green pitch (story #2 passes!)
            for _ in range(180):
                wr.write(_synth_turf_frame())
            wr.release()

            chk_bad = scan_uncut_wide_shot(vp, 0.0, 9.0, min_turf_ratio=0.35, sample_step=2)
            self.assertFalse(chk_bad["is_clean_uncut"])

            chk_good = scan_uncut_wide_shot(vp, 11.0, 27.0, min_turf_ratio=0.35, sample_step=2)
            self.assertTrue(chk_good["is_clean_uncut"])
            self.assertEqual(chk_good["camera_cuts"], 0)
            self.assertGreaterEqual(chk_good["min_turf_ratio"], 0.35)

            stories = [
                {"story_id": "s1", "start_sec": 0.0, "end_sec": 9.0, "score": 99.0},
                {"story_id": "s2", "start_sec": 11.0, "end_sec": 27.0, "score": 80.0},
            ]
            chosen = select_verified_stories(stories, video_path=vp, video_start_sec=0.0, min_turf_ratio=0.35)
            self.assertEqual(chosen["story_id"], "s2")

    def test_export_match_dossier_schema(self):
        if not REAL_WS_JSON.is_file():
            self.skipTest("whoscored_raw_1993934.json not present")
        with tempfile.TemporaryDirectory() as td:
            out_p = Path(td) / "match_dossier.json"
            dos = export_match_dossier(REAL_WS_JSON, out_p, clip_start_sec=660.0, clip_end_sec=743.4, max_stories=5)
            self.assertTrue(out_p.is_file())
            self.assertIn("top_stories", dos)
            self.assertIn("player_profiles", dos)
            self.assertIn("receipt_clips_index", dos)
            self.assertIsNotNone(dos["verified_story_id"])


if __name__ == "__main__":
    unittest.main()
