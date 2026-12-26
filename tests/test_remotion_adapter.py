"""Unit tests for v13 tactical_timeline.json -> Kokoro TTS + Remotion adapter bridge."""

import unittest
from unittest import mock

from src.rendering.tactical_narrator import TacticalNarrator
from vision_pipeline.full_clip_tracker_sync import validate_raw_video_input
from vision_pipeline.timeline_to_remotion_adapter import (
    _build_grounded_offline_3beat_script,
    build_clip_tracks_and_telestration,
    map_bbox_to_remotion_cover,
    map_point_to_remotion_cover,
    select_breakdown_beats,
)


class TestRemotionAdapter(unittest.TestCase):
    def test_raw_video_guard_rejects_debug_tracked_mp4(self):
        with self.assertRaises(ValueError):
            validate_raw_video_input("output/screen_rec_171709_v13_prod/tracked_el_clasico.mp4")

    def test_cover_coordinate_mapping_1920x1040_to_1920x1080(self):
        # scale = max(1920/1920, 1080/1040) = 1.0384615..., off_x = -36.923, off_y = 0
        bx, by = map_point_to_remotion_cover(960.0, 520.0, 1920, 1040, 1920, 1080)
        self.assertAlmostEqual(bx, 960.0, delta=0.5)
        self.assertAlmostEqual(by, 540.0, delta=0.5)

        bbox_rem, xp, yp = map_bbox_to_remotion_cover([940.0, 420.0, 980.0, 520.0], 1920, 1040, 1920, 1080)
        # Must return [ymin, xmin, ymax, xmax]
        ymin, xmin, ymax, xmax = bbox_rem
        self.assertLess(ymin, ymax)
        self.assertLess(xmin, xmax)
        self.assertAlmostEqual(0.5 * (xmin + xmax), 960.0, delta=1.0)
        self.assertAlmostEqual(ymax, 540.0, delta=1.0)
        self.assertAlmostEqual(xp, 50.0, delta=0.2)
        self.assertAlmostEqual(yp, 50.0, delta=0.2)

    def test_focused_telestration_zero_unknown_hallucination_and_props_schema(self):
        timeline = {
            "metadata": {
                "fps": 30.0,
                "cut_frame": 2500,
                "match_clock_range": {"start_sec": 660.0, "end_sec": 743.4},
            },
            "possession_chain": [
                {
                    "event_id": 1,
                    "start_frame": 560,
                    "end_frame": 620,
                    "clock": "11:18",
                    "team": "BAR",
                    "passer": {"name": None, "tier": "UNKNOWN", "track_id": 99, "tts_label": "a Barcelona midfielder"},
                    "receiver": {"name": "Pedri", "tier": "CERTAIN", "track_id": 14, "tts_label": "Pedri"},
                }
            ],
            "telestration_cues": [
                {
                    "cue_type": "high_press",
                    "team": "REA",
                    "frame_range": [552, 598],
                    "time_range_sec": [678.4, 679.9],
                    "clock": "11:18",
                    "primary_track_id": 99,
                    "track_ids": [99, 201, 202, 203],
                    "metric": {"peak_defenders_within_120px": 3},
                    "description": "REA high press (3 defenders within 120px)",
                },
                # Too close (<12s) -> must be skipped
                {
                    "cue_type": "high_press",
                    "team": "REA",
                    "frame_range": [600, 620],
                    "time_range_sec": [680.0, 680.7],
                    "clock": "11:20",
                    "primary_track_id": 99,
                    "track_ids": [99, 201, 202],
                    "metric": {"peak_defenders_within_120px": 3},
                    "description": "Nearby duplicate press",
                },
                {
                    "cue_type": "switch_of_play",
                    "team": "REA",
                    "frame_range": [2010, 2094],
                    "time_range_sec": [727.0, 729.8],
                    "clock": "12:07",
                    "primary_track_id": 201,
                    "track_ids": [201, 202],
                    "metric": {"lateral_y_span": 37.0},
                    "description": "Switch of play",
                },
            ],
        }
        beats = select_breakdown_beats(timeline, max_beats=4, min_gap_sec=12.0)
        self.assertEqual(len(beats), 2)
        self.assertEqual([b["cue_type"] for b in beats], ["high_press", "switch_of_play"])

        # Build tracks: 99 is UNKNOWN (BAR), 14 is Pedri (CERTAIN, BAR), 201/202/203 are REA pressers, 500 is silent background
        dense_tracks = {
            f: {
                99: [800.0, 420.0, 840.0, 520.0],
                14: [1000.0, 430.0, 1040.0, 530.0],
                201: [760.0, 400.0, 800.0, 500.0],
                202: [850.0, 410.0, 890.0, 510.0],
                203: [810.0, 480.0, 850.0, 580.0],
                500: [200.0, 300.0, 240.0, 400.0],
            }
            for f in range(beats[0]["clip_start_frame"], beats[0]["clip_end_frame"] + 1)
        }
        tid_roles = {99: "BAR", 14: "BAR", 201: "REA", 202: "REA", 203: "REA", 500: "BAR"}
        certain = {14: {"tid": 14, "name": "Pedri", "shirtNo": 8, "position": "MC", "prop_span": [0, 2500]}}
        probable = {201: {"tid": 201, "name": "Dean Huijsen", "shirtNo": 4, "position": "DC", "prop_span": [0, 2500]}}
        ball_cache = {beats[0]["cause_abs_frame"]: {"center": [820.0, 515.0], "segment_id": 0}}

        built = build_clip_tracks_and_telestration(
            beat=beats[0],
            dense_tracks=dense_tracks,
            tid_roles=tid_roles,
            ball_cache=ball_cache,
            certain_by_tid=certain,
            probable_by_tid=probable,
            home_short="BAR",
            away_short="REA",
            team_name_by_short={"BAR": "Barcelona", "REA": "Real Madrid"},
            attack_sign_by_short={"BAR": 1, "REA": -1},
            src_w=1920,
            src_h=1040,
            kit_mapping={"DARK": "BAR", "LIGHT": "REA"},
        )
        ct = built["cause_telestration"]
        self.assertIn(99, ct["focal_track_ids"])
        self.assertNotIn(500, ct["focal_track_ids"])  # Background stays silent!
        self.assertEqual(ct["catalyst_player"]["name"], "")  # UNKNOWN MUST keep empty name!
        self.assertIn("midfielder", ct["catalyst_player"]["tts_label"].lower())
        self.assertEqual(ct["structural_network"]["type"], "PRESSING_TRAP")
        self.assertGreaterEqual(len(ct["vectors"]), 3)
        self.assertIn("players", built["minimap_radar"])

        # Offline grounded script keeps safe role phrase without hallucinating a starter or 'collapse'/'trap' triggers
        sc = _build_grounded_offline_3beat_script(
            beats[0], ct, built["catalyst_tts"], built["runner_tts"], {"BAR": "Barcelona", "REA": "Real Madrid"}
        )
        self.assertIn("a Barcelona midfielder", sc["beat_2_cause"])
        self.assertNotIn("Lewandowski", sc["beat_2_cause"])
        self.assertNotIn("collapse", sc["beat_2_cause"].lower())
        self.assertNotIn("trap", sc["beat_2_cause"].lower())

        # Off-screen cue (primary_track_id=None) must rank below tracked visible cues
        timeline_off = {
            "metadata": {"fps": 30.0, "cut_frame": 2500, "match_clock_range": {"start_sec": 660.0, "end_sec": 743.4}},
            "possession_chain": [],
            "telestration_cues": [
                {"cue_type": "line_breaking_pass", "team": "REA", "frame_range": [450, 560], "time_range_sec": [675.0, 678.7], "clock": "11:15", "primary_track_id": None, "track_ids": []},
                {"cue_type": "high_press", "team": "REA", "frame_range": [162, 170], "time_range_sec": [665.4, 665.7], "clock": "11:05", "primary_track_id": 2, "track_ids": [2, 4, 8]},
            ],
        }
        picked = select_breakdown_beats(timeline_off, max_beats=1, min_gap_sec=12.0)
        self.assertEqual(picked[0]["clock"], "11:05")

    def test_narrator_authoritative_2026_roster_and_env_isolation(self):
        # Must ignore machine GEMINI_API_KEY
        with mock.patch.dict("os.environ", {"GEMINI_API_KEY": "do-not-read-pro-key"}, clear=True), \
             mock.patch("vision_pipeline.pass3_identity_solver.load_pass3_api_key", return_value=""):
            narr = TacticalNarrator()
            self.assertEqual(narr.api_key, "")

        # Authoritative roster MUST protect real 2026 players from legacy PHANTOM_REPLACEMENTS!
        auth_roster = {
            "authoritative": True,
            "home_name": "Barcelona",
            "away_name": "Real Madrid",
            "home": [
                {"name": "João Cancelo", "shirtNo": 2, "position": "DL"},
                {"name": "Marc Cucurella", "shirtNo": 3, "position": "DL"},
            ],
            "away": [
                {"name": "Dean Huijsen", "shirtNo": 4, "position": "DC"},
                {"name": "Bernardo Silva", "shirtNo": 20, "position": "MC"},
                {"name": "Ibrahima Konaté", "shirtNo": 5, "position": "DC"},
            ],
        }
        beats_in = {
            "beat_1_setup": "Cancelo drives up the left flank.",
            "beat_2_cause": "Huijsen steps up while Bernardo Silva and Konaté close down Cucurella.",
            "beat_3_effect": "Cancelo keeps possession cleanly under pressure.",
        }
        out = TacticalNarrator._post_process_beats(
            beats_in,
            home_team="Barcelona",
            away_team="Real Madrid",
            active_roster=auth_roster,
        )
        joined = " ".join(out[k] for k in ("beat_1_setup", "beat_2_cause", "beat_3_effect"))
        for real_name in ("Cancelo", "Huijsen", "Bernardo Silva", "Konaté", "Cucurella"):
            self.assertIn(real_name, joined)


if __name__ == "__main__":
    unittest.main()
