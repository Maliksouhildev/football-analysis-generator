"""Unit tests for v13 tactical_timeline.json -> Kokoro TTS + Remotion adapter bridge."""

import unittest
from unittest import mock

from src.rendering.tactical_narrator import TacticalNarrator
from vision_pipeline.export_tactical_timeline import detect_telestration_cues
from vision_pipeline.full_clip_tracker_sync import validate_raw_video_input
from vision_pipeline.timeline_to_remotion_adapter import (
    _build_grounded_offline_3beat_script,
    build_clip_tracks_and_telestration,
    compute_audio_locked_segment_timing,
    map_bbox_to_remotion_cover,
    map_point_to_remotion_cover,
    select_breakdown_beats,
    select_sharpest_freeze_frame,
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

    def test_b1_audio_duration_lock_freeze_cap_and_no_graphic_no_freeze(self):
        # 1) Normal beat: video duration strictly >= wav total + 0.30s, freeze <= 4.5s
        t1 = compute_audio_locked_segment_timing(b1_sec=2.1, b2_sec=3.8, b3_sec=2.4, cause_frame_idx=60, has_active_graphic=True, fps=30.0)
        self.assertGreaterEqual(t1["duration_sec"], (2.1 + 3.8 + 2.4) + 0.30)
        self.assertLessEqual(t1["freeze_frames"] / 30.0, 4.5)
        rates = [s["rate"] for s in t1["speed_segments"]]
        self.assertIn(1.35, rates)
        self.assertIn(0.40, rates)

        # 2) Long beat_2 (12.0s WAV!): freeze MUST cap at 4.5s, overflow plays in post-roll so audio NEVER cuts off!
        t2 = compute_audio_locked_segment_timing(b1_sec=2.0, b2_sec=12.0, b3_sec=3.0, cause_frame_idx=60, has_active_graphic=True, fps=30.0)
        self.assertLessEqual(t2["freeze_frames"] / 30.0, 4.5)
        self.assertGreaterEqual(t2["duration_sec"], (2.0 + 12.0 + 3.0) + 0.30)
        self.assertGreater(t2["b2_overflow_sec"], 7.0)

        # 3) No active graphic -> ZERO static freeze!
        t3 = compute_audio_locked_segment_timing(b1_sec=2.0, b2_sec=3.5, b3_sec=2.0, cause_frame_idx=60, has_active_graphic=False, fps=30.0)
        self.assertEqual(t3["freeze_frames"], 0)
        self.assertGreaterEqual(t3["duration_sec"], (2.0 + 3.5 + 2.0) + 0.30)

    def test_b1_sharpest_freeze_frame_selection(self):
        import tempfile
        from pathlib import Path
        import cv2
        import numpy as np

        with tempfile.TemporaryDirectory() as td:
            vp = Path(td) / "blur_test.mp4"
            wr = cv2.VideoWriter(str(vp), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (160, 120))
            for f in range(20):
                if f == 12:
                    # Super crisp checkerboard at f=12 (inside 10 +- 6!)
                    yy, xx = np.mgrid[0:120, 0:160]
                    pat = (((xx // 4) + (yy // 4)) % 2) * 240 + 5
                    img = np.stack([pat, pat, pat], axis=-1).astype(np.uint8)
                else:
                    # Uniform blurred frame
                    img = np.full((120, 160, 3), 120, dtype=np.uint8)
                wr.write(img)
            wr.release()

            best_f, best_var, best_img = select_sharpest_freeze_frame(vp, target_frame=10, window=6)
            self.assertEqual(best_f, 12)
            self.assertGreater(best_var, 50.0)
            self.assertIsNotNone(best_img)

    def test_b1_press_polarity_no_ref_no_zero_badges_and_dual_pass_badges(self):
        # 1) export_tactical_timeline.detect_telestration_cues:
        #    Carrier is BAR (tid=10 at ball); 3 REA defenders press (tid=20,21,22); 1 REF (tid=99) & 1 BAR teammate (tid=11) also nearby!
        frame_bodies = {
            f: [
                {"tid": 10, "bbox": [490, 490, 510, 510]},  # BAR carrier right on ball (500,500)
                {"tid": 11, "bbox": [520, 490, 540, 510]},  # BAR teammate -> MUST NOT be in pressing_track_ids!
                {"tid": 20, "bbox": [450, 480, 470, 500]},  # REA presser 1
                {"tid": 21, "bbox": [540, 480, 560, 500]},  # REA presser 2
                {"tid": 22, "bbox": [490, 430, 510, 450]},  # REA presser 3
                {"tid": 99, "bbox": [495, 460, 515, 480]},  # REF -> MUST NOT be in pressing_track_ids or carrier!
            ]
            for f in range(10, 20, 2)
        }
        tid_roles = {10: "BAR", 11: "BAR", 20: "REA", 21: "REA", 22: "REA", 99: "REF"}
        ball_cache = {f: {"center": [500.0, 510.0], "predicted_only": False} for f in range(10, 20, 2)}

        cues = detect_telestration_cues([], frame_bodies, tid_roles, ball_cache, fps=30.0, clip_start_sec=660.0)
        hp = [c for c in cues if c["cue_type"] == "high_press"]
        self.assertEqual(len(hp), 1)
        self.assertEqual(hp[0]["carrier_team"], "BAR")
        self.assertEqual(hp[0]["pressing_team"], "REA")
        self.assertEqual(hp[0]["carrier_track_id"], 10)
        self.assertNotIn(99, hp[0]["pressing_track_ids"])
        self.assertNotIn(11, hp[0]["pressing_track_ids"])
        self.assertEqual(set(hp[0]["pressing_track_ids"]), {20, 21, 22})

        # 2) Adapter enforces defender.team != carrier.team, 0 REF, 0 "0" shirt badges, and dual Passer+Receiver badges!
        dense = {
            f: {
                10: [490.0, 410.0, 530.0, 510.0],
                20: [450.0, 400.0, 490.0, 500.0],
                21: [540.0, 400.0, 580.0, 500.0],
                22: [490.0, 350.0, 530.0, 450.0],
                99: [495.0, 380.0, 535.0, 480.0],
            }
            for f in range(0, 60)
        }
        certain = {
            10: {"tid": 10, "name": "Aurélien Tchouaméni", "shirtNo": 14, "position": "DM", "prop_span": [0, 60]},
            20: {"tid": 20, "name": "Marc Cucurella", "shirtNo": 3, "position": "DL", "prop_span": [0, 60]},
            21: {"tid": 21, "name": "Unknown Zero Test", "shirtNo": 0, "position": "DC", "prop_span": [0, 60]},
        }
        beat_hp = {
            "clip_id": "test_hp",
            "cue": hp[0],
            "cue_type": "high_press",
            "team_short": "REA",
            "clock": "11:01",
            "clip_start_frame": 0,
            "clip_end_frame": 50,
            "cause_abs_frame": 12,
            "cue_end_abs_frame": 18,
            "local_cause_frame": 12,
            "linked_event": None,
        }
        built_hp = build_clip_tracks_and_telestration(
            beat=beat_hp, dense_tracks=dense, tid_roles=tid_roles, ball_cache=ball_cache,
            certain_by_tid=certain, probable_by_tid={}, home_short="BAR", away_short="REA",
            team_name_by_short={"BAR": "Barcelona", "REA": "Real Madrid"},
            attack_sign_by_short={"BAR": 1, "REA": -1}, src_w=1920, src_h=1040,
            kit_mapping={"DARK": "BAR", "LIGHT": "REA"},
        )
        ct_hp = built_hp["cause_telestration"]
        cat_team = ct_hp["catalyst_player"]["team"]
        for p in ct_hp["players"]:
            self.assertNotEqual(str(p.get("team_short", "")).upper(), "REF")
            self.assertNotEqual(str(p.get("number", "")), "0")
            if p["track_id"] in ct_hp["pressing_track_ids"]:
                self.assertNotEqual(p["team"], cat_team)

        # Dual Passer + Receiver badges on switch_of_play arrow
        beat_sw = {
            **beat_hp,
            "clip_id": "test_sw",
            "cue_type": "switch_of_play",
            "cue": {"cue_type": "switch_of_play", "team": "REA", "primary_track_id": 10, "track_ids": [10, 20], "clock": "12:07"},
        }
        built_sw = build_clip_tracks_and_telestration(
            beat=beat_sw, dense_tracks=dense, tid_roles=tid_roles, ball_cache=ball_cache,
            certain_by_tid=certain, probable_by_tid={}, home_short="BAR", away_short="REA",
            team_name_by_short={"BAR": "Barcelona", "REA": "Real Madrid"},
            attack_sign_by_short={"BAR": 1, "REA": -1}, src_w=1920, src_h=1040,
            kit_mapping={"DARK": "BAR", "LIGHT": "REA"},
        )
        vec0 = built_sw["cause_telestration"]["vectors"][0]
        self.assertEqual(vec0["from_track_id"], 10)
        self.assertEqual(vec0["to_track_id"], 20)
        by_tid_sw = {p["track_id"]: p for p in built_sw["cause_telestration"]["players"]}
        self.assertTrue(by_tid_sw[10]["showBadge"] and by_tid_sw[10]["showRing"])
        self.assertTrue(by_tid_sw[20]["showBadge"] and by_tid_sw[20]["showRing"])


if __name__ == "__main__":
    unittest.main()
