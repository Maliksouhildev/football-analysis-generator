import unittest

from vision_pipeline.export_tactical_timeline import (
    build_keyframes_1hz,
    build_possession_chain,
    build_role_fallback_phrase,
    detect_telestration_cues,
)


class TestTacticalTimelineExport(unittest.TestCase):
    def test_role_fallback_phrase_no_hallucination(self):
        self.assertEqual(build_role_fallback_phrase("Real Madrid", 0.50, -1), "a Real Madrid midfielder")
        self.assertEqual(build_role_fallback_phrase("Real Madrid", 0.85, -1), "a Real Madrid defender")
        self.assertEqual(build_role_fallback_phrase("Real Madrid", 0.15, -1), "a Real Madrid forward")
        self.assertEqual(build_role_fallback_phrase("Barcelona", 0.10, +1, is_gk=True), "the Barcelona goalkeeper")

    def test_possession_chain_schema_monotonic_and_zero_unknown_names(self):
        touches = [
            {"t_sec": 661, "clock": "11:01", "team_short": "BAR", "player": "João Cancelo", "type": "Pass", "qualifiers": ["ThrowIn"], "x": 10.0, "y": 90.0, "endX": 25.0, "endY": 85.0},
            {"t_sec": 663, "clock": "11:03", "team_short": "REA", "player": "Mystery Mid", "type": "Pass", "qualifiers": [], "x": 50.0, "y": 50.0, "endX": 74.0, "endY": 10.0},
            {"t_sec": 665, "clock": "11:05", "team_short": "REA", "player": "Kylian Mbappé", "type": "Pass", "qualifiers": ["Throughball"], "x": 75.0, "y": 40.0, "endX": 88.0, "endY": 50.0},
        ]
        anchor_records = [
            {"event_index": 1, "status": "LOCKED", "frame": 30, "tid": 14, "player": "João Cancelo"},
            {"event_index": 2, "status": "ABSTAIN", "frame": None, "tid": None, "player": "Mystery Mid"},
            {"event_index": 3, "status": "ABSTAIN", "frame": None, "tid": None, "player": "Kylian Mbappé"},
        ]
        ball_cache = {
            30: {"center": [200.0, 250.0], "segment_id": 1, "state": "DETECTED", "predicted_only": False},
            90: {"center": [900.0, 500.0], "segment_id": 1, "state": "DETECTED", "predicted_only": False},
            150: {"center": [1500.0, 480.0], "segment_id": 2, "state": "DETECTED", "predicted_only": False},
        }
        certain = {14: {"tid": 14, "name": "João Cancelo", "shirtNo": 2, "team_short": "BAR", "prop_span": [0, 200]}}
        probable = {3: {"tid": 3, "name": "Kylian Mbappé", "shirtNo": 10, "team_short": "REA", "confidence": 0.81, "prop_span": [0, 200]}}

        chain = build_possession_chain(
            touches=touches,
            anchor_records=anchor_records,
            ball_cache=ball_cache,
            certain_by_tid=certain,
            probable_by_tid=probable,
            track_history={},
            team_name_by_short={"BAR": "Barcelona", "REA": "Real Madrid"},
            attack_sign_by_short={"BAR": +1, "REA": -1},
            clip_start_sec=660.0,
            fps=30.0,
            stride=2,
            cut_frame=240,
            w_img=1920,
        )
        self.assertEqual(len(chain), 3)
        # Strictly non-decreasing timestamps
        for i in range(1, len(chain)):
            self.assertGreaterEqual(chain[i]["start_sec"], chain[i - 1]["start_sec"])
        # Zero hallucinated names on UNKNOWN entity!
        self.assertEqual(chain[1]["passer"]["tier"], "UNKNOWN")
        self.assertIsNone(chain[1]["passer"]["name"])
        self.assertIsNone(chain[1]["passer"]["shirt_no"])
        self.assertEqual(chain[1]["passer"]["tts_label"], "a Real Madrid midfielder")
        # Known entities populated properly
        self.assertEqual(chain[0]["passer"]["tier"], "CERTAIN")
        self.assertEqual(chain[0]["passer"]["name"], "João Cancelo")
        self.assertEqual(chain[0]["ball_segment_id"], 1)
        self.assertEqual(chain[2]["passer"]["tier"], "PROBABLE")
        self.assertEqual(chain[2]["passer"]["name"], "Kylian Mbappé")

        # Keyframes 1Hz check: strictly increasing sec, zero UNKNOWN names
        frame_bodies = {
            f: [
                {"tid": 14, "bbox": [200.0, 200.0, 240.0, 290.0], "kit_bucket": "DARK"},
                {"tid": 99, "bbox": [880.0, 420.0, 920.0, 510.0], "kit_bucket": "LIGHT"},  # UNKNOWN REA
                {"tid": 500, "bbox": [900.0, 100.0, 930.0, 180.0], "kit_bucket": "REF"},   # REF excluded
            ]
            for f in range(0, 180, 2)
        }
        tid_roles = {14: "BAR", 99: "REA", 500: "REF"}
        kfs = build_keyframes_1hz(
            frame_bodies, tid_roles, ball_cache, certain, probable,
            {"BAR": "Barcelona", "REA": "Real Madrid"}, {"BAR": +1, "REA": -1},
            clip_start_sec=660.0, fps=30.0, stride=2, cut_frame=180, w_img=1920, h_img=1040,
        )
        self.assertEqual([k["sec"] for k in kfs], [0, 1, 2, 3, 4, 5, 6])
        for k in kfs:
            for p in k["players"]:
                self.assertNotEqual(p["team"], "REF")
                if p["tier"] == "UNKNOWN":
                    self.assertIsNone(p["name"])
                    self.assertTrue(p["tts_label"].startswith(("a ", "the ")))

        # Telestration cues check: switch_of_play, line_breaking_pass, box_entry, and high_press (3+ opposing defs <= 120px)
        press_bodies = {
            f: [
                {"tid": 20, "bbox": [485.0, 400.0, 515.0, 490.0]},  # REA ball carrier
                {"tid": 10, "bbox": [465.0, 400.0, 495.0, 490.0]},  # BAR presser 1
                {"tid": 11, "bbox": [520.0, 400.0, 550.0, 490.0]},  # BAR presser 2
                {"tid": 12, "bbox": [440.0, 400.0, 470.0, 490.0]},  # BAR presser 3
            ]
            for f in range(0, 20, 2)
        }
        press_roles = {20: "REA", 10: "BAR", 11: "BAR", 12: "BAR"}
        press_ball = {f: {"center": [500.0, 485.0], "predicted_only": False} for f in range(0, 20, 2)}
        cues = detect_telestration_cues(chain, press_bodies, press_roles, press_ball, fps=30.0, clip_start_sec=660.0)
        cue_types = {c["cue_type"] for c in cues}
        self.assertIn("switch_of_play", cue_types)
        self.assertIn("line_breaking_pass", cue_types)
        self.assertIn("box_entry", cue_types)
        self.assertIn("high_press", cue_types)
        for c in cues:
            self.assertLessEqual(c["frame_range"][0], c["frame_range"][1])


if __name__ == "__main__":
    unittest.main()
