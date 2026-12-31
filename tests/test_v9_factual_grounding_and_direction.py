"""Tests for V9 factual grounding, scoreboard clock OCR, ball-carrier lock, arrow direction, and hard render gates."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from vision_pipeline.action_anchor import (
    anchor_clip_tactical_events_vlm,
    ground_freeze_ball_carrier_and_players_vlm,
    parse_match_minute_from_clock,
    read_scoreboard_clock_and_teams_vlm,
)
from vision_pipeline.fullmatch_documentary_builder import (
    map_golden_plate_overlays_to_beat,
    validate_golden_plate_render_gate,
)
from vision_pipeline.tactical_director import (
    find_placeholder_role_violations,
    find_start_zone_contradictions,
    find_turnover_hallucination_violations,
)


def _write_dummy_mp4(path: Path, dur_s: float = 8.0, fps: int = 10, w: int = 640, h: int = 360) -> Path:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(str(path), fourcc, float(fps), (w, h))
    fr = np.full((h, w, 3), (45, 118, 48), dtype=np.uint8)
    for _ in range(int(dur_s * fps)):
        vw.write(fr)
    vw.release()
    return path


def _make_clean_passing_payload() -> dict:
    return {
        "title": "EL CLÁSICO · TACTICAL BREAKDOWN",
        "homeTeam": "Barcelona",
        "awayTeam": "Real Madrid",
        "score": "24'",
        "durationInSeconds": 20.0,
        "subtitles": [{"word": "Minute", "startMs": 100, "endMs": 400}],
        "metadata": {
            "engine": "broadcast_tactical_v2",
            "action_type": "chance_created",
            "is_goal": False,
            "match_minute": 24,
            "scoreboard_clock": {
                "parsed": True,
                "start_clock_mmss": "23:18",
                "end_clock_mmss": "23:37",
                "match_minute": 24,
                "scoreboard_home_team": "Barcelona",
                "scoreboard_away_team": "Real Madrid",
            },
            "scoreboard_home_team": "Barcelona",
            "scoreboard_away_team": "Real Madrid",
            "attack_team": "BAR",
            "defend_team": "REA",
            "attack_direction": "left_to_right",
            "start_zone": "own_penalty_box",
            "had_turnover": False,
            "director_mode": "gemini_2.5_flash",
            "tts_engine": "kokoro",
            "climax_event_sec": 18.0,
            "t_climax_s": 18.0,
            "slice_duration_s": 20.7,
        },
        "segments": [
            {
                "id": "gp_00_intro",
                "duration": 3.0,
                "durationInFrames": 90,
                "duration_frames": 90,
                "freeze_frames": 0,
                "director_data": {
                    "beatId": "gp_00_intro",
                    "beatRole": "paradox_hook",
                    "beatType": "live",
                    "narrationText": "Minute 24: how Barcelona played cleanly out of their own box.",
                    "paradoxHookIntro": {
                        "homeTeam": "BARCELONA",
                        "awayTeam": "REAL MADRID",
                        "scoreline": "24' · BIG CHANCE CREATED",
                        "actionType": "chance_created",
                        "isGoal": False,
                    },
                },
            },
            {
                "id": "gp_01_live_buildup",
                "duration": 12.0,
                "durationInFrames": 360,
                "duration_frames": 360,
                "freeze_frames": 0,
                "director_data": {
                    "beatId": "gp_01_live_buildup",
                    "beatRole": "live_buildup",
                    "beatType": "live",
                    "playbackRate": 1.0,
                    "freezeFrames": 0,
                    "overlayCount": 1,
                    "narrationText": "Barcelona play calmly out of their own box, pulling Real Madrid forward.",
                    "spokenTags": [{"trackId": 1, "label": "PEDRI", "playerName": "Pedri", "team": "BAR"}],
                },
            },
            {
                "id": "gp_02_freeze_cause1",
                "duration": 5.0,
                "durationInFrames": 150,
                "duration_frames": 150,
                "freeze_frames": 150,
                "director_data": {
                    "beatId": "gp_02_freeze_cause1",
                    "beatRole": "causal_freeze",
                    "beatType": "freeze",
                    "freezeFrames": 150,
                    "overlayCount": 4,
                    "backdropDimOpacity": 0.33,
                    "zoomTarget": {"xPct": 55.0, "yPct": 50.0, "maxScale": 1.30},
                    "narrationText": "Pedri steps into midfield, opening an unmarked lane down the right.",
                    "dkFalcon": {
                        "discs": [
                            {"id": "d1", "xPct": 42.0, "yPct": 52.0, "team": "BAR"},
                            {"id": "d2", "xPct": 58.0, "yPct": 46.0, "team": "BAR"},
                        ],
                        "zones": [{"id": "z1", "label": "OPEN MIDFIELD POCKET"}],
                        "arrows": [
                            {"id": "a1", "fromXPct": 42.0, "fromYPct": 52.0, "toXPct": 57.0, "toYPct": 46.0, "attackDirX": 1.0}
                        ],
                        "tags": [
                            {"id": "t1", "label": "PEDRI", "playerName": "Pedri", "team": "BAR", "variant": "player"},
                            {"id": "t2", "label": "+1", "team": "BAR", "variant": "callout"},
                        ],
                    },
                },
            },
            {
                "id": "gp_99_outro",
                "duration": 3.0,
                "durationInFrames": 90,
                "duration_frames": 90,
                "freeze_frames": 0,
                "director_data": {
                    "beatId": "gp_99_outro",
                    "beatRole": "stats_proof_outro",
                    "beatType": "outro",
                    "narrationText": "Calm build-up, clean opening carved.",
                    "statsProofCard": {
                        "homeTeam": "BARCELONA",
                        "awayTeam": "REAL MADRID",
                        "scoreline": "24' · BIG CHANCE CREATED",
                        "actionType": "chance_created",
                        "isGoal": False,
                        "debatePhase": {"question": "PEDRI BUILD-UP  →  DECISIVE PASS  →  BIG CHANCE CREATED"},
                    },
                },
            },
        ],
    }


class TestV9FactualGroundingAndDirection(unittest.TestCase):
    def test_1_scoreboard_clock_ocr_and_vlm_factual_fields(self) -> None:
        self.assertEqual(parse_match_minute_from_clock("23:18"), 24)
        self.assertEqual(parse_match_minute_from_clock("86:49"), 87)
        self.assertEqual(parse_match_minute_from_clock("00:05"), 1)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            vid_p = _write_dummy_mp4(td_p / "clip.mp4", dur_s=8.0)

            sb = read_scoreboard_clock_and_teams_vlm(
                video_path=vid_p,
                out_dir=td_p,
                home_team="Barcelona",
                away_team="Real Madrid",
                llm_fn=lambda _p, _imgs: {
                    "start_clock_mmss": "23:18",
                    "end_clock_mmss": "23:37",
                    "scoreboard_home_abbr": "BAR",
                    "scoreboard_away_abbr": "RMA",
                    "scoreboard_home_team": "Barcelona",
                    "scoreboard_away_team": "Real Madrid",
                    "home_score": 0,
                    "away_score": 0,
                },
            )
            self.assertTrue(sb["parsed"])
            self.assertEqual(sb["match_minute"], 24)
            self.assertEqual(sb["scoreboard_home_team"], "Barcelona")
            self.assertEqual(sb["scoreboard_away_team"], "Real Madrid")

            anc = anchor_clip_tactical_events_vlm(
                video_path=vid_p,
                out_dir=td_p,
                home_team="Barcelona",
                away_team="Real Madrid",
                attack_team="Barcelona",
                action_type="chance_created",
                is_goal=False,
                scoreboard_fn=lambda _p, _imgs: {
                    "start_clock_mmss": "23:18",
                    "end_clock_mmss": "23:37",
                    "scoreboard_home_abbr": "BAR",
                    "scoreboard_away_abbr": "RMA",
                    "scoreboard_home_team": "Barcelona",
                    "scoreboard_away_team": "Real Madrid",
                    "home_score": 0,
                    "away_score": 0,
                },
                llm_fn=lambda _p, _imgs: {
                    "possession_team_at_start": "Barcelona",
                    "start_zone": "own_penalty_box",
                    "had_turnover": False,
                    "actual_tactical_pattern": "press_resistant_buildup",
                    "attack_direction": "left_to_right",
                    "turnover_sec": 0.0,
                    "freeze_1_sec": 3.5,
                    "freeze_1_truth": "Barcelona's center-back plays past the first pressing line.",
                    "freeze_1_zone_label": "OPEN MIDFIELD POCKET",
                    "freeze_2_sec": 5.5,
                    "freeze_2_truth": "Pedri slips a forward pass toward the edge of the box.",
                    "freeze_2_zone_label": "RIGHT HALF-SPACE",
                    "climax_event_sec": 7.0,
                    "reasoning": "Continuous build-up from own box without losing possession.",
                },
            )
            self.assertEqual(anc["match_minute"], 24)
            self.assertEqual(anc["start_zone"], "own_penalty_box")
            self.assertFalse(anc["had_turnover"])
            self.assertEqual(anc["actual_tactical_pattern"], "press_resistant_buildup")
            self.assertEqual(anc["attack_direction"], "left_to_right")
            self.assertEqual(anc["freeze_1_zone_label"], "OPEN MIDFIELD POCKET")

    def test_2_factual_text_validators(self) -> None:
        self.assertTrue(find_placeholder_role_violations("The carrier drives forward toward the runner."))
        self.assertTrue(find_placeholder_role_violations("CARRIER faces 1V1"))
        self.assertEqual(find_placeholder_role_violations("Pedri slips a sharp pass to Barcelona's winger."), [])

        self.assertTrue(find_turnover_hallucination_violations("A sudden turnover sparks a counter-attack.", had_turnover=False))
        self.assertEqual(find_turnover_hallucination_violations("A sudden turnover sparks a break.", had_turnover=True), [])
        self.assertEqual(find_turnover_hallucination_violations("Barcelona play calmly out from the back.", had_turnover=False), [])

        self.assertTrue(find_start_zone_contradictions("Barcelona trades passes across the center circle.", "own_penalty_box"))
        self.assertEqual(find_start_zone_contradictions("Barcelona build calmly inside their own penalty box.", "own_penalty_box"), [])

    def test_3_factual_freeze_overlays_ball_lock_direction_and_no_placeholders(self) -> None:
        snap = [
            # Trailing attacker far behind the ball (must NOT get backward arrow!)
            {"track_id": 10, "team": "BAR", "name": None, "is_gk": False, "pct": [20.0, 50.0]},
            # True ball carrier right on top of the ball at (46, 52)
            {"track_id": 11, "team": "BAR", "name": "Pedri", "is_gk": False, "pct": [46.5, 52.0]},
            # Forward open attacker ahead in left_to_right direction
            {"track_id": 12, "team": "BAR", "name": "Lamine Yamal", "is_gk": False, "pct": [64.0, 44.0]},
            # Nearby defender directly in front at (53, 52)
            {"track_id": 21, "team": "REA", "name": "Aurélien Tchouaméni", "is_gk": False, "pct": [53.0, 52.0]},
            {"track_id": 22, "team": "REA", "name": None, "is_gk": False, "pct": [72.0, 50.0]},
        ]
        ov = map_golden_plate_overlays_to_beat(
            beat_type="freeze",
            player_tags=[],
            archetype=None,
            seg_frames=150,
            beat_play_start_s=12.0,
            beat_play_end_s=12.0,
            fps=30.0,
            freeze_snapshot_players=snap,
            causal_context={
                "phase": "factual_tactical_freeze",
                "zone_label": "OPEN MIDFIELD POCKET",
                "actual_tactical_pattern": "press_resistant_buildup",
            },
            attack_team="BAR",
            defend_team="REA",
            freeze_ball_pct=[46.0, 52.0],
            attack_dir_x=1.0,
        )
        dkf = ov["dkFalcon"]
        self.assertIsNotNone(dkf)
        # Carrier disc must lock strictly to T11 (Pedri near ball), NOT T10 or T12!
        car_disc = next(d for d in dkf["discs"] if d["id"] == "carrier_focus_disc")
        self.assertEqual(car_disc["trackId"], 11)
        # Zero placeholder labels ('CARRIER', 'RUNNER', '1V1')
        tag_labels = [t["label"] for t in dkf["tags"]]
        for bad in ("CARRIER", "RUNNER", "1V1"):
            self.assertNotIn(bad, tag_labels)
        # Any '+1' tag MUST belong to attacking team 'BAR', NEVER defender 'REA'
        for t in dkf["tags"]:
            if t["label"] == "+1":
                self.assertEqual(t["team"], "BAR")
        # Every arrow must move forward (+X for left_to_right), NEVER backwards to T10 at x=20%!
        self.assertGreaterEqual(len(dkf["arrows"]), 1)
        for arr in dkf["arrows"]:
            self.assertGreater(arr["toXPct"] - arr["fromXPct"], 0.0)

    def test_4_freeze_vlm_grounding_rejects_backward_target_and_filters_roster(self) -> None:
        fr = np.full((360, 640, 3), (45, 118, 48), dtype=np.uint8)
        snap = [
            {"track_id": 1, "team": "BAR", "pct": [25.0, 50.0]},
            {"track_id": 2, "team": "BAR", "pct": [50.0, 52.0]},
            {"track_id": 3, "team": "REA", "pct": [58.0, 50.0]},
        ]
        roster = {
            "enforced": True,
            "by_norm_name": {"pedri": {"name": "Pedri", "team": "BAR"}},
            "by_last_name": {"pedri": [{"name": "Pedri", "team": "BAR"}]},
            "team_rosters": {"BAR": ["Pedri"], "REA": ["Federico Valverde"]},
        }
        res = ground_freeze_ball_carrier_and_players_vlm(
            frame_bgr=fr,
            freeze_snap=snap,
            roster_allowlist=roster,
            attack_team="BAR",
            defend_team="REA",
            attack_direction="left_to_right",
            llm_fn=lambda _p, _imgs: {
                "ball_xy_pct": [50.5, 52.0],
                "carrier_marker": 2,
                # Marker 1 is BEHIND marker 2 -> must be rejected as a forward target!
                "target_marker": 1,
                "closest_defender_marker": 3,
                "open_space_xy_pct": [68.0, 44.0],
                "zone_label": "RIGHT HALF-SPACE",
                "identified_players": [
                    {"marker": 2, "name": "Pedri", "team": "BAR", "confidence": 0.90},
                    {"marker": 3, "name": "Rodri", "team": "REA", "confidence": 0.95},
                ],
            },
        )
        self.assertEqual(res["carrier_track_id"], 2)
        self.assertIsNone(res["target_track_id"])
        self.assertEqual([x["name"] for x in res["identified_players"]], ["Pedri"])

    def test_5_hard_render_gates_catch_all_six_flaws(self) -> None:
        # Clean baseline passes
        base = _make_clean_passing_payload()
        gate = validate_golden_plate_render_gate(base, fps=30.0, require_kokoro=True)
        self.assertTrue(gate["passed"])

        # (a) ClockMinuteGate: 28' vs 24' scoreboard clock
        p_clk = json.loads(json.dumps(base))
        p_clk["metadata"]["match_minute"] = 28
        with self.assertRaises(RuntimeError) as ctx_clk:
            validate_golden_plate_render_gate(p_clk, fps=30.0)
        self.assertIn("ClockMinuteGate", str(ctx_clk.exception))

        # (b) TurnoverFactGate: turnover claim when had_turnover == False
        p_tv = json.loads(json.dumps(base))
        p_tv["segments"][1]["director_data"]["narrationText"] = "A sudden turnover launches the attack."
        with self.assertRaises(RuntimeError) as ctx_tv:
            validate_golden_plate_render_gate(p_tv, fps=30.0)
        self.assertIn("TurnoverFactGate", str(ctx_tv.exception))

        # (c) PlaceholderBanGate: 'the carrier' in VO & 'CARRIER' in pill
        p_ph = json.loads(json.dumps(base))
        p_ph["segments"][1]["director_data"]["narrationText"] = "The carrier drives forward into open grass."
        with self.assertRaises(RuntimeError) as ctx_ph:
            validate_golden_plate_render_gate(p_ph, fps=30.0)
        self.assertIn("PlaceholderBanGate", str(ctx_ph.exception))

        p_ph2 = json.loads(json.dumps(base))
        p_ph2["segments"][2]["director_data"]["dkFalcon"]["tags"][0]["label"] = "CARRIER"
        with self.assertRaises(RuntimeError) as ctx_ph2:
            validate_golden_plate_render_gate(p_ph2, fps=30.0)
        self.assertIn("PlaceholderBanGate", str(ctx_ph2.exception))

        # (d) OverloadTeamGate: '+1' on defender ('REA' != attack_team 'BAR')
        p_ov = json.loads(json.dumps(base))
        p_ov["segments"][2]["director_data"]["dkFalcon"]["tags"][1]["team"] = "REA"
        with self.assertRaises(RuntimeError) as ctx_ov:
            validate_golden_plate_render_gate(p_ov, fps=30.0)
        self.assertIn("OverloadTeamGate", str(ctx_ov.exception))

        # (e) ArrowDirectionGate: backward arrow opposite left_to_right
        p_arr = json.loads(json.dumps(base))
        p_arr["segments"][2]["director_data"]["dkFalcon"]["arrows"][0]["toXPct"] = 20.0
        with self.assertRaises(RuntimeError) as ctx_arr:
            validate_golden_plate_render_gate(p_arr, fps=30.0)
        self.assertIn("ArrowDirectionGate", str(ctx_arr.exception))

        # (f) ScoreboardOrderGate: flipped REAL MADRID left / BARCELONA right on Outro
        p_sb = json.loads(json.dumps(base))
        p_sb["segments"][3]["director_data"]["statsProofCard"]["homeTeam"] = "REAL MADRID"
        p_sb["segments"][3]["director_data"]["statsProofCard"]["awayTeam"] = "BARCELONA"
        with self.assertRaises(RuntimeError) as ctx_sb:
            validate_golden_plate_render_gate(p_sb, fps=30.0)
        self.assertIn("ScoreboardOrderGate", str(ctx_sb.exception))


if __name__ == "__main__":
    unittest.main()
