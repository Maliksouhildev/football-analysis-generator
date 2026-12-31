"""Tests for V10 Active-XI hard lock, bidirectional monotonic freezes, final-third Freeze 2, overlay integrity & zone titles."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from vision_pipeline.action_anchor import (
    anchor_clip_tactical_events_vlm,
    is_generic_zone_label,
    sanitize_tactical_zone_label,
)
from vision_pipeline.fullmatch_documentary_builder import (
    map_golden_plate_overlays_to_beat,
    validate_golden_plate_render_gate,
)
from vision_pipeline.pass3_identity_solver import (
    check_player_position_and_gk_sanity,
    find_out_of_active_xi_names_in_text,
    load_active_xi_for_minute,
)
from vision_pipeline.tactical_director import (
    build_verified_outro_chain,
    find_boring_pbp_filler_violations,
    generate_tactical_puzzle_headline,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _write_sample_lineup_json(path: Path) -> Path:
    data = {
        "schema_version": "1.0_match_lineup_active_xi",
        "home_team": {
            "name": "Barcelona",
            "short_name": "BAR",
            "starting_xi": [
                {"name": "Joan García", "shirt_number": 1, "position": "GK", "side": "center", "is_gk": True},
                {"name": "Xavi Espart", "shirt_number": 12, "position": "RB", "side": "right", "is_gk": False},
                {"name": "Pau Cubarsí", "shirt_number": 5, "position": "RCB", "side": "center", "is_gk": False},
                {"name": "Gerard Martín", "shirt_number": 18, "position": "LCB", "side": "center", "is_gk": False},
                {"name": "João Cancelo", "shirt_number": 2, "position": "LB", "side": "left", "is_gk": False},
                {"name": "Rodri", "shirt_number": 16, "position": "DM", "side": "center", "is_gk": False},
                {"name": "Pedri", "shirt_number": 8, "position": "LCM", "side": "center", "is_gk": False},
                {"name": "Fermín López", "shirt_number": 7, "position": "RCM", "side": "center", "is_gk": False},
                {"name": "Lamine Yamal", "shirt_number": 10, "position": "RW", "side": "right", "is_gk": False},
                {"name": "Raphinha", "shirt_number": 11, "position": "LW", "side": "left", "is_gk": False},
                {"name": "Anthony Gordon", "shirt_number": 17, "position": "CF", "side": "center", "is_gk": False},
            ],
            "substitutions": [
                {"minute": 30, "player_out": "Xavi Espart", "player_in": "Alejandro Balde", "in_number": 3, "in_position": "LB", "in_side": "left"},
            ],
        },
        "away_team": {
            "name": "Real Madrid",
            "short_name": "REA",
            "starting_xi": [
                {"name": "Andrii Lunin", "shirt_number": 13, "position": "GK", "side": "center", "is_gk": True},
                {"name": "Federico Valverde", "shirt_number": 8, "position": "RB", "side": "right", "is_gk": False},
                {"name": "Ibrahima Konaté", "shirt_number": 16, "position": "RCB", "side": "center", "is_gk": False},
                {"name": "Dean Huijsen", "shirt_number": 4, "position": "LCB", "side": "center", "is_gk": False},
                {"name": "Marc Cucurella", "shirt_number": 17, "position": "LB", "side": "left", "is_gk": False},
                {"name": "Arda Güler", "shirt_number": 15, "position": "RM", "side": "right", "is_gk": False},
                {"name": "Aurélien Tchouaméni", "shirt_number": 14, "position": "DM", "side": "center", "is_gk": False},
                {"name": "Bernardo Silva", "shirt_number": 20, "position": "CM", "side": "center", "is_gk": False},
                {"name": "Jude Bellingham", "shirt_number": 5, "position": "LM", "side": "left", "is_gk": False},
                {"name": "Kylian Mbappé", "shirt_number": 10, "position": "FW", "side": "center", "is_gk": False},
                {"name": "Yan Diomande", "shirt_number": 25, "position": "FW", "side": "center", "is_gk": False},
            ],
            "substitutions": [],
        },
    }
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def _make_v10_base_payload(xi: dict) -> dict:
    return {
        "title": "EL CLÁSICO · TACTICAL BREAKDOWN",
        "homeTeam": "Barcelona",
        "awayTeam": "Real Madrid",
        "score": "24'",
        "durationInSeconds": 24.0,
        "subtitles": [{"word": "Minute", "startMs": 100, "endMs": 400}],
        "metadata": {
            "engine": "broadcast_tactical_v2",
            "action_type": "chance_created",
            "is_goal": False,
            "match_minute": 24,
            "scoreboard_clock": {"parsed": True, "start_clock_mmss": "23:18", "match_minute": 24},
            "scoreboard_home_team": "Barcelona",
            "scoreboard_away_team": "Real Madrid",
            "attack_team": "BAR",
            "defend_team": "REA",
            "attack_direction": "left_to_right",
            "had_turnover": False,
            "director_mode": "gemini_2.5_flash",
            "tts_engine": "kokoro",
            "climax_event_sec": 18.0,
            "t_climax_s": 18.0,
            "slice_duration_s": 20.7,
            "roster_allowlist": {
                "enforced": True,
                "active_xi_locked": True,
                "source": xi["source"],
                "source_path": xi["source_path"],
                "team_rosters": xi["team_rosters"],
                "out_of_xi_norm": xi["out_of_xi_norm"],
            },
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
                    "narrationText": "Minute 24: how one pass broke Madrid's entire press.",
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
                "duration": 10.0,
                "durationInFrames": 300,
                "duration_frames": 300,
                "freeze_frames": 0,
                "director_data": {
                    "beatId": "gp_01_live_buildup",
                    "beatRole": "live_buildup",
                    "beatType": "live",
                    "playbackRate": 1.0,
                    "freezeFrames": 0,
                    "sourceStartSec": 0.0,
                    "sourceEndSec": 10.0,
                    "overlayCount": 1,
                    "narrationText": "Pedri baits two Real Madrid pressers high, opening a vertical passing lane through midfield.",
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
                    "freezeSourceSec": 10.0,
                    "overlayCount": 4,
                    "backdropDimOpacity": 0.33,
                    "zoomTarget": {"xPct": 55.0, "yPct": 50.0, "maxScale": 1.30},
                    "narrationText": "Pedri splits three pressers with one touch, leaving Raphinha unmarked in the half-space.",
                    "dkFalcon": {
                        "discs": [
                            {"id": "d1", "xPct": 45.0, "yPct": 52.0, "team": "BAR"},
                            {"id": "d2", "xPct": 62.0, "yPct": 42.0, "team": "BAR"},
                        ],
                        "zones": [{"id": "z1", "label": "EXPOSED HALF-SPACE"}],
                        "arrows": [
                            {"id": "a1", "fromXPct": 45.0, "fromYPct": 52.0, "toXPct": 61.0, "toYPct": 43.0, "attackDirX": 1.0}
                        ],
                        "tags": [
                            {"id": "t1", "label": "PEDRI", "playerName": "Pedri", "team": "BAR", "variant": "player"},
                            {"id": "t2", "label": "+1", "team": "BAR", "xPct": 62.0, "yPct": 42.0, "variant": "callout"},
                        ],
                    },
                },
            },
            {
                "id": "gp_03_live_transition",
                "duration": 6.0,
                "durationInFrames": 180,
                "duration_frames": 180,
                "freeze_frames": 0,
                "director_data": {
                    "beatId": "gp_03_live_transition",
                    "beatRole": "live_transition",
                    "beatType": "live",
                    "playbackRate": 1.0,
                    "freezeFrames": 0,
                    "sourceStartSec": 10.0,
                    "sourceEndSec": 16.0,
                    "overlayCount": 1,
                    "narrationText": "Raphinha drags the full-back inside, leaving a central shooting pocket.",
                    "spokenTags": [{"trackId": 2, "label": "RAPHINHA", "playerName": "Raphinha", "team": "BAR"}],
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
                    "narrationText": "One vertical pass, entire press broken.",
                    "statsProofCard": {
                        "homeTeam": "BARCELONA",
                        "awayTeam": "REAL MADRID",
                        "scoreline": "24' · BIG CHANCE CREATED",
                        "actionType": "chance_created",
                        "isGoal": False,
                        "debatePhase": {"question": "PEDRI STRETCH LINE  →  RAPHINHA KEY PASS  →  BIG CHANCE CREATED"},
                    },
                },
            },
        ],
    }


class TestV10ActiveXIMonotonicAndOverlays(unittest.TestCase):
    def test_a_active_xi_hard_fail_missing_and_out_of_xi_and_positional_sanity(self) -> None:
        # Missing lineup JSON fails loudly
        with self.assertRaises(FileNotFoundError):
            load_active_xi_for_minute(None, match_minute=24)
        with self.assertRaises(FileNotFoundError):
            load_active_xi_for_minute("nonexistent_match_lineup.json", match_minute=24)

        with tempfile.TemporaryDirectory() as td:
            lp = _write_sample_lineup_json(Path(td) / "lineup.json")
            xi_24 = load_active_xi_for_minute(lp, match_minute=24)
            self.assertTrue(xi_24["active_xi_locked"])
            # At 24', Xavi Espart is ON, Alejandro Balde (subbed on 30') is OFF, Iñaki Peña & Lewandowski absent!
            self.assertIn("joan garcia", xi_24["by_norm_name"])
            self.assertIn("xavi espart", xi_24["by_norm_name"])
            self.assertNotIn("alejandro balde", xi_24["by_norm_name"])
            self.assertNotIn("inaki pena", xi_24["by_norm_name"])
            self.assertNotIn("robert lewandowski", xi_24["by_norm_name"])

            # At 35', Balde IS on and Xavi Espart is OFF!
            xi_35 = load_active_xi_for_minute(lp, match_minute=35)
            self.assertIn("alejandro balde", xi_35["by_norm_name"])
            self.assertNotIn("xavi espart", xi_35["by_norm_name"])

            # Catch out-of-XI names in VO text!
            self.assertTrue(find_out_of_active_xi_names_in_text("Iñaki Peña slips past the press.", xi_24))
            self.assertTrue(find_out_of_active_xi_names_in_text("Balde sprints down the wing.", xi_24))
            self.assertTrue(find_out_of_active_xi_names_in_text("Robert Lewandowski fires a shot.", xi_24))
            self.assertEqual(find_out_of_active_xi_names_in_text("Pedri splits the press for Raphinha.", xi_24), [])

            # GK and left/right flank positional sanity checks
            gk_ok, _ = check_player_position_and_gk_sanity(
                {"name": "Joan García", "position": "GK", "is_gk": True, "side": "center"},
                x_pct=52.0, y_pct=50.0, attack_dir_x=1.0,
            )
            self.assertFalse(gk_ok)
            lb_on_rw_ok, _ = check_player_position_and_gk_sanity(
                {"name": "João Cancelo", "position": "LB", "is_gk": False, "side": "left"},
                x_pct=58.0, y_pct=82.0, attack_dir_x=1.0,  # bottom touchline = right wing when attacking +X!
            )
            self.assertFalse(lb_on_rw_ok)

            # Render gate fails loudly if out-of-XI player leaks into VO or Outro, or if require_active_xi without lock
            base = _make_v10_base_payload(xi_24)
            self.assertTrue(validate_golden_plate_render_gate(base, fps=30.0, require_active_xi=True)["passed"])

            p_bad_vo = json.loads(json.dumps(base))
            p_bad_vo["segments"][1]["director_data"]["narrationText"] = "Robert Lewandowski drags two defenders wide."
            with self.assertRaises(RuntimeError) as ctx_vo:
                validate_golden_plate_render_gate(p_bad_vo, fps=30.0, require_active_xi=True)
            self.assertIn("ActiveXIGate", str(ctx_vo.exception))

            p_nolock = json.loads(json.dumps(base))
            p_nolock["metadata"]["roster_allowlist"]["active_xi_locked"] = False
            with self.assertRaises(RuntimeError) as ctx_nl:
                validate_golden_plate_render_gate(p_nolock, fps=30.0, require_active_xi=True)
            self.assertIn("ActiveXIGate", str(ctx_nl.exception))

    def test_b_strict_bidirectional_monotonic_and_final_third_freeze2(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lp = _write_sample_lineup_json(Path(td) / "lineup.json")
            xi_24 = load_active_xi_for_minute(lp, match_minute=24)
            base = _make_v10_base_payload(xi_24)

            # Backward jump Beat1_end (10.0s) -> Freeze1 (9.55s) MUST FAIL ContinuityGate (catches 23:24 -> 23:23!)
            p_rew = json.loads(json.dumps(base))
            p_rew["segments"][2]["director_data"]["freezeSourceSec"] = 9.55
            with self.assertRaises(RuntimeError) as ctx_rew:
                validate_golden_plate_render_gate(p_rew, fps=30.0)
            self.assertIn("ContinuityGate", str(ctx_rew.exception))

            # Final-third Freeze 2 clamping for chance_created (must land within [climax - 3.5, climax - 1.5])
            vid_p = Path(td) / "clip.mp4"
            vw = cv2.VideoWriter(str(vid_p), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 180))
            fr = np.full((180, 320, 3), (45, 118, 48), dtype=np.uint8)
            for _ in range(200):
                vw.write(fr)
            vw.release()
            anc = anchor_clip_tactical_events_vlm(
                video_path=vid_p,
                out_dir=Path(td),
                action_type="chance_created",
                is_goal=False,
                read_scoreboard=False,
                llm_fn=lambda _p, _imgs: {
                    "possession_team_at_start": "Barcelona",
                    "start_zone": "own_penalty_box",
                    "had_turnover": False,
                    "actual_tactical_pattern": "press_resistant_buildup",
                    "attack_direction": "left_to_right",
                    "turnover_sec": 0.0,
                    "freeze_1_sec": 9.0,
                    "freeze_1_truth": "Pedri splits the press.",
                    "freeze_1_zone_label": "DEFENSIVE THIRD",  # must be sanitized!
                    "freeze_2_sec": 10.5,  # too early in midfield -> must clamp to [14.5, 16.5]!
                    "freeze_2_truth": "Shot pocket opens.",
                    "freeze_2_zone_label": "ATTACKING MIDFIELD",  # must be sanitized!
                    "climax_event_sec": 18.0,
                },
            )
            self.assertGreaterEqual(anc["freeze_2_sec"], 14.5)
            self.assertLessEqual(anc["freeze_2_sec"], 16.5)
            self.assertFalse(is_generic_zone_label(anc["freeze_1_zone_label"]))
            self.assertFalse(is_generic_zone_label(anc["freeze_2_zone_label"]))

    def test_c_zero_plus1_on_defenders_or_empty_grass_and_no_arrow_into_defender(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lp = _write_sample_lineup_json(Path(td) / "lineup.json")
            xi_24 = load_active_xi_for_minute(lp, match_minute=24)
            base = _make_v10_base_payload(xi_24)

            # +1 sitting on empty grass (>2.5% from attacking discs) MUST FAIL OverloadTeamGate
            p_grass = json.loads(json.dumps(base))
            p_grass["segments"][2]["director_data"]["dkFalcon"]["tags"][1]["xPct"] = 70.0
            with self.assertRaises(RuntimeError) as ctx_g:
                validate_golden_plate_render_gate(p_grass, fps=30.0)
            self.assertIn("OverloadTeamGate", str(ctx_g.exception))

            # +1 on defender MUST FAIL OverloadTeamGate
            p_def = json.loads(json.dumps(base))
            p_def["segments"][2]["director_data"]["dkFalcon"]["tags"][1]["team"] = "REA"
            with self.assertRaises(RuntimeError) as ctx_d:
                validate_golden_plate_render_gate(p_def, fps=30.0)
            self.assertIn("OverloadTeamGate", str(ctx_d.exception))

            # Arrow terminating on top of a defender gets deflected into open space!
            snap = [
                {"track_id": 1, "team": "BAR", "name": "Pedri", "is_gk": False, "pct": [45.0, 52.0]},
                {"track_id": 2, "team": "BAR", "name": "Raphinha", "is_gk": False, "pct": [64.0, 44.0]},
                {"track_id": 3, "team": "REA", "name": "Aurélien Tchouaméni", "is_gk": False, "pct": [61.5, 45.0]},
            ]
            ov = map_golden_plate_overlays_to_beat(
                beat_type="freeze",
                player_tags=[],
                archetype=None,
                seg_frames=150,
                beat_play_start_s=10.0,
                beat_play_end_s=10.0,
                freeze_snapshot_players=snap,
                causal_context={"phase": "factual_tactical_freeze", "zone_label": "ATTACKING MIDFIELD"},
                attack_team="BAR",
                defend_team="REA",
                freeze_ball_pct=[45.0, 52.0],
                attack_dir_x=1.0,
            )
            dkf = ov["dkFalcon"]
            # No arrow endpoint may sit within 4.5% of defender T3 at (61.5, 45.0)!
            for arr in dkf["arrows"]:
                dist_def = ((arr["toXPct"] - 61.5) ** 2 + (arr["toYPct"] - 45.0) ** 2) ** 0.5
                self.assertGreaterEqual(dist_def, 4.4)
            # Generic zone title 'ATTACKING MIDFIELD' must be replaced with tactical vulnerability title!
            for z in dkf["zones"]:
                self.assertFalse(is_generic_zone_label(z["label"]))

    def test_d_zero_generic_zone_titles_puzzle_headline_outro_sync_and_pronunciation(self) -> None:
        self.assertTrue(is_generic_zone_label("DEFENSIVE THIRD"))
        self.assertTrue(is_generic_zone_label("ATTACKING MIDFIELD"))
        self.assertTrue(is_generic_zone_label("MIDFIELD"))
        self.assertFalse(is_generic_zone_label("PRESS BAIT POCKET"))
        self.assertFalse(is_generic_zone_label("CENTRAL SHOOTING LANE"))
        self.assertFalse(is_generic_zone_label("EXPOSED HALF-SPACE"))
        self.assertEqual(sanitize_tactical_zone_label("DEFENSIVE THIRD", is_final_third_freeze=True), "CENTRAL SHOOTING LANE")

        with tempfile.TemporaryDirectory() as td:
            lp = _write_sample_lineup_json(Path(td) / "lineup.json")
            xi_24 = load_active_xi_for_minute(lp, match_minute=24)
            base = _make_v10_base_payload(xi_24)
            base["segments"][2]["director_data"]["dkFalcon"]["zones"][0]["label"] = "ATTACKING MIDFIELD"
            with self.assertRaises(RuntimeError) as ctx_z:
                validate_golden_plate_render_gate(base, fps=30.0)
            self.assertIn("GenericZoneTitleGate", str(ctx_z.exception))

            # Outro chain excludes GK and uses exact VO players in order
            chain = build_verified_outro_chain(
                beats=[
                    {"narration_text": "Joan García plays short to Pedri.", "playerTags": []},
                    {"narration_text": "Pedri splits the press for Raphinha, who feeds Anthony Gordon.", "playerTags": []},
                ],
                action_type="chance_created",
                is_goal=False,
                active_xi_allowlist=xi_24,
            )
            self.assertEqual(chain["players"], ["Pedri", "Raphinha", "Anthony Gordon"])
            self.assertNotIn("GARCÍA", chain["display_text"])

        # Punchy puzzle headline + boring PBP filler detection
        hl = generate_tactical_puzzle_headline("chance_created", "Barcelona", "Real Madrid", "press_resistant_buildup")
        self.assertIn("BROKE", hl)
        self.assertNotIn("LEADING TO A CHANCE IN THE BOX", hl)
        self.assertTrue(find_boring_pbp_filler_violations("He drives into the final third and fires a sharp shot toward goal."))

        # Pronunciation overrides check
        pron = json.loads((REPO_ROOT / "configs" / "pronunciation_overrides.json").read_text(encoding="utf-8"))["overrides"]
        self.assertEqual(pron["Pedri"], "Peh-dree")
        self.assertEqual(pron["Balde"], "Bahl-day")
        self.assertEqual(pron["Lewandowski"], "Leh-van-dov-skee")
        self.assertEqual(pron["Mbappé"], "Mbah-pay")


if __name__ == "__main__":
    unittest.main()
