"""Milestone U2 Unit Tests: Climax-First 90-Minute Match DNA & Recurring Theme Clusterer."""

from __future__ import annotations

import json
from pathlib import Path
import re
import tempfile
import unittest

from vision_pipeline.match_story_finder import (
    CLIMAX_CONSEQUENCE_WEIGHTS,
    export_match_tactical_dna,
    score_climax_windows,
)

WS_REAL = Path("output/el_clasico_1993934/whoscored_raw_1993934.json")
V13_DIR = Path("output/screen_rec_171709_v13_prod")
RAW_VIDEO = Path(r"F:\screenshots\Screen Recording 2026-12-01 171709.mp4")


def _make_ev(
    ev_id: int,
    minute: int,
    second: int,
    team_id: int,
    player_id: int,
    ev_type: str,
    outcome: str = "Successful",
    x: float = 50.0,
    y: float = 50.0,
    end_x: float | None = None,
    end_y: float | None = None,
    quals: list[dict] | None = None,
    period: int = 1,
    is_touch: bool = True,
) -> dict:
    ev = {
        "eventId": ev_id,
        "minute": minute,
        "second": second,
        "period": {"value": period},
        "teamId": team_id,
        "playerId": player_id,
        "type": {"displayName": ev_type},
        "outcomeType": {"displayName": outcome},
        "x": x,
        "y": y,
        "isTouch": is_touch,
        "qualifiers": quals or [],
    }
    if end_x is not None:
        ev["endX"] = end_x
    if end_y is not None:
        ev["endY"] = end_y
    return ev


def _q(name: str, val: str | int | None = None) -> dict:
    d: dict = {"type": {"displayName": name}}
    if val is not None:
        d["value"] = val
    return d


def _build_second_match_synthetic_whoscored() -> dict:
    """
    Completely independent second-match WhoScored fixture:
      Arsenal FC (home, 3) vs. Inter Milan (away, 0), 3-4-2-1 vs 4-4-2.
    Contains dead midfield throw-ins, 3 Goals, GK Saves, Byline Cut-Backs,
    a Halftime Substitution Turning Point (45'), High Final-Third Turnovers,
    and Recurring Zone Turnovers + Flank Switches.
    """
    home_id, away_id = 13, 75
    players_h = [
        {"playerId": 1001, "name": "David Raya", "shirtNo": 22, "position": "GK", "isFirstEleven": True},
        {"playerId": 1002, "name": "William Saliba", "shirtNo": 2, "position": "DC", "isFirstEleven": True},
        {"playerId": 1003, "name": "Declan Rice", "shirtNo": 41, "position": "MC", "isFirstEleven": True},
        {"playerId": 1004, "name": "Martin Odegaard", "shirtNo": 8, "position": "AMC", "isFirstEleven": True},
        {"playerId": 1005, "name": "Bukayo Saka", "shirtNo": 7, "position": "AMR", "isFirstEleven": True},
        {"playerId": 1006, "name": "Leandro Trossard", "shirtNo": 19, "position": "AML", "isFirstEleven": True},
        {"playerId": 1007, "name": "Gabriel Martinelli", "shirtNo": 11, "position": "Sub", "isFirstEleven": False},
    ]
    players_a = [
        {"playerId": 2001, "name": "Yann Sommer", "shirtNo": 1, "position": "GK", "isFirstEleven": True},
        {"playerId": 2002, "name": "Alessandro Bastoni", "shirtNo": 95, "position": "DC", "isFirstEleven": True},
        {"playerId": 2003, "name": "Nicolo Barella", "shirtNo": 23, "position": "MC", "isFirstEleven": True},
        {"playerId": 2004, "name": "Hakan Calhanoglu", "shirtNo": 20, "position": "DMC", "isFirstEleven": True},
        {"playerId": 2005, "name": "Lautaro Martinez", "shirtNo": 10, "position": "FW", "isFirstEleven": True},
    ]
    pdict = {str(p["playerId"]): p["name"] for p in players_h + players_a}

    evs = []
    eid = 1

    # 1) Dead midfield throw-ins & backwards recycling passes (10:00 - 11:30) -> MUST NOT outrank climaxes!
    for s in range(0, 45, 5):
        evs.append(_make_ev(
            eid, 10, s, home_id, 1002 if s % 10 == 0 else 1003,
            "Pass", "Successful", x=48.0, y=50.0, end_x=45.0, end_y=48.0,
            quals=[_q("ThrowIn")] if s == 0 else [],
        ))
        eid += 1

    # 2) GOAL #1 at 24:30 (with 20s causal build-up from 24:10)
    evs.append(_make_ev(eid, 24, 10, home_id, 1002, "Pass", "Successful", 38.0, 42.0, 56.0, 46.0)); eid += 1
    evs.append(_make_ev(eid, 24, 15, home_id, 1003, "Pass", "Successful", 56.0, 46.0, 72.0, 35.0)); eid += 1
    evs.append(_make_ev(eid, 24, 21, home_id, 1004, "Pass", "Successful", 72.0, 35.0, 86.0, 44.0, quals=[_q("KeyPass"), _q("Throughball")])); eid += 1
    evs.append(_make_ev(eid, 24, 30, home_id, 1005, "Goal", "Successful", 89.0, 48.0)); eid += 1

    # 3) HIGH TURNOVER IN FINAL THIRD at 31:20 (with 18s build-up)
    evs.append(_make_ev(eid, 31, 2, away_id, 2002, "Pass", "Successful", 18.0, 35.0, 24.0, 45.0)); eid += 1
    evs.append(_make_ev(eid, 31, 9, away_id, 2004, "Pass", "Successful", 24.0, 45.0, 28.0, 52.0)); eid += 1
    evs.append(_make_ev(eid, 31, 16, away_id, 2003, "Dispossessed", "Successful", 26.0, 50.0)); eid += 1
    evs.append(_make_ev(eid, 31, 20, home_id, 1003, "BallRecovery", "Successful", 74.0, 50.0)); eid += 1
    evs.append(_make_ev(eid, 31, 26, home_id, 1004, "Pass", "Successful", 74.0, 50.0, 86.0, 55.0)); eid += 1

    # 4) GK SAVE / SHOT ON TARGET at 38:15 (with 20s build-up)
    evs.append(_make_ev(eid, 37, 55, away_id, 2002, "Pass", "Successful", 42.0, 62.0, 60.0, 55.0)); eid += 1
    evs.append(_make_ev(eid, 38, 4, away_id, 2003, "Pass", "Successful", 60.0, 55.0, 78.0, 48.0, quals=[_q("KeyPass")])); eid += 1
    shot_eid = eid
    evs.append(_make_ev(eid, 38, 15, away_id, 2005, "SavedShot", "Successful", 86.0, 50.0)); eid += 1
    evs.append(_make_ev(eid, 38, 15, home_id, 1001, "Save", "Successful", 4.0, 50.0, quals=[_q("KeeperSaveInTheBox"), _q("OppositeRelatedEvent", shot_eid)])); eid += 1

    # 5) HALFTIME SUBSTITUTION TURNING POINT at 45:00 (Martinelli on for Trossard)
    sub_on_eid = eid + 1
    evs.append(_make_ev(eid, 45, 0, home_id, 1006, "SubstitutionOff", "Successful", period=2, is_touch=False, quals=[_q("RelatedEventId", sub_on_eid)])); eid += 1
    evs.append(_make_ev(eid, 45, 0, home_id, 1007, "SubstitutionOn", "Successful", period=2, is_touch=False, quals=[_q("PlayerPosition", "AML")])); eid += 1
    # Immediate post-sub progressive sequence at 46:30 -> 46:50
    evs.append(_make_ev(eid, 46, 30, home_id, 1003, "Pass", "Successful", 45.0, 32.0, 62.0, 18.0, period=2)); eid += 1
    evs.append(_make_ev(eid, 46, 40, home_id, 1007, "Pass", "Successful", 62.0, 18.0, 78.0, 26.0, period=2)); eid += 1
    evs.append(_make_ev(eid, 46, 50, home_id, 1004, "Pass", "Successful", 78.0, 26.0, 90.0, 46.0, period=2, quals=[_q("KeyPass")])); eid += 1

    # 6) RECURRING ZONE TURNOVER + WIDE OVERLOAD SWITCH at 58:20
    evs.append(_make_ev(eid, 52, 10, away_id, 2004, "Pass", "Unsuccessful", 50.0, 20.0, 70.0, 25.0, period=2, quals=[_q("Longball")])); eid += 1
    evs.append(_make_ev(eid, 58, 2, home_id, 1002, "Pass", "Successful", 48.0, 16.0, 54.0, 20.0, period=2)); eid += 1
    evs.append(_make_ev(eid, 58, 10, away_id, 2003, "Pass", "Unsuccessful", 52.0, 18.0, 66.0, 22.0, period=2, quals=[_q("Longball")])); eid += 1
    evs.append(_make_ev(eid, 58, 20, home_id, 1004, "Pass", "Successful", 58.0, 15.0, 74.0, 82.0, period=2)); eid += 1

    # 7) BYLINE CUT-BACK BIG CHANCE at 63:30 (with 18s build-up)
    evs.append(_make_ev(eid, 63, 12, home_id, 1003, "Pass", "Successful", 55.0, 65.0, 74.0, 84.0, period=2)); eid += 1
    evs.append(_make_ev(eid, 63, 21, home_id, 1005, "Pass", "Successful", 74.0, 84.0, 93.0, 86.0, period=2)); eid += 1
    evs.append(_make_ev(eid, 63, 30, home_id, 1005, "Pass", "Successful", 93.0, 86.0, 86.0, 52.0, period=2, quals=[_q("KeyPass")])); eid += 1

    # 8) GOAL #2 at 67:40 (with 20s build-up)
    evs.append(_make_ev(eid, 67, 20, home_id, 1002, "Pass", "Successful", 42.0, 48.0, 64.0, 42.0, period=2)); eid += 1
    evs.append(_make_ev(eid, 67, 29, home_id, 1007, "Pass", "Successful", 64.0, 42.0, 84.0, 46.0, period=2, quals=[_q("KeyPass")])); eid += 1
    evs.append(_make_ev(eid, 67, 40, home_id, 1007, "Goal", "Successful", 90.0, 49.0, period=2)); eid += 1

    # 9) GOAL #3 at 81:15 (with 20s build-up) + extra post-sub shots/passes so post-sub delta is clearly positive
    evs.append(_make_ev(eid, 80, 55, home_id, 1003, "Pass", "Successful", 52.0, 30.0, 72.0, 20.0, period=2)); eid += 1
    evs.append(_make_ev(eid, 81, 6, home_id, 1007, "Pass", "Successful", 72.0, 20.0, 88.0, 44.0, period=2, quals=[_q("KeyPass")])); eid += 1
    evs.append(_make_ev(eid, 81, 15, home_id, 1004, "Goal", "Successful", 91.0, 46.0, period=2)); eid += 1
    evs.append(_make_ev(eid, 89, 50, home_id, 1002, "Pass", "Successful", 45.0, 50.0, 50.0, 50.0, period=2)); eid += 1

    return {
        "score": "3 : 0",
        "htScore": "1 : 0",
        "ftScore": "3 : 0",
        "venueName": "Emirates Stadium",
        "home": {"teamId": home_id, "name": "Arsenal FC", "scores": {"halftime": 1, "fulltime": 3}, "players": players_h},
        "away": {"teamId": away_id, "name": "Inter Milan", "scores": {"halftime": 0, "fulltime": 0}, "players": players_a},
        "playerIdNameDictionary": pdict,
        "events": evs,
    }


class TestMatchTacticalDNAU2(unittest.TestCase):
    def test_zero_hardcoded_match_or_club_strings_in_match_story_finder(self) -> None:
        src = Path("vision_pipeline/match_story_finder.py").read_text(encoding="utf-8")
        banned = [
            "Barcelona", "Real Madrid", "Clasico", "1993934",
            "Valverde", "Tchouameni", "Cucurella", "Cancelo",
            "Bellingham", "Mbappe", "Pedri", "Lunin", "Huijsen", "Diomande",
        ]
        for tok in banned:
            self.assertNotIn(tok.lower(), src.lower(), f"Hardcoded token '{tok}' found in match_story_finder.py")
        self.assertIsNone(re.search(r'["\'](BAR|REA|RMA|FCB)["\']', src))

    def test_second_match_synthetic_fixture_climax_ranking_and_themes(self) -> None:
        ws = _build_second_match_synthetic_whoscored()
        syn_detections = {
            "summary_counts": {
                "man_marking_pairs": 4,
                "overload_to_isolates": 3,
                "pressing_triggers": 2,
                "high_line_offside_traps": 3,
                "cut_backs": 1,
                "line_breaking_passes": 2,
            },
            "detector_1_marking_compactness": {
                "teams": {"ARS": {"defensive_scheme": "MAN_MARKING"}, "INT": {"defensive_scheme": "ZONAL_BLOCK"}},
                "man_marking_pairs": [{"defender_track_id": 3, "attacker_track_id": 23, "follow_pct": 0.78}],
            },
            "detector_2_rotations_drops_pinning": {"pivot_drops": [], "positional_permutations": [], "pinnings": [{"t_sec": 3495.0, "type": "PINNING", "team": "ARS"}]},
            "detector_3_lanes_superiorities_line_breaks": {
                "between_the_lines": [{"t_sec": 1458.0, "type": "BETWEEN_THE_LINES", "team": "ARS"}],
                "line_breaking_passes": [{"t_sec": 1461.0, "type": "LINE_BREAKING_PASS", "team": "ARS"}],
                "numerical_superiorities": [],
                "overload_to_isolates": [{"t_sec": 3500.0, "type": "OVERLOAD_TO_ISOLATE", "team": "ARS"}],
            },
            "detector_4_pressing_triggers_shadows_third_man": {
                "pressing_triggers": [{"t_sec": 1878.0, "type": "PRESSING_TRIGGER", "team": "ARS"}],
                "cover_shadows": [],
                "third_man_runs": [{"t_sec": 4050.0, "type": "THIRD_MAN_RUN", "team": "ARS"}],
            },
            "detector_5_transitions_rest_defense_box": {
                "rest_defenses": [{"t_sec": 1880.0, "type": "REST_DEFENSE", "team": "ARS"}],
                "high_line_offside_traps": [{"t_sec": 2290.0, "type": "HIGH_LINE_OFFSIDE_TRAP", "team": "ARS"}],
                "second_ball_battles": [],
                "cut_backs": [{"t_sec": 3810.0, "type": "CUT_BACK", "team": "ARS"}],
            },
        }
        with tempfile.TemporaryDirectory() as td:
            out_dna = Path(td) / "match_tactical_dna.json"
            dna = export_match_tactical_dna(
                ws_json_path=ws,
                out_path=out_dna,
                tactical_detections_path=syn_detections,
                max_windows=8,
            )
            self.assertTrue(out_dna.is_file())
            self.assertEqual(dna["mode"], "full_match_90m")
            self.assertEqual(dna["metadata"]["ft_score"], "3 : 0")
            self.assertEqual(dna["metadata"]["home_team"]["name"], "Arsenal FC")
            self.assertEqual(dna["metadata"]["away_team"]["name"], "Inter Milan")

            wins = dna["climax_windows"]
            self.assertGreaterEqual(len(wins), 6)
            # Top 3 climaxes MUST be the 3 Goals (+100 base score)
            self.assertEqual([w["consequence_type"] for w in wins[:3]], ["GOAL", "GOAL", "GOAL"])
            for w in wins[:3]:
                self.assertEqual(w["base_score"], CLIMAX_CONSEQUENCE_WEIGHTS["GOAL"])

            # Dead midfield throw-ins at 10:00-10:45 (600-645s) MUST NOT appear in climax_windows!
            for w in wins:
                self.assertFalse(600.0 <= w["t_climax"] <= 660.0, f"Dead midfield throw-in leaked into climax windows: {w}")
                # Verify 15-25s backward causal chain trace & t_setup <= t_decision <= t_climax
                self.assertGreaterEqual(w["t_climax"] - w["t_setup"], 15.0)
                self.assertLessEqual(w["t_climax"] - w["t_setup"], 25.0)
                self.assertLessEqual(w["t_setup"], w["t_decision"])
                self.assertLessEqual(w["t_decision"], w["t_climax"])

            # Verify all core consequence types are present and properly weighted
            ctypes = {w["consequence_type"] for w in wins}
            self.assertIn("GOAL", ctypes)
            self.assertIn("SHOT_ON_TARGET_OR_SAVE", ctypes)
            self.assertIn("BIG_CHANCE_OR_CUTBACK", ctypes)
            self.assertIn("POST_SUB_TURNING_POINT", ctypes)
            self.assertIn("HIGH_TURNOVER_FINAL_THIRD", ctypes)

            # Post-sub turning point carries real pre-sub vs post-sub team stats comparison
            sub_win = next(w for w in wins if w["consequence_type"] == "POST_SUB_TURNING_POINT")
            self.assertIn("pre_sub_team_stats", sub_win["consequence_details"])
            self.assertIn("post_sub_team_stats", sub_win["consequence_details"])

            # 3-5 cohesive recurring tactical themes with real supporting clips, concepts, and WhoScored proof stats
            themes = dna["themes"]
            self.assertGreaterEqual(len(themes), 3)
            self.assertLessEqual(len(themes), 5)
            for th in themes:
                self.assertGreaterEqual(len(th["supporting_clips"]), 1)
                self.assertGreaterEqual(len(th["verified_concepts"]), 1)
                self.assertTrue(isinstance(th["whoscored_proof_stats"], dict) and len(th["whoscored_proof_stats"]) >= 3)
                # Zero hardcoded El Clasico leakage
                blob = json.dumps(th).lower()
                self.assertNotIn("barcelona", blob)
                self.assertNotIn("real madrid", blob)

    @unittest.skipUnless(WS_REAL.is_file(), "Real WhoScored match fixture not present")
    def test_real_90min_whoscored_and_bounded_clip_dna(self) -> None:
        det_p = V13_DIR / "universal_tactical_detections.json"
        out_full = V13_DIR / "match_tactical_dna.json"
        dna_full = export_match_tactical_dna(
            ws_json_path=WS_REAL,
            out_path=out_full,
            tactical_detections_path=det_p if det_p.is_file() else None,
            max_windows=8,
        )
        self.assertTrue(out_full.is_file())
        self.assertEqual(dna_full["mode"], "full_match_90m")

        wins = dna_full["climax_windows"]
        self.assertGreaterEqual(len(wins), 5)
        # Real 1-2 match has 3 Goals -> top 3 climax windows MUST be the 3 actual Goals (+100)!
        self.assertEqual([w["consequence_type"] for w in wins[:3]], ["GOAL", "GOAL", "GOAL"])
        # Remaining top climaxes MUST be high-consequence saves/shots/big-chances/subs (base_score >= 60)
        for w in wins[:6]:
            self.assertGreaterEqual(w["base_score"], 60.0)
            self.assertGreaterEqual(w["t_climax"] - w["t_setup"], 15.0)
            self.assertLessEqual(w["t_climax"] - w["t_setup"], 25.0)
            self.assertLessEqual(w["t_setup"], w["t_decision"])
            self.assertLessEqual(w["t_decision"], w["t_climax"])

        # 3-5 cohesive recurring themes (with real detector counts fused & chronologically valid sub clips)
        themes = dna_full["themes"]
        self.assertGreaterEqual(len(themes), 3)
        self.assertLessEqual(len(themes), 5)
        for th in themes:
            self.assertGreaterEqual(len(th["supporting_clips"]), 1)
            self.assertGreaterEqual(len(th["verified_concepts"]), 1)
            self.assertTrue(th["whoscored_proof_stats"])
            if th["theme_family"] == "coaching_sub_turning_point":
                sub_min_sec = float(th["whoscored_proof_stats"]["minute"]) * 60.0
                for sc in th["supporting_clips"]:
                    self.assertGreaterEqual(float(sc["t_climax"]), sub_min_sec)
        if det_p.is_file():
            mid_th = next((t for t in themes if t["theme_family"] == "midfield_marking_and_line_breaks"), None)
            if mid_th is not None:
                self.assertGreater(mid_th["whoscored_proof_stats"]["man_marking_pairs"], 0)
                self.assertGreater(mid_th["whoscored_proof_stats"]["between_the_lines_events"], 0)

        # Bounded clip window mode (660s..743s) uses the exact same universal scorer seamlessly
        dna_clip = export_match_tactical_dna(
            ws_json_path=WS_REAL,
            tactical_detections_path=det_p if det_p.is_file() else None,
            video_path=RAW_VIDEO if RAW_VIDEO.is_file() else None,
            clip_start_sec=660.0,
            clip_end_sec=743.0,
            video_start_sec=660.0,
            max_windows=5,
        )
        self.assertEqual(dna_clip["mode"], "bounded_clip")
        self.assertGreaterEqual(len(dna_clip["climax_windows"]), 1)
        for cw in dna_clip["climax_windows"]:
            self.assertGreaterEqual(cw["t_setup"], 660.0 - 0.5)
            self.assertLessEqual(cw["t_climax"], 743.0 + 0.5)
        self.assertGreaterEqual(len(dna_clip["themes"]), 3)
        self.assertLessEqual(len(dna_clip["themes"]), 5)


if __name__ == "__main__":
    unittest.main()
