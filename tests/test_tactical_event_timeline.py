"""
Milestone A1 Unit & Integration Tests (`tests/test_tactical_event_timeline.py`):
  1. Velocity-based tactical role classifier: retreating (`vx * opp_attack_dir > 0.4 m/s`)
     and lane-screening defenders are NEVER counted as `ACTIVE_PRESSER`; distinguishes
     `ACTIVE_PRESSER`, `CHASING_FROM_BEHIND`, and `RETREATING_SCREENING`.
  2. Marking & structural state detector: `MAN_MARKING`, `ZONAL_BLOCK`, `MARKING_BREAKDOWN`.
  3. Hard 6.0s outcome truth: possession flip within 6.0s MUST emit `TURNOVER_LOST`;
     also validates `SHOT_CREATED`, `FOUL_STOPPAGE`, `PROGRESSION_SUCCESS`, `RESET_BACKWARD`.
  4. Safe actor naming (`CERTAIN`/`PROBABLE` named; `UNKNOWN` neutral role, zero `ST<id>`).
  5. Real El Clasico clip generates `tactical_event_timeline.json` in `< 1.0s` CPU (`0` tokens).
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest import mock

import cv2
import numpy as np

from vision_pipeline.tactical_director import (
    build_chapter_contact_sheet,
    find_outcome_contradictions,
    generate_le_coach_documentary,
    validate_le_coach_documentary,
)
from vision_pipeline.tactical_event_timeline import (
    VALID_VERIFIED_OUTCOMES,
    build_tactical_event_timeline,
    classify_defender_tactical_role,
    classify_defenders_around_carrier,
    compute_verified_outcome,
    detect_marking_and_structural_state,
    export_tactical_event_timeline,
    format_safe_actor_label,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
V13_DIR = REPO_ROOT / "output" / "screen_rec_171709_v13_prod"
V13_TL = V13_DIR / "tactical_timeline.json"
CLASICO_WS = REPO_ROOT / "output" / "el_clasico_1993934" / "whoscored_raw_1993934.json"
RAW_VIDEO = Path(r"F:\screenshots\Screen Recording 2026-12-01 171709.mp4")


class TestTacticalEventTimelineA1(unittest.TestCase):
    def test_retreating_and_screening_defenders_never_counted_as_active_presser(self) -> None:
        # Carrier (BAR, attacks right +1) at (20m, 20m); forward teammate at (32m, 20m)
        carrier = {"track_id": 10, "name": "Pedri", "tier": "CERTAIN", "team": "BAR", "is_gk": False, "norm_xy": [20.0 / 58.0, 20.0 / 42.0]}
        fwd_tm = {"track_id": 11, "name": "Cancelo", "tier": "CERTAIN", "team": "BAR", "is_gk": False, "norm_xy": [32.0 / 58.0, 20.0 / 42.0]}

        # 3 retreating / screening REA defenders within 14m (MUST NEVER be ACTIVE_PRESSER!)
        ret1 = {"track_id": 21, "name": "Retreater1", "tier": "CERTAIN", "team": "REA", "is_gk": False, "norm_xy": [26.0 / 58.0, 19.0 / 42.0]}
        ret2 = {"track_id": 22, "name": "Retreater2", "tier": "CERTAIN", "team": "REA", "is_gk": False, "norm_xy": [28.0 / 58.0, 22.0 / 42.0]}
        scr3 = {"track_id": 23, "name": "Screener3", "tier": "CERTAIN", "team": "REA", "is_gk": False, "norm_xy": [25.0 / 58.0, 20.5 / 42.0]}

        # 1 genuine ACTIVE_PRESSER charging straight at carrier at 3.4 m/s (angle ~0 deg)
        ap = {"track_id": 24, "name": "ActivePresser", "tier": "CERTAIN", "team": "REA", "is_gk": False, "norm_xy": [26.0 / 58.0, 20.0 / 42.0]}
        # 1 CHASING_FROM_BEHIND trailing carrier at x=15m sprinting right (+3.8 m/s)
        ch = {"track_id": 25, "name": "Chaser", "tier": "CERTAIN", "team": "REA", "is_gk": False, "norm_xy": [15.0 / 58.0, 20.0 / 42.0]}
        # 1 angled jogger (angle 65 deg >= 45 deg) -> must NOT be ACTIVE_PRESSER
        ang = {"track_id": 26, "name": "SideJogger", "tier": "CERTAIN", "team": "REA", "is_gk": False, "norm_xy": [26.0 / 58.0, 20.0 / 42.0]}

        # First test ONLY the 3 retreating/screening defenders -> active_pressers MUST be 0!
        vels_retreat = {
            21: np.array([2.4, 0.2]),   # vx * (+1) = +2.4 > 0.4 -> retreating toward own goal!
            22: np.array([1.2, -0.3]),  # vx * (+1) = +1.2 > 0.4 -> retreating toward own goal!
            23: np.array([0.0, 0.1]),   # stationary screening lane between Pedri & Cancelo!
        }
        res_ret = classify_defenders_around_carrier(
            players=[carrier, fwd_tm, ret1, ret2, scr3],
            velocities_by_tid=vels_retreat,
            carrier=carrier,
            attack_dirs={"BAR": 1, "REA": -1},
            radius_m=14.0,
        )
        self.assertEqual(len(res_ret["active_pressers"]), 0, f"Retreating/screening defenders misclassified as pressers: {res_ret['active_pressers']}")
        self.assertEqual(len(res_ret["retreating_screeners"]), 3)

        # Now add the genuine ACTIVE_PRESSER, CHASING_FROM_BEHIND, and wide-angle jogger
        vels_all = {
            **vels_retreat,
            24: np.array([-3.4, 0.2]),  # closing directly at 3.4 m/s, angle ~3 deg -> ACTIVE_PRESSER
            25: np.array([3.8, 0.0]),   # behind carrier (x=15 < 20) closing at 3.8 m/s -> CHASING_FROM_BEHIND
            26: np.array([-1.0, 2.5]),  # angle ~68 deg >= 45 deg -> NOT ACTIVE_PRESSER
        }
        res_all = classify_defenders_around_carrier(
            players=[carrier, fwd_tm, ret1, ret2, scr3, ap, ch, ang],
            velocities_by_tid=vels_all,
            carrier=carrier,
            attack_dirs={"BAR": 1, "REA": -1},
            radius_m=14.0,
        )
        self.assertEqual([d["track_id"] for d in res_all["active_pressers"]], [24])
        self.assertEqual([d["track_id"] for d in res_all["chasing_from_behind"]], [25])
        self.assertEqual(sorted(d["track_id"] for d in res_all["retreating_screeners"]), [21, 22, 23, 26])

        # Also verify opposite attack direction (-1, REA attacking left toward BAR goal on left)
        cls_left = classify_defender_tactical_role(
            defender_pos_m=[20.0, 20.0],
            defender_vel_mps=[-2.0, 0.0],  # moving left = vx * (-1) = +2.0 > 0.4 -> retreating toward own goal!
            carrier_pos_m=[26.0, 20.0],
            opp_attack_dir=-1,
        )
        self.assertEqual(cls_left["role"], "RETREATING_SCREENING")

    def test_marking_and_structural_state_detector(self) -> None:
        atk_dirs = {"BAR": 1, "REA": -1}
        # 1) MAN_MARKING: defenders within 3.5m matching attacker velocities
        p_man = [
            {"track_id": 1, "team": "BAR", "is_gk": False, "norm_xy": [0.40, 0.30]},
            {"track_id": 2, "team": "BAR", "is_gk": False, "norm_xy": [0.45, 0.65]},
            {"track_id": 11, "team": "REA", "is_gk": False, "norm_xy": [0.43, 0.31]},
            {"track_id": 12, "team": "REA", "is_gk": False, "norm_xy": [0.48, 0.64]},
        ]
        v_man = {1: np.array([2.5, 0.3]), 11: np.array([2.3, 0.2]), 2: np.array([1.8, -0.2]), 12: np.array([1.7, -0.1])}
        st_man = detect_marking_and_structural_state(p_man, v_man, attacking_team="BAR", attack_dirs=atk_dirs)
        self.assertEqual(st_man["marking_state"], "MAN_MARKING")
        self.assertEqual(st_man["man_marked_count"], 2)

        # 2) ZONAL_BLOCK: 4 defenders in compact horizontal line (x~0.70, std_x < 1m), no close attackers
        p_zonal = [
            {"track_id": 1, "team": "BAR", "is_gk": False, "norm_xy": [0.35, 0.50]},
            {"track_id": 21, "team": "REA", "is_gk": False, "norm_xy": [0.70, 0.20]},
            {"track_id": 22, "team": "REA", "is_gk": False, "norm_xy": [0.71, 0.40]},
            {"track_id": 23, "team": "REA", "is_gk": False, "norm_xy": [0.70, 0.60]},
            {"track_id": 24, "team": "REA", "is_gk": False, "norm_xy": [0.69, 0.80]},
        ]
        v_zonal = {tid: np.array([0.4, 0.0]) for tid in (1, 21, 22, 23, 24)}
        st_zonal = detect_marking_and_structural_state(p_zonal, v_zonal, attacking_team="BAR", attack_dirs=atk_dirs)
        self.assertEqual(st_zonal["marking_state"], "ZONAL_BLOCK")
        self.assertTrue(st_zonal["is_zonal_block"])

        # 3) MARKING_BREAKDOWN: runner sprints past stationary defender
        p_brk = [
            {"track_id": 1, "team": "BAR", "is_gk": False, "norm_xy": [0.55, 0.40]},
            {"track_id": 31, "team": "REA", "is_gk": False, "norm_xy": [0.52, 0.41]},
        ]
        v_brk = {1: np.array([5.8, 0.2]), 31: np.array([0.2, 0.0])}
        st_brk = detect_marking_and_structural_state(p_brk, v_brk, attacking_team="BAR", attack_dirs=atk_dirs)
        self.assertEqual(st_brk["marking_state"], "MARKING_BREAKDOWN")
        self.assertEqual(st_brk["marking_breakdown_count"], 1)

    def test_hard_6s_outcome_truth_and_safe_neutral_actor_naming(self) -> None:
        # 1) Possession flips within 6.0s (even at exact 6.0s boundary) -> MUST be TURNOVER_LOST!
        evs_flip = [
            {"_order": 0, "t": 699.0, "team": "REA", "whoscored_type": "Pass", "whoscored_outcome": "Successful", "ws_x": 71.5, "ws_end_x": 75.4},
            {"_order": 1, "t": 705.0, "team": "REA", "whoscored_type": "TakeOn", "whoscored_outcome": "Unsuccessful", "ws_x": 80.1},
            {"_order": 2, "t": 705.0, "team": "BAR", "whoscored_type": "Tackle", "whoscored_outcome": "Successful", "ws_x": 19.9},
            {"_order": 3, "t": 706.0, "team": "BAR", "whoscored_type": "BallRecovery", "whoscored_outcome": "Successful", "ws_x": 22.8},
            {"_order": 4, "t": 708.0, "team": "BAR", "whoscored_type": "Pass", "whoscored_outcome": "Successful", "ws_x": 24.0, "ws_end_x": 38.0},
        ]
        out_rea = compute_verified_outcome("REA", t_eval=699.0, t_start=699.0, all_events=evs_flip, start_x_ws=71.5, end_x_ws=75.4, eval_order=0)
        self.assertEqual(out_rea["verified_outcome"], "TURNOVER_LOST")

        # Winning BAR tackle at 705.0 (_order=2) MUST NOT be poisoned by simultaneous earlier REA TakeOn Unsuccessful (_order=1)!
        out_bar = compute_verified_outcome("BAR", t_eval=705.0, t_start=705.0, all_events=evs_flip, start_x_ws=19.9, end_x_ws=19.9, eval_order=2)
        self.assertEqual(out_bar["verified_outcome"], "PROGRESSION_SUCCESS")

        # 2) SHOT_CREATED, FOUL_STOPPAGE, RESET_BACKWARD
        evs_shot = [
            {"_order": 0, "t": 100.0, "team": "BAR", "whoscored_type": "Pass", "whoscored_outcome": "Successful", "ws_x": 70.0, "ws_end_x": 86.0},
            {"_order": 1, "t": 103.5, "team": "BAR", "whoscored_type": "SavedShot", "whoscored_outcome": "Successful", "ws_x": 88.0},
        ]
        self.assertEqual(compute_verified_outcome("BAR", 100.0, 100.0, evs_shot, eval_order=0)["verified_outcome"], "SHOT_CREATED")

        evs_foul = [
            {"_order": 0, "t": 200.0, "team": "BAR", "whoscored_type": "Pass", "whoscored_outcome": "Successful", "ws_x": 50.0, "ws_end_x": 55.0},
            {"_order": 1, "t": 202.0, "team": "REA", "whoscored_type": "Foul", "whoscored_outcome": "Successful", "ws_x": 45.0},
        ]
        self.assertEqual(compute_verified_outcome("BAR", 200.0, 200.0, evs_foul, eval_order=0)["verified_outcome"], "FOUL_STOPPAGE")

        evs_reset = [
            {"_order": 0, "t": 300.0, "team": "BAR", "whoscored_type": "Pass", "whoscored_outcome": "Successful", "ws_x": 55.0, "ws_end_x": 44.0},
            {"_order": 1, "t": 304.0, "team": "BAR", "whoscored_type": "Pass", "whoscored_outcome": "Successful", "ws_x": 44.0, "ws_end_x": 42.0},
        ]
        self.assertEqual(compute_verified_outcome("BAR", 300.0, 300.0, evs_reset, start_x_ws=55.0, end_x_ws=44.0, eval_order=0)["verified_outcome"], "RESET_BACKWARD")

        # 3) Safe actor naming: CERTAIN/PROBABLE named; UNKNOWN -> neutral role (zero ST<id>)
        lbl_c, t_c = format_safe_actor_label({"name": "Federico Valverde", "tier": "CERTAIN", "team": "REA"})
        self.assertEqual((lbl_c, t_c), ("Federico Valverde", "CERTAIN"))
        lbl_u, t_u = format_safe_actor_label({"name": None, "tier": "UNKNOWN", "team": "REA"}, norm_xy=[0.20, 0.18], attack_dir=-1)
        self.assertEqual(t_u, "UNKNOWN")
        self.assertEqual(lbl_u, "REA right winger")
        self.assertNotIn("ST", lbl_u)

    @unittest.skipUnless(V13_TL.is_file() and CLASICO_WS.is_file(), "El Clasico v13_prod artifacts not present")
    def test_el_clasico_real_tactical_event_timeline_under_1s(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_p = Path(td) / "tactical_event_timeline.json"
            t0 = time.perf_counter()
            res = export_tactical_event_timeline(V13_TL, whoscored_path=CLASICO_WS, out_path=out_p)
            wall_sec = time.perf_counter() - t0

            self.assertTrue(out_p.is_file())
            self.assertLess(wall_sec, 1.0, f"Expected < 1.0s CPU, took {wall_sec:.3f}s")
            self.assertEqual(res["metadata"]["api_tokens_used"], 0)
            self.assertTrue(res["metadata"]["whoscored_fused"])
            self.assertGreaterEqual(len(res["sequences"]), 4)
            self.assertGreaterEqual(len(res["events"]), 25)

            # Every sequence has valid chronological timestamps & mandatory verified_outcome
            prev_t = -1.0
            for seq in res["sequences"]:
                self.assertIn(seq["verified_outcome"], VALID_VERIFIED_OUTCOMES)
                self.assertLessEqual(seq["t_start"], seq["t_end"])
                self.assertGreaterEqual(seq["t_start"], prev_t)
                prev_t = seq["t_start"]

            # Real El Clasico truth checks:
            # 1) 11:39 Valverde pass -> possession lost at 11:45 (6.0s) MUST be TURNOVER_LOST!
            ev_1139 = next(e for e in res["events"] if e["clock"] == "11:39" and "Valverde" in e["actor"])
            self.assertEqual(ev_1139["verified_outcome_6s"], "TURNOVER_LOST")
            self.assertEqual(ev_1139["active_presser_count"], 0)
            self.assertGreaterEqual(ev_1139["retreating_screener_count"], 1)

            # 2) 11:45 Cancelo winning tackle -> BAR retains & progresses (NOT TURNOVER_LOST!)
            ev_1145_bar = next(e for e in res["events"] if e["clock"] == "11:45" and e["team"] == "BAR")
            self.assertNotEqual(ev_1145_bar["verified_outcome_6s"], "TURNOVER_LOST")

            # 3) Final REA sequence (12:02->12:22 Tchouameni -> Cucurella -> Diomande) -> PROGRESSION_SUCCESS
            seq_final = res["sequences"][-1]
            self.assertEqual(seq_final["team"], "REA")
            self.assertEqual(seq_final["verified_outcome"], "PROGRESSION_SUCCESS")

    @unittest.skipUnless(
        (V13_DIR / "rich_match_dossier.json").is_file()
        and (V13_DIR / "tactical_analysis_enriched.json").is_file()
        and (V13_DIR / "tactical_event_timeline.json").is_file()
        and RAW_VIDEO.is_file(),
        "v13_prod A2 assets not present",
    )
    def test_a2_multimodal_contact_sheets_outcome_honesty_and_connected_narrative(self) -> None:
        # 1) Outcome contradiction detector catches press-break praise on TURNOVER_LOST
        self.assertGreaterEqual(
            len(find_outcome_contradictions("The entire counter-press collapses and territory flips instantly.", "TURNOVER_LOST")),
            2,
        )
        self.assertEqual(
            find_outcome_contradictions("The receiver is immediately trapped on the touchline and possession flips straight back.", "TURNOVER_LOST"),
            [],
        )

        # 2) Direct 3-frame chapter contact sheet generation (640px x 3 panels horizontal JPEG)
        with tempfile.TemporaryDirectory() as td:
            strip_p = Path(td) / "chapter_1.jpg"
            res_p = build_chapter_contact_sheet(
                raw_video_path=RAW_VIDEO,
                t_setup_sec=694.5,
                t_decision_sec=697.0,
                t_outcome_sec=701.5,
                out_jpg=strip_p,
                clip_start_abs_sec=660.0,
                panel_width=640,
                chapter_label="CH1",
                verified_outcome="TURNOVER_LOST",
                active_pressers=0,
                retreating_screeners=2,
            )
            self.assertIsNotNone(res_p)
            self.assertTrue(strip_p.is_file())
            img = cv2.imread(str(strip_p))
            self.assertIsNotNone(img)
            self.assertEqual(img.shape[1], 640 * 3 + 4)  # 3 panels + two 2px dividers
            self.assertGreater(img.shape[0], 300)

            # 3) Offline LE COACH director strictly obeys A1 verified_outcome & exact active_pressers counts
            sb_out = Path(td) / "le_coach_a2.json"
            sb = generate_le_coach_documentary(
                rich_dossier_path=V13_DIR / "rich_match_dossier.json",
                enriched_path=V13_DIR / "tactical_analysis_enriched.json",
                out_path=sb_out,
                api_key="",
                force_regenerate=True,
                event_timeline_path=V13_DIR / "tactical_event_timeline.json",
                raw_video_path=RAW_VIDEO,
                allow_offline_fallback=True,
            )
            self.assertEqual(validate_le_coach_documentary(sb), [])
            self.assertTrue(sb["event_timeline_grounded"])
            self.assertIn("chapter_1", sb["contact_sheets"])
            self.assertIn("chapter_2", sb["contact_sheets"])
            self.assertTrue(Path(sb["contact_sheets"]["chapter_1"]).is_file())
            self.assertTrue(Path(sb["contact_sheets"]["chapter_2"]).is_file())

            # Chapter 1 is TURNOVER_LOST with AP=0 -> ZERO press-break praise, exact AP count matched!
            ch1 = next(c for c in sb["chapters"] if c["chapter_id"] == "chapter_01_press_4beat")
            self.assertEqual(ch1["verified_outcome"], "TURNOVER_LOST")
            self.assertEqual(ch1["active_presser_count"], 0)
            ch1_text = " ".join(b["narration_text"] for b in ch1["beats"])
            self.assertEqual(find_outcome_contradictions(ch1_text, "TURNOVER_LOST"), [], ch1_text)
            self.assertNotIn("0 active pressers", ch1_text.lower())
            self.assertTrue("no forward" in ch1_text.lower() or "resists biting" in ch1_text.lower() or "retreat" in ch1_text.lower(), ch1_text)

            # Chapter 2 is PROGRESSION_SUCCESS with AP=3 -> connected contrast bridge referencing CH1 turnover + exact AP=3!
            ch2 = next(c for c in sb["chapters"] if c["chapter_id"] == "chapter_02_switch_4beat")
            self.assertEqual(ch2["verified_outcome"], "PROGRESSION_SUCCESS")
            self.assertEqual(ch2["active_presser_count"], 3)
            self.assertIn("turnover", ch2["beats"][0]["narration_text"].lower())
            self.assertIn("3 active", ch2["beats"][0]["narration_text"].lower())

            # 4) Multimodal live Gemini call sends inline JPEG contact sheets AND rejects contradicting LLM beats!
            captured_payload = {}
            fake_resp = mock.MagicMock()
            fake_resp.status_code = 200
            fake_resp.json.return_value = {
                "candidates": [{
                    "content": {
                        "parts": [{
                            "text": json.dumps({
                                "narrations": {
                                    "lc_00_paradox": "Barcelona held sixty-two percent possession yet lost two-one.",
                                    "lc_ch1_a_board": "Barcelona drops two screening defenders centrally ahead of Federico Valverde.",
                                    "lc_ch1_b_loupe": "Zero active pressers dive in as Barcelona guides Valverde wide.",
                                    "lc_ch1_c_causal": "Why does this attack stall wide? Because Barcelona screens the inside lane.",
                                    # Deliberate contradicting hallucination on TURNOVER_LOST -> MUST be rejected back to safe fallback!
                                    "lc_ch1_d_payoff": "The press collapses and territory flips instantly.",
                                    "lc_ch2_a_board": "Contrast that earlier turnover to three active pressers jumping centrally here.",
                                    "lc_ch2_b_loupe": "Tchouameni lifts his head as Marc Cucurella stays open on the weak side.",
                                    "lc_ch2_c_causal": "When three active pressers collapse inside, Cancelo must tuck inside.",
                                    "lc_ch2_d_payoff": "Watch the switch land.",
                                    "lc_98_stats_proof": "Across ninety minutes Andrii Lunin made five saves to seal the win.",
                                    "lc_99_debate_cta": "Did screening discipline or weak-side switches decide it?",
                                }
                            })
                        }]
                    }
                }]
            }

            def _fake_post(url, json=None, timeout=60):
                captured_payload["body"] = json
                return fake_resp

            sb_live_p = Path(td) / "le_coach_live.json"
            with mock.patch("vision_pipeline.tactical_director.requests.post", side_effect=_fake_post):
                sb_live = generate_le_coach_documentary(
                    rich_dossier_path=V13_DIR / "rich_match_dossier.json",
                    enriched_path=V13_DIR / "tactical_analysis_enriched.json",
                    out_path=sb_live_p,
                    api_key="dummy_test_key",
                    force_regenerate=True,
                    event_timeline_path=V13_DIR / "tactical_event_timeline.json",
                    raw_video_path=RAW_VIDEO,
                )

            parts = captured_payload["body"]["contents"][0]["parts"]
            img_parts = [p for p in parts if "inline_data" in p and p["inline_data"].get("mime_type") == "image/jpeg"]
            self.assertEqual(len(img_parts), 2, "Expected 2 inline JPEG chapter contact sheets sent to gemini-2.5-flash")
            self.assertEqual(sb_live["source"], "gemini:gemini-2.5-flash")
            self.assertEqual(validate_le_coach_documentary(sb_live), [])
            # Confirm contradicting LLM beat `lc_ch1_d_payoff` was rejected and replaced by outcome-honest fallback!
            b1d = next(b for b in sb_live["beats"] if b["beat_id"] == "lc_ch1_d_payoff")
            self.assertEqual(find_outcome_contradictions(b1d["narration_text"], "TURNOVER_LOST"), [])
            self.assertNotIn("press collapses", b1d["narration_text"].lower())


if __name__ == "__main__":
    unittest.main()
