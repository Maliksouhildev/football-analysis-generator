"""Milestone U1 Unit Tests: Universal 5-Detector Mathematical Tactical Engine + Strict HSV Referee Exclusion."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import unittest

from vision_pipeline.director_remotion_builder import build_director_v2_remotion_payload
from vision_pipeline.tactical_detectors import (
    VERTICAL_LANES,
    analyze_match_tactics,
    circular_hue_distance_deg,
    classify_vertical_lane,
    detect_lanes_superiorities_and_line_breaks,
    detect_marking_and_compactness,
    detect_pressing_triggers_shadows_and_third_man,
    detect_rotations_drops_and_pinning,
    detect_transitions_rest_defense_and_box_actions,
    filter_referees_strict,
)
from vision_pipeline.trajectory_physics import load_dense_frame_index, map_cover_pct_to_native

V13_DIR = Path("output/screen_rec_171709_v13_prod")
RAW_VIDEO = Path(r"F:\screenshots\Screen Recording 2026-12-01 171709.mp4")


class TestUniversalTacticalDetectorsU1(unittest.TestCase):
    def test_zero_hardcoded_club_player_or_match_strings(self) -> None:
        src = Path("vision_pipeline/tactical_detectors.py").read_text(encoding="utf-8")
        banned_tokens = [
            "Barcelona", "Real Madrid", "Clasico", "1993934",
            "Valverde", "Tchouaméni", "Tchouameni", "Cucurella",
            "Cancelo", "Bellingham", "Mbappé", "Mbappe", "Pedri",
            "Lunin", "Huijsen", "Diomande", "Güler", "Guler",
        ]
        for tok in banned_tokens:
            self.assertNotIn(tok.lower(), src.lower(), f"Hardcoded token '{tok}' found in tactical_detectors.py")
        # Also verify no hardcoded team code literals like "BAR" or "REA"
        self.assertIsNone(re.search(r'["\'](BAR|REA|RMA|FCB)["\']', src))

    def test_strict_hsv_referee_exclusion_25deg_and_sky_blue(self) -> None:
        self.assertAlmostEqual(circular_hue_distance_deg(355.0, 10.0), 15.0)
        self.assertAlmostEqual(circular_hue_distance_deg(280.0, 195.0), 85.0)

        # Case 1: White team (A) + Purple team (B) + mislabeled sky-blue ref & neon ref + explicit OFFICIAL
        players = [
            {"track_id": 1, "team": "TM_A", "role": "TM_A", "torso_hsv_deg": [220, 18, 235], "cyan_frac": 0.0},
            {"track_id": 2, "team": "TM_A", "role": "TM_A", "torso_hsv_deg": [215, 22, 230], "cyan_frac": 0.0},
            {"track_id": 3, "team": "TM_A", "role": "TM_A", "torso_hsv_deg": [225, 20, 238], "cyan_frac": 0.0},
            {"track_id": 4, "team": "TM_B", "role": "TM_B", "torso_hsv_deg": [284, 74, 96], "cyan_frac": 0.0},
            {"track_id": 5, "team": "TM_B", "role": "TM_B", "torso_hsv_deg": [288, 70, 92], "cyan_frac": 0.0},
            {"track_id": 6, "team": "TM_B", "role": "TM_B", "torso_hsv_deg": [278, 76, 100], "cyan_frac": 0.0},
            # Mislabeled sky-blue referee tagged as TM_A
            {"track_id": 90, "team": "TM_A", "role": "TM_A", "torso_hsv_deg": [196, 175, 210], "cyan_frac": 0.78},
            # Mislabeled neon referee tagged as TM_B
            {"track_id": 91, "team": "TM_B", "role": "TM_B", "torso_hsv_deg": [72, 190, 220], "neon_frac": 0.80},
            # Explicit OFFICIAL
            {"track_id": 92, "team": "OFFICIAL", "role": "OFFICIAL", "torso_hsv_deg": [0, 0, 40]},
        ]
        clean, excluded = filter_referees_strict(players, hue_outlier_deg=25.0)
        clean_ids = {p["track_id"] for p in clean}
        excl_ids = {p["track_id"] for p in excluded}
        self.assertEqual(clean_ids, {1, 2, 3, 4, 5, 6})
        self.assertEqual(excl_ids, {90, 91, 92})

        # Case 2: Two chromatic teams (Red H=5° vs Blue H=225°) + Green/Yellow outlier (H=115°, >25° from both)
        chromatic_players = [
            {"track_id": 11, "team": "RED", "torso_hsv_deg": [4, 180, 180]},
            {"track_id": 12, "team": "RED", "torso_hsv_deg": [8, 175, 185]},
            {"track_id": 21, "team": "BLU", "torso_hsv_deg": [224, 170, 180]},
            {"track_id": 22, "team": "BLU", "torso_hsv_deg": [228, 165, 175]},
            {"track_id": 99, "team": "RED", "torso_hsv_deg": [115, 150, 180]},
        ]
        clean2, excl2 = filter_referees_strict(chromatic_players, hue_outlier_deg=25.0)
        self.assertEqual({p["track_id"] for p in clean2}, {11, 12, 21, 22})
        self.assertEqual({p["track_id"] for p in excl2}, {99})

    def test_detector_1_man_marking_vs_zonal_block_and_compactness(self) -> None:
        # Team DEF has 2 defenders shadow-following 2 attackers across 3 pitch zones (< 2.5m),
        # while Team ATT holds a zonal block when defending.
        frames = []
        for t in range(8):
            shift_x = t * 7.0
            shift_y = t * 4.5
            frames.append({
                "t_sec": float(t),
                "possession_team": "ATT",
                "players": [
                    # ATT attackers moving across zones
                    {"track_id": 101, "team": "ATT", "x_m": 25.0 + shift_x, "y_m": 15.0 + shift_y},
                    {"track_id": 102, "team": "ATT", "x_m": 32.0 + shift_x, "y_m": 48.0 - shift_y * 0.5},
                    # DEF man-markers sticking within ~2.0m across zones
                    {"track_id": 201, "team": "DEF", "x_m": 26.8 + shift_x, "y_m": 15.5 + shift_y},
                    {"track_id": 202, "team": "DEF", "x_m": 33.8 + shift_x, "y_m": 47.2 - shift_y * 0.5},
                    # DEF backline + midfield line for compactness
                    {"track_id": 203, "team": "DEF", "x_m": 78.0, "y_m": 20.0},
                    {"track_id": 204, "team": "DEF", "x_m": 78.0, "y_m": 45.0},
                ],
            })
        res = detect_marking_and_compactness(frames, {"ATT": 1, "DEF": -1})
        def_info = res["teams"]["DEF"]
        self.assertEqual(def_info["defensive_scheme"], "MAN_MARKING")
        self.assertGreaterEqual(len(def_info["man_marking_pairs"]), 2)
        self.assertGreaterEqual(def_info["man_marking_pairs"][0]["follow_pct"], 0.95)
        self.assertLess(def_info["man_marking_pairs"][0]["avg_dist_m"], 4.0)
        self.assertGreater(def_info["compactness_m"], 0.0)
        self.assertIn(def_info["line_of_engagement"], ("HIGH_BLOCK", "MID_BLOCK", "LOW_BLOCK"))

        # Zonal test: defenders hold fixed x/y while attackers move far away -> ZONAL_BLOCK
        zonal_frames = []
        for t in range(6):
            zonal_frames.append({
                "t_sec": float(t),
                "possession_team": "ATT",
                "players": [
                    {"track_id": 101, "team": "ATT", "x_m": 20.0 + t * 8.0, "y_m": 12.0 + t * 8.0},
                    {"track_id": 201, "team": "DEF", "x_m": 75.0, "y_m": 22.0},
                    {"track_id": 202, "team": "DEF", "x_m": 75.0, "y_m": 46.0},
                    {"track_id": 203, "team": "DEF", "x_m": 62.0, "y_m": 25.0},
                    {"track_id": 204, "team": "DEF", "x_m": 62.0, "y_m": 43.0},
                ],
            })
        zres = detect_marking_and_compactness(zonal_frames, {"ATT": 1, "DEF": -1})
        self.assertEqual(zres["teams"]["DEF"]["defensive_scheme"], "ZONAL_BLOCK")
        self.assertAlmostEqual(zres["teams"]["DEF"]["compactness_m"], 13.0, delta=0.5)

    def test_detector_2_rotations_drops_and_pinning(self) -> None:
        frames = []
        # 5 baseline frames + 3 rotation/drop/pin frames
        for t in range(8):
            is_action = t >= 5
            # Striker (tid=10) baseline at x=80 -> drops >12m to x=58 behind opp midfield (x=66)
            fw_x = 58.0 if is_action else 80.0
            # Fullback (tid=11, base x=45, y=14) overlaps outside Winger (tid=12, base x=65, y=10) -> (x=72, y=6) vs (x=60, y=16)
            fb_x, fb_y = (72.0, 6.0) if is_action else (45.0, 14.0)
            wg_x, wg_y = (60.0, 16.0) if is_action else (65.0, 10.0)
            # Pinner (tid=13) stays on bottom touchline y=64 pinning defender (tid=23) at y=62 (<3.5m), while tid=10 is free inside (>3.5m)
            frames.append({
                "t_sec": float(t),
                "possession_team": "ATT",
                "ball_x_m": fw_x,
                "ball_y_m": 34.0,
                "players": [
                    {"track_id": 10, "team": "ATT", "position": "FW", "x_m": fw_x, "y_m": 34.0},
                    {"track_id": 11, "team": "ATT", "position": "LB", "x_m": fb_x, "y_m": fb_y},
                    {"track_id": 12, "team": "ATT", "position": "LW", "x_m": wg_x, "y_m": wg_y},
                    {"track_id": 13, "team": "ATT", "position": "RW", "x_m": 76.0, "y_m": 64.0},
                    {"track_id": 20, "team": "DEF", "x_m": 68.0, "y_m": 25.0},
                    {"track_id": 21, "team": "DEF", "x_m": 68.0, "y_m": 45.0},
                    {"track_id": 22, "team": "DEF", "x_m": 82.0, "y_m": 34.0},
                    {"track_id": 23, "team": "DEF", "x_m": 76.5, "y_m": 62.0},
                ],
            })
        res = detect_rotations_drops_and_pinning(frames, {"ATT": 1, "DEF": -1})
        self.assertGreaterEqual(len(res["pivot_drops"]), 1)
        self.assertEqual(res["pivot_drops"][0]["type"], "FALSE_9")
        self.assertGreater(res["pivot_drops"][0]["drop_depth_m"], 12.0)
        self.assertGreaterEqual(len(res["positional_permutations"]), 1)
        self.assertEqual(res["positional_permutations"][0]["subtype"], "OVERLAP")
        self.assertGreaterEqual(len(res["pinnings"]), 1)
        self.assertEqual(res["pinnings"][0]["pin_zone"], "touchline")
        self.assertGreater(res["pinnings"][0]["free_space_m"], 3.5)

    def test_detector_3_lanes_superiorities_and_line_breaking(self) -> None:
        # Check all 5 vertical lanes
        self.assertEqual(classify_vertical_lane(5.0, 1, 68.0), "wide_left")
        self.assertEqual(classify_vertical_lane(18.0, 1, 68.0), "left_half_space")
        self.assertEqual(classify_vertical_lane(34.0, 1, 68.0), "center_zone14")
        self.assertEqual(classify_vertical_lane(50.0, 1, 68.0), "right_half_space")
        self.assertEqual(classify_vertical_lane(64.0, 1, 68.0), "wide_right")

        frames = [{
            "t_sec": 10.0,
            "possession_team": "ATT",
            "ball_x_m": 50.0,
            "ball_y_m": 14.0,  # Top side overload
            "players": [
                # ATT: 4 players on top/midfield + 1 isolated winger on bottom wide_right (y=62 -> dy=48m >= 25m)
                {"track_id": 1, "team": "ATT", "x_m": 48.0, "y_m": 14.0},
                {"track_id": 2, "team": "ATT", "x_m": 52.0, "y_m": 22.0},
                {"track_id": 3, "team": "ATT", "x_m": 56.0, "y_m": 28.0},
                {"track_id": 4, "team": "ATT", "x_m": 71.0, "y_m": 32.0},  # Between DEF mid (60) and back (82), space > 3.5m
                {"track_id": 5, "team": "ATT", "x_m": 64.0, "y_m": 62.0},  # Isolated weak-side winger
                # DEF: 3 backline @ x=82, 3 midfield @ x=60 (mostly clustered on top ball-side!)
                {"track_id": 21, "team": "DEF", "x_m": 60.0, "y_m": 12.0},
                {"track_id": 22, "team": "DEF", "x_m": 60.0, "y_m": 20.0},
                {"track_id": 23, "team": "DEF", "x_m": 60.0, "y_m": 26.0},
                {"track_id": 24, "team": "DEF", "x_m": 82.0, "y_m": 16.0},
                {"track_id": 25, "team": "DEF", "x_m": 82.0, "y_m": 26.0},
                {"track_id": 26, "team": "DEF", "x_m": 82.0, "y_m": 60.0},
            ],
        }]
        chain = [{
            "event_type": "pass",
            "start_sec": 10.0,
            "team": "ATT",
            "passer": {"track_id": 1, "name": "Passer"},
            "receiver": {"track_id": 4, "name": "Pocket"},
        }]
        res = detect_lanes_superiorities_and_line_breaks(frames, {"ATT": 1, "DEF": -1}, possession_chain=chain)
        self.assertEqual(set(res["lane_occupancy"]["ATT"].keys()), set(VERTICAL_LANES))
        self.assertGreaterEqual(len(res["between_the_lines"]), 1)
        self.assertEqual(res["between_the_lines"][0]["receiver_track_id"], 4)
        self.assertGreaterEqual(len(res["line_breaking_passes"]), 1)
        self.assertGreaterEqual(res["line_breaking_passes"][0]["defenders_bypassed"], 2)
        self.assertGreaterEqual(len(res["numerical_superiorities"]), 1)
        self.assertGreaterEqual(len(res["overload_to_isolates"]), 1)
        self.assertGreaterEqual(res["overload_to_isolates"][0]["ball_side_ratio"], 0.65)
        self.assertGreaterEqual(res["overload_to_isolates"][0]["switch_dy_m"], 25.0)

    def test_detector_4_pressing_triggers_cover_shadows_and_third_man(self) -> None:
        # t=0..2: touchline reception + >=2 defenders accelerating > 2.5 m/s^2 + cover shadow < 15° + third-man run!
        frames = [
            {
                "t_sec": 0.0,
                "ball_x_m": 50.0,
                "ball_y_m": 5.0,  # Touchline reception trigger
                "players": [
                    {"track_id": 1, "team": "ATT", "x_m": 50.0, "y_m": 5.0, "vx": 0.0, "vy": 0.0},
                    {"track_id": 2, "team": "ATT", "x_m": 65.0, "y_m": 32.0, "vx": 0.0, "vy": 0.0},  # Central teammate B
                    {"track_id": 3, "team": "ATT", "x_m": 58.0, "y_m": 20.0, "vx": 6.8, "vy": 0.0},  # Runner C already sprinting >5.5 m/s!
                    # Presser D1 sitting directly on the ray from carrier (50,5) to central teammate (65,32) (< 15°)
                    {"track_id": 21, "team": "DEF", "x_m": 53.0, "y_m": 10.4, "vx": -0.5, "vy": -0.9},
                    {"track_id": 22, "team": "DEF", "x_m": 55.0, "y_m": 6.0, "vx": -0.2, "vy": 0.0},
                ],
            },
            {
                "t_sec": 0.8,
                "ball_x_m": 50.0,
                "ball_y_m": 5.0,
                "players": [
                    {"track_id": 1, "team": "ATT", "x_m": 50.0, "y_m": 5.0, "vx": 0.0, "vy": 0.0},
                    {"track_id": 2, "team": "ATT", "x_m": 65.0, "y_m": 32.0, "vx": 0.0, "vy": 0.0},
                    {"track_id": 3, "team": "ATT", "x_m": 63.4, "y_m": 20.0, "vx": 6.8, "vy": 0.0},
                    # Both D1 & D2 accelerate sharply (> 4 m/s^2) toward ball!
                    {"track_id": 21, "team": "DEF", "x_m": 51.8, "y_m": 8.0, "vx": -2.5, "vy": -4.0},
                    {"track_id": 22, "team": "DEF", "x_m": 53.0, "y_m": 5.5, "vx": -4.2, "vy": -0.5},
                ],
            },
        ]
        chain = [
            {"event_type": "pass", "start_sec": 0.0, "end_sec": 0.8, "team": "ATT", "passer": {"track_id": 1}, "receiver": {"track_id": 2}},
            {"event_type": "pass", "start_sec": 1.4, "end_sec": 2.2, "team": "ATT", "passer": {"track_id": 2}, "receiver": {"track_id": 3, "name": "ThirdMan"}},
        ]
        res = detect_pressing_triggers_shadows_and_third_man(frames, {"ATT": 1, "DEF": -1}, possession_chain=chain)
        self.assertGreaterEqual(len(res["pressing_triggers"]), 1)
        self.assertEqual(res["pressing_triggers"][0]["trigger_type"], "TOUCHLINE_RECEPTION")
        self.assertGreaterEqual(res["pressing_triggers"][0]["accelerator_count"], 2)
        self.assertGreaterEqual(len(res["cover_shadows"]), 1)
        self.assertLess(res["cover_shadows"][0]["ray_angle_deg"], 15.0)
        self.assertGreaterEqual(len(res["third_man_runs"]), 1)
        self.assertGreater(res["third_man_runs"][0]["runner_pre_touch_speed_mps"], 5.5)

    def test_detector_5_transitions_rest_defense_high_line_second_ball_cutback(self) -> None:
        frames = [
            {
                "t_sec": 10.0,
                "possession_team": "ATT",
                "ball_x_m": 70.0,
                "ball_y_m": 34.0,
                "players": [
                    {"track_id": 1, "team": "ATT", "x_m": 45.0, "y_m": 20.0, "vx": 3.0, "vy": 0.0},  # Behind ball
                    {"track_id": 2, "team": "ATT", "x_m": 46.0, "y_m": 46.0, "vx": 3.0, "vy": 0.0},  # Behind ball
                    {"track_id": 3, "team": "ATT", "x_m": 66.0, "y_m": 34.0, "vx": 3.2, "vy": 0.0},  # Behind ball & counter-pressing!
                    {"track_id": 21, "team": "DEF", "x_m": 56.0, "y_m": 18.0, "vx": -2.5, "vy": 0.0},  # High line (105-56=49m > 42m!)
                    {"track_id": 22, "team": "DEF", "x_m": 55.0, "y_m": 34.0, "vx": -2.5, "vy": 0.0},
                    {"track_id": 23, "team": "DEF", "x_m": 57.0, "y_m": 50.0, "vx": -2.5, "vy": 0.0},
                ],
            },
            {
                "t_sec": 11.0,
                "possession_team": "DEF",
                "ball_x_m": 70.0,
                "ball_y_m": 34.0,
                "players": [
                    {"track_id": 1, "team": "ATT", "x_m": 48.0, "y_m": 20.0, "vx": 3.0, "vy": 0.0},
                    {"track_id": 2, "team": "ATT", "x_m": 49.0, "y_m": 46.0, "vx": 3.0, "vy": 0.0},
                    {"track_id": 3, "team": "ATT", "x_m": 68.5, "y_m": 34.0, "vx": 3.0, "vy": 0.0},
                    {"track_id": 21, "team": "DEF", "x_m": 53.5, "y_m": 18.0, "vx": -2.5, "vy": 0.0},
                    {"track_id": 22, "team": "DEF", "x_m": 52.5, "y_m": 34.0, "vx": -2.5, "vy": 0.0},
                    {"track_id": 23, "team": "DEF", "x_m": 54.5, "y_m": 50.0, "vx": -2.5, "vy": 0.0},
                ],
            },
        ]
        chain = [
            {"event_type": "pass", "start_sec": 9.5, "team": "ATT", "whoscored_qualifiers": ["Longball"], "passer": {"track_id": 1}},
            {"event_type": "pass", "start_sec": 11.0, "team": "DEF", "whoscored_qualifiers": [], "passer": {"track_id": 22, "name": "Winner"}},
        ]
        ws_events = [
            # Cut-back from byline flank (98m, 12m) pulled back to penalty spot (91m, 34m)
            {"t_sec": 15.0, "team": "ATT", "x_m": 98.0, "y_m": 12.0, "end_x_m": 91.0, "end_y_m": 34.0},
        ]
        res = detect_transitions_rest_defense_and_box_actions(
            frames, {"ATT": 1, "DEF": -1}, possession_chain=chain, whoscored_events=ws_events
        )
        self.assertGreaterEqual(len(res["rest_defenses"]), 1)
        self.assertEqual(res["rest_defenses"][0]["defenders_behind_ball"], 3)
        self.assertEqual(res["rest_defenses"][0]["reaction_2s"], "COUNTER_PRESS")
        self.assertGreaterEqual(len(res["high_line_offside_traps"]), 1)
        self.assertGreater(res["high_line_offside_traps"][0]["backline_x_m"], 42.0)
        self.assertGreaterEqual(len(res["second_ball_battles"]), 1)
        self.assertGreaterEqual(len(res["cut_backs"]), 1)

    @unittest.skipUnless(
        (V13_DIR / "tactical_timeline.json").is_file()
        and (V13_DIR / "le_coach_documentary.json").is_file()
        and RAW_VIDEO.is_file(),
        "Real match fixtures not present",
    )
    def test_real_match_detectors_fast_cpu_and_zero_ref_pins_at_1137_and_1204(self) -> None:
        tl = json.loads((V13_DIR / "tactical_timeline.json").read_text(encoding="utf-8"))
        out_p = V13_DIR / "universal_tactical_detections.json"
        rep = analyze_match_tactics(tl, out_path=out_p)
        self.assertEqual(rep["api_tokens_used"], 0)
        self.assertLess(rep["elapsed_ms"], 500.0)
        self.assertTrue(out_p.is_file())
        self.assertGreater(sum(rep["summary_counts"].values()), 0)

        # Verify 0 ref pins in BOTH 11:37 (lc_ch1_c_causal) AND 12:04 (lc_ch2_a_board)!
        meta = tl["metadata"]
        src_w, src_h = int(meta["resolution"]["width"]), int(meta["resolution"]["height"])
        di = load_dense_frame_index(V13_DIR, tl, fps=float(meta.get("fps", 30.0)), src_w=src_w, src_h=src_h)
        payload = build_director_v2_remotion_payload(
            run_dir=V13_DIR,
            raw_video_path=RAW_VIDEO,
            extract_media=False,
            storyboard_path=V13_DIR / "le_coach_documentary.json",
        )
        # 1) 11:37 screening barrier: no ring within 55px of known sky-blue referee
        ch1_c = next(s["director_data"] for s in payload["segments"] if s["director_data"]["beatId"] == "lc_ch1_c_causal")
        fz_1137 = ch1_c["chapterTimeline"]["freezeFrame"]
        refs_1137 = di.ref_frames_by_idx.get(fz_1137) or di.ref_frames_by_idx.get(fz_1137 - 1) or di.ref_frames_by_idx.get(fz_1137 + 1) or []
        for sb in (ch1_c.get("structureGeometry") or {}).get("screeningBarriers") or []:
            for xp, yp in sb.get("pointsPct") or []:
                nx, ny = map_cover_pct_to_native(xp, yp, src_w, src_h)
                for rx, ry in refs_1137:
                    self.assertGreaterEqual(math.hypot(nx - rx, ny - ry), 55.0, f"Ref pin in 11:37 screening barrier at ({nx:.1f},{ny:.1f}) vs ref ({rx:.1f},{ry:.1f})")

        # 2) 12:04 formation connectors: cyan-occluded tid=300 at BOTH frame 1935 and Laplacian peak 1939 MUST NOT be pinned!
        ch2_a = next(s["director_data"] for s in payload["segments"] if s["director_data"]["beatId"] == "lc_ch2_a_board")
        fz_1204 = ch2_a["chapterTimeline"]["freezeFrame"]
        t300 = di.tracks_by_tid.get(300, {}).get(fz_1204) or di.tracks_by_tid.get(300, {}).get(fz_1204 - 1) or di.tracks_by_tid.get(300, {}).get(fz_1204 + 1)
        for cn in (ch2_a.get("structureGeometry") or {}).get("connectors") or []:
            for xp, yp in cn.get("pointsPct") or []:
                nx, ny = map_cover_pct_to_native(xp, yp, src_w, src_h)
                if t300 is not None:
                    self.assertGreater(math.hypot(nx - t300[0], ny - t300[1]), 20.0, "Sky-blue ref-occluded track pinned in 12:04 formation connector!")

        # Also directly verify raw BGR pixel exclusion on the exact Laplacian-peak freeze frame 1939 (v8 01:06)
        import cv2
        from vision_pipeline.trajectory_physics import snap_freeze_frame_players
        cap = cv2.VideoCapture(str(RAW_VIDEO))
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 1939)
            ok, bgr_1939 = cap.read()
        finally:
            cap.release()
        self.assertTrue(ok and bgr_1939 is not None)
        snapped_1939 = snap_freeze_frame_players(di, 1939, max_frame_delta=1)
        clean_1939, excl_1939 = filter_referees_strict(snapped_1939, frame_bgr=bgr_1939, hue_outlier_deg=25.0, cyan_frac_thresh=0.25)
        self.assertNotIn(300, {p["track_id"] for p in clean_1939})
        self.assertIn(300, {p["track_id"] for p in excl_1939})


if __name__ == "__main__":
    unittest.main()
