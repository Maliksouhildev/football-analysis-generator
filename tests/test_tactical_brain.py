"""Unit tests for Milestone B2: Data-First Match Intelligence, Story Finder, Heatmaps & Receipt Clips."""

import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from vision_pipeline.match_story_finder import (
    compute_match_player_profiles,
    compute_team_comparison_summary,
    detect_paradoxes_and_turning_points,
    export_match_dossier,
    export_rich_match_dossier,
    extract_substitutions_with_impact,
    find_tactical_stories,
    scan_uncut_wide_shot,
    select_verified_stories,
)
from vision_pipeline.tactical_math_engine import (
    analyze_pressing_events,
    compute_formation_and_subunit_geometry,
    compute_passing_network,
    detect_exploitable_zones,
    enforce_non_overlapping_clip_windows,
    enrich_tactical_timeline,
    infer_attacking_directions,
    simulate_counterfactual_ghost,
)
from vision_pipeline.tactical_director import (
    ALLOWED_PLAYBACK_MODES,
    ALLOWED_VISUAL_LAYERS,
    find_jargon_violations,
    generate_director_storyboard,
    sanitize_football_narration,
    validate_entity_stat_alignment,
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

    def test_b3_pressing_classifier_counter_press_vs_mid_block(self):
        # 1) Counter-Press: 3 REA defenders within 12m closing rapidly (> 3.0 m/s) on BAR carrier at (0.50, 0.50)
        #    Plus 1 REA laggard at (0.65, 0.72) drifting away
        kfs_cp = []
        for s in range(5):
            # Move 3 defenders > 3.1 m/s inward per second (0.075 * 42m = 3.15 m/s on Y, 4.35 m/s on X)
            d_off = max(0.01, 0.20 - 0.075 * s)
            kfs_cp.append({
                "sec": s,
                "abs_sec": 700.0 + s,
                "clock": f"11:{40 + s:02d}",
                "ball_norm_xy": [0.50, 0.50],
                "players": [
                    {"track_id": 10, "name": "Pedri", "team": "BAR", "is_gk": False, "norm_xy": [0.50, 0.50]},
                    {"track_id": 11, "name": "Cancelo", "team": "BAR", "is_gk": False, "norm_xy": [0.35, 0.35]},
                    {"track_id": 20, "name": "Valverde", "team": "REA", "is_gk": False, "norm_xy": [0.50 + d_off, 0.50]},
                    {"track_id": 21, "name": "Bellingham", "team": "REA", "is_gk": False, "norm_xy": [0.50, 0.50 + d_off]},
                    {"track_id": 22, "name": "Tchouaméni", "team": "REA", "is_gk": False, "norm_xy": [0.50 - d_off, 0.50]},
                    {"track_id": 23, "name": "Laggard Def", "team": "REA", "is_gk": False, "norm_xy": [0.68 + 0.02 * s, 0.72]},
                ],
            })
        tl_cp = {
            "keyframes_1hz": kfs_cp,
            "possession_chain": [],
            "telestration_cues": [{"cue_type": "high_press", "time_range_sec": [700.0, 703.0], "clock": "11:40", "carrier_track_id": 10, "carrier_team": "BAR", "pressing_team": "REA"}],
        }
        res_cp = analyze_pressing_events(tl_cp)
        self.assertEqual(len(res_cp), 1)
        self.assertEqual(res_cp[0]["press_class"], "COUNTER_PRESS")
        self.assertGreaterEqual(res_cp[0]["counter_press_closers"], 3)
        self.assertTrue(any(lg["track_id"] == 23 for lg in res_cp[0]["laggards"]))
        self.assertGreaterEqual(len(res_cp[0]["cover_shadows"]), 1)

        # 2) Mid-Block Drop-Off: defenders back off away from the ball
        kfs_mb = []
        for s in range(5):
            kfs_mb.append({
                "sec": s,
                "abs_sec": 700.0 + s,
                "clock": f"11:{40 + s:02d}",
                "ball_norm_xy": [0.40, 0.50],
                "players": [
                    {"track_id": 10, "name": "Pedri", "team": "BAR", "is_gk": False, "norm_xy": [0.40, 0.50]},
                    {"track_id": 20, "name": "Valverde", "team": "REA", "is_gk": False, "norm_xy": [0.58 + 0.03 * s, 0.48]},
                    {"track_id": 21, "name": "Bellingham", "team": "REA", "is_gk": False, "norm_xy": [0.62 + 0.03 * s, 0.55]},
                    {"track_id": 22, "name": "Tchouaméni", "team": "REA", "is_gk": False, "norm_xy": [0.66 + 0.03 * s, 0.42]},
                ],
            })
        tl_mb = {
            "keyframes_1hz": kfs_mb,
            "possession_chain": [
                {"team": "REA", "start_sec": 698.0, "clock": "11:38", "passer": {"track_id": 20}},
                {"team": "BAR", "start_sec": 700.0, "clock": "11:40", "passer": {"track_id": 10}},
            ],
            "telestration_cues": [],
        }
        res_mb = analyze_pressing_events(tl_mb)
        self.assertEqual(len(res_mb), 1)
        self.assertEqual(res_mb[0]["press_class"], "MID_BLOCK_DROP_OFF")

    def test_b3_passing_lane_openness_drops_sharply_when_blocked(self):
        # Carrier at (0.30, 0.50), open receiver at (0.60, 0.50) (~17.4m pass)
        base_players = [
            {"track_id": 1, "name": "Passer", "team": "BAR", "is_gk": False, "norm_xy": [0.30, 0.50]},
            {"track_id": 2, "name": "Receiver", "team": "BAR", "is_gk": False, "norm_xy": [0.60, 0.50]},
            {"track_id": 9, "name": "Far Opp", "team": "REA", "is_gk": False, "norm_xy": [0.45, 0.20]},
        ]
        open_net = compute_passing_network(base_players, carrier_tid=1)
        open_pct = open_net["top_options"][0]["openness_pct"]
        self.assertGreaterEqual(open_pct, 75)

        # Place opponent directly on pass segment midpoint (0.45, 0.50)!
        blocked_players = [
            base_players[0],
            base_players[1],
            {"track_id": 9, "name": "Blocker Opp", "team": "REA", "is_gk": False, "norm_xy": [0.45, 0.50]},
        ]
        blocked_net = compute_passing_network(blocked_players, carrier_tid=1)
        blocked_pct = blocked_net["top_options"][0]["openness_pct"]
        self.assertLessEqual(blocked_pct, 15)
        self.assertGreater(open_pct - blocked_pct, 60)

    def test_b3_counterfactual_ghost_reduces_prob_by_more_than_25pct(self):
        # Defender sits ~3.8m (0.0905 norm_y) off the midpoint of the open pass lane (0.30,0.50)->(0.60,0.50)
        players = [
            {"track_id": 1, "name": "Tchouaméni", "team": "REA", "is_gk": False, "norm_xy": [0.30, 0.50]},
            {"track_id": 2, "name": "Cucurella", "team": "REA", "is_gk": False, "norm_xy": [0.60, 0.50]},
            {"track_id": 10, "name": "Late Mid", "team": "BAR", "is_gk": False, "norm_xy": [0.45, 0.59]},
        ]
        ghost = simulate_counterfactual_ghost(players, carrier_tid=1, target_tid=2, w_img=1920, h_img=1040)
        self.assertIsNotNone(ghost)
        self.assertEqual(ghost["defender_track_id"], 10)
        self.assertGreaterEqual(ghost["shift_distance_m"], 3.0)
        self.assertLessEqual(ghost["shift_distance_m"], 4.5)
        self.assertLess(ghost["lane_prob_after"], ghost["lane_prob_before"] - 25)
        # Valid screen coordinates inside 1920x1040
        gx, gy = ghost["ghost_screen_xy"]
        self.assertTrue(0.0 <= gx <= 1920.0 and 0.0 <= gy <= 1040.0)
        sx, sy = ghost["start_screen_xy"]
        self.assertTrue(0.0 <= sx <= 1920.0 and 0.0 <= sy <= 1040.0)

    def test_b4_director_zero_jargon_schema_and_caching(self):
        from unittest import mock

        dirty = "Minute 11:15, TRACK: ST142 plays 52 units across 37 pitch units on seg=0."
        clean = sanitize_football_narration(dirty)
        self.assertEqual(find_jargon_violations(clean), [])
        self.assertNotIn("ST142", clean)
        self.assertNotIn("units", clean.lower())

        dos_p = Path("output/screen_rec_171709_v13_prod/match_dossier.json")
        enr_p = Path("output/screen_rec_171709_v13_prod/tactical_analysis_enriched.json")
        if not (dos_p.is_file() and enr_p.is_file()):
            self.skipTest("v13_prod dossier/enriched outputs not present")

        with tempfile.TemporaryDirectory() as td:
            sb_p = Path(td) / "director_storyboard.json"
            with mock.patch("vision_pipeline.tactical_director.load_pass3_api_key", return_value=""):
                sb = generate_director_storyboard(dos_p, enr_p, out_path=sb_p, api_key="", allow_offline_fallback=True)
            self.assertTrue(sb_p.is_file())
            self.assertGreaterEqual(len(sb["beats"]), 4)
            for b in sb["beats"]:
                self.assertEqual(find_jargon_violations(b["narration_text"]), [], f"Jargon found in: {b['narration_text']}")
                self.assertIn(b["playback_mode"], ALLOWED_PLAYBACK_MODES)
                self.assertLessEqual(b["freeze_max_sec"], 4.5)
                if b["playback_mode"] == "freeze":
                    self.assertGreaterEqual(len(b["visual_layers"]), 1)
                for ly in b["visual_layers"]:
                    self.assertIn(ly, ALLOWED_VISUAL_LAYERS)

            # Second call MUST hit cache (0 HTTP calls even with a key!)
            with mock.patch("vision_pipeline.tactical_director.requests.post") as mock_post:
                sb2 = generate_director_storyboard(dos_p, enr_p, out_path=sb_p, api_key="never-called-key")
            mock_post.assert_not_called()
            self.assertEqual(sb2["beats"][0]["beat_id"], sb["beats"][0]["beat_id"])

    def test_v3_dynamic_6min_documentary_entity_alignment_and_zero_jargon(self):
        from unittest import mock

        dos_p = Path("output/screen_rec_171709_v13_prod/match_dossier.json")
        enr_p = Path("output/screen_rec_171709_v13_prod/tactical_analysis_enriched.json")
        if not (dos_p.is_file() and enr_p.is_file()):
            self.skipTest("v13_prod dossier/enriched outputs not present")

        with tempfile.TemporaryDirectory() as td:
            # 1) Multi-story full match dossier (auto mode) -> >= 6 min, >= 4 tactical chapters + Intro + Outro
            sb_long_p = Path(td) / "doc_long.json"
            with mock.patch("vision_pipeline.tactical_director.load_pass3_api_key", return_value=""):
                sb_long = generate_director_storyboard(dos_p, enr_p, out_path=sb_long_p, api_key="", allow_offline_fallback=True)
            tactical_chs = [c for c in sb_long["chapters"] if c["chapter_type"] == "tactical"]
            self.assertEqual(sb_long["chapters"][0]["chapter_type"], "intro")
            self.assertEqual(sb_long["chapters"][-1]["chapter_type"], "outro")
            self.assertGreaterEqual(len(tactical_chs), 4)
            self.assertGreaterEqual(sb_long["total_estimated_duration_sec"], 360.0)
            self.assertEqual(validate_entity_stat_alignment(sb_long), [])
            for b in sb_long["beats"]:
                self.assertEqual(find_jargon_violations(b["narration_text"]), [], f"Jargon in: {b['narration_text']}")

            # 2) Explicit mismatched stat_card MUST be caught by entity alignment guard
            tampered = json.loads(json.dumps(sb_long))
            for ch in tampered["chapters"]:
                if ch["chapter_type"] == "tactical":
                    for b in ch["beats"]:
                        if "stat_card" in (b.get("visual_layers") or []):
                            b["focus_entities"]["player_id"] = 999999999
                            break
                    break
            self.assertGreaterEqual(len(validate_entity_stat_alignment(tampered)), 1)

            # 3) Shorter 2-story clip fixture scales dynamically down to 2 tactical chapters (~2.5-3.5 min)
            dos_short = json.loads(dos_p.read_text(encoding="utf-8"))
            dos_short["top_stories"] = dos_short["top_stories"][:2]
            dos_short_p = Path(td) / "dossier_short.json"
            dos_short_p.write_text(json.dumps(dos_short), encoding="utf-8")
            sb_short_p = Path(td) / "doc_short.json"
            with mock.patch("vision_pipeline.tactical_director.load_pass3_api_key", return_value=""):
                sb_short = generate_director_storyboard(dos_short_p, enr_p, out_path=sb_short_p, api_key="", allow_offline_fallback=True)
            tactical_short = [c for c in sb_short["chapters"] if c["chapter_type"] == "tactical"]
            self.assertEqual(len(tactical_short), 2)
            self.assertEqual(validate_entity_stat_alignment(sb_short), [])
            self.assertLess(sb_short["total_estimated_duration_sec"], 260.0)

    def test_t1_attacking_directions_progressive_grounding_and_narration_bound_pills(self):
        # (a1) Synthetic arbitrary-team direction inference (zero hardcoding)
        syn_tl = {
            "keyframes_1hz": [
                {
                    "sec": 0,
                    "abs_sec": 100.0,
                    "players": [
                        {"track_id": 1, "team": "RED", "is_gk": True, "norm_xy": [0.88, 0.50]},
                        {"track_id": 2, "team": "BLU", "is_gk": True, "norm_xy": [0.12, 0.50]},
                        {"track_id": 3, "team": "RED", "is_gk": False, "norm_xy": [0.65, 0.50]},
                        {"track_id": 4, "team": "BLU", "is_gk": False, "norm_xy": [0.35, 0.50]},
                    ],
                }
            ]
        }
        syn_dirs = infer_attacking_directions(syn_tl)
        self.assertEqual(syn_dirs["BLU"], 1)   # BLU GK on left -> attacks right (+1)
        self.assertEqual(syn_dirs["RED"], -1)  # RED GK on right -> attacks left (-1)

        # (b1) Backwards safety pass (99% open) must NEVER beat a progressive forward option
        players = [
            {"track_id": 1, "name": "Carrier", "team": "RED", "is_gk": False, "norm_xy": [0.50, 0.50]},
            {"track_id": 2, "name": "BackSafety", "team": "RED", "is_gk": False, "norm_xy": [0.65, 0.50]},  # backwards for RED (-1)
            {"track_id": 3, "name": "ForwardOpt", "team": "RED", "is_gk": False, "norm_xy": [0.35, 0.52]},  # progressive for RED (-1)
            {"track_id": 9, "name": "Opp", "team": "BLU", "is_gk": False, "norm_xy": [0.42, 0.45]},
        ]
        net = compute_passing_network(players, carrier_tid=1, attack_dir=-1)
        self.assertTrue(net["has_progressive_option"])
        self.assertEqual(net["top_options"][0]["receiver_track_id"], 3)
        self.assertGreater(net["top_options"][0]["forward_gain"], 0.0)
        self.assertEqual(net["progressive_options"][0]["receiver_track_id"], 3)

        # (a2) + (b2) Real El Clasico clip: BAR attacks right (+1), REA attacks left (-1), 0 backwards primaries
        tl_p = Path("output/screen_rec_171709_v13_prod/tactical_timeline.json")
        if tl_p.is_file():
            tl = json.loads(tl_p.read_text(encoding="utf-8"))
            real_dirs = infer_attacking_directions(tl)
            self.assertEqual(real_dirs.get("BAR"), 1)
            self.assertEqual(real_dirs.get("REA"), -1)
            with tempfile.TemporaryDirectory() as td:
                en = enrich_tactical_timeline(tl_p, out_path=Path(td) / "en.json")
            self.assertGreater(len(en["passing_networks"]), 0)
            for pn in en["passing_networks"]:
                self.assertGreater(pn["top_options"][0]["forward_gain"], 0.0, f"Backward primary pass at {pn['clock']}")
            for gh in en["counterfactual_ghosts"]:
                self.assertGreater(gh["forward_gain"], 0.0, f"Backward ghost lane at {gh['clock']}")
            # 12:07 switch_of_play must ground on actual progressive pass to Marc Cucurella (not backwards Diomande)
            pn_1207 = next((x for x in en["passing_networks"] if x["clock"] == "12:07"), None)
            self.assertIsNotNone(pn_1207)
            self.assertEqual(pn_1207["top_options"][0]["receiver_name"], "Marc Cucurella")
            self.assertTrue(pn_1207["top_options"][0]["is_actual_pass"])

        # (c) Zero unmentioned decorative text pills on setup beats
        from vision_pipeline.director_remotion_builder import build_director_v2_remotion_payload
        from scripts.run_director_v2_breakdown import run_preflight_audit

        run_dir = Path("output/screen_rec_171709_v13_prod")
        raw_video = Path(r"F:\screenshots\Screen Recording 2026-12-01 171709.mp4")
        if (run_dir / "director_storyboard.json").is_file():
            payload = build_director_v2_remotion_payload(run_dir=run_dir, raw_video_path=raw_video, extract_media=False)
            audit = run_preflight_audit(payload)
            self.assertEqual(audit["unmentioned_decorative_pills"], 0)
            setup_dd = payload["segments"][0]["director_data"]
            shown_setup_pills = [a for a in setup_dd["spotlightActors"] if a.get("showPill")]
            self.assertEqual(len(shown_setup_pills), 0, "Opening setup beat must have 0 unmentioned decorative pills")

    def test_l1_rich_dossier_paradox_hooks_and_substitutions(self):
        if not REAL_WS_JSON.is_file():
            self.skipTest("whoscored_raw_1993934.json not present")
        with tempfile.TemporaryDirectory() as td:
            out_p = Path(td) / "rich_match_dossier.json"
            rich = export_rich_match_dossier(REAL_WS_JSON, out_p, clip_start_sec=660.0, clip_end_sec=743.4, max_stories=6)
            self.assertTrue(out_p.is_file())
            self.assertEqual(rich["schema_version"], "3.0_rich")
            ts = rich["team_summary"]
            for side in ("home", "away"):
                for k in (
                    "goals", "shots", "shots_on_target", "gk_saves", "possession_pct",
                    "passes_attempted", "pass_accuracy_pct", "progressive_passes",
                    "long_ball_accuracy_pct", "turnovers", "pressing_recoveries",
                    "aerials_won", "aerials_lost", "fouls_committed", "yellow_cards",
                ):
                    self.assertIn(k, ts[side], f"Missing {k} in team_summary[{side}]")
            # Real match: BAR 1-2 REA with >= 16 shots, GK saves, substitutions, and paradox hooks
            self.assertEqual(ts["home"]["goals"], 1)
            self.assertEqual(ts["away"]["goals"], 2)
            self.assertAlmostEqual(ts["home"]["possession_pct"] + ts["away"]["possession_pct"], 100.0, delta=0.2)
            self.assertGreater(ts["away"]["gk_saves"] + ts["home"]["gk_saves"], 0)
            self.assertGreaterEqual(len(rich["paradox_hooks"]), 2)
            self.assertTrue(any(h["category"] == "result_vs_dominance" for h in rich["paradox_hooks"]))
            self.assertGreaterEqual(len(rich["substitutions"]), 4)
            sub0 = rich["substitutions"][0]
            self.assertIn("pre_sub_team_stats", sub0)
            self.assertIn("post_sub_team_stats", sub0)
            self.assertIn("delta_shots_per_15m", sub0)

    def test_l1_8lens_press_outcome_geometry_zones_and_non_overlapping_windows(self):
        # 1) Pressing outcome: SUCCEEDED (turnover won) vs BROKEN (carrier escaped + passive escorting defender)
        kfs_broken = []
        for s in range(5):
            kfs_broken.append({
                "sec": s,
                "abs_sec": 700.0 + s,
                "clock": f"11:{40 + s:02d}",
                "ball_norm_xy": [0.40 + 0.045 * s, 0.50],  # BAR attacks right (+1) and progresses >10m!
                "players": [
                    {"track_id": 1, "name": "GK Home", "team": "BAR", "is_gk": True, "norm_xy": [0.08, 0.50]},
                    {"track_id": 2, "name": "GK Away", "team": "REA", "is_gk": True, "norm_xy": [0.92, 0.50]},
                    {"track_id": 10, "name": "Pedri", "team": "BAR", "is_gk": False, "norm_xy": [0.40 + 0.045 * s, 0.50]},
                    {"track_id": 11, "name": "Runner", "team": "BAR", "is_gk": False, "norm_xy": [0.48 + 0.06 * s, 0.36]},
                    {"track_id": 20, "name": "Active Presser", "team": "REA", "is_gk": False, "norm_xy": [0.54 - 0.03 * s, 0.52]},
                    # Passive escorting defender sitting >4.5m off runner and failing to close
                    {"track_id": 21, "name": "Passive Escort", "team": "REA", "is_gk": False, "norm_xy": [0.50, 0.24]},
                ],
            })
        tl_broken = {
            "keyframes_1hz": kfs_broken,
            "possession_chain": [
                {"team": "BAR", "start_sec": 702.0, "clock": "11:42", "passer": {"track_id": 10}, "receiver": {"track_id": 11}},
            ],
            "telestration_cues": [{"cue_type": "high_press", "time_range_sec": [700.0, 703.0], "clock": "11:40", "carrier_track_id": 10, "carrier_team": "BAR", "pressing_team": "REA"}],
        }
        res_b = analyze_pressing_events(tl_broken)
        self.assertEqual(res_b[0]["press_outcome"], "BROKEN")
        self.assertIsNotNone(res_b[0]["passive_defender"])
        self.assertEqual(res_b[0]["passive_defender"]["track_id"], 21)
        self.assertGreater(res_b[0]["passive_defender"]["gap_m"], 3.2)

        # Pressing SUCCEEDED when pressing team wins turnover in [F+1..F+120]
        tl_ok = json.loads(json.dumps(tl_broken))
        tl_ok["possession_chain"] = [{"team": "REA", "start_sec": 702.0, "clock": "11:42", "passer": {"track_id": 20}}]
        res_ok = analyze_pressing_events(tl_ok)
        self.assertEqual(res_ok[0]["press_outcome"], "SUCCEEDED")

        # 2) Formation/sub-unit geometry + Hatched pocket (>12m wide) + Weak-side 1v1 isolation + Curved switch
        players = [
            # Defending REA (attacks left -1): back line at x=0.78, midfield line at x=0.52 (15m depth, wide open middle!)
            {"track_id": 30, "name": "Def1", "team": "REA", "is_gk": False, "norm_xy": [0.78, 0.16]},
            {"track_id": 31, "name": "Def2", "team": "REA", "is_gk": False, "norm_xy": [0.78, 0.42]},
            {"track_id": 32, "name": "Def3", "team": "REA", "is_gk": False, "norm_xy": [0.78, 0.72]},
            {"track_id": 33, "name": "Mid1", "team": "REA", "is_gk": False, "norm_xy": [0.52, 0.18]},
            {"track_id": 34, "name": "Mid2", "team": "REA", "is_gk": False, "norm_xy": [0.52, 0.34]},
            {"track_id": 35, "name": "Mid3", "team": "REA", "is_gk": False, "norm_xy": [0.52, 0.46]},
            # Attacking BAR (attacks right +1): 3+ ball-side overload on top (y<0.45) + isolated wide winger on bottom (y=0.84)
            {"track_id": 40, "name": "Carrier", "team": "BAR", "is_gk": False, "norm_xy": [0.40, 0.24]},
            {"track_id": 41, "name": "TopMid", "team": "BAR", "is_gk": False, "norm_xy": [0.46, 0.34]},
            {"track_id": 42, "name": "TopWing", "team": "BAR", "is_gk": False, "norm_xy": [0.58, 0.22]},
            {"track_id": 43, "name": "WeakSideWing", "team": "BAR", "is_gk": False, "norm_xy": [0.64, 0.84]},
        ]
        atk_dirs = {"BAR": 1, "REA": -1}
        geom = compute_formation_and_subunit_geometry(players, atk_dirs, ball_norm_xy=[0.40, 0.24], pressing_team="REA")
        self.assertGreaterEqual(len(geom["team_lines"]["REA"]["back_line"]["track_ids"]), 3)
        self.assertIsNotNone(geom["pressing_cage_polygon"])
        self.assertGreaterEqual(geom["pressing_cage_polygon"]["player_count"], 4)
        self.assertGreaterEqual(len(geom["sub_units"]["REA"]), 1)

        zones = detect_exploitable_zones(players, atk_dirs, ball_norm_xy=[0.40, 0.24], possession_team="BAR")
        self.assertGreaterEqual(len(zones["hatched_pockets"]), 1)
        self.assertGreater(zones["hatched_pockets"][0]["width_m"], 12.0)
        self.assertGreaterEqual(len(zones["weak_side_isolations"]), 1)
        self.assertEqual(zones["weak_side_isolations"][0]["receiver_track_id"], 43)

        # Ground short pass (`straight`) vs lofted cross-pitch switch (`curved`)
        net = compute_passing_network(players, carrier_tid=40, attack_dir=1, top_k=5)
        opt_short = next(o for o in net["all_options"] if o["receiver_track_id"] == 41)
        opt_switch = next(o for o in net["all_options"] if o["receiver_track_id"] == 43)
        self.assertEqual(opt_short["pass_trajectory_style"], "straight")
        self.assertEqual(opt_switch["pass_trajectory_style"], "curved")

        # 3) Strict non-overlapping chronological clip windows: clip[i+1].start_frame > clip[i].end_frame
        overlapping = [
            {"id": "b1", "start_frame": 100, "end_frame": 320},
            {"id": "b2", "start_frame": 280, "end_frame": 500},
            {"id": "b3", "start_frame": 450, "end_frame": 650},
            {"id": "b4", "start_frame": 600, "end_frame": 760},
        ]
        fixed = enforce_non_overlapping_clip_windows(overlapping, min_frame=0, max_frame=2500)
        self.assertEqual(len(fixed), 4)
        for i in range(len(fixed) - 1):
            self.assertGreater(fixed[i + 1]["start_frame"], fixed[i]["end_frame"])

    def test_r2_anti_hallucination_blame_and_action_grounded_pockets(self):
        # 1) Distant defender (> 11m away from actual escape trajectory / pass lane) MUST NOT be blamed!
        kfs_far = []
        for s in range(5):
            kfs_far.append({
                "sec": s,
                "abs_sec": 700.0 + s,
                "clock": f"11:{40 + s:02d}",
                "ball_norm_xy": [0.35 + 0.04 * s, 0.25],  # Action stays in top-left corridor (y=0.25)
                "players": [
                    {"track_id": 1, "name": "GK Home", "team": "BAR", "is_gk": True, "norm_xy": [0.08, 0.50]},
                    {"track_id": 2, "name": "GK Away", "team": "REA", "is_gk": True, "norm_xy": [0.92, 0.50]},
                    {"track_id": 10, "name": "Valverde", "team": "REA", "is_gk": False, "norm_xy": [0.35 + 0.04 * s, 0.25]},
                    {"track_id": 11, "name": "Guler", "team": "REA", "is_gk": False, "norm_xy": [0.46, 0.22]},
                    # Active presser closing aggressively (>= 2.2 m/s peak -> never blamed)
                    {"track_id": 20, "name": "Active Presser", "team": "BAR", "is_gk": False, "norm_xy": [0.42 - 0.05 * s, 0.27]},
                    # Distant irrelevant player (Anthony Gordon ~25m away on opposite bottom flank y=0.82)
                    {"track_id": 25, "name": "Anthony Gordon", "team": "BAR", "is_gk": False, "norm_xy": [0.75, 0.82]},
                ],
            })
        tl_far = {
            "keyframes_1hz": kfs_far,
            "possession_chain": [
                {"team": "REA", "start_sec": 701.5, "clock": "11:41", "passer": {"track_id": 10}, "receiver": {"track_id": 11}},
            ],
            "telestration_cues": [{"cue_type": "high_press", "time_range_sec": [700.0, 703.0], "clock": "11:40", "carrier_track_id": 10, "carrier_team": "REA", "pressing_team": "BAR"}],
        }
        res_far = analyze_pressing_events(tl_far)
        self.assertIsNone(res_far[0]["passive_defender"], f"Distant >11m player must never be blamed: {res_far[0]['passive_defender']}")
        self.assertTrue(res_far[0]["structural_gap_fallback"])

        # 2) Action-grounded open pockets: reject non-intersecting pockets, REF-covered pockets, and yPct > 72%
        players = [
            {"track_id": 30, "name": "Def1", "team": "REA", "is_gk": False, "norm_xy": [0.78, 0.16]},
            {"track_id": 31, "name": "Def2", "team": "REA", "is_gk": False, "norm_xy": [0.78, 0.42]},
            {"track_id": 32, "name": "Def3", "team": "REA", "is_gk": False, "norm_xy": [0.78, 0.72]},
            {"track_id": 33, "name": "Mid1", "team": "REA", "is_gk": False, "norm_xy": [0.52, 0.18]},
            {"track_id": 34, "name": "Mid2", "team": "REA", "is_gk": False, "norm_xy": [0.52, 0.34]},
            {"track_id": 35, "name": "Mid3", "team": "REA", "is_gk": False, "norm_xy": [0.52, 0.46]},
            {"track_id": 40, "name": "Carrier", "team": "BAR", "is_gk": False, "norm_xy": [0.40, 0.24]},
            # Referee sitting right at (0.65, 0.48) inside the open void!
            {"track_id": 99, "name": None, "team": "REF", "is_gk": False, "norm_xy": [0.65, 0.48]},
        ]
        atk_dirs = {"BAR": 1, "REA": -1}
        # (a) Play stays far away on left side (x=0.15..0.25) -> 0 hallucinated pockets!
        z_miss = detect_exploitable_zones(
            players, atk_dirs, ball_norm_xy=[0.20, 0.25], possession_team="BAR",
            post_freeze_trajectory_norm=[(0.18, 0.25), (0.22, 0.26)],
            max_centroid_y_norm=0.72,
        )
        self.assertEqual(len(z_miss["hatched_pockets"]), 0, "Non-intersecting open pocket must not be emitted")

        # (b) Real progressive pass cuts through (0.52..0.78, y=0.62) -> pocket emitted, ref-safe, yPct <= 72%!
        z_hit = detect_exploitable_zones(
            players, atk_dirs, ball_norm_xy=[0.40, 0.58], possession_team="BAR",
            post_freeze_trajectory_norm=[(0.48, 0.60), (0.64, 0.64)],
            ref_positions_norm=[(0.65, 0.48)],
            max_centroid_y_norm=0.72,
        )
        self.assertGreaterEqual(len(z_hit["hatched_pockets"]), 1)
        pk0 = z_hit["hatched_pockets"][0]
        self.assertTrue(pk0["action_grounded"])
        self.assertTrue(pk0["ref_safe"])
        self.assertLessEqual(pk0["centroid_y_pct"], 72.0)
        # Centroid must stay clear of REF at (0.65, 0.48)
        cx, cy = pk0["centroid_norm_xy"]
        self.assertGreaterEqual(((cx - 0.65) ** 2 + (cy - 0.48) ** 2) ** 0.5, 0.06)

        # 3) Real El Clasico enriched data: 0 distant (>11m) players blamed, 100% pockets action-grounded & <= 72%
        enr_p = Path("output/screen_rec_171709_v13_prod/tactical_analysis_enriched.json")
        if enr_p.is_file():
            enr = json.loads(enr_p.read_text(encoding="utf-8"))
            for pr in enr.get("pressing_analysis") or []:
                pd = pr.get("passive_defender")
                if pd is not None:
                    d_act = float(pd.get("dist_to_action_m", pd.get("gap_m", 99.0)))
                    self.assertTrue(2.5 <= d_act <= 11.0, f"Blamed defender outside [2.5, 11.0]m: {pd}")
                    self.assertNotIn("Gordon", str(pd.get("name") or pd.get("label") or ""))
            for snap in enr.get("spatial_geometry") or []:
                for pk in snap.get("hatched_pockets") or []:
                    self.assertTrue(pk.get("action_grounded"), f"Un-grounded pocket at {snap.get('clock')}")
                    self.assertTrue(pk.get("ref_safe"), f"REF-unsafe pocket at {snap.get('clock')}")
                    self.assertLessEqual(float(pk.get("centroid_y_pct", 100.0)), 72.0)


if __name__ == "__main__":
    unittest.main()
