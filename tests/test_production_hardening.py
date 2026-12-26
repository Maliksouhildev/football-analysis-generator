"""Unit tests for Milestone P2: Scene-Cut Guard, OSNet Appearance Bank Wave-2 Rescue, and Active-XI Subs/Red Cards."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from vision_pipeline.pass3_identity_solver import (
    get_active_xi_at_time,
    parse_active_xi_timeline,
    run_pass3b_identity,
    sync_bank_with_timeline,
)
from vision_pipeline.player_appearance_bank import PlayerAppearanceBank
from vision_pipeline.scene_cut_guard import (
    NON_TACTICAL,
    TACTICAL_WIDE,
    SceneCutGuard,
    apply_cut_segment_breaks,
)


def _make_pitch_frame(seed: int = 0) -> np.ndarray:
    """Generates a green tactical wide-pitch synthetic frame."""
    rng = np.random.default_rng(seed)
    img = np.full((180, 320, 3), (45, 130, 50), dtype=np.uint8)
    # Add light white pitch line noise
    cv2.line(img, (160, 0), (160, 180), (235, 240, 235), 2)
    noise = rng.integers(-6, 7, size=img.shape, dtype=np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def _make_closeup_replay_frame(seed: int = 99) -> np.ndarray:
    """Generates a bright non-green close-up / crowd replay frame."""
    rng = np.random.default_rng(seed)
    img = np.full((180, 320, 3), (185, 65, 215), dtype=np.uint8)
    cv2.rectangle(img, (80, 20), (240, 165), (220, 210, 245), -1)
    noise = rng.integers(-8, 9, size=img.shape, dtype=np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def _unit_vec(dim: int, idx_weights: dict) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    for idx, w in idx_weights.items():
        v[idx] = float(w)
    return v / float(np.linalg.norm(v))


class TestProductionHardening(unittest.TestCase):
    def test_scene_cut_and_closeup_replay_skipping(self):
        guard = SceneCutGuard(
            chi_sq_thresh=0.35,
            mad_thresh=34.0,
            min_turf_ratio=0.25,
            min_players=5,
            non_tactical_min_frames=10,
            recovery_min_frames=3,
            cut_cooldown_frames=4,
        )

        # 1) Frames 0..19: TACTICAL_WIDE pitch with 10 players
        for f in range(0, 20):
            dec = guard.evaluate_frame(f, _make_pitch_frame(f), detected_players=10)
            self.assertFalse(dec.is_cut)
            self.assertEqual(dec.shot_class, TACTICAL_WIDE)
            self.assertFalse(dec.skip_frame)
            self.assertEqual(dec.ball_segment_id, 0)

        # 2) Frame 20: Hard camera cut to close-up/crowd replay (magenta/white, 1 player) for 15 frames
        cut_dec = guard.evaluate_frame(20, _make_closeup_replay_frame(20), detected_players=1)
        self.assertTrue(cut_dec.is_cut)
        self.assertTrue(cut_dec.reset_phase_correlate)
        self.assertTrue(cut_dec.close_active_tracks)
        self.assertEqual(cut_dec.shot_id, 1)
        self.assertGreaterEqual(cut_dec.ball_segment_id, 1)

        skipped_flags = []
        for f in range(21, 36):
            dec = guard.evaluate_frame(f, _make_closeup_replay_frame(f), detected_players=1)
            skipped_flags.append(dec.skip_frame)
            if f >= 29:  # 10th consecutive failing frame (f=20..29)
                self.assertEqual(dec.shot_class, NON_TACTICAL)
                self.assertTrue(dec.skip_frame)
        self.assertGreaterEqual(sum(skipped_flags), 6)

        # 3) Frame 36: Camera cuts BACK to wide pitch with 11 players -> recovers to TACTICAL_WIDE!
        rec_dec = guard.evaluate_frame(36, _make_pitch_frame(36), detected_players=11)
        self.assertTrue(rec_dec.is_cut)
        self.assertTrue(rec_dec.reset_phase_correlate)
        self.assertTrue(rec_dec.close_active_tracks)
        self.assertEqual(rec_dec.shot_class, TACTICAL_WIDE)
        self.assertFalse(rec_dec.skip_frame)
        self.assertEqual(rec_dec.shot_id, 2)

        # 4) Low player count (< 5) on green grass for >= 10 frames also triggers NON_TACTICAL
        for f in range(37, 48):
            dec = guard.evaluate_frame(f, _make_pitch_frame(f), detected_players=2)
            if f >= 46:
                self.assertEqual(dec.shot_class, NON_TACTICAL)
                self.assertTrue(dec.skip_frame)

        tel = guard.finalize(47)
        self.assertEqual(tel["camera_cuts"], 2)
        self.assertEqual(tel["cut_frames"], [20, 36])
        self.assertGreaterEqual(tel["skipped_non_tactical_count"], 8)

        # 5) apply_cut_segment_breaks MUST split ball segment_id cleanly across cut frames
        ball_cache = {
            10: {"x": 500.0, "y": 400.0, "segment_id": 0},
            18: {"x": 520.0, "y": 405.0, "segment_id": 0},
            36: {"x": 900.0, "y": 300.0, "segment_id": 0},
            40: {"x": 910.0, "y": 305.0, "segment_id": 0},
        }
        apply_cut_segment_breaks(ball_cache, cut_frames=[20])
        self.assertEqual(ball_cache[10]["segment_id"], ball_cache[18]["segment_id"])
        self.assertNotEqual(ball_cache[18]["segment_id"], ball_cache[36]["segment_id"])
        self.assertEqual(ball_cache[36]["segment_id"], ball_cache[40]["segment_id"])

    def test_wave2_osnet_bank_rescue_after_cut_zero_api_zero_dups(self):
        dim = 16
        emb_p10 = _unit_vec(dim, {0: 1.0, 1: 0.05})
        emb_p8 = _unit_vec(dim, {4: 1.0, 5: 0.05})
        # Post-cut fragment of player #10 (cos > 0.99 with p10, ~0 with p8) -> CERTAIN!
        emb_frag_certain = _unit_vec(dim, {0: 0.99, 1: 0.08, 2: 0.05})
        # Post-cut fragment of player #8 at cos ~ 0.84 -> PROBABLE!
        emb_frag_probable = _unit_vec(dim, {4: 0.84, 5: 0.04, 6: 0.54})
        # Overlapping duplicate track ALSO looking like #10 on same frames as ST10 -> MUST BE BLOCKED!
        emb_dup_overlap = _unit_vec(dim, {0: 0.99, 1: 0.06})
        # Cross-team track looking like #10 but on AWAY team -> MUST BE REJECTED!
        emb_cross_team = _unit_vec(dim, {0: 1.0, 1: 0.05})

        bank = PlayerAppearanceBank(ema_alpha=0.25)
        track_history = {
            10: [(f, [100.0, 200.0, 140.0, 300.0], "DARK") for f in range(0, 40, 2)],
            8: [(f, [200.0, 200.0, 240.0, 300.0], "DARK") for f in range(0, 40, 2)],
            # After simulated camera cut at f=50: short fragments ST194 & ST162
            194: [(f, [500.0, 210.0, 540.0, 310.0], "DARK") for f in range(52, 60, 2)],
            162: [(f, [600.0, 210.0, 640.0, 310.0], "DARK") for f in range(52, 60, 2)],
            # Co-occurring with ST10 on f=10..20 -> blocked by hard mutual exclusion
            99: [(f, [300.0, 200.0, 340.0, 300.0], "DARK") for f in range(10, 22, 2)],
            # Opposite team -> blocked by hard same_team check
            250: [(f, [700.0, 200.0, 740.0, 300.0], "LIGHT") for f in range(52, 60, 2)],
        }
        tid_roles = {10: "HOM", 8: "HOM", 194: "HOM", 162: "HOM", 99: "HOM", 250: "AWY"}
        track_embs = {
            10: {0: emb_p10, 2: emb_p10},
            8: {0: emb_p8, 2: emb_p8},
            194: {52: emb_frag_certain, 54: emb_frag_certain},
            162: {52: emb_frag_probable, 54: emb_frag_probable},
            99: {10: emb_dup_overlap, 12: emb_dup_overlap},
            250: {52: emb_cross_team, 54: emb_cross_team},
        }
        locked_pre = {
            10: {"tid": 10, "team_short": "HOM", "name": "Star Ten", "shirtNo": 10, "position": "FW", "span_frames": [0, 38], "prop_span": [0, 38]},
            8: {"tid": 8, "team_short": "HOM", "name": "Mid Eight", "shirtNo": 8, "position": "MC", "span_frames": [0, 38], "prop_span": [0, 38]},
        }

        seeded = bank.seed_from_certain_tracks(locked_pre, track_embs)
        self.assertEqual(seeded, 4)

        # Verify save/load persistence roundtrip
        with tempfile.TemporaryDirectory() as td:
            bank_path = Path(td) / "bank.json"
            bank.save(bank_path)
            reloaded = PlayerAppearanceBank.load(bank_path)
            self.assertEqual(len(reloaded.entries), 2)

            resc_cert, resc_prob, stats = reloaded.wave2_rescue_fragments(
                unnamed_track_ids=[194, 162, 99, 250],
                track_history=track_history,
                tid_roles=tid_roles,
                track_embs=track_embs,
                locked_by_tid=locked_pre,
                min_hits=2,
            )
            self.assertEqual(stats["api_calls"], 0)
            self.assertEqual(stats["same_frame_duplicate_names"], 0)
            self.assertIn(194, resc_cert)
            self.assertEqual(resc_cert[194]["name"], "Star Ten")
            self.assertEqual(resc_cert[194]["tier"], "CERTAIN")
            self.assertIn(162, resc_prob)
            self.assertEqual(resc_prob[162]["name"], "Mid Eight")
            self.assertEqual(resc_prob[162]["tier"], "PROBABLE")
            self.assertNotIn(99, resc_cert)
            self.assertNotIn(99, resc_prob)
            self.assertNotIn(250, resc_cert)
            self.assertNotIn(250, resc_prob)
            self.assertGreaterEqual(stats["blocked_mutual_exclusion"], 1)

            # Confirm run_pass3b_identity calls 0 HTTP API requests when Wave-2 rescues the fragment!
            strip_p = Path(td) / "HOM_unknown_strips.jpg"
            cv2.imwrite(str(strip_p), np.full((280, 948, 3), 30, dtype=np.uint8))
            manifest = {
                "home_short": "HOM",
                "away_short": "AWY",
                "remaining_candidates": {"HOM": [{"name": "Other Nine", "shirt_no": 9, "position": "DC"}], "AWY": []},
                "p_position_matrix": {
                    "HOM": {"track_ids": [194], "candidates": ["Other Nine"], "matrix": [[1.0]]},
                    "AWY": {"track_ids": [], "candidates": [], "matrix": []},
                },
                "strip_files": {"HOM": str(strip_p)},
            }
            with mock.patch("vision_pipeline.pass3_identity_solver.requests.post") as mock_post:
                nc, np_res, p3_sum = run_pass3b_identity(
                    manifest=manifest,
                    track_history=track_history,
                    certain_by_tid=locked_pre,
                    vision_cache_path=Path(td) / "cache.json",
                    api_key="dummy-never-called",
                    appearance_bank=reloaded,
                    track_embs=track_embs,
                    tid_roles=tid_roles,
                )
            mock_post.assert_not_called()
            self.assertIn(194, nc)
            self.assertEqual(p3_sum["wave2_bank_rescue"]["rescued_certain"], 1)
            self.assertEqual(p3_sum["wave2_bank_rescue"]["api_calls"], 0)
            self.assertEqual(np_res, {})

    def test_active_xi_substitution_swap_at_minute_65_and_red_card(self):
        # Synthetic match with 65:00 sub (Starter #8 off -> Sub #24 on) + 75:00 SecondYellow red card (#4 off)
        ws_synth = {
            "playerIdNameDictionary": {
                "1": "Home GK", "4": "Def Four", "8": "Starter Eight", "24": "Sub TwentyFour", "10": "Away Ten",
            },
            "home": {
                "teamId": 100,
                "name": "Home FC",
                "players": [
                    {"playerId": 1, "name": "Home GK", "shirtNo": 1, "position": "GK", "isFirstEleven": True},
                    {"playerId": 4, "name": "Def Four", "shirtNo": 4, "position": "DC", "isFirstEleven": True},
                    {"playerId": 8, "name": "Starter Eight", "shirtNo": 8, "position": "MC", "isFirstEleven": True},
                    {"playerId": 24, "name": "Sub TwentyFour", "shirtNo": 24, "position": "MC", "isFirstEleven": False},
                ],
            },
            "away": {
                "teamId": 200,
                "name": "Away FC",
                "players": [
                    {"playerId": 10, "name": "Away Ten", "shirtNo": 10, "position": "FW", "isFirstEleven": True},
                ],
            },
            "events": [
                {
                    "eventId": 500, "minute": 65, "second": 0, "expandedMinute": 65, "teamId": 100,
                    "playerId": 8, "relatedPlayerId": 24,
                    "type": {"displayName": "SubstitutionOff"},
                    "qualifiers": [{"type": {"displayName": "JerseyNumber"}, "value": "8"}],
                },
                {
                    "eventId": 501, "minute": 65, "second": 0, "expandedMinute": 65, "teamId": 100,
                    "playerId": 24, "relatedPlayerId": 8,
                    "type": {"displayName": "SubstitutionOn"},
                    "qualifiers": [
                        {"type": {"displayName": "JerseyNumber"}, "value": "24"},
                        {"type": {"displayName": "PlayerPosition"}, "value": "Midfielder"},
                    ],
                },
                {
                    "eventId": 600, "minute": 75, "second": 10, "expandedMinute": 75, "teamId": 100,
                    "playerId": 4,
                    "type": {"displayName": "Card"},
                    "cardType": {"displayName": "SecondYellow"},
                    "qualifiers": [{"type": {"displayName": "SecondYellow"}}],
                },
            ],
        }

        timeline = parse_active_xi_timeline(ws_synth)
        self.assertEqual(len(timeline["substitutions"]), 2)
        self.assertEqual(len(timeline["red_cards"]), 1)
        self.assertEqual(timeline["red_cards"][0]["kind"], "SecondYellow")

        # Minute 64:59 -> Starter #8 ON, Sub #24 OFF
        names_before = {p["name"] for p in get_active_xi_at_time(timeline, "HOM", 64 * 60 + 59)}
        self.assertIn("Starter Eight", names_before)
        self.assertIn("Def Four", names_before)
        self.assertNotIn("Sub TwentyFour", names_before)

        # Minute 65:00 -> Starter #8 OFF, Sub #24 ON
        names_at_65 = {p["name"] for p in get_active_xi_at_time(timeline, "HOM", 65 * 60)}
        self.assertNotIn("Starter Eight", names_at_65)
        self.assertIn("Sub TwentyFour", names_at_65)
        self.assertIn("Def Four", names_at_65)

        # Minute 75:10 -> Def Four sent off (SecondYellow)
        names_after_red = {p["name"] for p in get_active_xi_at_time(timeline, "HOM", 75 * 60 + 10)}
        self.assertNotIn("Def Four", names_after_red)
        self.assertIn("Sub TwentyFour", names_after_red)

        # Verify Appearance Bank respects sub-off window at minute 65:00!
        bank = PlayerAppearanceBank()
        emb_8 = _unit_vec(16, {0: 1.0, 2: 0.1})
        bank.update("HOM", 8, "Starter Eight", emb_8, position="MC")
        sync_bank_with_timeline(bank, timeline)

        frag_hist = {500: [(f, [100.0, 200.0, 140.0, 300.0], "DARK") for f in range(0, 10, 2)]}
        # At clip_start_sec=66:00 (3960s), Starter #8 is ALREADY subbed off -> MUST NOT rescue!
        rc_after, rp_after, _ = bank.wave2_rescue_fragments(
            [500], frag_hist, {500: "HOM"}, {500: {0: emb_8}}, {}, clip_start_sec=66 * 60.0, fps=30.0
        )
        self.assertEqual(rc_after, {})
        self.assertEqual(rp_after, {})

        # At clip_start_sec=60:00 (3600s), Starter #8 IS active -> MUST rescue!
        rc_before, _, _ = bank.wave2_rescue_fragments(
            [500], frag_hist, {500: "HOM"}, {500: {0: emb_8}}, {}, clip_start_sec=60 * 60.0, fps=30.0
        )
        self.assertIn(500, rc_before)

        # Real-data smoke check on repo WhoScored file if present
        real_ws = Path("output/el_clasico_1993934/whoscored_raw_1993934.json")
        if real_ws.is_file():
            rt = parse_active_xi_timeline(real_ws)
            self.assertGreaterEqual(len(rt["substitutions"]), 2)
            # Confirm starter count is 11 per team at kickoff
            for ts in rt["starters_by_team"]:
                self.assertEqual(len(get_active_xi_at_time(rt, ts, 0.0)), 11)


if __name__ == "__main__":
    unittest.main()
