"""Unit tests for objective match_context, causal WHY/Honesty gates, Freeze 1 timing, and zero-stale pill sync."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from vision_pipeline.fullmatch_documentary_builder import (
    _clean_topleft_black_box_clip,
    detect_bottom_banner_lift_px,
    map_golden_plate_overlays_to_beat,
)
from vision_pipeline.tactical_archetypes import extract_match_context
from vision_pipeline.tactical_director import (
    emit_spoken_player_tags,
    find_emotional_or_fake_complexity_violations,
    find_play_by_play_violations,
    generate_golden_plate_director_script,
    validate_golden_plate_director_script,
)


class TestCausalWhyAndSyncV2(unittest.TestCase):
    # (a) match_context populates is_fresh_sub and rest_defense_ratio (universal + zero hardcoding)
    def test_a_match_context_populates_fresh_sub_and_rest_defense_ratio(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ev_p = Path(td) / "events.json"
            ev_p.write_text(
                json.dumps({
                    "playerIdNameDictionary": {"10": "Alex Fresh", "20": "Sam Tired", "30": "Max Passer"},
                    "home": {
                        "teamId": 1,
                        "name": "Home FC",
                        "players": [
                            {"playerId": 20, "name": "Sam Tired", "shirtNo": 4, "position": "DC", "isFirstEleven": True, "subbedOutExpandedMinute": None},
                        ],
                    },
                    "away": {
                        "teamId": 2,
                        "name": "Away FC",
                        "players": [
                            {"playerId": 30, "name": "Max Passer", "shirtNo": 8, "position": "MC", "isFirstEleven": True, "subbedOutExpandedMinute": None},
                            {"playerId": 10, "name": "Alex Fresh", "shirtNo": 19, "position": "FW", "isFirstEleven": False, "subbedInExpandedMinute": 81, "subbedOutExpandedMinute": None},
                        ],
                    },
                    "events": [
                        {"minute": 22, "second": 10, "teamId": 1, "isGoal": True, "type": {"displayName": "Goal"}, "qualifiers": []},
                        {"minute": 58, "second": 5, "teamId": 2, "isGoal": True, "type": {"displayName": "Goal"}, "qualifiers": []},
                        {"minute": 86, "second": 42, "teamId": 1, "playerId": 20, "type": {"displayName": "Pass"}, "outcomeType": {"displayName": "Unsuccessful"}, "x": 42.0, "y": 50.0, "endX": 43.0, "endY": 72.0},
                        {"minute": 86, "second": 43, "teamId": 2, "playerId": 30, "type": {"displayName": "Interception"}, "outcomeType": {"displayName": "Successful"}, "x": 57.0, "y": 28.0},
                    ],
                }),
                encoding="utf-8",
            )
            frames = [
                {
                    "sec": 5.0,
                    "ball": {"x_m": 68.0, "y_m": 34.0},
                    "players": [
                        # 3 AWA rest defenders strictly behind x_ball - 5m (63m)
                        {"track_id": 1, "team": "AWA", "is_gk": False, "x_m": 46.0, "y_m": 34.0},
                        {"track_id": 2, "team": "AWA", "is_gk": False, "x_m": 48.0, "y_m": 20.0},
                        {"track_id": 3, "team": "AWA", "is_gk": False, "x_m": 50.0, "y_m": 46.0},
                        # 3 HOM counter-attack outlets behind x_ball (68m)
                        {"track_id": 4, "team": "HOM", "is_gk": False, "x_m": 54.0, "y_m": 25.0},
                        {"track_id": 5, "team": "HOM", "is_gk": False, "x_m": 58.0, "y_m": 38.0},
                        {"track_id": 6, "team": "HOM", "is_gk": False, "x_m": 62.0, "y_m": 52.0},
                    ],
                }
            ]
            ctx = extract_match_context(
                frames=frames,
                passes=[],
                attack_team="AWA",
                defend_team="HOM",
                events_json_path=ev_p,
                clip_clock_range={"start_sec": 5190.0, "end_sec": 5214.0},
                involved_player_names=["Alex Fresh", "Sam Tired"],
            )
            self.assertEqual(ctx["minute"], 87)
            self.assertEqual(ctx["scoreline"], "1-1")
            self.assertEqual(ctx["game_state"], "tied_late_2h")
            self.assertTrue(ctx["player_fatigue"]["Alex Fresh"]["is_fresh_sub"])
            self.assertEqual(ctx["player_fatigue"]["Alex Fresh"]["minutes_played"], 6)
            self.assertFalse(ctx["player_fatigue"]["Sam Tired"]["is_fresh_sub"])
            self.assertEqual(ctx["player_fatigue"]["Sam Tired"]["minutes_played"], 87)
            self.assertGreaterEqual(len(ctx["fresh_sub_matchups"]), 1)
            self.assertEqual(ctx["fresh_sub_matchups"][0]["fresh_attacker"], "Alex Fresh")
            self.assertEqual(ctx["rest_defense_ratio"]["ratio_str"], "3v3")
            self.assertTrue(ctx["rest_defense_ratio"]["is_exposed"])
            self.assertEqual(ctx["turnover_cause"]["cause_type"], "unforced_sideways_pass")

    # (b) prompt/validator rejects pure play-by-play beats with no causal connector & emotional mind-reading
    def test_b_rejects_pure_play_by_play_and_emotional_mind_reading(self) -> None:
        pbp = "Arda Güler passes to Eduardo Camavinga, who runs into the box."
        self.assertGreaterEqual(len(find_play_by_play_violations(pbp)), 1)

        causal = (
            "Arda Güler releases the ball early because the high line sits flat, "
            "which forces Pau Cubarsí to choose between stepping up or protecting the lane behind."
        )
        self.assertEqual(find_play_by_play_violations(causal), [])

        emo = "Barcelona lost hope and collapsed emotionally against a secret masterplan."
        self.assertGreaterEqual(len(find_emotional_or_fake_complexity_violations(emo)), 2)

        bad_script = {
            "schema_version": "4.2_causal_why_realtime",
            "t_climax_s": 20.0,
            "beats": [
                {
                    "beat_id": "gp_01_live_buildup",
                    "beat_type": "live",
                    "play_start_s": 0.0,
                    "play_end_s": 15.8,
                    "playbackRate": 1.0,
                    "is_climax_beat": False,
                    "narration_text": "Arda Güler passes to Eduardo Camavinga down the right wing.",
                },
                {
                    "beat_id": "gp_05_live_climax",
                    "beat_type": "live",
                    "play_start_s": 15.8,
                    "play_end_s": 24.0,
                    "playbackRate": 1.0,
                    "is_climax_beat": True,
                    "narration_text": "Because the defender commits early, Kylian Mbappé finishes cleanly.",
                },
            ],
        }
        errs = validate_golden_plate_director_script(bad_script, strict_why_gate=True)
        self.assertTrue(any("play_by_play_without_why" in e for e in errs), errs)

    # (c) Freeze 1 anchors strictly at <= t_pass_release + 0.5s
    def test_c_freeze1_anchors_before_or_at_pass_release(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            vid_p = td_p / "slice.mp4"
            vw = cv2.VideoWriter(str(vid_p), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 180))
            for _ in range(240):
                vw.write(np.full((180, 320, 3), (45, 130, 50), dtype=np.uint8))
            vw.release()

            ws_p = td_p / "ws.json"
            ws_p.write_text(
                json.dumps({
                    "playerIdNameDictionary": {"1": "Arda Güler", "2": "Eduardo Camavinga", "3": "Pau Cubarsí", "4": "Kylian Mbappé"},
                    "home": {"teamId": 10, "name": "Barcelona", "players": [{"playerId": 3, "name": "Pau Cubarsí", "shirtNo": 5, "isFirstEleven": True}]},
                    "away": {
                        "teamId": 20,
                        "name": "Real Madrid",
                        "players": [
                            {"playerId": 1, "name": "Arda Güler", "shirtNo": 15, "isFirstEleven": True},
                            {"playerId": 2, "name": "Eduardo Camavinga", "shirtNo": 6, "isFirstEleven": False, "subbedInExpandedMinute": 82},
                            {"playerId": 4, "name": "Kylian Mbappé", "shirtNo": 10, "isFirstEleven": True},
                        ],
                    },
                    "events": [
                        {"minute": 86, "second": 49, "teamId": 20, "playerId": 1, "isTouch": True, "type": {"displayName": "Pass"}, "outcomeType": {"displayName": "Successful"}, "x": 61.5, "y": 4.0, "endX": 81.9, "endY": 29.4, "qualifiers": [{"type": {"displayName": "Throughball"}}]},
                        {"minute": 86, "second": 51, "teamId": 20, "playerId": 2, "isTouch": True, "type": {"displayName": "TakeOn"}, "outcomeType": {"displayName": "Successful"}, "x": 86.8, "y": 29.6, "qualifiers": []},
                        {"minute": 86, "second": 51, "teamId": 10, "playerId": 3, "isTouch": False, "type": {"displayName": "Challenge"}, "outcomeType": {"displayName": "Unsuccessful"}, "x": 13.2, "y": 70.4, "qualifiers": []},
                        {"minute": 86, "second": 53, "teamId": 20, "playerId": 2, "isTouch": True, "type": {"displayName": "Pass"}, "outcomeType": {"displayName": "Successful"}, "x": 94.9, "y": 33.6, "endX": 91.9, "endY": 46.2, "qualifiers": [{"type": {"displayName": "IntentionalAssist"}}]},
                        {"minute": 86, "second": 54, "teamId": 20, "playerId": 4, "isTouch": True, "isGoal": True, "type": {"displayName": "Goal"}, "outcomeType": {"displayName": "Successful"}, "x": 91.6, "y": 48.8, "qualifiers": []},
                    ],
                }),
                encoding="utf-8",
            )
            gp_p = td_p / "gp.json"
            gp_p.write_text(
                json.dumps({
                    "attack_team": "REA",
                    "defend_team": "BAR",
                    "climax_anchor": {"climax": {"finish_type": "close-range tap-in"}, "slice": {"slice_duration_sec": 24.0, "climax_local_sec": 20.0}},
                    "match_context": {"minute": 87, "scoreline": "1-1", "game_state": "tied_late_2h"},
                    "archetypes": [],
                }),
                encoding="utf-8",
            )
            tl_p = td_p / "tl.json"
            tl_p.write_text(
                json.dumps({
                    "metadata": {"fps": 30.0, "match_clock_range": {"start_sec": 5192.6, "end_sec": 5216.6, "duration_sec": 24.0}},
                    "keyframes_1hz": [
                        {
                            "sec": float(t),
                            "players": [
                                {"track_id": 1, "name": "Arda Güler", "team": "REA", "bbox": [600, 700, 640, 790]} if t <= 12 else {"track_id": 99, "team": "BAR", "bbox": [200, 300, 240, 380]},
                                {"track_id": 13, "name": "Eduardo Camavinga", "team": "REA", "bbox": [1100, 420, 1140, 510]},
                                {"track_id": 27, "name": "Pau Cubarsí", "team": "BAR", "bbox": [1140, 480, 1180, 570]},
                                {"track_id": 2, "name": "Kylian Mbappé", "team": "REA", "bbox": [900, 450, 940, 540]},
                            ],
                        }
                        for t in range(24)
                    ],
                }),
                encoding="utf-8",
            )

            def _fake_why_llm(_prompt: str, _strip: Path | None) -> dict:
                return {
                    "narrations": {
                        "gp_01_live_buildup": "Barcelona push high in a tied late game, leaving space behind midfield for Arda Güler.",
                        "gp_02_freeze_cause1": "Arda Güler releases early — the flat line forces Pau Cubarsí into a dilemma over Eduardo Camavinga.",
                        "gp_03_live_transition": "Fresh-legged Eduardo Camavinga outpaces Pau Cubarsí with fresher legs after eighty-seven minutes.",
                        "gp_04_freeze_cause2": "Eduardo Camavinga isolates Pau Cubarsí 1v1, forcing the defender to step and leaving Kylian Mbappé open centrally.",
                        "gp_05_live_climax": "Because the central lane is vacated, Kylian Mbappé arrives cleanly to convert the close-range tap-in.",
                    }
                }

            sc = generate_golden_plate_director_script(
                golden_plate_path=gp_p,
                timeline_path=tl_p,
                video_path=vid_p,
                out_path=td_p / "out.json",
                whoscored_path=ws_p,
                llm_fn=_fake_why_llm,
            )
            f1 = next(b for b in sc["beats"] if b["beat_id"] == "gp_02_freeze_cause1")
            t_pass_release = sc["whoscored_chain_summary"]["t_pass_release_s"]
            self.assertIsNotNone(t_pass_release)
            self.assertLessEqual(float(f1["freeze_at_s"]), float(t_pass_release) + 0.50)

            # (d) Zero stale previous-player pills (Arda Güler ended at t=12s) leak onto Freeze 1!
            f1_tag_names = [t["name"] for t in f1["playerTags"]]
            self.assertNotIn("Arda Güler", f1_tag_names, f"Stale Güler pill leaked onto Freeze 1: {f1_tag_names}")

            # Verify validator also rejects a late Freeze 1 (> t_pass_release + 0.5s)
            bad_late = json.loads(json.dumps(sc))
            bad_late["beats"][1]["freeze_at_s"] = float(t_pass_release) + 0.90
            late_errs = validate_golden_plate_director_script(bad_late, strict_why_gate=True)
            self.assertTrue(any("t_pass_release_s + 0.5s" in e for e in late_errs), late_errs)

    # (d) Spoken-word startMs sync & zero stale pills + visual hygiene helpers
    def test_d_spoken_word_startms_sync_and_visual_hygiene(self) -> None:
        # 1. Exact spoken-word startMs trigger on live beat (zero 3-6s lag) + immediate drop on frame exit
        dense = {
            "1": [[round(t * 0.1, 2), 600.0 + t * 5.0, 700.0] for t in range(100)],  # visible 0..9.9s ONLY
            "13": [[round(t * 0.1, 2), 1100.0 + t * 4.0, 500.0] for t in range(150)],  # visible 0..14.9s
        }
        tags = emit_spoken_player_tags(
            narration_text="Arda Güler finds Eduardo Camavinga because the line steps too late.",
            play_start_s=0.0,
            play_end_s=15.0,
            fps=30.0,
            verified_players=[
                {"track_id": 1, "name": "Arda Güler", "team": "REA"},
                {"track_id": 13, "name": "Eduardo Camavinga", "team": "REA"},
            ],
            keyframes=[],
            dense_tracks=dense,
            beat_type="live",
            sync_to_spoken_word=True,
        )
        # Re-align directly to exact subtitle startMs via map_golden_plate_overlays_to_beat
        sub_words = [
            {"word": "Arda", "startMs": 1200, "endMs": 1500},
            {"word": "Güler", "startMs": 1500, "endMs": 1900},
            {"word": "finds", "startMs": 1900, "endMs": 2300},
            {"word": "Eduardo", "startMs": 2300, "endMs": 2800},
            {"word": "Camavinga", "startMs": 2800, "endMs": 3400},
        ]
        ov = map_golden_plate_overlays_to_beat(
            beat_type="live",
            player_tags=tags,
            archetype=None,
            seg_frames=450,
            beat_play_start_s=0.0,
            beat_play_end_s=15.0,
            fps=30.0,
            beat_subtitle_words=sub_words,
            beat_start_ms=0.0,
        )
        guler_tag = next(t for t in ov["spokenTags"] if t["playerName"] == "Arda Güler")
        cama_tag = next(t for t in ov["spokenTags"] if t["playerName"] == "Eduardo Camavinga")
        # Triggered right at spoken word startMs (1.2s -> frame 36; 2.3s -> frame 69), NOT lagged 3-6s!
        self.assertEqual(guler_tag["startFrame"], 36)
        self.assertEqual(cama_tag["startFrame"], 69)
        # Visibility drops to 0.0 once past track exit (10.5s -> frame 315)
        self.assertEqual(guler_tag["visibility"][360], 0.0)

        # 2. Freeze beat map drops stale previous passer pill not in freeze_snapshot_players
        ov_fz = map_golden_plate_overlays_to_beat(
            beat_type="freeze",
            player_tags=[{"track_id": 1, "name": "Arda Güler", "label": "GULER", "team": "REA", "anchor_px": [600, 700], "start_sec": 15.8, "end_sec": 18.0}],
            archetype=None,
            seg_frames=159,
            beat_play_start_s=15.8,
            beat_play_end_s=15.8,
            fps=30.0,
            freeze_snapshot_players=[
                {"track_id": 13, "name": "Eduardo Camavinga", "team": "REA", "is_gk": False, "px": [1200, 500], "pct": [62.5, 46.3]},
                {"track_id": 27, "name": "Pau Cubarsí", "team": "BAR", "is_gk": False, "px": [1180, 560], "pct": [61.5, 51.9]},
            ],
            causal_context={"phase": "throughball_splits_high_line", "passer": "Arda Güler", "runner": "Eduardo Camavinga", "beaten_defender": "Pau Cubarsí"},
        )
        self.assertEqual(ov_fz["spokenTags"], [])

        # 3. Visual hygiene: bottom-center banner lift + top-left black-box cleaner
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # Green pitch frame with white/black bottom-center scorebar
            img = np.full((360, 640, 3), (45, 130, 50), dtype=np.uint8)
            img[305:335, 220:420] = (245, 245, 245)
            jpg_p = td_p / "banner.jpg"
            cv2.imwrite(str(jpg_p), img)
            self.assertEqual(detect_bottom_banner_lift_px(jpg_p, lift_px=124), 124)

            clean_p = td_p / "clean.jpg"
            cv2.imwrite(str(clean_p), np.full((360, 640, 3), (45, 130, 50), dtype=np.uint8))
            self.assertEqual(detect_bottom_banner_lift_px(clean_p, lift_px=124), 0)

            # Synthetic clip with 2 frames containing an opaque black top-left transition box
            clip_p = td_p / "cut.mp4"
            vw = cv2.VideoWriter(str(clip_p), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 180))
            for i in range(6):
                fr = np.full((180, 320, 3), (45, 130, 50), dtype=np.uint8)
                if i in (0, 1):
                    fr[0:30, 0:50] = (0, 0, 0)
                vw.write(fr)
            vw.release()
            cleaned = _clean_topleft_black_box_clip(clip_p)
            self.assertEqual(cleaned, 2)


if __name__ == "__main__":
    unittest.main()
