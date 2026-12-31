"""
V5 Factual Grounding, Kokoro Strictness, Kit-Color/Roster/Referee Locks,
Visual VLM Event Anchoring, Two-Phrase Climax Sync & Hard Audit Gate Tests.
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
import wave

import cv2
import numpy as np

from vision_pipeline.action_anchor import anchor_clip_tactical_events_vlm
from vision_pipeline.audio_engine import AudioEngine
from vision_pipeline.fullmatch_documentary_builder import (
    _snapshot_players_at_time,
    map_golden_plate_overlays_to_beat,
    validate_golden_plate_render_gate,
)
from vision_pipeline.pass3_identity_solver import (
    build_match_roster_allowlist,
    infer_team_kit_lightness_map,
    is_player_in_roster_allowlist,
    verify_track_kit_color_and_referee,
)
from vision_pipeline.tactical_director import (
    generate_golden_plate_director_script,
    validate_golden_plate_director_script,
)


def _write_tone_wav(path: Path, dur_s: float, sr: int = 48000) -> float:
    n = int(round(dur_s * sr))
    t = np.linspace(0.0, dur_s, n, endpoint=False)
    sig = (0.35 * np.sin(2.0 * np.pi * 240.0 * t) * 32767.0).astype(np.int16)
    stereo = np.column_stack([sig, sig])
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(stereo.tobytes())
    return dur_s


def _make_synthetic_broadcast_frame() -> np.ndarray:
    """Builds a 1920x1080 green-pitch BGR frame with white REA players, dark BAR players, and a cyan referee."""
    img = np.full((1080, 1920, 3), (45, 130, 50), dtype=np.uint8)  # Broadcast green turf (BGR)
    # REA #1 (white kit) at (1200, 520) -> bbox [1170, 420, 1230, 520]
    cv2.rectangle(img, (1170, 420), (1230, 520), (242, 242, 242), -1)
    # REA #2 (white kit) at (1050, 440) -> bbox [1020, 340, 1080, 440]
    cv2.rectangle(img, (1020, 340), (1080, 440), (238, 238, 238), -1)
    # BAR #1 (dark blaugrana kit) at (1360, 540) -> bbox [1330, 440, 1390, 540]
    cv2.rectangle(img, (1330, 440), (1390, 540), (75, 22, 48), -1)
    # BAR #2 (dark blaugrana kit) at (1320, 680) -> bbox [1290, 580, 1350, 680]
    cv2.rectangle(img, (1290, 580), (1350, 680), (80, 25, 42), -1)
    # REFEREE (bright cyan kit, BGR=(235, 210, 40) -> H~94, S~210, V~235) at (900, 500) -> bbox [870, 400, 930, 500]
    cv2.rectangle(img, (870, 400), (930, 500), (235, 210, 40), -1)
    return img


def _base_valid_v5_payload() -> dict:
    return {
        "title": "EL CLÁSICO · TACTICAL BREAKDOWN",
        "homeTeam": "Barcelona",
        "awayTeam": "Real Madrid",
        "score": "87'",
        "segments": [
            {
                "id": "gp_01_live_buildup",
                "startTime": 0.0,
                "duration": 10.0,
                "durationInFrames": 300,
                "freezeFrames": 0,
                "director_data": {
                    "beatId": "gp_01_live_buildup",
                    "beatRole": "unfrozen_payoff",
                    "beatType": "live",
                    "ttsEngine": "kokoro",
                    "playbackRate": 1.0,
                    "freezeFrames": 0,
                    "resumeFrames": 300,
                    "durationInFrames": 300,
                    "overlayCount": 1,
                    "spokenTags": [
                        {
                            "trackId": 13,
                            "playerName": "Eduardo Camavinga",
                            "label": "CAMAVINGA",
                            "team": "REA",
                            "isReferee": False,
                            "startFrame": 10,
                            "endFrame": 80,
                            "xPct": 55.0,
                            "yPct": 50.0,
                        }
                    ],
                    "audioTiming": {
                        "beat_start_s": 0.0,
                        "beat_end_s": 10.0,
                        "audio_start_s": 0.15,
                        "audio_end_s": 9.70,
                        "tts_dur_s": 9.55,
                        "is_climax_crowd_moment": False,
                    },
                },
            },
            {
                "id": "gp_02_freeze_cause1",
                "startTime": 10.0,
                "duration": 5.0,
                "durationInFrames": 150,
                "freezeFrames": 150,
                "director_data": {
                    "beatId": "gp_02_freeze_cause1",
                    "beatRole": "causal_freeze",
                    "beatType": "freeze",
                    "ttsEngine": "kokoro",
                    "playbackRate": 0.0,
                    "freezeFrames": 150,
                    "resumeFrames": 0,
                    "durationInFrames": 150,
                    "overlayCount": 4,
                    "backdropDimOpacity": 0.33,
                    "zoomTarget": {"xPct": 60.0, "yPct": 50.0, "maxScale": 1.32},
                    "dkFalcon": {
                        "discs": [
                            {"id": "d1", "team": "REA", "isReferee": False, "xPct": 62.0, "yPct": 48.0, "variant": "focus"},
                            {"id": "d2", "team": "BAR", "isReferee": False, "xPct": 70.0, "yPct": 50.0, "variant": "threat"},
                        ],
                        "zones": [
                            {
                                "id": "z1",
                                "label": "EXPOSED CHANNEL",
                                "quadPct": [[64.0, 42.0], [78.0, 42.0], [80.0, 56.0], [62.0, 56.0]],
                                "anchoredPlayerCount": 2,
                            }
                        ],
                        "arrows": [
                            {"id": "a1", "fromXPct": 62.0, "fromYPct": 48.0, "toXPct": 74.0, "toYPct": 46.0}
                        ],
                        "tags": [
                            {"id": "t1", "playerName": "Eduardo Camavinga", "label": "CAMAVINGA", "team": "REA", "isReferee": False, "variant": "player", "xPct": 62.0, "yPct": 48.0},
                            {"id": "t2", "playerName": "Pau Cubarsí", "label": "CUBARSÍ", "team": "BAR", "isReferee": False, "variant": "player", "xPct": 70.0, "yPct": 50.0},
                        ],
                    },
                    "audioTiming": {
                        "beat_start_s": 10.0,
                        "beat_end_s": 15.0,
                        "audio_start_s": 10.10,
                        "audio_end_s": 14.75,
                        "tts_dur_s": 4.65,
                        "is_climax_crowd_moment": False,
                    },
                },
            },
            {
                "id": "gp_05_live_climax",
                "startTime": 15.0,
                "duration": 5.0,
                "durationInFrames": 150,
                "freezeFrames": 0,
                "director_data": {
                    "beatId": "gp_05_live_climax",
                    "beatRole": "unfrozen_payoff",
                    "beatType": "live",
                    "ttsEngine": "kokoro",
                    "playbackRate": 1.0,
                    "freezeFrames": 0,
                    "resumeFrames": 150,
                    "durationInFrames": 150,
                    "overlayCount": 1,
                    "climaxPunchIn": {"peakFrame": 90, "maxScale": 1.06, "xPct": 72.0, "yPct": 44.0},
                    "audioTiming": {
                        "beat_start_s": 15.0,
                        "beat_end_s": 20.0,
                        "audio_start_s": 15.10,
                        "audio_end_s": 19.30,
                        "tts_dur_s": 4.20,
                        "is_climax_crowd_moment": True,
                        "goal_finish_call_s": 18.10,
                        "goal_finish_sync_err_s": 0.10,
                    },
                },
            },
        ],
        "subtitles": [{"word": "MBAPPÉ", "startMs": 15000, "endMs": 15400}],
        "metadata": {
            "engine": "broadcast_tactical_v2",
            "director_mode": "gemini_2.5_flash",
            "tts_engine": "kokoro",
            "t_climax_s": 20.0,
            "slice_duration_s": 24.0,
            "goal_rendered_video_ts_s": 18.0,
        },
    }


class TestV5FactualGroundingAndKokoro(unittest.TestCase):
    def test_1_kokoro_clean_text_no_pydantic_and_strict_kokoro_bans_sapi(self) -> None:
        # Must work cleanly without importing src.rendering.tactical_narrator / pydantic
        cleaned = AudioEngine.clean_commentary_text("[PAUSE=0.4s] [CAMAVINGA] slips past the high line. [SPEED=1.0x]")
        self.assertNotIn("[PAUSE", cleaned)
        self.assertNotIn("[SPEED", cleaned)
        self.assertIn("slips past the high line", cleaned)

        # strict_kokoro=True MUST raise RuntimeError instead of silently falling back to SAPI!
        with tempfile.TemporaryDirectory() as td:
            eng_strict = AudioEngine(endpoint="http://127.0.0.1:1/v1/audio/speech", timeout=0.5, strict_kokoro=True)
            with self.assertRaises(RuntimeError) as ctx:
                eng_strict.synthesize_commentary_clip("Mbappe scores.", Path(td) / "out.wav")
            self.assertIn("strict_kokoro=True", str(ctx.exception))

    def test_2_roster_allowlist_kit_color_team_lock_and_referee_exclusion(self) -> None:
        allowlist = build_match_roster_allowlist(
            home_team="Barcelona",
            away_team="Real Madrid",
            home_short="BAR",
            away_short="REA",
        )
        self.assertTrue(allowlist["enforced"])
        # Reject RODRI in BAR vs REA
        ok_rodri, rsn_rodri = is_player_in_roster_allowlist("Rodri", "REA", allowlist)
        self.assertFalse(ok_rodri)
        self.assertIn("player_not_in_match_roster", str(rsn_rodri))
        # Reject Cubarsí assigned to REA
        ok_wrong_team, _ = is_player_in_roster_allowlist("Pau Cubarsí", "REA", allowlist)
        self.assertFalse(ok_wrong_team)
        # Accept real squad members on correct teams
        self.assertTrue(is_player_in_roster_allowlist("Pau Cubarsí", "BAR", allowlist)[0])
        self.assertTrue(is_player_in_roster_allowlist("Kylian Mbappé", "REA", allowlist)[0])

        frame = _make_synthetic_broadcast_frame()
        raw_snap = [
            {"track_id": 1, "name": "Eduardo Camavinga", "team": "REA", "bbox": [1170, 420, 1230, 520]},
            {"track_id": 2, "name": "Kylian Mbappé", "team": "REA", "bbox": [1020, 340, 1080, 440]},
            {"track_id": 3, "name": "Pau Cubarsí", "team": "BAR", "bbox": [1330, 440, 1390, 540]},
            {"track_id": 4, "name": "Alejandro Balde", "team": "BAR", "bbox": [1290, 580, 1350, 680]},
            {"track_id": 5, "name": None, "team": "BAR", "bbox": [870, 400, 930, 500]},  # cyan referee!
        ]
        kit_map = infer_team_kit_lightness_map(frame, raw_snap)
        self.assertEqual(kit_map.get("REA"), "LIGHT")
        self.assertEqual(kit_map.get("BAR"), "DARK")

        # Cyan referee MUST be detected and excluded
        ref_ver = verify_track_kit_color_and_referee(frame, [870, 400, 930, 500], "BAR", kit_map)
        self.assertTrue(ref_ver["is_referee"])

        # BAR player (CUBARSÍ) on a WHITE-kit Real Madrid player's bbox MUST fail kit lock!
        mismatch_ver = verify_track_kit_color_and_referee(frame, [1170, 420, 1230, 520], "BAR", kit_map)
        self.assertFalse(mismatch_ver["matches_team"])
        self.assertIn("kit_color_team_mismatch", mismatch_ver["reason"])

        # End-to-end _snapshot_players_at_time drops RODRI, drops wrong-kit CUBARSÍ, and excludes referee
        timeline = {
            "keyframes_1hz": [
                {
                    "sec": 15.0,
                    "players": [
                        {"track_id": 1, "name": "Pau Cubarsí", "team": "BAR", "bbox": [1170, 420, 1230, 520]},  # white kit! wrong team!
                        {"track_id": 2, "name": "Rodri", "team": "REA", "bbox": [1020, 340, 1080, 440]},  # out of roster!
                        {"track_id": 3, "name": "Alejandro Balde", "team": "BAR", "bbox": [1330, 440, 1390, 540]},  # valid dark kit
                        {"track_id": 5, "name": "Ref", "team": "BAR", "bbox": [870, 400, 930, 500]},  # cyan referee
                    ],
                }
            ]
        }
        audit_ev: list = []
        clean_snap = _snapshot_players_at_time(
            timeline,
            15.0,
            {},
            frame_bgr=frame,
            roster_allowlist=allowlist,
            team_kit_map=kit_map,
            audit_events=audit_ev,
        )
        # Referee track 5 completely excluded
        self.assertNotIn(5, [p["track_id"] for p in clean_snap])
        # Track 1 had wrong kit -> CUBARSÍ identity cleared
        t1 = next(p for p in clean_snap if p["track_id"] == 1)
        self.assertIsNone(t1["name"])
        # Track 2 was RODRI -> out-of-roster identity cleared
        t2 = next(p for p in clean_snap if p["track_id"] == 2)
        self.assertIsNone(t2["name"])

        # Minimum 2 real non-referee players required to emit a tactical zone:
        # Only 1 BAR player + 1 cyan referee -> ZERO zones emitted!
        sparse_snap = [
            {"track_id": 1, "name": "Eduardo Camavinga", "team": "REA", "is_gk": False, "bbox": [1170, 420, 1230, 520], "pct": [62.5, 48.1]},
            {"track_id": 3, "name": "Pau Cubarsí", "team": "BAR", "is_gk": False, "bbox": [1330, 440, 1390, 540], "pct": [70.8, 50.0]},
            {"track_id": 5, "name": None, "team": "BAR", "is_gk": False, "bbox": [870, 400, 930, 500], "pct": [46.9, 46.3]},  # referee
        ]
        ov_sparse = map_golden_plate_overlays_to_beat(
            beat_type="freeze",
            player_tags=[],
            archetype={"archetype_id": "LINE_BREAKING_PASS"},
            seg_frames=120,
            beat_play_start_s=15.0,
            beat_play_end_s=15.0,
            freeze_snapshot_players=sparse_snap,
            causal_context={"phase": "throughball_splits_high_line", "runner": "Eduardo Camavinga", "beaten_defender": "Pau Cubarsí"},
            attack_team="REA",
            defend_team="BAR",
            frame_bgr=frame,
            roster_allowlist=allowlist,
            team_kit_map=kit_map,
        )
        # Fewer than 2 non-referee players on either team -> ZERO zones!
        self.assertEqual(len((ov_sparse.get("dkFalcon") or {}).get("zones") or []), 0)

    def test_3_vlm_event_anchoring_and_two_phrase_climax_sync(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # Create tiny 24s synthetic 1fps video (24 frames @ 1fps)
            vid_p = td_p / "clip.mp4"
            vw = cv2.VideoWriter(str(vid_p), cv2.VideoWriter_fourcc(*"mp4v"), 1.0, (320, 180))
            for _ in range(24):
                vw.write(np.full((180, 320, 3), (40, 125, 45), dtype=np.uint8))
            vw.release()

            def _mock_vlm(_img_path: Path, _prompt: str) -> str:
                return json.dumps({
                    "possession_team_at_start": "Barcelona",
                    "turnover_sec": 7.5,
                    "freeze_1_sec": 13.0,
                    "freeze_2_sec": 17.5,
                    "goal_impact_sec": 21.0,
                    "confidence": 0.94,
                    "notes": "Real Madrid win it at 7.5s, split the high line at 13.0s, enter box 1v1 at 17.5s, net impact at 21.0s.",
                })

            anchors = anchor_clip_tactical_events_vlm(
                video_path=vid_p,
                out_dir=td_p,
                home_team="Barcelona",
                away_team="Real Madrid",
                attack_team="Real Madrid",
                llm_fn=_mock_vlm,
            )
            self.assertEqual(anchors["possession_team_at_start"], "Barcelona")
            self.assertAlmostEqual(anchors["turnover_sec"], 7.5, delta=0.05)
            self.assertAlmostEqual(anchors["freeze_1_sec"], 13.0, delta=0.05)
            self.assertAlmostEqual(anchors["freeze_2_sec"], 17.5, delta=0.05)
            self.assertAlmostEqual(anchors["goal_impact_sec"], 21.0, delta=0.05)

            # Verify two-phrase climax alignment with synthesize_sub_beat_track (anchor_on_verb=True)
            eng = AudioEngine(strict_kokoro=False)
            out_wav = td_p / "climax.wav"
            subs = [
                {"sub_id": "gp_05_sub1_approach", "role": "climax_approach_pre_shot", "text": "Camavinga bursts into the box and squares it across.", "start_s": 0.0, "end_s": 2.0, "event_anchor_s": 0.0},
                {"sub_id": "gp_05_sub2_finish", "role": "climax_goal_finish", "text": "Mbappé taps the finish home.", "start_s": 2.3, "end_s": 5.0, "event_anchor_s": 3.5},
            ]
            res = eng.synthesize_sub_beat_track(
                sub_segments=subs,
                output_path=out_wav,
                beat_duration_s=5.0,
                max_silence_s=0.45,
                synth_fn=lambda txt, p: _write_tone_wav(Path(p), max(1.0, len(txt.split()) / 3.2)),
                anchor_on_verb=True,
            )
            fin_sub = res["sub_segments"][-1]
            self.assertLessEqual(abs(float(fin_sub["event_sync_err_s"])), 0.35)

    def test_4_hard_audit_gates_a_b_c_d_fail_loudly(self) -> None:
        # Baseline clean payload passes
        clean = _base_valid_v5_payload()
        self.assertTrue(validate_golden_plate_render_gate(clean, require_kokoro=True)["passed"])

        # Gate (a): SAPI fallback MUST fail loudly
        p_sapi = _base_valid_v5_payload()
        p_sapi["metadata"]["tts_engine"] = "sapi_fallback"
        with self.assertRaises(RuntimeError) as c_a:
            validate_golden_plate_render_gate(p_sapi)
        self.assertIn("TTSGate failed", str(c_a.exception))

        # Gate (b1): Out-of-roster player tag (RODRI in BAR vs REA) MUST fail loudly
        p_rodri = _base_valid_v5_payload()
        p_rodri["segments"][0]["director_data"]["spokenTags"][0]["playerName"] = "Rodri"
        p_rodri["segments"][0]["director_data"]["spokenTags"][0]["label"] = "RODRI"
        with self.assertRaises(RuntimeError) as c_b1:
            validate_golden_plate_render_gate(p_rodri)
        self.assertIn("RosterGate failed", str(c_b1.exception))

        # Gate (b2): Kit-color team mismatch MUST fail loudly
        p_kit = _base_valid_v5_payload()
        p_kit["segments"][1]["director_data"]["dkFalcon"]["tags"][1]["kitMismatch"] = True
        with self.assertRaises(RuntimeError) as c_b2:
            validate_golden_plate_render_gate(p_kit)
        self.assertIn("KitColorGate failed", str(c_b2.exception))

        # Gate (c): Referee targeted by arrow/zone/tag MUST fail loudly
        p_ref = _base_valid_v5_payload()
        p_ref["segments"][1]["director_data"]["dkFalcon"]["arrows"][0]["targetTeam"] = "REF"
        with self.assertRaises(RuntimeError) as c_c:
            validate_golden_plate_render_gate(p_ref)
        self.assertIn("RefereeExclusionGate failed", str(c_c.exception))

        # Gate (d): Goal-finish phrase landing 4.0s early MUST fail loudly
        p_sync = _base_valid_v5_payload()
        p_sync["segments"][2]["director_data"]["audioTiming"]["goal_finish_sync_err_s"] = 4.0
        with self.assertRaises(RuntimeError) as c_d:
            validate_golden_plate_render_gate(p_sync)
        self.assertIn("ClimaxSyncGate failed", str(c_d.exception))


if __name__ == "__main__":
    unittest.main()
