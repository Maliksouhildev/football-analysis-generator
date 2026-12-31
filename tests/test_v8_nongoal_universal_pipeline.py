"""
Universal Non-Goal Pipeline Tests (`tests/test_v8_nongoal_universal_pipeline.py`):
  1. `ACTION_TYPE_SPECS` supports all 5 action types (`goal`, `build_up_break`, `pressing_trap`,
     `defensive_recovery`, `chance_created`) with zero hardcoded `WINNER`/`FINISH` on non-goals.
  2. `generate_golden_plate_director_script(..., action_type="build_up_break", is_goal=False)`
     produces valid non-goal narration, `climax_event_sec`, non-goal `outro_chain`, and passes
     `validate_golden_plate_director_script()`.
  3. `build_golden_plate_proof_payload()` + `validate_golden_plate_render_gate()` pass cleanly
     for non-goal sequences (`is_goal=False`, `is_climax_crowd_moment=False`) and reject any
     accidental `WINNER` / `CLINICAL FINISH` UI leak on non-goal cards (`NonGoalCardGate`).
  4. `ParadoxHookIntro.tsx` and `StatsProofCard.tsx` accept `actionType` & `isGoal` props cleanly.
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
import wave

import cv2
import numpy as np

from vision_pipeline.action_anchor import anchor_clip_tactical_events_vlm, mine_nongoal_tactical_sequence_vlm
from vision_pipeline.fullmatch_documentary_builder import (
    build_golden_plate_proof_payload,
    validate_golden_plate_render_gate,
)
from vision_pipeline.tactical_director import (
    ACTION_TYPE_SPECS,
    build_verified_outro_chain,
    generate_golden_plate_director_script,
    validate_golden_plate_director_script,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _write_tone_wav(path: Path, dur_s: float, sr: int = 48000) -> Path:
    n = int(round(dur_s * sr))
    t = np.linspace(0.0, dur_s, n, endpoint=False)
    sig = (0.30 * np.sin(2.0 * np.pi * 240.0 * t) * 32767.0).astype(np.int16)
    stereo = np.column_stack([sig, sig])
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(stereo.tobytes())
    return path


class TestUniversalNonGoalPipeline(unittest.TestCase):
    def test_1_action_type_specs_and_nongoal_outro_chain(self) -> None:
        for at in ("goal", "build_up_break", "pressing_trap", "defensive_recovery", "chance_created"):
            self.assertIn(at, ACTION_TYPE_SPECS)

        beats = [
            {
                "beat_id": "b1",
                "narration_text": "Pedri drops deep to bait the press, opening the midfield pocket.",
                "playerTags": [{"name": "Pedri", "team": "BAR"}],
            },
            {
                "beat_id": "b2",
                "narration_text": "Lamine Yamal receives cleanly between the lines, breaking the press.",
                "playerTags": [{"name": "Lamine Yamal", "team": "BAR"}],
            },
        ]
        chain = build_verified_outro_chain(beats=beats, action_type="build_up_break", is_goal=False)
        self.assertFalse(chain["is_goal"])
        self.assertEqual(chain["action_type"], "build_up_break")
        self.assertIn("PEDRI", chain["display_text"])
        self.assertIn("YAMAL", chain["display_text"])
        self.assertNotIn("FINISH", chain["display_text"])
        self.assertNotIn("WINNER", chain["display_text"])

    def test_2_nongoal_script_generation_payload_and_render_gate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            vid_p = td_p / "nongoal.mp4"
            vw = cv2.VideoWriter(str(vid_p), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 180))
            for _ in range(220):
                vw.write(np.full((180, 320, 3), (42, 134, 48), dtype=np.uint8))
            vw.release()

            # Test non-goal VLM miner & anchorer with injected mock VLMs
            mined = mine_nongoal_tactical_sequence_vlm(
                video_path=vid_p,
                scan_start_sec=0.0,
                scan_end_sec=21.0,
                out_dir=td_p,
                llm_fn=lambda _p, _s: {
                    "start_sec": 0.0,
                    "end_sec": 21.0,
                    "match_minute": 28,
                    "action_type": "pressing_trap",
                    "attack_team": "BAR",
                    "defend_team": "REA",
                    "headline": "HOW BARCELONA SPRUNG THE PRESSING TRAP",
                    "summary": "Barcelona steer Real Madrid wide and win the ball high.",
                },
            )
            self.assertEqual(mined["action_type"], "pressing_trap")
            self.assertFalse(mined["is_goal"])
            self.assertEqual(mined["match_minute"], 28)

            anchors = anchor_clip_tactical_events_vlm(
                video_path=vid_p,
                out_dir=td_p,
                home_team="Barcelona",
                away_team="Real Madrid",
                attack_team="Barcelona",
                action_type="pressing_trap",
                is_goal=False,
                llm_fn=lambda _p, _s: {
                    "possession_team_at_start": "Real Madrid",
                    "turnover_sec": 17.5,
                    "freeze_1_sec": 7.0,
                    "freeze_2_sec": 14.0,
                    "climax_event_sec": 18.0,
                    "reasoning": "Trap triggers at 7s, lanes shut at 14s, high recovery at 18s.",
                },
            )
            self.assertFalse(anchors["is_goal"])
            self.assertEqual(anchors["action_type"], "pressing_trap")
            self.assertAlmostEqual(anchors["climax_event_sec"], 18.0, delta=0.1)

            gp_p = td_p / "gp.json"
            gp_p.write_text(
                json.dumps({
                    "attack_team": "BAR",
                    "defend_team": "REA",
                    "archetypes": [
                        {
                            "archetype_id": "PRESSING_TRAP",
                            "peak_t_s": 7.0,
                            "confidence": 92,
                            "involved_players": [
                                {"track_id": 10, "name": "Pedri", "team": "BAR", "px": [920, 520]},
                                {"track_id": 11, "name": "Raphinha", "team": "BAR", "px": [1120, 480]},
                            ],
                        }
                    ],
                }),
                encoding="utf-8",
            )
            tl_p = td_p / "tl.json"
            kfs = []
            dt = {"10": [], "11": [], "20": [], "21": []}
            for sec in range(22):
                kfs.append({
                    "sec": float(sec),
                    "players": [
                        {"track_id": 10, "name": "Pedri", "team": "BAR", "bbox": [900, 440, 940, 520]},
                        {"track_id": 11, "name": "Raphinha", "team": "BAR", "bbox": [1100, 400, 1140, 480]},
                        {"track_id": 20, "name": "Jude Bellingham", "team": "REA", "bbox": [1000, 450, 1040, 530]},
                        {"track_id": 21, "name": "Arda Güler", "team": "REA", "bbox": [1040, 560, 1080, 640]},
                    ],
                })
                dt["10"].append([float(sec), 920.0, 520.0])
                dt["11"].append([float(sec), 1120.0, 480.0])
                dt["20"].append([float(sec), 1020.0, 530.0])
                dt["21"].append([float(sec), 1060.0, 640.0])
            tl_p.write_text(
                json.dumps({
                    "metadata": {
                        "fps": 30.0,
                        "home_team": {"name": "Barcelona", "short": "BAR"},
                        "away_team": {"name": "Real Madrid", "short": "REA"},
                        "match_clock_range": {"start_sec": 1680.0, "end_sec": 1702.0, "duration_sec": 22.0},
                    },
                    "keyframes_1hz": kfs,
                    "dense_tracks": dt,
                }),
                encoding="utf-8",
            )

            sc_p = td_p / "script.json"
            sc = generate_golden_plate_director_script(
                golden_plate_path=gp_p,
                timeline_path=tl_p,
                video_path=vid_p,
                out_path=sc_p,
                allow_offline_fallback=False,
                vlm_event_anchors=anchors,
                action_type="pressing_trap",
                is_goal=False,
                match_minute=28,
                headline_override="HOW BARCELONA SPRUNG THE PRESSING TRAP",
                llm_fn=lambda _p, _s: {
                    "narrations": {
                        "gp_01_live_buildup": "Real Madrid play wide, forcing their midfielder toward the touchline.",
                        "gp_02_freeze_cause1": "Pedri closes the inside angle—trapping the full-back with zero backward escape.",
                        "gp_03_live_transition": "Raphinha sprints across to lock the sideline, cutting off the safety pass.",
                        "gp_04_freeze_cause2": "Step inside and Pedri intercepts; play wide and Raphinha wins it.",
                        "gp_05_live_climax": "Pedri steps in cleanly, forcing the high turnover.",
                    }
                },
            )
            self.assertFalse(sc["is_goal"])
            self.assertEqual(sc["action_type"], "pressing_trap")
            self.assertEqual(sc["match_minute"], 28)
            self.assertEqual(validate_golden_plate_director_script(sc), [])
            self.assertNotIn("WINNER", sc["outro_chain"]["display_text"])
            self.assertNotIn("FINISH", sc["outro_chain"]["display_text"])

            # Attach realistic Kokoro-sized WAVs and validate payload & render gate
            sc["tts_engine"] = "kokoro"
            sc["intro_audio_wav_path"] = str(_write_tone_wav(td_p / "intro.wav", 2.4))
            sc["intro_tts_dur_s"] = 2.4
            sc["outro_audio_wav_path"] = str(_write_tone_wav(td_p / "outro.wav", 2.5))
            sc["outro_tts_dur_s"] = 2.5
            for bi, b in enumerate(sc["beats"]):
                d = 3.8 if b["beat_type"] == "freeze" else max(2.2, min(6.0, (b["play_end_s"] - b["play_start_s"]) - 0.35))
                b["audio_wav_path"] = str(_write_tone_wav(td_p / f"b{bi}.wav", d))
                b["tts_dur_s"] = d
                b["audio_duration_sec"] = d
                b["tts_engine"] = "kokoro"
            sc_p.write_text(json.dumps(sc, indent=2, ensure_ascii=False), encoding="utf-8")

            payload = build_golden_plate_proof_payload(
                director_script_path=sc_p,
                golden_plate_path=gp_p,
                slice_video_path=vid_p,
                run_dir=td_p,
                docker_renders_dir=td_p,
                include_intro_sec=2.5,
                include_outro_sec=2.8,
                extract_media=False,
                timeline_path=tl_p,
            )
            gate = validate_golden_plate_render_gate(payload, fps=30.0, require_kokoro=True)
            self.assertTrue(gate["passed"])
            self.assertFalse(payload["metadata"]["is_goal"])
            self.assertEqual(payload["metadata"]["action_type"], "pressing_trap")
            intro_dd = payload["segments"][0]["director_data"]["paradoxHookIntro"]
            outro_dd = payload["segments"][-1]["director_data"]["statsProofCard"]
            self.assertIn("PRESSING TRAP", intro_dd["scoreline"])
            self.assertNotIn("WINNER", intro_dd["scoreline"])
            self.assertIn("PRESSING TRAP", outro_dd["scoreline"])
            self.assertFalse(outro_dd["isGoal"])

            # Verify NonGoalCardGate rejects accidental WINNER leak on a non-goal Outro card
            payload["segments"][-1]["director_data"]["statsProofCard"]["scoreline"] = "87' WINNER"
            with self.assertRaises(RuntimeError) as ctx:
                validate_golden_plate_render_gate(payload, fps=30.0)
            self.assertIn("NonGoalCardGate failed", str(ctx.exception))

    def test_3_tsx_cards_support_nongoal_action_types(self) -> None:
        phi = (REPO_ROOT / "src/rendering/remotion/components/ParadoxHookIntro.tsx").read_text(encoding="utf-8")
        spc = (REPO_ROOT / "src/rendering/remotion/components/StatsProofCard.tsx").read_text(encoding="utf-8")
        for sym in ("actionType", "isGoal", "BUILD-UP PROGRESSION", "PRESSING TRAP", "DEFENSIVE STOP", "BIG CHANCE CREATED"):
            self.assertIn(sym, phi)
            self.assertIn(sym, spc)

    def test_4_sub_beat_track_caps_leading_silence_and_preserves_event_sync(self) -> None:
        import wave
        import numpy as np
        from src.rendering.audio_engine import AudioEngine

        def _fake_synth(dur_map):
            def _fn(txt: str, out_wav: Path) -> float:
                dur = dur_map[txt]
                sr = 48000
                n = int(round(dur * sr))
                t = np.arange(n, dtype=np.float32) / sr
                tone = (0.25 * np.sin(2.0 * np.pi * 440.0 * t) * 32767.0).astype(np.int16)
                stereo = np.stack([tone, tone], axis=1)
                with wave.open(str(out_wav), "wb") as wf:
                    wf.setnchannels(2)
                    wf.setsampwidth(2)
                    wf.setframerate(sr)
                    wf.writeframes(stereo.tobytes())
                return dur
            return _fn

        eng = AudioEngine()
        with tempfile.TemporaryDirectory() as td:
            out_w = Path(td) / "climax_sub.wav"
            res = eng.synthesize_sub_beat_track(
                sub_segments=[
                    {"sub_id": "sub1", "start_s": 0.0, "end_s": 1.74, "event_anchor_s": 0.0, "text": "The runner sprints."},
                    {"sub_id": "sub2", "start_s": 2.04, "end_s": 5.94, "event_anchor_s": 3.24, "text": "Towards the box for a dangerous chance."},
                ],
                output_path=out_w,
                beat_duration_s=5.94,
                max_silence_s=0.45,
                max_lead_silence_s=0.25,
                anchor_on_verb=True,
                synth_fn=_fake_synth({
                    "The runner sprints.": 1.10,
                    "Towards the box for a dangerous chance.": 3.22,
                }),
            )
            self.assertLessEqual(float(res["speech_start_s"]), 0.251)
            subs = res["sub_segments"]
            self.assertEqual(len(subs), 2)
            self.assertLessEqual(float(subs[1]["actual_start_s"]) - float(subs[0]["actual_end_s"]), 0.451)
            self.assertLessEqual(float(subs[1]["event_sync_err_s"]), 0.50)


if __name__ == "__main__":
    unittest.main()
