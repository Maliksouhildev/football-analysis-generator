"""
Unit tests for Sync, Cadence, Zero-Overlap Audio, Strict Rest-Defense & Anti-Because-Spam (v3):
  1. Sub-beat event alignment (±0.8s of t_turnover_s, max_internal_silence_s <= 1.2s, zero premature turnover mentions)
  2. Strict atempo cap <= 1.15x (`compute_safe_voice_atempo` + FFmpeg filter check + zero-overlap `atrim`)
  3. Outro +0.55s safety tail padding (`OUTRO_TAIL_PAD_SEC`) & `beatId`/`beatEndMs` stamped on every subtitle word
  4. Universal `_compute_rest_defense_ratio()` & `REST_DEFENSE` archetype: 7v7 midfield buildup NOT flagged as exposed
  5. Natural analyst voice: `count("because") <= 1` (`find_because_spam_violations`) while accepting natural causal syntax
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
import wave

import cv2
import numpy as np

from src.rendering.audio_engine import AudioEngine
from vision_pipeline.audio_mastering import (
    MAX_VOICE_ATEMPO,
    _build_ffmpeg_sfx_loudnorm_filter,
    compute_safe_voice_atempo,
    master_audio_wav,
    probe_audio_stream,
)
from vision_pipeline.fullmatch_documentary_builder import (
    OUTRO_TAIL_PAD_SEC,
    _append_kinetic_subtitle_words,
    build_golden_plate_proof_payload,
)
from vision_pipeline.tactical_archetypes import _compute_rest_defense_ratio
from vision_pipeline.tactical_director import (
    compute_max_words_for_duration,
    find_because_spam_violations,
    find_play_by_play_violations,
    generate_golden_plate_director_script,
    validate_golden_plate_director_script,
)


def _write_tone_wav(path: Path, dur_sec: float, sr: int = 48000, freq: float = 220.0) -> Path:
    n = int(round(dur_sec * sr))
    t = np.linspace(0.0, dur_sec, n, endpoint=False)
    sig = (0.3 * np.sin(2.0 * np.pi * freq * t)).astype(np.float64)
    stereo = np.stack([sig, sig], axis=1)
    pcm = (np.clip(stereo, -0.99, 0.99) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


class TestSyncCadenceAndLogicV3(unittest.TestCase):
    # 1) Sub-beat event alignment (±0.8s) + <= 1.2s max silence + sub-segment caption anchoring
    def test_1_sub_beat_event_alignment_and_silence_budget(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            engine = AudioEngine()

            # Mock Kokoro synthesis to produce deterministic 48kHz stereo WAVs proportional to word count (~2.35 wps)
            def _fake_synth(text: str, out_p: Path) -> float:
                words = max(1, len(text.split()))
                dur = words / 2.35
                _write_tone_wav(Path(out_p), dur)
                return round(dur, 3)

            out_wav = td_p / "gp_01_live.wav"
            sub_specs = [
                {
                    "sub_id": "gp_01_sub1_pre_event",
                    "start_s": 0.0,
                    "end_s": 8.5,
                    "event_anchor_s": None,
                    "narration_text": "Level late in the second half, Home FC probe across midfield searching for an opening.",
                },
                {
                    "sub_id": "gp_01_sub2_event_action",
                    "start_s": 8.7,
                    "end_s": 15.8,
                    "event_anchor_s": 9.0,
                    "narration_text": "At the touchline, Max Passer steps across the square pass, trapping Home FC out of shape.",
                },
            ]
            res = engine.synthesize_sub_beat_track(
                sub_segments=sub_specs,
                output_path=out_wav,
                beat_duration_s=15.8,
                speed=1.10,
                max_silence_s=1.2,
                synth_fn=_fake_synth,
            )
            self.assertTrue(out_wav.is_file())
            self.assertLessEqual(res["max_internal_silence_s"], 1.2 + 1e-3)
            self.assertEqual(len(res["sub_segments"]), 2)
            ev_sub = res["sub_segments"][1]
            # Event narration MUST start within ±0.8s of the 9.0s turnover!
            self.assertLessEqual(abs(float(ev_sub["actual_start_s"]) - 9.0), 0.8 + 1e-3)
            # Total WAV must never exceed beat duration
            self.assertLessEqual(float(res["duration_sec"]), 15.8 + 0.05)

    # 2) Strict atempo <= 1.15x cap + zero-overlap audio trim (`atrim`)
    def test_2_atempo_strictly_capped_at_1_15_and_zero_overlap_trim(self) -> None:
        self.assertEqual(MAX_VOICE_ATEMPO, 1.15)
        self.assertEqual(compute_safe_voice_atempo(4.0, 5.0), 1.0)
        self.assertAlmostEqual(compute_safe_voice_atempo(5.5, 5.0), 1.10, places=3)
        # Even if input WAV is 1.8x longer than slot, atempo MUST NEVER exceed 1.15x!
        self.assertEqual(compute_safe_voice_atempo(9.0, 5.0), 1.15)

        fc = _build_ffmpeg_sfx_loudnorm_filter(
            sfx_inputs=[],
            voice_atempo=1.75,  # caller passes excessive speed -> filter MUST still clamp to 1.15!
            trim_max_sec=4.80,
        )
        self.assertIn("atempo=1.1500", fc)
        self.assertNotIn("atempo=1.45", fc)
        self.assertIn("atrim=0:4.8000", fc)
        self.assertIn("afade=t=out:", fc)

        # Verify actual mastered WAV duration strictly respects trim_max_sec (zero overlap!)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            in_wav = _write_tone_wav(td_p / "long.wav", 6.2)
            out_wav = td_p / "mastered.wav"
            master_audio_wav(in_wav, out_wav, sfx_cues=[], target_max_duration_sec=4.50)
            pr = probe_audio_stream(out_wav)
            self.assertLessEqual(float(pr["duration_sec"]), 4.55)

    # 3) Outro safety tail padding (`OUTRO_TAIL_PAD_SEC >= 0.35s`: 0.15s lead-in + 0.20s breath tail) & beatId/beatEndMs subtitle boundary stamps
    def test_3_outro_tail_safety_and_subtitle_beat_boundaries(self) -> None:
        self.assertGreaterEqual(OUTRO_TAIL_PAD_SEC, 0.35)
        subs: list = []
        _append_kinetic_subtitle_words(
            subs,
            "One sharp pass broke the line.",
            start_sec=10.0,
            span_sec=2.0,
            beat_id="gp_02_freeze_cause1",
            beat_end_ms=12500,
        )
        self.assertGreaterEqual(len(subs), 5)
        for w in subs:
            self.assertEqual(w["beatId"], "gp_02_freeze_cause1")
            self.assertEqual(w["beatEndMs"], 12500)
            self.assertLessEqual(w["endMs"], 12500)

        # Build a synthetic proof payload with outro_audio_duration_sec=3.6 -> outro duration MUST be >= 4.15s!
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            vid_p = td_p / "slice.mp4"
            vw = cv2.VideoWriter(str(vid_p), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 180))
            for _ in range(240):
                vw.write(np.full((180, 320, 3), (45, 130, 50), dtype=np.uint8))
            vw.release()

            gp_p = td_p / "gp.json"
            gp_p.write_text(
                json.dumps({
                    "attack_team": "AWY",
                    "defend_team": "HOM",
                    "archetypes": [
                        {
                            "archetype_id": "LINE_BREAKING_PASS",
                            "peak_t_s": 12.0,
                            "score": 0.90,
                            "involved_players": [
                                {"track_id": 11, "name": "Marcus Vance", "team": "AWY", "px": [900, 620], "x_m": 64.0, "y_m": 32.0},
                                {"track_id": 9, "name": "Leo Mercer", "team": "AWY", "px": [1320, 480], "x_m": 82.0, "y_m": 24.0},
                            ],
                            "overlay_spec": {"type": "line_breaking_pass", "coords_m": [[64.0, 32.0], [82.0, 24.0]]},
                        }
                    ],
                }),
                encoding="utf-8",
            )
            sc_p = td_p / "script.json"
            sc_p.write_text(
                json.dumps({
                    "director_mode": "gemini_2.5_flash",
                    "t_climax_s": 20.0,
                    "finish_type": "close-range finish",
                    "outro_audio_duration_sec": 3.60,
                    "outro_narration_text": "One early release undid the entire high line.",
                    "beats": [
                        {
                            "beat_id": "gp_01_live_buildup",
                            "beat_type": "live",
                            "play_start_s": 0.0,
                            "play_end_s": 12.0,
                            "playbackRate": 1.0,
                            "narration_text": "Home probe across midfield. Away jump the square ball to launch the break.",
                            "sub_segments": [
                                {"sub_id": "s1", "actual_start_s": 0.0, "actual_end_s": 5.5, "narration_text": "Home probe across midfield."},
                                {"sub_id": "s2", "actual_start_s": 6.4, "actual_end_s": 11.4, "narration_text": "Away jump the square ball to launch the break."},
                            ],
                            "playerTags": [{"track_id": 11, "name": "Marcus Vance", "team": "AWY", "start_frame": 180, "end_frame": 340, "anchor_px": [900, 620]}],
                        },
                        {
                            "beat_id": "gp_02_freeze_cause1",
                            "beat_type": "freeze",
                            "freeze_at_s": 12.0,
                            "play_start_s": 12.0,
                            "play_end_s": 12.0,
                            "freeze_duration_s": 5.0,
                            "playbackRate": 0.0,
                            "archetype_id": "LINE_BREAKING_PASS",
                            "narration_text": "Vance releases early, forcing the center-back into a tough choice.",
                            "playerTags": [{"track_id": 11, "name": "Marcus Vance", "team": "AWY", "start_frame": 0, "end_frame": 150, "anchor_px": [900, 620]}],
                        },
                        {
                            "beat_id": "gp_03_live_climax",
                            "beat_type": "live",
                            "play_start_s": 12.0,
                            "play_end_s": 24.0,
                            "playbackRate": 1.0,
                            "is_climax_beat": True,
                            "narration_text": "Mercer outpaces the line and converts the close-range finish.",
                            "playerTags": [{"track_id": 9, "name": "Leo Mercer", "team": "AWY", "start_frame": 20, "end_frame": 300, "anchor_px": [1320, 480]}],
                        },
                    ],
                }),
                encoding="utf-8",
            )
            tl_p = td_p / "tl.json"
            tl_p.write_text(
                json.dumps({
                    "metadata": {"fps": 30.0},
                    "keyframes_1hz": [
                        {
                            "sec": 12.0,
                            "players": [
                                {"track_id": 11, "name": "Marcus Vance", "team": "AWY", "bbox": [880, 540, 920, 620]},
                                {"track_id": 9, "name": "Leo Mercer", "team": "AWY", "bbox": [1300, 400, 1340, 480]},
                                {"track_id": 21, "name": "Sam Tired", "team": "HOM", "bbox": [1100, 460, 1140, 540]},
                                {"track_id": 22, "name": "Dan Cover", "team": "HOM", "bbox": [1130, 580, 1170, 660]},
                            ],
                        }
                    ],
                }),
                encoding="utf-8",
            )
            payload = build_golden_plate_proof_payload(
                director_script_path=sc_p,
                golden_plate_path=gp_p,
                slice_video_path=vid_p,
                run_dir=td_p,
                docker_renders_dir=td_p,
                include_intro_sec=2.4,
                include_outro_sec=3.0,
                extract_media=False,
                timeline_path=tl_p,
            )
            outro_seg = next(s for s in payload["segments"] if s["id"] == "gp_99_outro")
            self.assertGreaterEqual(float(outro_seg["duration"]), 3.60 + OUTRO_TAIL_PAD_SEC - 0.05)

            # Verify sub-segment 2 words start AFTER cursor(2.4s) + 6.4s = 8.8s (NOT dumped at 2.4s!)
            away_words = [w for w in payload["subtitles"] if w["word"].lower() == "away"]
            self.assertTrue(away_words, "Expected 'Away' subtitle word from sub-segment 2")
            self.assertGreaterEqual(away_words[0]["startMs"], 8700)
            # Every subtitle word must carry beatId and beatEndMs for zero bleed across cuts
            for w in payload["subtitles"]:
                self.assertIn("beatId", w)
                self.assertIn("beatEndMs", w)

    # 4) Universal `_compute_rest_defense_ratio()` & `REST_DEFENSE`: 7v7 midfield NOT flagged as exposed!
    def test_4_midfield_7v7_not_flagged_as_exposed_rest_defense(self) -> None:
        # Case A: Midfield buildup (ball at 48m <= 55m, def_line at 34m <= 42m, 7v7)
        midfield_frames = [
            {
                "sec": float(t),
                "ball": {"x_m": 48.0, "y_m": 34.0},
                "players": (
                    [{"track_id": i, "team": "AWA", "is_gk": False, "x_m": 32.0 + i * 2.0, "y_m": 10.0 + i * 7.0} for i in range(1, 8)]
                    + [{"track_id": 10 + i, "team": "HOM", "is_gk": False, "x_m": 35.0 + i * 2.0, "y_m": 12.0 + i * 7.0} for i in range(1, 8)]
                ),
            }
            for t in range(6)
        ]
        rd_mid = _compute_rest_defense_ratio(midfield_frames, attack_team="AWA", defend_team="HOM")
        self.assertFalse(rd_mid["is_exposed"], f"7v7 midfield buildup MUST NOT be exposed: {rd_mid}")
        self.assertEqual(rd_mid["status"], "MIDFIELD_BUILDUP")

        # Case B: Ball just past halfway (60m), but attacking team STILL has 7 players strictly behind x_ball - 5m (55m) vs 7 opponents
        crowded_7v7_frames = [
            {
                "sec": float(t),
                "ball": {"x_m": 60.0, "y_m": 34.0},
                "players": (
                    [{"track_id": i, "team": "AWA", "is_gk": False, "x_m": 42.0 + i * 1.5, "y_m": 10.0 + i * 7.0} for i in range(1, 8)]
                    + [{"track_id": 10 + i, "team": "HOM", "is_gk": False, "x_m": 45.0 + i * 1.5, "y_m": 12.0 + i * 7.0} for i in range(1, 8)]
                ),
            }
            for t in range(6)
        ]
        rd_7v7 = _compute_rest_defense_ratio(crowded_7v7_frames, attack_team="AWA", defend_team="HOM")
        self.assertFalse(rd_7v7["is_exposed"], f"7v7 behind ball MUST NOT be flagged as exposed rest defense: {rd_7v7}")

        # Case C: Genuine attacking-phase rest defense exposure (ball at 74m, only 2 AWA defenders < 69m vs 3 HOM outlets < 74m)
        exposed_frames = [
            {
                "sec": 5.0,
                "ball": {"x_m": 74.0, "y_m": 34.0},
                "players": [
                    {"track_id": 1, "team": "AWA", "is_gk": False, "x_m": 50.0, "y_m": 25.0},
                    {"track_id": 2, "team": "AWA", "is_gk": False, "x_m": 52.0, "y_m": 44.0},
                    {"track_id": 3, "team": "AWA", "is_gk": False, "x_m": 82.0, "y_m": 30.0},
                    {"track_id": 4, "team": "HOM", "is_gk": False, "x_m": 56.0, "y_m": 22.0},
                    {"track_id": 5, "team": "HOM", "is_gk": False, "x_m": 60.0, "y_m": 36.0},
                    {"track_id": 6, "team": "HOM", "is_gk": False, "x_m": 64.0, "y_m": 48.0},
                ],
            }
        ]
        rd_exp = _compute_rest_defense_ratio(exposed_frames, attack_team="AWA", defend_team="HOM")
        self.assertTrue(rd_exp["is_exposed"], f"2v3 attacking-phase exposure MUST be flagged: {rd_exp}")
        self.assertEqual(rd_exp["ratio_str"], "2v3")

    # 5) Natural Analyst Voice: forbid `count("because") > 1` while accepting natural causal syntax
    def test_5_forbids_because_spam_and_accepts_natural_causal_prose(self) -> None:
        self.assertEqual(compute_max_words_for_duration(5.0), 11)

        # Natural causal phrasing WITHOUT repeating "because" passes play-by-play check!
        natural_beats = [
            "At 1-1 late on, Home FC push up — leaving space behind midfield.",
            "Max Passer releases early: the high line forces Sam Tired into a two-way dilemma.",
            "Fresh legs widen the gap, trapping the cover defender outside the box.",
            "One sharp touch opens the far-post corridor for the winner.",
        ]
        for txt in natural_beats:
            self.assertEqual(find_play_by_play_violations(txt), [], f"Should accept natural causal line: {txt}")
        self.assertEqual(find_because_spam_violations(natural_beats, max_allowed=1), [])

        # Repeating "because" >= 2 times across a chapter MUST be rejected!
        spam_beats = [
            "Home FC push high because the match is tied.",
            "Max Passer releases early because the line sits flat.",
            "Alex Fresh scores because the lane is open.",
        ]
        v = find_because_spam_violations(spam_beats, max_allowed=1)
        self.assertEqual(len(v), 1)
        self.assertIn("because_spam", v[0])

        # And validate_golden_plate_director_script enforces it end-to-end
        bad_script = {
            "director_mode": "gemini_2.5_flash",
            "t_climax_s": 20.0,
            "beats": [
                {"beat_id": "b1", "beat_type": "live", "play_start_s": 0.0, "play_end_s": 12.0, "playbackRate": 1.0, "narration_text": "Home push high because it is level late on."},
                {"beat_id": "b2", "beat_type": "freeze", "freeze_at_s": 12.0, "play_start_s": 12.0, "play_end_s": 12.0, "freeze_duration_s": 5.0, "playbackRate": 0.0, "narration_text": "He passes early because the line is flat."},
                {"beat_id": "b3", "beat_type": "live", "play_start_s": 12.0, "play_end_s": 24.0, "playbackRate": 1.0, "is_climax_beat": True, "narration_text": "The striker arrives cleanly for the tap-in."},
            ],
        }
        errs = validate_golden_plate_director_script(bad_script)
        self.assertTrue(any("because_spam" in e for e in errs), errs)


if __name__ == "__main__":
    unittest.main()
