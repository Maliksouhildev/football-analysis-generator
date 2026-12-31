"""
V5 Prompt 1 Unit & Audit Gate Tests:
  1. Exact sample-accurate WAV silence trimming (>80ms leading/trailing) & duration measurement
  2. Audio-First Beat Sizing (intro, freeze, live, outro): `tts_dur_s + 0.35s` (0.15s lead-in + 0.20s tail),
     never `< tts_dur_s + 0.20s`, zero mid-word WAV cutoffs, zero dead-air voids
  3. Tight Event-to-Voice Anchoring: key action verb lands within ±0.25s of on-screen event,
     and word-level subtitles lock directly to trimmed WAV timestamps
  4. Automated Audit Gate (`audit_payload_audio_sync_and_silence` + `validate_golden_plate_render_gate`):
     (a) zero clipped TTS tails (`audio_end <= beat_end - 0.10s`)
     (b) zero unintended silence gaps > 0.60s (allowing <= 0.80s intentional crowd-roar after goal)
  5. `DirectorBeatView.tsx` supports `audioStartOffsetFrames`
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
    AUDIO_BREATH_TAIL_SEC,
    AUDIO_FIRST_PAD_SEC,
    AUDIO_LEAD_IN_SEC,
    MAX_EDGE_SILENCE_MS,
    compute_action_verb_offset_sec,
    measure_trimmed_wav_duration_sec,
    trim_wav_silence,
)
from vision_pipeline.fullmatch_documentary_builder import (
    align_live_beat_audio_to_event,
    audit_payload_audio_sync_and_silence,
    build_golden_plate_proof_payload,
    compute_audio_first_beat_duration,
    validate_golden_plate_render_gate,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _write_padded_speech_wav(
    path: Path,
    speech_dur_s: float,
    lead_sil_s: float = 0.0,
    tail_sil_s: float = 0.0,
    sr: int = 48000,
    freq: float = 240.0,
) -> Path:
    n_lead = int(round(lead_sil_s * sr))
    n_sp = int(round(speech_dur_s * sr))
    n_tail = int(round(tail_sil_s * sr))
    t = np.linspace(0.0, speech_dur_s, n_sp, endpoint=False)
    speech = 0.35 * np.sin(2.0 * np.pi * freq * t)
    mono = np.concatenate([
        np.zeros(n_lead, dtype=np.float64),
        speech,
        np.zeros(n_tail, dtype=np.float64),
    ])
    stereo = np.stack([mono, mono], axis=1)
    pcm = (np.clip(stereo, -0.99, 0.99) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


class TestV5AudioSyncAndPacing(unittest.TestCase):
    def test_1_trim_wav_silence_trims_edges_over_80ms_accurately(self) -> None:
        self.assertEqual(MAX_EDGE_SILENCE_MS, 80.0)
        with tempfile.TemporaryDirectory() as td:
            wav_p = _write_padded_speech_wav(
                Path(td) / "padded.wav",
                speech_dur_s=2.40,
                lead_sil_s=0.35,
                tail_sil_s=0.45,
            )
            measured = measure_trimmed_wav_duration_sec(wav_p)
            # 2.40s speech + 0.015s kept lead + 0.020s kept tail = ~2.435s (vs 3.20s raw)
            self.assertAlmostEqual(measured, 2.435, delta=0.04)

            res = trim_wav_silence(wav_p)
            self.assertTrue(res["was_trimmed"])
            self.assertAlmostEqual(res["raw_duration_sec"], 3.20, delta=0.01)
            self.assertAlmostEqual(res["duration_sec"], measured, delta=0.01)
            self.assertGreater(res["trimmed_leading_s"], 0.25)
            self.assertGreater(res["trimmed_trailing_s"], 0.35)

            # Short silence (<= 80ms) must NOT be trimmed
            short_p = _write_padded_speech_wav(
                Path(td) / "short_pad.wav",
                speech_dur_s=1.50,
                lead_sil_s=0.05,
                tail_sil_s=0.05,
            )
            res2 = trim_wav_silence(short_p)
            self.assertFalse(res2["was_trimmed"])
            self.assertAlmostEqual(res2["duration_sec"], 1.60, delta=0.01)

    def test_2_audio_first_beat_sizing_and_zero_dead_air_end_to_end(self) -> None:
        self.assertAlmostEqual(AUDIO_LEAD_IN_SEC, 0.15, places=3)
        self.assertAlmostEqual(AUDIO_BREATH_TAIL_SEC, 0.20, places=3)
        self.assertAlmostEqual(AUDIO_FIRST_PAD_SEC, 0.35, places=3)

        dur_fz, lead_fz = compute_audio_first_beat_duration("freeze", 3.50, fallback_dur_s=5.50)
        self.assertAlmostEqual(dur_fz, 3.85, places=3)
        self.assertAlmostEqual(lead_fz, 0.15, places=3)

        dur_out, lead_out = compute_audio_first_beat_duration("outro", 3.20, fallback_dur_s=4.50)
        self.assertAlmostEqual(dur_out, 3.55, places=3)
        self.assertAlmostEqual(lead_out, 0.15, places=3)

        # Build full synthetic payload with real padded WAVs reproducing V4's exact failure modes:
        # - Intro WAV (3.1s speech) longer than include_intro_sec=2.5 (V4 clipped "broke." at 2.46s!)
        # - Freeze 2 WAV (3.3s speech) shorter than freeze_duration_s=5.5 (V4 left 1.8s dead air!)
        # - Climax live beat with 2.2s extra footage after goal (V4 left 2.2s dead air before Outro!)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            vid_p = td_p / "slice.mp4"
            vw = cv2.VideoWriter(str(vid_p), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 180))
            for _ in range(240):
                vw.write(np.full((180, 320, 3), (45, 130, 50), dtype=np.uint8))
            vw.release()

            intro_wav = _write_padded_speech_wav(td_p / "intro.wav", speech_dur_s=3.10, lead_sil_s=0.25, tail_sil_s=0.30)
            b1_wav = _write_padded_speech_wav(td_p / "b1.wav", speech_dur_s=4.80)
            b2_wav = _write_padded_speech_wav(td_p / "b2.wav", speech_dur_s=3.30, lead_sil_s=0.20, tail_sil_s=0.25)
            b3_wav = _write_padded_speech_wav(td_p / "b3.wav", speech_dur_s=4.40, lead_sil_s=0.15, tail_sil_s=0.20)
            outro_wav = _write_padded_speech_wav(td_p / "outro.wav", speech_dur_s=3.00, lead_sil_s=0.20, tail_sil_s=0.25)

            gp_p = td_p / "gp.json"
            gp_p.write_text(
                json.dumps({
                    "attack_team": "AWY",
                    "defend_team": "HOM",
                    "archetypes": [
                        {
                            "archetype_id": "LINE_BREAKING_PASS",
                            "peak_t_s": 12.0,
                            "score": 0.92,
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
                    "t_climax_s": 15.0,
                    "finish_type": "close-range finish",
                    "intro_narration_text": "Watch how the high line broke.",
                    "intro_audio_wav_path": str(intro_wav),
                    "intro_audio_duration_sec": 3.65,
                    "outro_narration_text": "One early release undid the entire high line.",
                    "outro_audio_wav_path": str(outro_wav),
                    "outro_audio_duration_sec": 3.45,
                    "beats": [
                        {
                            "beat_id": "gp_01_live_buildup",
                            "beat_type": "live",
                            "play_start_s": 0.0,
                            "play_end_s": 7.5,
                            "playbackRate": 1.0,
                            "narration_text": "Vance steals the loose pass to launch the counter.",
                            "audio_wav_path": str(b1_wav),
                            "audio_duration_sec": 4.80,
                            "playerTags": [{"track_id": 11, "name": "Marcus Vance", "team": "AWY", "start_frame": 10, "end_frame": 140, "anchor_px": [900, 620]}],
                        },
                        {
                            "beat_id": "gp_02_freeze_cause1",
                            "beat_type": "freeze",
                            "freeze_at_s": 12.0,
                            "play_start_s": 12.0,
                            "play_end_s": 12.0,
                            "freeze_duration_s": 5.5,
                            "playbackRate": 0.0,
                            "archetype_id": "LINE_BREAKING_PASS",
                            "narration_text": "Vance splits the back line, leaving two defenders isolated.",
                            "audio_wav_path": str(b2_wav),
                            "audio_duration_sec": 3.75,
                            "playerTags": [{"track_id": 11, "name": "Marcus Vance", "team": "AWY", "start_frame": 0, "end_frame": 110, "anchor_px": [900, 620]}],
                        },
                        {
                            "beat_id": "gp_03_live_climax",
                            "beat_type": "live",
                            "play_start_s": 12.0,
                            "play_end_s": 21.0,
                            "playbackRate": 1.0,
                            "is_climax_beat": True,
                            "narration_text": "Mercer drives inside and converts the close-range finish.",
                            "audio_wav_path": str(b3_wav),
                            "audio_duration_sec": 4.75,
                            "playerTags": [{"track_id": 9, "name": "Leo Mercer", "team": "AWY", "start_frame": 10, "end_frame": 150, "anchor_px": [1320, 480]}],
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
                include_intro_sec=2.5,
                include_outro_sec=2.8,
                extract_media=False,
                timeline_path=tl_p,
            )

            by_id = {s["id"]: s for s in payload["segments"]}

            # Intro sized Audio-First (~3.135s trimmed + 0.35s = ~3.49s), NOT clipped at 2.5s!
            intro_seg = by_id["gp_00_intro"]
            intro_at = intro_seg["director_data"]["audioTiming"]
            self.assertGreaterEqual(float(intro_seg["duration"]), float(intro_at["tts_dur_s"]) + 0.20)
            self.assertLessEqual(float(intro_at["audio_end_s"]), float(intro_at["beat_end_s"]) - 0.10)

            # Freeze beat sized tightly (~3.335s + 0.35s = ~3.69s), NOT padded to 5.5s with 1.8s dead air!
            fz_seg = by_id["gp_02_freeze_cause1"]
            fz_at = fz_seg["director_data"]["audioTiming"]
            self.assertLess(float(fz_seg["duration"]), 4.10)
            self.assertGreaterEqual(float(fz_seg["duration"]), float(fz_at["tts_dur_s"]) + 0.20)

            # Outro sized tightly (~3.035s + 0.35s = ~3.39s)
            out_seg = by_id["gp_99_outro"]
            out_at = out_seg["director_data"]["audioTiming"]
            self.assertAlmostEqual(float(out_seg["duration"]), float(out_at["tts_dur_s"]) + 0.35, delta=0.06)

            # Audit gate passes with ZERO clipped tails and ZERO unintended silence gaps > 0.60s!
            audit = audit_payload_audio_sync_and_silence(payload)
            self.assertTrue(audit["passed"], f"Audio audit failed: {audit}")
            self.assertGreaterEqual(float(audit["min_tail_margin_s"]), 0.10)
            self.assertLessEqual(float(audit["max_silence_gap_s"]), 0.80)

            # Verify word-level subtitles lock directly to trimmed WAV timestamps for Intro & Freeze
            for sid in ("gp_00_intro", "gp_02_freeze_cause1", "gp_99_outro"):
                at = by_id[sid]["director_data"]["audioTiming"]
                b_subs = [w for w in payload["subtitles"] if w.get("beatId") == sid]
                self.assertGreater(len(b_subs), 0)
                self.assertAlmostEqual(b_subs[0]["startMs"] / 1000.0, float(at["audio_start_s"]), delta=0.05)
                self.assertAlmostEqual(b_subs[-1]["endMs"] / 1000.0, float(at["audio_end_s"]), delta=0.08)

    def test_3_tight_event_to_voice_verb_anchoring_within_250ms(self) -> None:
        # 1) Direct live beat alignment helper
        txt = "Mercer drives inside and converts the close-range finish."
        info = compute_action_verb_offset_sec(txt, tts_dur_s=3.20)
        self.assertIsNotNone(info["verb"])
        aligned = align_live_beat_audio_to_event(
            text=txt,
            tts_dur_s=3.20,
            live_dur_s=6.00,
            event_local_s=2.00,
        )
        self.assertLessEqual(float(aligned["event_sync_err_s"]), 0.25 + 1e-4)

        # 2) Sub-beat verb-anchored synthesis (`anchor_on_verb=True`, `max_silence_s=0.45`)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            engine = AudioEngine()

            def _fake_synth(text: str, out_p: Path) -> float:
                dur = max(0.8, len(text.split()) / 2.35)
                _write_padded_speech_wav(Path(out_p), speech_dur_s=dur, lead_sil_s=0.15, tail_sil_s=0.15)
                return round(dur + 0.30, 3)

            out_wav = td_p / "verb_aligned.wav"
            sub_specs = [
                {
                    "sub_id": "sub1_pre",
                    "start_s": 0.0,
                    "end_s": 4.2,
                    "event_anchor_s": None,
                    "narration_text": "Home circulate patiently across midfield looking for a seam.",
                },
                {
                    "sub_id": "sub2_turnover",
                    "start_s": 4.5,
                    "end_s": 8.5,
                    "event_anchor_s": 5.20,
                    "narration_text": "Bellingham recovers the loose ball and sparks the transition.",
                },
            ]
            res = engine.synthesize_sub_beat_track(
                sub_segments=sub_specs,
                output_path=out_wav,
                beat_duration_s=8.5,
                speed=1.10,
                max_silence_s=0.45,
                synth_fn=_fake_synth,
                anchor_on_verb=True,
            )
            ev_sub = res["sub_segments"][1]
            self.assertEqual(ev_sub["action_verb"], "recovers")
            # Action verb "recovers" MUST land within ±0.25s of event_anchor_s=5.20s!
            self.assertLessEqual(float(ev_sub["event_sync_err_s"]), 0.25 + 1e-3)
            # Internal gap between sub1 and sub2 MUST be <= 0.45s!
            internal_gap = float(res["sub_segments"][1]["actual_start_s"]) - float(res["sub_segments"][0]["actual_end_s"])
            self.assertLessEqual(internal_gap, 0.45 + 1e-3)

    def test_4_audit_gate_rejects_clipped_tail_and_dead_air_void(self) -> None:
        base_payload = {
            "metadata": {"director_mode": "gemini_2.5_flash", "t_climax_s": 10.0, "slice_duration_s": 24.0},
            "subtitles": [{"word": "GOAL", "startMs": 100, "endMs": 400}],
            "segments": [
                {
                    "id": "b1",
                    "startTime": 0.0,
                    "duration": 3.0,
                    "durationInFrames": 90,
                    "director_data": {
                        "beatId": "b1",
                        "beatType": "live",
                        "playbackRate": 1.0,
                        "overlayCount": 1,
                        "freezeFrames": 0,
                        "resumeFrames": 90,
                        "audioTiming": {
                            "beat_start_s": 0.0,
                            "beat_end_s": 3.0,
                            "audio_start_s": 0.15,
                            "audio_end_s": 2.96,  # Only 0.04s margin < 0.10s -> CLIPPED!
                            "tts_dur_s": 2.81,
                            "is_climax_crowd_moment": False,
                        },
                    },
                },
                {
                    "id": "b2",
                    "startTime": 3.0,
                    "duration": 5.0,
                    "durationInFrames": 150,
                    "director_data": {
                        "beatId": "b2",
                        "beatType": "live",
                        "playbackRate": 1.0,
                        "overlayCount": 1,
                        "freezeFrames": 0,
                        "resumeFrames": 150,
                        "audioTiming": {
                            "beat_start_s": 3.0,
                            "beat_end_s": 8.0,
                            "audio_start_s": 4.20,  # 1.24s dead-air gap > 0.60s!
                            "audio_end_s": 7.60,
                            "tts_dur_s": 3.40,
                            "is_climax_crowd_moment": False,
                        },
                    },
                },
            ],
        }
        audit = audit_payload_audio_sync_and_silence(base_payload)
        self.assertFalse(audit["passed"])
        joined = " | ".join(audit["errors"])
        self.assertIn("clipped TTS tail", joined)
        self.assertIn("silence gap", joined)

        with self.assertRaises(RuntimeError) as ctx:
            validate_golden_plate_render_gate(base_payload, fps=30.0)
        self.assertIn("AudioSyncGate failed", str(ctx.exception))

    def test_5_director_beat_view_supports_audio_start_offset_frames(self) -> None:
        tsx = (REPO_ROOT / "src" / "rendering" / "remotion" / "components" / "DirectorBeatView.tsx").read_text(encoding="utf-8")
        self.assertIn("audioStartOffsetFrames?: number", tsx)
        self.assertIn("<Sequence from={audioOffsetF}>", tsx)


if __name__ == "__main__":
    unittest.main()
