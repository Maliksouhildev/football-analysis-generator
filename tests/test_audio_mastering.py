"""Unit tests for Milestone L4: Football Pronunciation Lexicon, Programmatic Tactical SFX & -14 LUFS Mastering."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from vision_pipeline.audio_mastering import (
    DEFAULT_LEXICON_PATH,
    apply_pronunciation_overrides,
    build_sfx_cue_schedule,
    ensure_tactical_sfx_bank,
    load_pronunciation_lexicon,
    master_audio_wav,
    probe_audio_stream,
    _write_stereo_wav_16bit,
)
from vision_pipeline.director_remotion_builder import _build_subtitles_from_beats


class TestAudioMastering(unittest.TestCase):
    def test_pronunciation_overrides_never_mutate_captions(self) -> None:
        self.assertTrue(DEFAULT_LEXICON_PATH.is_file(), "Missing configs/pronunciation_overrides.json")
        lex = load_pronunciation_lexicon()
        for required in ("Cucurella", "Valverde", "Tchouaméni", "Huijsen", "Diomande", "Güler", "João", "Cancelo"):
            self.assertIn(required, lex)

        original_caption = (
            "If João Cancelo tucks inside, Aurélien Tchouaméni's switch to Marc Cucurella collapses, "
            "just like Valverde, Huijsen, Diomande, and Arda Güler faced earlier."
        )
        caption_copy = str(original_caption)

        tts_text = apply_pronunciation_overrides(original_caption, lexicon=lex)

        # Phonetic replacements applied strictly to TTS string
        self.assertIn("Koo-koo-reh-yah", tts_text)
        self.assertIn("Val-vehr-day", tts_text)
        self.assertIn("Choo-ah-men-ee's", tts_text)
        self.assertIn("How-sen", tts_text)
        self.assertIn("Dee-oh-mahn-day", tts_text)
        self.assertIn("Goo-lair", tts_text)
        self.assertIn("Zhoo-ow", tts_text)
        self.assertIn("Kan-seh-lo", tts_text)

        # Original string & generated Remotion captions MUST retain 100% real football spellings!
        self.assertEqual(original_caption, caption_copy)
        subs = _build_subtitles_from_beats(
            [{"narration_text": original_caption, "timeline_start_sec": 0.0, "audio_duration_sec": 6.0}],
            highlight_vocab={"VALVERDE", "CANCELO"},
        )
        sub_joined = " ".join(w["word"] for w in subs)
        self.assertIn("CUCURELLA", sub_joined)
        self.assertIn("TCHOUAMÉNI'S", sub_joined)
        self.assertIn("VALVERDE", sub_joined)
        self.assertNotIn("KOO-KOO", sub_joined)
        self.assertNotIn("HOW-SEN", sub_joined)

    def test_synthesize_storyboard_audio_uses_phonetics_without_mutating_narration_text(self) -> None:
        from vision_pipeline.tactical_director import synthesize_storyboard_audio

        captured_texts = []

        def _fake_synth(self_eng, text: str, wav_path: Path, **kwargs) -> float:
            captured_texts.append(text)
            t = np.linspace(0, 1.5, 48000, endpoint=False)
            _write_stereo_wav_16bit(Path(wav_path), 0.1 * np.sin(2 * np.pi * 220 * t), sample_rate=48000)
            return 1.5

        with tempfile.TemporaryDirectory() as td:
            sb_p = Path(td) / "sb.json"
            raw_narr = "Aurélien Tchouaméni switches out to Marc Cucurella past João Cancelo."
            sb_p.write_text(json.dumps({"beats": [{"beat_id": "b1", "narration_text": raw_narr}]}), encoding="utf-8")
            with mock.patch("src.rendering.audio_engine.AudioEngine.synthesize_commentary_clip", new=_fake_synth):
                out_sb = synthesize_storyboard_audio(sb_p, Path(td) / "audio")
            self.assertEqual(len(captured_texts), 1)
            self.assertIn("Choo-ah-men-ee", captured_texts[0])
            self.assertIn("Koo-koo-reh-yah", captured_texts[0])
            # Saved storyboard narration_text stays 100% real spelling!
            self.assertEqual(out_sb["beats"][0]["narration_text"], raw_narr)

    def test_programmatic_tactical_sfx_synthesis_and_48khz_stereo_loudnorm_mastering(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sfx_dir = Path(td) / "sfx"
            bank = ensure_tactical_sfx_bank(sfx_dir, force_regenerate=True)
            self.assertTrue({"freeze_whoosh", "spotlight_swell", "rewind_tick", "draw_tick", "tension_riser", "goal_impact"}.issubset(set(bank.keys())))

            expected_durs = {
                "freeze_whoosh": 0.35,
                "spotlight_swell": 0.25,
                "rewind_tick": 0.30,
                "draw_tick": 0.14,
                "tension_riser": 0.90,
                "goal_impact": 0.55,
                "crowd_swell": 1.25,
            }
            for k, p in bank.items():
                self.assertTrue(p.is_file())
                pr = probe_audio_stream(p)
                self.assertEqual(pr["sample_rate"], 48000)
                self.assertEqual(pr["channels"], 2)
                self.assertAlmostEqual(pr["duration_sec"], expected_durs[k], delta=0.03)
                self.assertTrue(pr["zero_clipping"], f"SFX {k} clipped: max={pr['max_volume_db']} dB")

            # Build realistic SFX schedule from synthetic 4-beat payload
            payload = {
                "segments": [
                    {
                        "id": "b_board",
                        "startTime": 0.0,
                        "director_data": {"beatId": "b_board", "beatRole": "board_state_freeze", "freezeFrames": 150},
                    },
                    {
                        "id": "b_loupe",
                        "startTime": 2.0,
                        "director_data": {"beatId": "b_loupe", "beatRole": "loupe_motion", "spotlightLoupe": {"targets": [{"appearAtFrame": 6}]}},
                    },
                    {
                        "id": "b_causal",
                        "startTime": 4.0,
                        "director_data": {
                            "beatId": "b_causal",
                            "beatRole": "causal_freeze",
                            "freezeFrames": 180,
                            "lightBeams": {"beams": [{"appearAtFrame": 9}]},
                            "ghostSimulation": {"defender": {}},
                            "revealSchedule": [{"appear_at_frame": 9}, {"appear_at_frame": 60}],
                        },
                    },
                ]
            }
            cues = build_sfx_cue_schedule(payload, fps=30.0)
            cue_keys = {c["sfx_key"] for c in cues}
            self.assertEqual(cue_keys, {"freeze_whoosh", "spotlight_swell", "rewind_tick"})

            # Synthesize a 6.5s 24kHz mono synthetic voiceover (like raw Kokoro output) and master it!
            sr_in = 24000
            t = np.linspace(0.0, 6.5, int(6.5 * sr_in), endpoint=False)
            voice_sig = 0.12 * np.sin(2.0 * np.pi * 190.0 * t) * (0.6 + 0.4 * np.sin(2.0 * np.pi * 3.0 * t))
            raw_wav = Path(td) / "voice_raw.wav"
            _write_stereo_wav_16bit(raw_wav, voice_sig, sample_rate=sr_in)

            mastered_wav = Path(td) / "voice_mastered.wav"
            master_audio_wav(raw_wav, mastered_wav, sfx_cues=cues, sfx_dir=sfx_dir)
            self.assertTrue(mastered_wav.is_file())

            m_probe = probe_audio_stream(mastered_wav)
            self.assertEqual(m_probe["sample_rate"], 48000)
            self.assertEqual(m_probe["channels"], 2)
            self.assertTrue(m_probe["zero_clipping"], f"Mastered WAV clipped: max={m_probe['max_volume_db']} dB")
            self.assertGreater(m_probe["mean_volume_db"], -25.0)


if __name__ == "__main__":
    unittest.main()
