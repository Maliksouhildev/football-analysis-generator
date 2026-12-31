"""
src/rendering/audio_engine.py
Kokoro TTS Audio Engine & Synchronized Broadcast Commentary Synthesizer.

Synthesizes high-fidelity British football commentary (bm_george) via the Kokoro
REST container on port 8880, aligns spoken commentary chunks across match event timestamps,
mixes and normalizes audio to EBU R128 (-14 LUFS) broadcast loudness, and exports
base64 payloads for Remotion composition playback.
"""

from __future__ import annotations

import base64
import json
import logging
import math
import os
import re
import shutil
import subprocess
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

# Ensure FFmpeg/FFprobe binaries are available in PATH (portable env var + standard Windows install dir)
for _p in filter(
    None,
    [
        os.environ.get("FFMPEG_BIN_DIR"),
        r"C:\ffmpeg\bin",
    ],
):
    if os.path.isdir(_p) and _p not in os.environ.get("PATH", ""):
        os.environ["PATH"] = _p + os.pathsep + os.environ.get("PATH", "")

logger = logging.getLogger("rendering.audio_engine")

DEFAULT_KOKORO_ENDPOINT = os.getenv("KOKORO_TTS_ENDPOINT", "http://127.0.0.1:8880/v1/audio/speech")
DEFAULT_VOICE = os.getenv("COMMENTARY_VOICE", "bm_george")
DEFAULT_KOKORO_SPEED = float(os.getenv("COMMENTARY_SPEED", "1.15"))


class AudioEngine:
    """Manages commentary voiceover synthesis and timeline audio alignment."""

    def __init__(
        self,
        endpoint: str = DEFAULT_KOKORO_ENDPOINT,
        voice: str = DEFAULT_VOICE,
        speed: float = DEFAULT_KOKORO_SPEED,
        timeout: float = 60.0,
        strict_kokoro: bool = True,
    ):
        self.endpoint = endpoint
        self.voice = voice
        self.speed = float(speed)
        self.timeout = float(timeout)
        self.strict_kokoro = bool(strict_kokoro)
        self.last_tts_engine: str = "kokoro"

    @staticmethod
    def normalize_for_tts(text: str) -> str:
        """
        Phonetic normalization for natural TTS vocalization:
        1. 2v1 / 3v1 / 3v2 -> 'two versus one' / 'three versus one' / 'three versus two'
        2. Expands all positional abbreviations: RB, LB, CB, CDM, RW, LW -> spoken equivalents
        3. Words in ALL-CAPS (e.g. VACATED, ZONE, FREEZE) -> lowercase (prevents spelling out)
        """
        if not text:
            return ""

        num_map = {
            "1": "one", "2": "two", "3": "three", "4": "four", "5": "five",
            "6": "six", "7": "seven", "8": "eight", "9": "nine", "10": "ten",
            "11": "eleven",
        }

        def repl_v(m):
            n1 = num_map.get(m.group(1), m.group(1))
            n2 = num_map.get(m.group(2), m.group(2))
            return f"{n1} versus {n2}"

        # 1. Convert 2v1 / 3v1 / 3v2 numerical matchups
        res = re.sub(r'(\d+)\s*(?:v|vs\.?|versus)\s*(\d+)', repl_v, text, flags=re.IGNORECASE)

        # 2. Expand all positional abbreviations and metrics
        abbr_map = [
            (r'\bCDM\b', 'central defensive midfielder'),
            (r'\bCB\b', 'center back'),
            (r'\bRB\b', 'right back'),
            (r'\bLB\b', 'left back'),
            (r'\bRW\b', 'right wing'),
            (r'\bLW\b', 'left wing'),
            (r'\bCAM\b', 'attacking midfielder'),
            (r'\bCM\b', 'central midfielder'),
            (r'\bGK\b', 'goalkeeper'),
            (r'\bST\b', 'striker'),
            (r'\b(?:xG|XG)\b', 'expected goals'),
        ]
        for pat, repl in abbr_map:
            res = re.sub(pat, repl, res)

        # 3. Phonetic pronunciation overrides for broadcast commentary (UCL)
        phonetic_map = [
            (r'\bTchouam[eé]ni\b', 'Choo-ah-meh-nee'),
            (r'\bValverde\b', 'Val-vair-day'),
            (r'\bSoul[eé]\b', 'Soo-leh'),
            (r'\bKoulierakis\b', 'Koo-lyeh-rah-kees'),
            (r'\bNdicka\b', 'En-dee-kah'),
            (r'\bG[uü]ler\b', 'Goo-lair'),
            (r'\bZone\s*14\b', 'zone fourteen'),
            (r'\bzone\s*14\b', 'zone fourteen'),
            (r'\bEsp[ií]\b', 'Es-pee'),
        ]
        for pat, repl in phonetic_map:
            res = re.sub(pat, repl, res, flags=re.IGNORECASE)

        # 4. Lowercase any ALL-CAPS words (2+ letters) so Kokoro TTS never spells words out
        def repl_caps(m):
            return m.group(0).lower()

        res = re.sub(r'\b[A-Z]{2,}\b', repl_caps, res)
        return res

    @staticmethod
    def _strip_cue_tags_inline(raw_text: str) -> str:
        """
        Strips bracketed visual cue tags like `[candidate_passes]`, `[highlight:Player]`,
        `[stat_card:Player]` without importing `src.rendering.tactical_narrator` / `pydantic`.
        """
        if not raw_text or not isinstance(raw_text, str):
            return ""
        tag_pat = re.compile(r"\[([a-zA-Z0-9_]+)(?::([^\]]+))?\]")

        def _repl(m: re.Match[str]) -> str:
            tag_type = (m.group(1) or "").lower()
            val = (m.group(2) or "").strip()
            if tag_type == "highlight" and val:
                return val
            return ""

        return tag_pat.sub(_repl, raw_text)

    @staticmethod
    def clean_commentary_text(raw_text: str) -> str:
        """
        Formats text for natural Kokoro vocal cadence without importing `tactical_narrator`/`pydantic`.
        Ensures continuous, stutter-free narration without awkward mid-sentence pauses or ellipses.
        """
        raw_clean = AudioEngine._strip_cue_tags_inline(raw_text)
        norm = AudioEngine.normalize_for_tts(raw_clean)
        # Strip ellipses, dashes, or multi-dots that cause awkward 0.5s pauses/stutters mid-sentence
        text = re.sub(r'\.{2,}', '.', norm)
        text = re.sub(r'…', '.', text)
        text = re.sub(r'\s*--+\s*', ', ', text)
        text = re.sub(r'\bthird\s*-\s*man\b', 'third man', text, flags=re.IGNORECASE)
        text = re.sub(r'\s*;\s*', ', ', text)
        text = re.sub(r'[\r\n]+', ' ', text)
        text = re.sub(r'\.\s*\.', '.', text)
        text = re.sub(r'\s+([.,!?;:])', r'\1', text)
        text = re.sub(r'\s{2,}', ' ', text).strip()
        return text

    def synthesize_speech(
        self,
        text: str,
        voice: Optional[str] = None,
        speed: Optional[float] = None,
        response_format: str = "mp3",
    ) -> bytes:
        """
        Synthesizes commentary text to audio bytes using Kokoro TTS container.
        """
        cleaned = self.clean_commentary_text(text)
        if not cleaned:
            raise ValueError("Cannot synthesize empty commentary text.")

        payload = {
            "model": "kokoro",
            "input": cleaned,
            "voice": voice or self.voice,
            "speed": float(speed or self.speed),
            "response_format": response_format,
        }

        req = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"Kokoro TTS returned HTTP {resp.status}")
                return resp.read()
        except Exception as exc:
            logger.warning(f"Kokoro TTS synthesis failed ({exc}).")
            raise

    @staticmethod
    def get_audio_duration(file_path: Union[str, Path]) -> float:
        """Measures exact duration in seconds of an audio file using wave/ffprobe."""
        p = Path(file_path)
        if p.suffix.lower() == ".wav" and p.is_file():
            try:
                import wave
                with wave.open(str(p), "rb") as wf:
                    frames = wf.getnframes()
                    rate = wf.getframerate()
                    if rate > 0 and frames > 0:
                        return frames / float(rate)
            except Exception:
                pass
        try:
            out = subprocess.check_output(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(file_path)],
                stderr=subprocess.DEVNULL,
                timeout=5.0,
            ).decode().strip()
            val = float(out)
            return val if val > 0 else 3.0
        except Exception:
            return 3.0

    def _generate_fallback_wav(self, text: str, output_path: Path) -> None:
        """Generates spoken commentary audio via Windows SAPI, or silent broadcast fallback."""
        try:
            safe_text = text.replace("'", "''")
            out_p_str = str(output_path).replace('\\', '\\\\')
            ps_code = f"Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; $s.SelectVoice('Microsoft David Desktop'); $s.Rate = 0; $s.SetOutputToWaveFile('{out_p_str}'); $s.Speak('{safe_text}'); $s.Dispose();"
            subprocess.run(["powershell", "-NoProfile", "-Command", ps_code], check=True, timeout=15)
            temp_sapi = output_path.with_name(f"_sapi_{output_path.name}")
            if output_path.exists():
                output_path.rename(temp_sapi)
                subprocess.run([
                    "ffmpeg", "-y", "-i", str(temp_sapi),
                    "-af", "adelay=100|100,apad=pad_dur=0.10",
                    "-ar", "48000", "-ac", "2", str(output_path)
                ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10)
                if temp_sapi.exists():
                    temp_sapi.unlink(missing_ok=True)
                return
        except Exception as e:
            logger.warning(f"SAPI voice synthesis notice ({e}), falling back to tone/silence.")

        words = len(text.split())
        duration_sec = max(2.5, words / 2.6)
        cmd = [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo",
            "-t", f"{duration_sec:.2f}",
            "-ar", "48000",
            "-ac", "2",
            str(output_path),
        ]
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10.0)
        except Exception as exc:
            logger.error(f"Failed to generate fallback audio via ffmpeg: {exc}, writing pure WAV fallback")
            try:
                import wave
                with wave.open(str(output_path), "wb") as wf:
                    wf.setnchannels(2)
                    wf.setsampwidth(2)
                    wf.setframerate(48000)
                    wf.writeframes(b"\x00" * int(48000 * 2 * 2 * duration_sec))
            except Exception as we:
                logger.error(f"Failed to write pure WAV fallback: {we}")

    def synthesize_commentary_clip(
        self,
        text: str,
        output_path: Union[str, Path],
        voice: Optional[str] = None,
        speed: Optional[float] = None,
        response_format: Optional[str] = None,
        strict_kokoro: Optional[bool] = None,
    ) -> float:
        """
        Synthesizes commentary text to an audio file via Kokoro TTS and returns its exact duration in seconds.
        When `strict_kokoro=True` (default), raises `RuntimeError` if Kokoro fails instead of
        silently falling back to robotic Windows SAPI.
        """
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        is_wav = out_p.suffix.lower() == ".wav"
        fmt = response_format or ("wav" if is_wav else "mp3")
        enforce_kokoro = self.strict_kokoro if strict_kokoro is None else bool(strict_kokoro)

        try:
            audio_bytes = self.synthesize_speech(text, voice=voice, speed=speed, response_format=fmt)
            with open(out_p, "wb") as f:
                f.write(audio_bytes)
            self.last_tts_engine = "kokoro"

            # If target is WAV, ensure standard broadcast 48kHz stereo WAV encoding
            # and trim leading/trailing silence > 80ms for sample-accurate beat sizing
            if is_wav:
                temp_src = out_p.with_name(f"_tmp_{out_p.name}")
                if out_p.exists():
                    out_p.rename(temp_src)
                    cmd = [
                        "ffmpeg", "-y", "-i", str(temp_src),
                        "-ar", "48000", "-ac", "2",
                        str(out_p),
                    ]
                    try:
                        subprocess.run(
                            cmd,
                            check=True,
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            timeout=10.0,
                        )
                    except Exception as fe:
                        logger.warning(f"Direct resample failed ({fe}), keeping original audio bytes.")
                        if temp_src.exists() and not out_p.exists():
                            temp_src.rename(out_p)
                    finally:
                        if temp_src.exists():
                            if not out_p.exists():
                                temp_src.rename(out_p)
                            else:
                                temp_src.unlink()
                try:
                    from vision_pipeline.audio_mastering import trim_wav_silence
                    trim_res = trim_wav_silence(out_p)
                    if float(trim_res.get("duration_sec") or 0.0) > 0.0:
                        return float(trim_res["duration_sec"])
                except Exception as te:
                    logger.warning(f"WAV silence trim notice ({te}); using raw duration.")
        except Exception as e:
            if enforce_kokoro:
                self.last_tts_engine = "kokoro_error"
                raise RuntimeError(
                    f"Kokoro TTS synthesis failed at {self.endpoint} (strict_kokoro=True; SAPI fallback banned): {e}"
                ) from e
            logger.warning(f"Synthesis failed ({e}). Generating broadcast fallback audio for: '{text[:40]}...'")
            self.last_tts_engine = "sapi_fallback"
            self._generate_fallback_wav(text, out_p)

        return self.get_audio_duration(out_p)

    def synthesize_sub_beat_track(
        self,
        sub_segments: List[Dict[str, Any]],
        output_path: Union[str, Path],
        beat_duration_s: float,
        voice: Optional[str] = None,
        speed: Optional[float] = None,
        max_silence_s: float = 0.45,
        max_lead_silence_s: Optional[float] = None,
        synth_fn: Optional[Any] = None,
        anchor_on_verb: bool = False,
    ) -> Dict[str, Any]:
        """
        Synthesizes time-anchored sub-segments of a live build-up beat and stitches them
        into ONE sample-accurate 48kHz stereo WAV:
          - Trims leading/trailing silence > 80ms from every sub-segment WAV.
          - When `anchor_on_verb=True`, aligns each event-anchored sub-segment so its key
            action verb lands within `±0.25s` of `event_anchor_s`.
          - NEVER hard-cuts a sub-segment WAV mid-word; shifts adjacent starts cleanly and
            enforces `<= max_silence_s` internal silence gaps.
        """
        import numpy as np
        import wave
        from vision_pipeline.audio_mastering import (
            compute_action_verb_offset_sec,
            trim_wav_silence,
        )

        sr = 48000
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        eff_speed = max(1.05, min(1.12, float(speed if speed is not None else self.speed)))
        eff_beat_dur = max(0.5, float(beat_duration_s))

        raw_clips: List[Tuple[Dict[str, Any], np.ndarray, float, Dict[str, Any]]] = []
        for idx, sub in enumerate(sub_segments or []):
            sub_txt = str(sub.get("tts_text") or sub.get("text") or sub.get("narration_text") or "").strip()
            disp_txt = str(sub.get("text") or sub.get("narration_text") or sub_txt).strip()
            if not sub_txt:
                continue
            sub_wav = out_p.with_name(f"_sub_{idx}_{out_p.name}")
            if synth_fn is not None:
                dur = float(synth_fn(sub_txt, sub_wav))
            else:
                dur = float(self.synthesize_commentary_clip(sub_txt, sub_wav, voice=voice, speed=eff_speed, response_format="wav"))
            try:
                trim_wav_silence(sub_wav)
            except Exception:
                pass
            # Read 48kHz stereo int16 PCM samples
            arr = self._read_pcm48k_stereo(sub_wav, sr=sr)
            sub_wav.unlink(missing_ok=True)
            actual_dur = len(arr) / float(sr) if len(arr) > 0 else max(0.2, dur)
            verb_info = compute_action_verb_offset_sec(disp_txt, actual_dur)
            raw_clips.append((dict(sub), arr, actual_dur, verb_info))

        if not raw_clips:
            self._generate_fallback_wav(" ", out_p)
            return {"wav_path": str(out_p), "duration_sec": 0.0, "max_internal_silence_s": 0.0, "sub_segments": []}

        # Compute non-overlapping, event-anchored start times without EVER truncating a WAV mid-word
        placements: List[List[float]] = []
        for sub, _arr, dur, verb_info in raw_clips:
            ev_anchor = sub.get("event_anchor_s")
            if anchor_on_verb and ev_anchor is not None:
                s0 = max(0.0, float(ev_anchor) - float(verb_info.get("offset_sec", 0.0)))
            else:
                s0 = max(0.0, float(sub.get("start_s", 0.0)))
            e0 = s0 + dur
            placements.append([s0, e0, dur])

        # Close excessive internal gaps (> max_silence_s) and prevent overlap WITHOUT chopping WAV tails
        eff_max_lead = (
            max(0.0, float(max_lead_silence_s))
            if max_lead_silence_s is not None
            else (min(0.25, max_silence_s) if anchor_on_verb else min(1.15, max_silence_s))
        )
        for i in range(len(placements) - 1):
            cur_s, cur_e, cur_d = placements[i]
            nxt_s, nxt_e, nxt_d = placements[i + 1]
            gap = nxt_s - cur_e
            if gap > max_silence_s:
                # Pull cur forward so gap <= max_silence_s * 0.75 while keeping cur_s >= 0.0
                # CRITICAL: for the first sub-segment (i == 0), NEVER create > max_lead_silence_s (0.25s)
                # of leading dead air at the beat boundary (otherwise prev_tail + lead > 0.60s!).
                target_cur_s = max(cur_s, nxt_s - cur_d - min(0.35, max_silence_s * 0.75))
                if not anchor_on_verb:
                    target_cur_s = min(target_cur_s, cur_s + 1.15)
                if i == 0:
                    target_cur_s = min(target_cur_s, max(cur_s, eff_max_lead))
                cur_s = max(0.0, target_cur_s)
                cur_e = cur_s + cur_d
                placements[i] = [cur_s, cur_e, cur_d]
                # If capping i == 0 left an internal gap > max_silence_s, gently pull nxt earlier
                # (bounded within <= 0.42s of its event anchor when anchor_on_verb=True so ±0.50s gate holds)
                rem_gap = nxt_s - cur_e
                if rem_gap > max_silence_s:
                    max_pull_nxt = min(rem_gap - min(0.35, max_silence_s * 0.85), 0.42 if anchor_on_verb else rem_gap)
                    if max_pull_nxt > 0.0:
                        nxt_s = max(cur_e + 0.12, nxt_s - max_pull_nxt)
                        nxt_e = nxt_s + nxt_d
                        placements[i + 1] = [nxt_s, nxt_e, nxt_d]
                # If internal gap STILL exceeds max_silence_s (e.g., long approach beat before climax),
                # gently slow sub_i with pitch-preserving FFmpeg atempo (bounded >= 0.85x) to close dead air cleanly!
                rem_gap2 = placements[i + 1][0] - placements[i][1]
                if rem_gap2 > max_silence_s and cur_d >= 1.2:
                    desired_d = cur_d + (rem_gap2 - min(0.32, max_silence_s * 0.78))
                    tempo = max(0.85, min(0.99, cur_d / max(0.5, desired_d)))
                    tmp_in = out_p.with_name(f"_stretch_in_{i}_{out_p.name}")
                    tmp_out = out_p.with_name(f"_stretch_out_{i}_{out_p.name}")
                    try:
                        with wave.open(str(tmp_in), "wb") as wf_s:
                            wf_s.setnchannels(2)
                            wf_s.setsampwidth(2)
                            wf_s.setframerate(sr)
                            wf_s.writeframes(np.clip(raw_clips[i][1], -32767, 32767).astype(np.int16).tobytes())
                        rc_s = subprocess.run(
                            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(tmp_in), "-af", f"atempo={tempo:.4f}", "-ar", str(sr), "-ac", "2", str(tmp_out)],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                        )
                        if rc_s.returncode == 0 and tmp_out.is_file():
                            stretched_arr = self._read_pcm48k_stereo(tmp_out, sr=sr)
                            if len(stretched_arr) > len(raw_clips[i][1]):
                                new_d = len(stretched_arr) / float(sr)
                                sub_i_d, _old_a, _old_d, old_vi = raw_clips[i]
                                raw_clips[i] = (sub_i_d, stretched_arr, new_d, old_vi)
                                cur_d = new_d
                                cur_e = cur_s + cur_d
                                placements[i] = [cur_s, cur_e, cur_d]
                    except Exception:
                        pass
                    finally:
                        tmp_in.unlink(missing_ok=True)
                        tmp_out.unlink(missing_ok=True)
            # Prevent overlap by shifting earlier segment left or later segment right (NEVER clipping!)
            if placements[i][1] > placements[i + 1][0] - 0.08:
                overlap = placements[i][1] - (placements[i + 1][0] - 0.08)
                shift_left = min(placements[i][0], overlap)
                placements[i][0] -= shift_left
                placements[i][1] = placements[i][0] + cur_d
                rem_ov = placements[i][1] - (placements[i + 1][0] - 0.08)
                if rem_ov > 0.0:
                    placements[i + 1][0] += rem_ov
                    placements[i + 1][1] = placements[i + 1][0] + nxt_d

        # If final sub-segment extends past eff_beat_dur - 0.15, shift the whole chain left if headroom exists
        tail_overflow = (placements[-1][1] + 0.15) - eff_beat_dur
        if tail_overflow > 0.0 and placements[0][0] > 0.0:
            shift_all = min(placements[0][0], tail_overflow)
            for p in placements:
                p[0] = max(0.0, p[0] - shift_all)
                p[1] = p[0] + p[2]

        # Canvas expands cleanly if needed so NO sub-segment WAV is ever hard-cut mid-word
        last_audio_end = max(p[1] for p in placements)
        total_dur_s = max(eff_beat_dur, last_audio_end + 0.15)
        total_samples = int(round(total_dur_s * sr))
        canvas = np.zeros((total_samples, 2), dtype=np.float32)

        timed_subs: List[Dict[str, Any]] = []
        for idx, ((sub, arr, raw_dur, verb_info), (s0, _e0, _d)) in enumerate(zip(raw_clips, placements)):
            start_i = max(0, int(round(s0 * sr)))
            seg_arr = arr.astype(np.float32)
            end_i = min(total_samples, start_i + len(seg_arr))
            if end_i > start_i:
                canvas[start_i:end_i] += seg_arr[: end_i - start_i]
            act_end = end_i / float(sr)
            ev_anchor = sub.get("event_anchor_s")
            verb_off = float(verb_info.get("offset_sec", 0.0))
            verb_t = s0 + verb_off
            if ev_anchor is not None:
                sync_err = abs(verb_t - float(ev_anchor)) if anchor_on_verb else abs(s0 - float(ev_anchor))
            else:
                sync_err = 0.0
            timed_subs.append({
                **sub,
                "actual_start_s": round(s0, 3),
                "actual_end_s": round(act_end, 3),
                "wav_duration_sec": round(raw_dur, 3),
                "action_verb": verb_info.get("verb"),
                "action_verb_offset_s": round(verb_off, 3),
                "action_verb_time_s": round(verb_t, 3),
                "event_sync_err_s": round(sync_err, 3),
            })

        # Compute max internal silence gap between consecutive sub-segments + leading/trailing
        gaps: List[float] = []
        if timed_subs:
            gaps.append(max(0.0, timed_subs[0]["actual_start_s"]))
            for j in range(len(timed_subs) - 1):
                gaps.append(max(0.0, timed_subs[j + 1]["actual_start_s"] - timed_subs[j]["actual_end_s"]))
            gaps.append(max(0.0, eff_beat_dur - timed_subs[-1]["actual_end_s"]))
        max_sil = max(gaps) if gaps else 0.0

        pcm16 = np.clip(canvas, -32767.0, 32767.0).astype(np.int16)
        with wave.open(str(out_p), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm16.tobytes())

        return {
            "wav_path": str(out_p),
            "duration_sec": round(total_samples / float(sr), 3),
            "speech_start_s": round(timed_subs[0]["actual_start_s"], 3) if timed_subs else 0.0,
            "speech_end_s": round(timed_subs[-1]["actual_end_s"], 3) if timed_subs else 0.0,
            "max_internal_silence_s": round(max_sil, 3),
            "sub_segments": timed_subs,
        }

    @staticmethod
    def _read_pcm48k_stereo(wav_path: Path, sr: int = 48000):
        import numpy as np
        import wave

        p = Path(wav_path)
        if not p.is_file():
            return np.zeros((0, 2), dtype=np.int16)
        try:
            with wave.open(str(p), "rb") as wf:
                ch = wf.getnchannels()
                rate = wf.getframerate()
                sw = wf.getsampwidth()
                raw = wf.readframes(wf.getnframes())
            if sw == 2 and rate == sr and ch in (1, 2):
                arr = np.frombuffer(raw, dtype=np.int16)
                if ch == 1:
                    return np.column_stack([arr, arr])
                return arr.reshape(-1, 2)
        except Exception:
            pass
        # Resample via ffmpeg to 48kHz stereo PCM16
        tmp = p.with_name(f"_rs48_{p.name}")
        try:
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(p), "-ar", str(sr), "-ac", "2", "-c:a", "pcm_s16le", str(tmp)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10.0,
            )
            with wave.open(str(tmp), "rb") as wf:
                raw = wf.readframes(wf.getnframes())
            tmp.unlink(missing_ok=True)
            return np.frombuffer(raw, dtype=np.int16).reshape(-1, 2)
        except Exception:
            tmp.unlink(missing_ok=True)
            return np.zeros((0, 2), dtype=np.int16)

    def synthesize_3beat_commentary(
        self,
        beats: Dict[str, Any],
        output_dir: Union[str, Path],
        fps: int = 30,
        voice: Optional[str] = None,
        speed: Optional[float] = None,
        cause_frame_idx: Optional[int] = None,
        actual_clip_video_frames: Optional[int] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """
        Synthesizes beat_1.wav, beat_2.wav, and beat_3.wav separately with Kokoro TTS.
        Measures exact millisecond durations and enforces:
        1. beat_1 finishes at least 8 frames before cause_frame_idx:
           beat_1_frames = math.ceil(beat_1_duration_sec * 30) + 8
           cause_frame_idx = max(cause_frame_idx, beat_1_frames)
        2. Freeze duration:
           freeze_frames = int(math.ceil((beat_2_duration_sec + 0.35) * 30))
        3. Total Remotion composition frames:
           total_composition_frames = actual_clip_video_frames + freeze_frames
           (capped cleanly with maximum 0.3s tail buffer).
        """
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        def extract_text(val: Any) -> str:
            if isinstance(val, str):
                return val.strip()
            if isinstance(val, dict):
                return str(val.get("text", "")).strip()
            return ""

        raw_text_1 = extract_text(beats.get("beat_1_setup"))
        raw_text_2 = extract_text(beats.get("beat_2_cause"))
        raw_text_3 = extract_text(beats.get("beat_3_effect"))

        from src.rendering.match_stats_provider import MatchStatsProvider

        text_1 = self._strip_cue_tags_inline(raw_text_1)
        text_2 = self._strip_cue_tags_inline(raw_text_2)
        text_3 = self._strip_cue_tags_inline(raw_text_3)
        tags_1, tags_2, tags_3 = [], [], []

        beat_1_path = out_dir / "beat_1.wav"
        beat_2_path = out_dir / "beat_2.wav"
        beat_3_path = out_dir / "beat_3.wav"

        dur_1_sec = self.synthesize_commentary_clip(text_1, beat_1_path, voice=voice, speed=speed, response_format="wav")
        dur_1_ms = int(round(dur_1_sec * 1000))
        beat_1_duration_sec = dur_1_ms / 1000.0

        dur_2_sec = self.synthesize_commentary_clip(text_2, beat_2_path, voice=voice, speed=speed, response_format="wav")
        dur_2_ms = int(round(dur_2_sec * 1000))
        beat_2_duration_sec = dur_2_ms / 1000.0

        dur_3_sec = self.synthesize_commentary_clip(text_3, beat_3_path, voice=voice, speed=speed, response_format="wav")
        dur_3_ms = int(round(dur_3_sec * 1000))
        beat_3_duration_sec = dur_3_ms / 1000.0

        # Lock cause_frame_idx to match beat_1_setup exactly: delete min(85) upper clamp
        actual_fps = int(fps) if fps and fps > 0 else 30
        beat_1_frames = int(math.ceil((beat_1_duration_sec + 0.15) * actual_fps))
        cause_frame_idx = max(50, beat_1_frames)
        adjusted_cause_frame_idx = cause_frame_idx

        # Compute freeze_frames: dynamically matches beat_2 duration plus buffer (min 150 frames / 5.0s)
        freeze_frames = max(150, int(math.ceil((beat_2_duration_sec + 0.5) * actual_fps)))

        # Fix 1 & 2: Start beat_3_effect immediately when freeze ends (cause_frame_idx + freeze_frames)
        beat_3_frames = math.ceil(beat_3_duration_sec * actual_fps) + 6
        start_frame_b3 = (adjusted_cause_frame_idx + freeze_frames) if adjusted_cause_frame_idx is not None else None

        # Compute exact word-level timestamp offsets & frames for visual cue tags
        for t in tags_1:
            frac = (t["word_index"] / max(1, t["total_words"])) if t.get("total_words") else 0.0
            t["offset_sec"] = round(frac * beat_1_duration_sec, 3)
            t["offset_ms"] = int(round(frac * dur_1_ms))
            t["start_frame"] = int(round(frac * beat_1_duration_sec * actual_fps))
            t["duration_frames"] = 18 if t.get("type") in ("mistake_flash", "red_flash", "mistake") else 75
            t["end_frame"] = t["start_frame"] + t["duration_frames"]
            t["beat"] = "beat_1_setup"

        for t in tags_2:
            frac = (t["word_index"] / max(1, t["total_words"])) if t.get("total_words") else 0.0
            t["offset_sec"] = round(frac * beat_2_duration_sec, 3)
            t["offset_ms"] = int(round(frac * dur_2_ms))
            local_f = int(round(frac * beat_2_duration_sec * actual_fps))
            t["start_frame"] = cause_frame_idx + local_f
            if t["type"] in ("candidate_passes", "pass_options", "run_vectors", "vectors", "player_runs"):
                t["duration_frames"] = max(30, (cause_frame_idx + freeze_frames) - t["start_frame"])
                t["end_frame"] = cause_frame_idx + freeze_frames
            elif any(k in t["type"] for k in ("heatmap", "average_position", "data_card", "comparison")):
                # Extended pause/blur modal display for ~8-10 seconds
                t["duration_frames"] = max(180, (cause_frame_idx + freeze_frames) - t["start_frame"])
                t["end_frame"] = cause_frame_idx + freeze_frames
            elif any(k in t["type"] for k in ("stat", "sofascore", "position", "player_stats", "match_heatmap")):
                t["duration_frames"] = max(180, (cause_frame_idx + freeze_frames) - t["start_frame"])
                t["end_frame"] = cause_frame_idx + freeze_frames
            elif t["type"] in ("mistake_flash", "red_flash", "mistake"):
                t["duration_frames"] = 18
                t["end_frame"] = t["start_frame"] + 18
            else:
                t["duration_frames"] = min(150, max(120, (cause_frame_idx + freeze_frames) - t["start_frame"]))
                t["end_frame"] = min(cause_frame_idx + freeze_frames, t["start_frame"] + t["duration_frames"])
            t["beat"] = "beat_2_cause"

        b3_start_f = (adjusted_cause_frame_idx + freeze_frames) if adjusted_cause_frame_idx is not None else 0
        for t in tags_3:
            frac = (t["word_index"] / max(1, t["total_words"])) if t.get("total_words") else 0.0
            t["offset_sec"] = round(frac * beat_3_duration_sec, 3)
            t["offset_ms"] = int(round(frac * dur_3_ms))
            local_f = int(round(frac * beat_3_duration_sec * actual_fps))
            t["start_frame"] = b3_start_f + local_f
            t["duration_frames"] = 18 if t.get("type") in ("mistake_flash", "red_flash", "mistake") else 75
            t["end_frame"] = t["start_frame"] + t["duration_frames"]
            t["beat"] = "beat_3_effect"

        # Enrich tags with authentic match statistics and player profiles
        stats_provider = MatchStatsProvider()
        all_cue_tags = tags_1 + tags_2 + tags_3
        for t in all_cue_tags:
            tgt = t.get("target")
            if tgt:
                if ":" in tgt:
                    p1_name, p2_name = [x.strip() for x in tgt.split(":", 1)]
                    p1_stats = stats_provider.get_player_stats(p1_name)
                    p2_stats = stats_provider.get_player_stats(p2_name)
                    if p1_stats:
                        t["player_stats"] = p1_stats
                        t["player_name"] = p1_stats.get("playerName")
                        t["heat_points"] = p1_stats.get("heatPoints")
                        t["country_flag"] = p1_stats.get("countryFlagEmoji")
                        t["country_code"] = p1_stats.get("countryCode")
                        t["avatar_url"] = p1_stats.get("portraitUrl")
                        t["portrait_url"] = p1_stats.get("portraitUrl")
                    if p2_stats:
                        t["comparison_player"] = p2_stats
                else:
                    p_stats = stats_provider.get_player_stats(tgt)
                    if p_stats:
                        t["player_stats"] = p_stats
                        t["player_name"] = p_stats.get("playerName")
                        t["player_number"] = p_stats.get("number")
                        t["player_role"] = p_stats.get("role")
                        t["avatar_url"] = p_stats.get("portraitUrl")
                        t["portrait_url"] = p_stats.get("portraitUrl")
                        t["heat_points"] = p_stats.get("heatPoints")
                        t["country_flag"] = p_stats.get("countryFlagEmoji")
                        t["country_code"] = p_stats.get("countryCode")
                        t["tactical_note"] = p_stats.get("tacticalNote")

        post_roll_frames = None
        total_composition_frames = None
        if adjusted_cause_frame_idx is not None:
            if actual_clip_video_frames is not None:
                post_roll_frames = max(1, int(actual_clip_video_frames) - adjusted_cause_frame_idx - 3, beat_3_frames)
            else:
                post_roll_frames = max(1, beat_3_frames)
            total_composition_frames = adjusted_cause_frame_idx + freeze_frames + post_roll_frames
        # Extract 4-Step YouTuber Analyst narration steps
        b2_steps = beats.get("beat_2_steps")
        if not isinstance(b2_steps, dict) and isinstance(beats.get("beat_2_cause"), dict):
            b2_steps = beats.get("beat_2_cause", {}).get("steps") or beats.get("beat_2_cause", {}).get("beat_2_steps")

        s1_text = ""
        s2_text = ""
        s3_text = ""
        s4_text = ""
        if isinstance(b2_steps, dict):
            s1_text = extract_text(b2_steps.get("step_1"))
            s2_text = extract_text(b2_steps.get("step_2"))
            s3_text = extract_text(b2_steps.get("step_3"))
            s4_text = extract_text(b2_steps.get("step_4"))

        # Fallback to splitting text_2 by sentence if b2_steps missing or incomplete
        if not (s1_text and s2_text and s3_text and s4_text) and text_2:
            s_list = [s.strip() for s in re.split(r'(?<=[.!?])\s+', text_2) if s.strip()]
            if len(s_list) >= 4:
                s1_text = s_list[0]
                s2_text = s_list[1]
                s3_text = s_list[2]
                s4_text = " ".join(s_list[3:])
            elif len(s_list) == 3:
                s1_text = s_list[0]
                s2_text = s_list[1]
                s3_text = s_list[2]
                s4_text = s_list[2]
            elif len(s_list) == 2:
                s1_text = s_list[0]
                s2_text = s_list[0]
                s3_text = s_list[1]
                s4_text = s_list[1]
            else:
                s1_text = s2_text = s3_text = s4_text = text_2

        # Compute word-proportional duration boundaries for the 4 steps
        w1 = max(1, len(s1_text.split()))
        w2 = max(1, len(s2_text.split()))
        w3 = max(1, len(s3_text.split()))
        w4 = max(1, len(s4_text.split()))
        total_w = w1 + w2 + w3 + w4

        step_1_ms = int(round(dur_2_ms * (w1 / total_w)))
        step_2_ms = int(round(dur_2_ms * (w2 / total_w)))
        step_3_ms = int(round(dur_2_ms * (w3 / total_w)))
        step_4_ms = max(0, dur_2_ms - (step_1_ms + step_2_ms + step_3_ms))

        step_1_start_ms = 0
        step_2_start_ms = step_1_ms
        step_3_start_ms = step_1_ms + step_2_ms
        step_4_start_ms = step_1_ms + step_2_ms + step_3_ms
        step_boundaries_ms = [0, step_1_ms, step_1_ms + step_2_ms, step_1_ms + step_2_ms + step_3_ms, dur_2_ms]

        # Calculate exact frame boundaries for Remotion
        step_1_frames = max(1, int(round((step_1_ms / max(1, dur_2_ms)) * freeze_frames)))
        step_2_frames = max(1, int(round((step_2_ms / max(1, dur_2_ms)) * freeze_frames)))
        step_3_frames = max(1, int(round((step_3_ms / max(1, dur_2_ms)) * freeze_frames)))
        step_4_frames = max(0, freeze_frames - (step_1_frames + step_2_frames + step_3_frames))
        step_boundaries_frames = [
            0,
            step_1_frames,
            step_1_frames + step_2_frames,
            step_1_frames + step_2_frames + step_3_frames,
            freeze_frames,
        ]

        def to_url(wav_p: Path) -> str:
            norm = str(wav_p).replace("\\", "/")
            if "DockerRenders" in norm:
                rel = norm.split("DockerRenders/")[1].lstrip("/")
                if rel.startswith("assets/"):
                    rel = rel[len("assets/"):]
                return f"http://127.0.0.1:3000/assets/{rel}"
            return str(wav_p)

        ret: Dict[str, Any] = {
            "visual_cue_tags": all_cue_tags,
            "beat_1_setup": {
                "text": text_1,
                "raw_text": raw_text_1,
                "visual_cue_tags": tags_1,
                "wav_path": str(beat_1_path),
                "url": to_url(beat_1_path),
                "duration_ms": dur_1_ms,
                "duration_sec": beat_1_duration_sec,
                "beat_1_frames": beat_1_frames,
            },
            "beat_2_cause": {
                "text": text_2,
                "raw_text": raw_text_2,
                "visual_cue_tags": tags_2,
                "wav_path": str(beat_2_path),
                "url": to_url(beat_2_path),
                "duration_ms": dur_2_ms,
                "duration_sec": beat_2_duration_sec,
                "freeze_frames": freeze_frames,
                "step_1_ms": step_1_ms,
                "step_2_ms": step_2_ms,
                "step_3_ms": step_3_ms,
                "step_4_ms": step_4_ms,
                "step_1_start_ms": step_1_start_ms,
                "step_2_start_ms": step_2_start_ms,
                "step_3_start_ms": step_3_start_ms,
                "step_4_start_ms": step_4_start_ms,
                "step_boundaries_ms": step_boundaries_ms,
                "step_1_frames": step_1_frames,
                "step_2_frames": step_2_frames,
                "step_3_frames": step_3_frames,
                "step_4_frames": step_4_frames,
                "step_boundaries_frames": step_boundaries_frames,
                "steps": {
                    "step_1": s1_text,
                    "step_2": s2_text,
                    "step_3": s3_text,
                    "step_4": s4_text,
                },
            },
            "beat_3_effect": {
                "text": text_3,
                "raw_text": raw_text_3,
                "visual_cue_tags": tags_3,
                "wav_path": str(beat_3_path),
                "url": to_url(beat_3_path),
                "duration_ms": dur_3_ms,
                "duration_sec": beat_3_duration_sec,
                "start_frame": start_frame_b3,
            },
            "step_1_ms": step_1_ms,
            "step_2_ms": step_2_ms,
            "step_3_ms": step_3_ms,
            "step_4_ms": step_4_ms,
            "step_1_start_ms": step_1_start_ms,
            "step_2_start_ms": step_2_start_ms,
            "step_3_start_ms": step_3_start_ms,
            "step_4_start_ms": step_4_start_ms,
            "step_boundaries_ms": step_boundaries_ms,
            "step_1_frames": step_1_frames,
            "step_2_frames": step_2_frames,
            "step_3_frames": step_3_frames,
            "step_4_frames": step_4_frames,
            "step_boundaries_frames": step_boundaries_frames,
            "beat_2_steps": {
                "step_1": s1_text,
                "step_2": s2_text,
                "step_3": s3_text,
                "step_4": s4_text,
            },
        }
        if adjusted_cause_frame_idx is not None:
            ret["cause_frame_idx"] = adjusted_cause_frame_idx
        if actual_clip_video_frames is not None:
            ret["actual_video_frames"] = actual_clip_video_frames
        if post_roll_frames is not None:
            ret["post_roll_frames"] = post_roll_frames
        if total_composition_frames is not None:
            ret["total_composition_frames"] = total_composition_frames
            ret["duration_frames"] = total_composition_frames
            ret["durationInFrames"] = total_composition_frames
            ret["duration"] = round(total_composition_frames / float(actual_fps), 4)
        if beats.get("is_actual_goal_scored_in_clip"):
            ret["is_actual_goal_scored_in_clip"] = True
            ret["goal_impact_frame_idx"] = beats.get("goal_impact_frame_idx", 265)
        return ret

    def generate_masterclass_audio_track(
        self,
        timeline_commentaries: List[Dict[str, Any]],
        total_duration: float,
        output_path: str,
    ) -> Dict[str, Any]:
        """
        Synthesizes multiple commentary snippets and mixes them into a continuous
        chronological audio track aligned with match segment start times.
        Guarantees STRICT SERIALIZATION (no overlapping voices / double speech).
        Normalizes loudness to -14 LUFS broadcast standard.
        """
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        temp_dir = out_file.parent / "temp_audio_chunks"
        temp_dir.mkdir(parents=True, exist_ok=True)

        inputs: List[str] = []
        filter_parts: List[str] = []
        mix_inputs: List[str] = []

        logger.info(f"Synthesizing {len(timeline_commentaries)} tactical commentary clips via Kokoro TTS...")

        current_audio_time = 0.5  # 0.5s opening stadium sound buffer

        for idx, item in enumerate(timeline_commentaries):
            text = item.get("text", "").strip()
            req_start = max(0.0, float(item.get("startTime", current_audio_time)))
            chunk_path = item.get("audio_path")
            dur = float(item.get("duration", 0.0))

            if not chunk_path or not Path(chunk_path).is_file():
                if not text:
                    continue
                chunk_path = str(temp_dir / f"chunk_{idx:03d}.mp3")
                try:
                    dur = self.synthesize_commentary_clip(text, chunk_path)
                except Exception as e:
                    logger.warning(f"Skipping audio chunk {idx} due to error: {e}")
                    continue
            elif not dur:
                dur = self.get_audio_duration(chunk_path)

            # Strict Anti-Overlap Guarantee:
            # Voice segment can NEVER start before the previous one finishes + 0.1s breathing pause
            actual_start = max(req_start, current_audio_time)
            delay_ms = int(actual_start * 1000)

            filter_parts.append(f"[{len(inputs)}:a]adelay={delay_ms}|{delay_ms}[a{idx}]")
            mix_inputs.append(f"[a{idx}]")
            inputs.append(str(chunk_path))

            current_audio_time = actual_start + dur + 0.1

        # If no clips could be generated, build ambient silent baseline
        if not inputs:
            logger.warning("No commentary audio clips generated. Generating silent track baseline.")
            cmd = [
                "ffmpeg", "-y",
                "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo",
                "-t", str(total_duration),
                "-b:a", "192k",
                str(out_file),
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            filter_str = "; ".join(filter_parts) + "; "
            filter_str += f"{''.join(mix_inputs)}amix=inputs={len(mix_inputs)}:normalize=0,apad,loudnorm=I=-14:LRA=7:TP=-1.0[outa]"

            cmd = ["ffmpeg", "-y"]
            for inp in inputs:
                cmd.extend(["-i", inp])
            cmd.extend([
                "-filter_complex", filter_str,
                "-map", "[outa]",
                "-t", str(total_duration),
                "-ar", "48000",
                "-b:a", "192k",
                str(out_file),
            ])

            logger.info("Assembling synchronized broadcast commentary track with FFmpeg...")
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        # Clean up chunk files
        for chunk in temp_dir.glob("chunk_*.mp3"):
            try:
                chunk.unlink()
            except Exception:
                pass
        try:
            temp_dir.rmdir()
        except Exception:
            pass

        # Read final audio as Base64 for Remotion
        with open(out_file, "rb") as f:
            audio_base64 = base64.b64encode(f.read()).decode("utf-8")

        logger.info(f"Masterclass audio track complete: {out_file.name} ({out_file.stat().st_size} bytes)")

        return {
            "audio_path": str(out_file),
            "audio_base64": audio_base64,
            "duration": total_duration,
        }
