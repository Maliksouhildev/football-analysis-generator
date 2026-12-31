"""
Milestone L4: Broadcast Audio Mastering, Football Pronunciation Lexicon & Programmatic Tactical SFX.

1. Football Pronunciation Lexicon (`configs/pronunciation_overrides.json`):
   - Rewrites tricky player/club names strictly for Kokoro TTS synthesis (e.g.,
     `Cucurella -> Koo-koo-reh-yah`, `Valverde -> Val-vehr-day`, `Tchouaméni -> Choo-ah-men-ee`,
     `Huijsen -> How-sen`, `Diomande -> Dee-oh-mahn-day`) while leaving captions, subtitles,
     and Remotion pills 100% untouched.
2. Programmatic Broadcast SFX (`output/sfx/` — pure NumPy/SciPy, zero copyrighted files):
   - `freeze_whoosh.wav` (0.35s, -18 dB): subtle low-pass sweep for Beat A/C freeze entries.
   - `spotlight_swell.wav` (0.25s, -20 dB): soft harmonic swell for light-beam / loupe lock.
   - `rewind_tick.wav` (0.30s, -16 dB): crisp mechanical tick sweep for WHAT-IF flash.
3. Broadcast Loudness Mastering (`-14 LUFS`, `48kHz stereo`, zero clipping):
   - Layers timed SFX cues onto Kokoro voiceover via FFmpeg `adelay` + `amix=normalize=0`
     and masters with `loudnorm=I=-14:TP=-1.5:LRA=11` + `alimiter=limit=0.95`.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any, Dict, List, Optional, Tuple
import wave

import numpy as np
from scipy.signal import butter, filtfilt

logger = logging.getLogger("vision_pipeline.audio_mastering")

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LEXICON_PATH = REPO_ROOT / "configs" / "pronunciation_overrides.json"
DEFAULT_SFX_DIR = REPO_ROOT / "output" / "sfx"
BROADCAST_SAMPLE_RATE = 48000
MAX_VOICE_ATEMPO = 1.15

# V5 Audio-First Beat Sizing & Silence Guard Constants
AUDIO_LEAD_IN_SEC = 0.15
AUDIO_BREATH_TAIL_SEC = 0.20
AUDIO_FIRST_PAD_SEC = AUDIO_LEAD_IN_SEC + AUDIO_BREATH_TAIL_SEC  # 0.35s
MIN_BEAT_AUDIO_MARGIN_SEC = 0.20
MAX_EDGE_SILENCE_MS = 80.0
MAX_INTER_BEAT_SILENCE_SEC = 0.45
MAX_CLIMAX_CROWD_GAP_SEC = 0.80
AUDIT_MIN_AUDIO_TAIL_MARGIN_SEC = 0.10
AUDIT_MAX_SILENCE_GAP_SEC = 0.60

_ACTION_VERB_RE = re.compile(
    r"^(?:wins?|steals?|recovers?|intercepts?|steps?|jumps?|snaps?|pounces?|"
    r"threads?|splits?|releases?|squares?|cuts?|taps?|finishes?|converts?|"
    r"buries?|slots?|strikes?|scores?|drives?|surges?|breaks?|beats?|clips?|"
    r"slips?|tucks?|pokes?|fires?|sweeps?|lays?|finds?|triggers?|forces?|"
    r"traps?|opens?|punishes?|exposes?|undoes?|undid|dismantles?)$",
    re.IGNORECASE,
)


def _read_pcm16_wav(wav_path: Path) -> Tuple[np.ndarray, int, int]:
    """Reads a 16-bit PCM WAV into float64 [-1, 1] array of shape (N, ch)."""
    with wave.open(str(wav_path), "rb") as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        n = wf.getnframes()
        raw = wf.readframes(n)
    if sw != 2 or n == 0 or sr <= 0:
        return np.zeros((0, max(1, ch)), dtype=np.float64), max(1, sr), max(1, ch)
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    if ch > 1:
        pcm = pcm.reshape(-1, ch)
    else:
        pcm = pcm.reshape(-1, 1)
    return pcm, int(sr), int(ch)


def _compute_trimmed_sample_bounds(
    pcm: np.ndarray,
    sr: int,
    silence_thresh_db: float = -42.0,
    max_edge_silence_ms: float = MAX_EDGE_SILENCE_MS,
    keep_lead_ms: float = 15.0,
    keep_tail_ms: float = 20.0,
) -> Tuple[int, int]:
    """Finds sample-accurate `[start_i, end_i)` bounds trimming leading/trailing silence > `max_edge_silence_ms`."""
    n = int(pcm.shape[0])
    if n == 0 or sr <= 0:
        return 0, 0
    mono = np.mean(pcm, axis=1) if pcm.ndim == 2 else pcm
    thresh = 10.0 ** (float(silence_thresh_db) / 20.0)
    win = max(1, int(round(0.010 * sr)))  # 10ms RMS window
    n_blocks = max(1, (n + win - 1) // win)
    pad_len = n_blocks * win - n
    if pad_len > 0:
        mono_p = np.pad(mono, (0, pad_len), mode="constant")
    else:
        mono_p = mono
    blocks = mono_p.reshape(n_blocks, win)
    rms = np.sqrt(np.mean(blocks ** 2, axis=1))
    active = np.flatnonzero(rms > thresh)
    if active.size == 0:
        return 0, n

    first_active_sample = int(active[0]) * win
    last_active_sample = min(n, (int(active[-1]) + 1) * win)

    start_i = 0
    if (first_active_sample / float(sr)) * 1000.0 > float(max_edge_silence_ms):
        keep_l = int(round((float(keep_lead_ms) / 1000.0) * sr))
        start_i = max(0, first_active_sample - keep_l)

    end_i = n
    if ((n - last_active_sample) / float(sr)) * 1000.0 > float(max_edge_silence_ms):
        keep_t = int(round((float(keep_tail_ms) / 1000.0) * sr))
        end_i = min(n, last_active_sample + keep_t)

    if end_i <= start_i:
        return 0, n
    return start_i, end_i


def measure_trimmed_wav_duration_sec(
    wav_path: Path | str,
    silence_thresh_db: float = -42.0,
    max_edge_silence_ms: float = MAX_EDGE_SILENCE_MS,
) -> float:
    """Returns exact sample-accurate speech duration (sec) after trimming leading/trailing silence > 80ms."""
    p = Path(wav_path)
    if not p.is_file():
        return 0.0
    try:
        pcm, sr, _ch = _read_pcm16_wav(p)
        if pcm.shape[0] == 0:
            return 0.0
        s_i, e_i = _compute_trimmed_sample_bounds(
            pcm, sr, silence_thresh_db=silence_thresh_db, max_edge_silence_ms=max_edge_silence_ms
        )
        return round((e_i - s_i) / float(sr), 6)
    except Exception:
        try:
            return float(probe_audio_stream(p).get("duration_sec") or 0.0)
        except Exception:
            return 0.0


def trim_wav_silence(
    in_wav: Path | str,
    out_wav: Optional[Path | str] = None,
    silence_thresh_db: float = -42.0,
    max_edge_silence_ms: float = MAX_EDGE_SILENCE_MS,
    keep_lead_ms: float = 15.0,
    keep_tail_ms: float = 20.0,
) -> Dict[str, Any]:
    """
    Trims leading and trailing silence > `max_edge_silence_ms` (default 80ms) from a PCM16 WAV
    with smooth 8ms edge micro-fades and returns exact sample-accurate duration metadata.
    """
    in_p = Path(in_wav)
    target_p = Path(out_wav) if out_wav is not None else in_p
    pcm, sr, ch = _read_pcm16_wav(in_p)
    n = int(pcm.shape[0])
    if n == 0:
        return {
            "wav_path": str(target_p),
            "sample_rate": sr,
            "raw_duration_sec": 0.0,
            "duration_sec": 0.0,
            "trimmed_leading_s": 0.0,
            "trimmed_trailing_s": 0.0,
            "was_trimmed": False,
        }

    s_i, e_i = _compute_trimmed_sample_bounds(
        pcm,
        sr,
        silence_thresh_db=silence_thresh_db,
        max_edge_silence_ms=max_edge_silence_ms,
        keep_lead_ms=keep_lead_ms,
        keep_tail_ms=keep_tail_ms,
    )
    was_trimmed = bool(s_i > 0 or e_i < n)
    if was_trimmed or target_p.resolve() != in_p.resolve():
        trimmed = pcm[s_i:e_i].copy()
        fade_n = min(int(round(0.008 * sr)), max(1, trimmed.shape[0] // 8))
        if s_i > 0 and fade_n > 1:
            trimmed[:fade_n] *= np.linspace(0.0, 1.0, fade_n, dtype=np.float64)[:, None]
        if e_i < n and fade_n > 1:
            trimmed[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float64)[:, None]
        target_p.parent.mkdir(parents=True, exist_ok=True)
        pcm16 = (np.clip(trimmed, -0.99, 0.99) * 32767.0).astype(np.int16)
        with wave.open(str(target_p), "wb") as wf:
            wf.setnchannels(ch)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm16.tobytes())

    return {
        "wav_path": str(target_p),
        "sample_rate": sr,
        "raw_duration_sec": round(n / float(sr), 6),
        "duration_sec": round((e_i - s_i) / float(sr), 6),
        "trimmed_leading_s": round(s_i / float(sr), 6),
        "trimmed_trailing_s": round((n - e_i) / float(sr), 6),
        "was_trimmed": was_trimmed,
    }


def compute_action_verb_offset_sec(text: str, tts_dur_s: float) -> Dict[str, Any]:
    """
    Locates the key football action verb in `text` and returns its estimated onset time
    (in seconds from start of the trimmed WAV) using character-weighted word durations
    identical to `_append_kinetic_subtitle_words`.
    """
    raw_toks = [t for t in re.split(r"\s+", str(text or "").strip()) if t]
    if not raw_toks or float(tts_dur_s) <= 0.0:
        return {"verb": None, "offset_sec": 0.0, "word_index": 0}
    weights = [max(2.0, float(len(re.sub(r"[^A-Za-z0-9]", "", t)))) for t in raw_toks]
    total_w = sum(weights) or float(len(raw_toks))
    cum_w = 0.0
    for idx, (tok, w) in enumerate(zip(raw_toks, weights)):
        clean = re.sub(r"[^A-Za-z]", "", tok)
        if clean and _ACTION_VERB_RE.match(clean):
            offset_s = float(tts_dur_s) * ((cum_w + 0.25 * w) / total_w)
            return {"verb": clean.lower(), "offset_sec": round(offset_s, 4), "word_index": idx}
        cum_w += w
    # Fallback: anchor around the midpoint of the first clause (~35% into utterance)
    return {"verb": None, "offset_sec": round(float(tts_dur_s) * 0.35, 4), "word_index": 0}


def compute_safe_voice_atempo(
    in_dur_sec: float,
    target_max_sec: Optional[float],
    max_atempo: float = MAX_VOICE_ATEMPO,
) -> float:
    """
    Computes a natural voice speedup factor strictly capped at `MAX_VOICE_ATEMPO` (1.15x).
    Never squeezes audio to chipmunk speeds (1.35x–1.85x); any remaining overflow is
    handled cleanly via word-budgeting + smooth end-trimming rather than pitch-warping.
    """
    if target_max_sec is None or float(target_max_sec) <= 0.5 or float(in_dur_sec) <= 0.0:
        return 1.0
    if float(in_dur_sec) <= float(target_max_sec):
        return 1.0
    cap = min(MAX_VOICE_ATEMPO, max(1.0, float(max_atempo)))
    return min(cap, float(in_dur_sec) / float(target_max_sec))


def load_pronunciation_lexicon(lexicon_path: Optional[Path | str] = None) -> Dict[str, str]:
    """Loads phonetic pronunciation overrides from `configs/pronunciation_overrides.json`."""
    p = Path(lexicon_path) if lexicon_path is not None else DEFAULT_LEXICON_PATH
    if not p.is_file():
        logger.warning("[Audio] Pronunciation lexicon not found at %s; using empty map.", p)
        return {}
    data = json.loads(p.read_text(encoding="utf-8"))
    raw = data.get("overrides", data) if isinstance(data, dict) else {}
    return {str(k): str(v) for k, v in raw.items() if str(k).strip() and not str(k).startswith("_")}


_SCORE_DIGITS = {
    "0": "nil",
    "1": "one",
    "2": "two",
    "3": "three",
    "4": "four",
    "5": "five",
    "6": "six",
    "7": "seven",
    "8": "eight",
    "9": "nine",
}

_SCORELINE_RE = re.compile(r"(?<!\d)([0-9])\s*[-–—]\s*([0-9])(?!\d)")
_MATCHUP_V_RE = re.compile(r"(?<!\w)([1-9])v([1-9])(?!\w)", re.IGNORECASE)


def normalize_football_tts_text(text: str) -> str:
    """
    Deterministic football TTS normalizer (runs strictly before Kokoro synthesis,
    never mutating on-screen captions or subtitles):
      - Scorelines: `1-1` -> `one-one` (NEVER `one to one`), `2-0` -> `two-nil`, `0-0` -> `nil-nil`.
      - Matchup ratios: `1v1` -> `one-v-one`, `2v1` -> `two-v-one`.
    """
    src = str(text or "")
    if not src:
        return ""

    def _repl_score(m: re.Match[str]) -> str:
        a, b = m.group(1), m.group(2)
        return f"{_SCORE_DIGITS.get(a, a)}-{_SCORE_DIGITS.get(b, b)}"

    def _repl_v(m: re.Match[str]) -> str:
        a, b = m.group(1), m.group(2)
        return f"{_SCORE_DIGITS.get(a, a)}-v-{_SCORE_DIGITS.get(b, b)}"

    out = _SCORELINE_RE.sub(_repl_score, src)
    out = _MATCHUP_V_RE.sub(_repl_v, out)
    return out


def apply_pronunciation_overrides(
    text: str,
    lexicon: Optional[Dict[str, str]] = None,
    lexicon_path: Optional[Path | str] = None,
) -> str:
    """
    Returns a NEW phonetic string strictly for Kokoro TTS synthesis.
    NEVER mutates original caption/display strings; preserves possessives (`'s`) and punctuation.
    Normalizes football scorelines (`1-1` -> `one-one`) and club/player pronunciations.
    """
    src = normalize_football_tts_text(str(text or ""))
    if not src:
        return ""
    lex = lexicon if lexicon is not None else load_pronunciation_lexicon(lexicon_path)
    if not lex:
        return src

    out = src
    # Apply longest keys first so multi-word names (e.g. "Real Madrid") match before single tokens
    for term in sorted(lex.keys(), key=len, reverse=True):
        phonetic = lex[term]
        # Match whole word/phrase with optional possessive suffix, case-insensitively
        pat = re.compile(rf"(?<!\w){re.escape(term)}(?=(?:'s|’s)?(?!\w))", re.IGNORECASE)
        out = pat.sub(phonetic, out)
    return out


def _normalize_to_dbfs_rms(sig: np.ndarray, target_rms_db: float, peak_ceiling: float = 0.85) -> np.ndarray:
    rms = float(np.sqrt(np.mean(sig ** 2))) + 1e-12
    target_rms = 10.0 ** (float(target_rms_db) / 20.0)
    scaled = sig * (target_rms / rms)
    peak = float(np.max(np.abs(scaled))) + 1e-12
    if peak > peak_ceiling:
        scaled = scaled * (peak_ceiling / peak)
    return scaled


def _write_stereo_wav_16bit(path: Path, mono_or_stereo: np.ndarray, sample_rate: int = BROADCAST_SAMPLE_RATE) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(mono_or_stereo, dtype=np.float64)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=1)
    arr = np.clip(arr, -0.99, 0.99)
    pcm = (arr * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())
    return path


def _synth_freeze_whoosh(sample_rate: int = BROADCAST_SAMPLE_RATE) -> np.ndarray:
    """Subtle low-pass freeze whoosh (0.35s, -18 dB RMS) for Beat A/C freeze entries."""
    dur = 0.35
    n = int(round(dur * sample_rate))
    t = np.linspace(0.0, dur, n, endpoint=False)
    rng = np.random.default_rng(1042)
    noise = rng.standard_normal(n)
    # Smooth low-pass filter (~650 Hz cutoff) for warm broadcast air movement
    b, a = butter(4, 650.0 / (0.5 * sample_rate), btype="low")
    lp_noise = filtfilt(b, a, noise)
    # Soft sub-bass downward pitch sweep (82 Hz -> 42 Hz)
    f_inst = 82.0 - 40.0 * (t / dur)
    phase = 2.0 * np.pi * np.cumsum(f_inst) / sample_rate
    sub = 0.45 * np.sin(phase)
    # Smooth asymmetric attack/decay window (zero clicks)
    env = np.sin(np.pi * (t / dur) ** 0.72) ** 1.6
    raw = (lp_noise * 1.15 + sub) * env
    return _normalize_to_dbfs_rms(raw, target_rms_db=-18.0)


def _synth_spotlight_swell(sample_rate: int = BROADCAST_SAMPLE_RATE) -> np.ndarray:
    """Soft harmonic spotlight/loupe swell (0.25s, -20 dB RMS) on light-beam / loupe lock."""
    dur = 0.25
    n = int(round(dur * sample_rate))
    t = np.linspace(0.0, dur, n, endpoint=False)
    # Subtle warm fifth chord rising gently in pitch
    glide = 1.0 + 0.04 * (t / dur)
    ph1 = 2.0 * np.pi * np.cumsum(330.0 * glide) / sample_rate
    ph2 = 2.0 * np.pi * np.cumsum(495.0 * glide) / sample_rate
    ph3 = 2.0 * np.pi * np.cumsum(660.0 * glide) / sample_rate
    tone = 0.55 * np.sin(ph1) + 0.30 * np.sin(ph2) + 0.15 * np.sin(ph3)
    env = np.sin(np.pi * (t / dur)) ** 1.8
    raw = tone * env
    return _normalize_to_dbfs_rms(raw, target_rms_db=-20.0)


def _synth_rewind_tick(sample_rate: int = BROADCAST_SAMPLE_RATE) -> np.ndarray:
    """Crisp rewind tick + subtle reverse sweep (0.30s, -16 dB RMS) for WHAT-IF flash."""
    dur = 0.30
    n = int(round(dur * sample_rate))
    t = np.linspace(0.0, dur, n, endpoint=False)
    # Two crisp mechanical clicks at 0.05s and 0.14s + upward reverse zip sweep (900 -> 2400 Hz)
    tick_env = (
        np.exp(-((t - 0.05) / 0.008) ** 2)
        + 0.85 * np.exp(-((t - 0.14) / 0.007) ** 2)
    )
    ticks = tick_env * (0.7 * np.sin(2.0 * np.pi * 1650.0 * t) + 0.3 * np.sin(2.0 * np.pi * 2480.0 * t))
    f_sweep = 900.0 + 1500.0 * (t / dur) ** 1.4
    ph_sw = 2.0 * np.pi * np.cumsum(f_sweep) / sample_rate
    sweep = 0.35 * np.sin(ph_sw) * (np.sin(np.pi * (t / dur)) ** 1.4)
    raw = ticks + sweep
    return _normalize_to_dbfs_rms(raw, target_rms_db=-16.0)


def _synth_draw_tick(sample_rate: int = BROADCAST_SAMPLE_RATE) -> np.ndarray:
    """Crisp broadcast telestrator pen/vector draw tick (0.14s, -15 dB RMS) synced to arrow/line draw-on."""
    dur = 0.14
    n = int(round(dur * sample_rate))
    t = np.linspace(0.0, dur, n, endpoint=False)
    env = np.exp(-((t - 0.025) / 0.016) ** 2)
    tone = 0.65 * np.sin(2.0 * np.pi * 1420.0 * t) + 0.35 * np.sin(2.0 * np.pi * 2130.0 * t)
    raw = tone * env
    return _normalize_to_dbfs_rms(raw, target_rms_db=-15.0)


def _synth_tension_riser(sample_rate: int = BROADCAST_SAMPLE_RATE) -> np.ndarray:
    """Subtle low-mid tension riser (0.90s, -22 dB RMS — lowered -6 dB so voiceover stays crystal clear)."""
    dur = 0.90
    n = int(round(dur * sample_rate))
    t = np.linspace(0.0, dur, n, endpoint=False)
    rng = np.random.default_rng(2088)
    noise = rng.standard_normal(n)
    b, a = butter(4, [240.0 / (0.5 * sample_rate), 1800.0 / (0.5 * sample_rate)], btype="band")
    bp_noise = filtfilt(b, a, noise)
    f_inst = 95.0 + 185.0 * (t / dur) ** 1.6
    ph = 2.0 * np.pi * np.cumsum(f_inst) / sample_rate
    tone = 0.55 * np.sin(ph) + 0.25 * np.sin(2.0 * ph)
    # Rising ramp with smooth release right at the crest
    env = ((t / dur) ** 1.8) * np.clip((dur - t) / 0.05, 0.0, 1.0)
    raw = (0.75 * bp_noise + tone) * env
    return _normalize_to_dbfs_rms(raw, target_rms_db=-22.0)


def _synth_crowd_swell(sample_rate: int = BROADCAST_SAMPLE_RATE) -> np.ndarray:
    """Warm, subtle stadium crowd roar swell (1.25s, -19 dB RMS) blended cleanly on net contact."""
    dur = 1.25
    n = int(round(dur * sample_rate))
    t = np.linspace(0.0, dur, n, endpoint=False)
    rng = np.random.default_rng(4096)
    noise = rng.standard_normal(n)
    # Pink-ish stadium crowd band (280 Hz .. 2600 Hz)
    b1, a1 = butter(3, [280.0 / (0.5 * sample_rate), 2400.0 / (0.5 * sample_rate)], btype="band")
    crowd_mid = filtfilt(b1, a1, noise)
    b2, a2 = butter(2, 520.0 / (0.5 * sample_rate), btype="low")
    crowd_low = filtfilt(b2, a2, noise)
    # Fast swell on net contact (0.0 -> 0.22s), warm sustain, smooth tail decay
    attack = np.clip(t / 0.22, 0.0, 1.0) ** 1.4
    release = np.clip((dur - t) / 0.55, 0.0, 1.0) ** 1.5
    env = attack * release
    raw = (0.78 * crowd_mid + 0.35 * crowd_low) * env
    return _normalize_to_dbfs_rms(raw, target_rms_db=-19.0)


def _synth_goal_impact(sample_rate: int = BROADCAST_SAMPLE_RATE) -> np.ndarray:
    """Deep cinematic sub-bass impact hit + crisp transient (0.55s, -13 dB RMS) on the goal finish."""
    dur = 0.55
    n = int(round(dur * sample_rate))
    t = np.linspace(0.0, dur, n, endpoint=False)
    # Pitch-dropping sub punch (120 Hz -> 38 Hz)
    f_sub = 38.0 + 82.0 * np.exp(-t / 0.08)
    ph = 2.0 * np.pi * np.cumsum(f_sub) / sample_rate
    sub = np.sin(ph) * np.exp(-t / 0.16)
    # Crisp air click transient in first 25ms
    rng = np.random.default_rng(3099)
    click = rng.standard_normal(n) * np.exp(-t / 0.018)
    b, a = butter(3, 1400.0 / (0.5 * sample_rate), btype="low")
    click_lp = filtfilt(b, a, click)
    raw = (0.85 * sub + 0.45 * click_lp) * np.clip(t / 0.004, 0.0, 1.0)
    return _normalize_to_dbfs_rms(raw, target_rms_db=-13.0)


def ensure_tactical_sfx_bank(
    sfx_dir: Path | str = DEFAULT_SFX_DIR,
    sample_rate: int = BROADCAST_SAMPLE_RATE,
    force_regenerate: bool = False,
) -> Dict[str, Path]:
    """Synthesizes and caches all 6 programmatic broadcast SFX WAVs in `output/sfx/`."""
    out_dir = Path(sfx_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = {
        "freeze_whoosh": (out_dir / "freeze_whoosh.wav", _synth_freeze_whoosh),
        "spotlight_swell": (out_dir / "spotlight_swell.wav", _synth_spotlight_swell),
        "rewind_tick": (out_dir / "rewind_tick.wav", _synth_rewind_tick),
        "draw_tick": (out_dir / "draw_tick.wav", _synth_draw_tick),
        "tension_riser": (out_dir / "tension_riser.wav", _synth_tension_riser),
        "goal_impact": (out_dir / "goal_impact.wav", _synth_goal_impact),
        "crowd_swell": (out_dir / "crowd_swell.wav", _synth_crowd_swell),
    }
    paths: Dict[str, Path] = {}
    for key, (wav_p, fn) in specs.items():
        if force_regenerate or not wav_p.is_file():
            sig = fn(sample_rate=sample_rate)
            _write_stereo_wav_16bit(wav_p, sig, sample_rate=sample_rate)
            logger.info("[SFX] Generated %s (%d bytes)", wav_p, wav_p.stat().st_size)
        paths[key] = wav_p
    return paths


def build_sfx_cue_schedule(payload: Dict[str, Any], fps: float = 30.0) -> List[Dict[str, Any]]:
    """
    Computes exact timeline-synced SFX cues (`sfx_key`, `time_ms`, `beat_id`) from a
    Remotion director payload for freeze whooshes, spotlight/loupe swells, and rewind ticks.
    """
    cues: List[Dict[str, Any]] = []
    for seg in payload.get("segments", []) or []:
        dd = seg.get("director_data") or {}
        ct = dd.get("chapterTimeline") or {}
        bid = str(dd.get("beatId") or seg.get("id") or "")
        role = str(dd.get("beatRole") or "")
        t0_sec = float(seg.get("startTime", 0.0))
        pre_s = float(dd.get("preRollFrames", ct.get("preRollFrames", 0)) or 0) / max(1.0, fps)
        rew_f = int(dd.get("rewindFlashFrames", ct.get("rewindFlashFrames", 0)) or 0)
        fz_f = int(dd.get("freezeFrames", ct.get("freezeFrames", 0)) or 0)

        # 1) Rewind tick on WHAT-IF SIMULATION flash or progressive What-If reveal
        if ct.get("isWhatIfRewind") or rew_f > 0:
            cues.append({"sfx_key": "rewind_tick", "time_ms": int(round(t0_sec * 1000.0)), "beat_id": bid})
        elif dd.get("ghostSimulation") and role == "causal_freeze":
            sched = dd.get("revealSchedule") or []
            wi_f = int(sched[1].get("appear_at_frame", 75)) if len(sched) >= 2 else 75
            cues.append({"sfx_key": "rewind_tick", "time_ms": int(round((t0_sec + wi_f / max(1.0, fps)) * 1000.0)), "beat_id": bid})

        # 2) Subtle freeze whoosh on Beat A / Beat C / freeze entries
        if role in ("board_state_freeze", "causal_freeze") or (fz_f > 0 and not ct.get("isWhatIfRewind")):
            cues.append({"sfx_key": "freeze_whoosh", "time_ms": int(round((t0_sec + pre_s) * 1000.0)), "beat_id": bid})

        # 3) Soft spotlight/loupe swell on yellow light-beam or color loupe lock
        if dd.get("lightBeams") and (dd["lightBeams"].get("beams") or []):
            af = int(dd["lightBeams"]["beams"][0].get("appearAtFrame", 9) or 0)
            cues.append({"sfx_key": "spotlight_swell", "time_ms": int(round((t0_sec + pre_s + af / max(1.0, fps)) * 1000.0)), "beat_id": bid})
        elif dd.get("spotlightLoupe") and (dd["spotlightLoupe"].get("targets") or []):
            af = int(dd["spotlightLoupe"]["targets"][0].get("appearAtFrame", 0) or 0)
            cues.append({"sfx_key": "spotlight_swell", "time_ms": int(round((t0_sec + af / max(1.0, fps)) * 1000.0)), "beat_id": bid})

        # 4) Crisp telestrator draw tick synced to staggered arrows / defensive-line connectors
        sg = dd.get("structureGeometry") or {}
        if isinstance(sg, dict):
            draw_frames: List[int] = []
            for arr in (sg.get("arrows") or []):
                draw_frames.append(int(arr.get("appearAtFrame", 12) or 12))
            for pk in (sg.get("hatchedPockets") or []):
                draw_frames.append(int(pk.get("appearAtFrame", 8) or 8))
            for df in sorted(set(draw_frames))[:2]:
                cues.append({"sfx_key": "draw_tick", "time_ms": int(round((t0_sec + pre_s + df / max(1.0, fps)) * 1000.0)), "beat_id": bid})

    # 5) Subtle tension riser + sub-bass goal impact hit at exact rendered goal timestamp
    goal_ts = (payload.get("metadata") or {}).get("goal_rendered_video_ts_s")
    if goal_ts is not None:
        g_ms = int(round(float(goal_ts) * 1000.0))
        if g_ms >= 950:
            cues.append({"sfx_key": "tension_riser", "time_ms": g_ms - 900, "beat_id": "goal_riser"})
        cues.append({"sfx_key": "goal_impact", "time_ms": max(0, g_ms), "beat_id": "goal_impact"})

    # Sort chronologically and drop near-duplicate cues of the same sound within 150ms
    cues.sort(key=lambda c: (c["time_ms"], c["sfx_key"]))
    dedup: List[Dict[str, Any]] = []
    for c in cues:
        if dedup and dedup[-1]["sfx_key"] == c["sfx_key"] and abs(dedup[-1]["time_ms"] - c["time_ms"]) < 150:
            continue
        dedup.append(c)
    return dedup


def _build_ffmpeg_sfx_loudnorm_filter(
    sfx_inputs: List[Tuple[Path, int]],
    target_lufs: float = -14.0,
    true_peak_db: float = -1.5,
    lra: float = 11.0,
    voice_atempo: float = 1.0,
    trim_max_sec: Optional[float] = None,
) -> str:
    """
    Builds an FFmpeg filter_complex string mixing timed SFX onto input 0:a, applying
    -14 LUFS loudnorm, capping voice `atempo <= 1.15x`, and optionally applying a
    strict zero-overlap end-trim + 50ms fade-out so adjacent beats never double-start.
    """
    tempo_chain = ""
    if voice_atempo > 1.01:
        rem = min(MAX_VOICE_ATEMPO, float(voice_atempo))
        tempo_chain = f",atempo={rem:.4f}"
    parts: List[str] = [
        f"[0:a]aresample={BROADCAST_SAMPLE_RATE},aformat=sample_fmts=fltp:channel_layouts=stereo{tempo_chain}[voice]"
    ]
    mix_labels = ["[voice]"]
    for idx, (_path, delay_ms) in enumerate(sfx_inputs, 1):
        d = max(0, int(delay_ms))
        parts.append(
            f"[{idx}:a]aresample={BROADCAST_SAMPLE_RATE},aformat=sample_fmts=fltp:channel_layouts=stereo,"
            f"adelay={d}|{d}[sfx{idx}]"
        )
        mix_labels.append(f"[sfx{idx}]")

    if len(mix_labels) > 1:
        parts.append(
            f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:duration=first:dropout_transition=0:normalize=0[mixed]"
        )
        in_norm = "[mixed]"
    else:
        in_norm = "[voice]"

    trim_chain = ""
    if trim_max_sec is not None and float(trim_max_sec) > 0.25:
        tmax = float(trim_max_sec)
        fade_d = min(0.05, tmax * 0.2)
        fade_st = max(0.0, tmax - fade_d)
        trim_chain = f",atrim=0:{tmax:.4f},asetpts=PTS-STARTPTS,afade=t=out:st={fade_st:.4f}:d={fade_d:.4f}"

    parts.append(
        f"{in_norm}loudnorm=I={target_lufs:.1f}:TP={true_peak_db:.1f}:LRA={lra:.1f},"
        f"alimiter=limit=0.95:attack=3:release=40,aresample={BROADCAST_SAMPLE_RATE},"
        f"aformat=channel_layouts=stereo{trim_chain}[aout]"
    )
    return ";".join(parts)


def master_audio_wav(
    voice_wav: Path | str,
    out_wav: Path | str,
    sfx_cues: Optional[List[Dict[str, Any]]] = None,
    sfx_dir: Path | str = DEFAULT_SFX_DIR,
    target_lufs: float = -14.0,
    true_peak_db: float = -1.5,
    lra: float = 11.0,
    target_max_duration_sec: Optional[float] = None,
) -> Path:
    """Layers optional timed SFX cues onto a WAV and masters to -14 LUFS, 48kHz stereo PCM WAV."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required for broadcast audio mastering.")
    voice_p = Path(voice_wav)
    out_p = Path(out_wav)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    voice_atempo = 1.0
    if target_max_duration_sec is not None and float(target_max_duration_sec) > 0.5:
        try:
            pr_in = probe_audio_stream(voice_p)
            in_dur = float(pr_in.get("duration_sec") or 0.0)
            voice_atempo = compute_safe_voice_atempo(in_dur, float(target_max_duration_sec))
        except Exception:
            voice_atempo = 1.0

    sfx_bank = ensure_tactical_sfx_bank(sfx_dir)
    sfx_inputs: List[Tuple[Path, int]] = []
    for cue in (sfx_cues or []):
        sp = sfx_bank.get(str(cue.get("sfx_key", "")))
        if sp and sp.is_file():
            sfx_inputs.append((sp, int(cue.get("time_ms", 0))))

    fc = _build_ffmpeg_sfx_loudnorm_filter(
        sfx_inputs,
        target_lufs=target_lufs,
        true_peak_db=true_peak_db,
        lra=lra,
        voice_atempo=voice_atempo,
        trim_max_sec=target_max_duration_sec,
    )
    cmd = [ffmpeg, "-y", "-i", str(voice_p)]
    for sp, _ in sfx_inputs:
        cmd.extend(["-i", str(sp)])
    cmd.extend([
        "-filter_complex", fc,
        "-map", "[aout]",
        "-c:a", "pcm_s16le",
        "-ar", str(BROADCAST_SAMPLE_RATE),
        "-ac", "2",
        str(out_p),
    ])
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0 or not out_p.is_file():
        raise RuntimeError(f"FFmpeg WAV mastering failed: {res.stderr[-400:]}")
    return out_p


def master_final_video_audio(
    input_mp4: Path | str,
    output_mp4: Path | str,
    payload: Dict[str, Any],
    sfx_dir: Path | str = DEFAULT_SFX_DIR,
    target_lufs: float = -14.0,
    true_peak_db: float = -1.5,
    lra: float = 11.0,
) -> Dict[str, Any]:
    """
    Copies video stream losslessly (`-c:v copy`) while layering timed tactical SFX cues
    onto the Kokoro voiceover track and applying broadcast `-14 LUFS` `loudnorm` mastering
    (`48kHz stereo` AAC 192k, zero clipping). Safe to pass `output_mp4 == input_mp4`.
    """
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required for broadcast audio mastering.")
    in_p = Path(input_mp4)
    out_p = Path(output_mp4)
    in_place = in_p.resolve() == out_p.resolve()
    tmp_out = out_p.with_suffix(".mastered_tmp.mp4") if in_place else out_p
    tmp_out.parent.mkdir(parents=True, exist_ok=True)

    sfx_bank = ensure_tactical_sfx_bank(sfx_dir)
    cues = build_sfx_cue_schedule(payload)
    sfx_inputs: List[Tuple[Path, int]] = [
        (sfx_bank[c["sfx_key"]], int(c["time_ms"]))
        for c in cues
        if c["sfx_key"] in sfx_bank
    ]

    fc = _build_ffmpeg_sfx_loudnorm_filter(sfx_inputs, target_lufs=target_lufs, true_peak_db=true_peak_db, lra=lra)
    cmd = [ffmpeg, "-y", "-i", str(in_p)]
    for sp, _ in sfx_inputs:
        cmd.extend(["-i", str(sp)])
    cmd.extend([
        "-filter_complex", fc,
        "-map", "0:v:0",
        "-map", "[aout]",
        "-c:v", "copy",
        "-c:a", "aac", "-b:a", "192k",
        "-ar", str(BROADCAST_SAMPLE_RATE),
        "-ac", "2",
        "-movflags", "+faststart",
        str(tmp_out),
    ])
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0 or not tmp_out.is_file():
        raise RuntimeError(f"FFmpeg video audio mastering failed: {res.stderr[-400:]}")
    if in_place:
        shutil.move(str(tmp_out), str(out_p))

    probe = probe_audio_stream(out_p)
    logger.info(
        "[Audio Mastering] %s | sfx_cues=%d | %sHz %sch | max_vol=%.2f dB",
        out_p.name,
        len(sfx_inputs),
        probe["sample_rate"],
        probe["channels"],
        probe["max_volume_db"],
    )
    return {"output_path": str(out_p), "sfx_cues_applied": len(sfx_inputs), "probe": probe}


def probe_audio_stream(media_path: Path | str) -> Dict[str, Any]:
    """Probes audio stream metadata via `ffprobe` and peak level via FFmpeg `volumedetect`."""
    ffprobe = shutil.which("ffprobe")
    ffmpeg = shutil.which("ffmpeg")
    if not ffprobe or not ffmpeg:
        raise RuntimeError("ffprobe and ffmpeg are required to inspect mastered audio.")

    p = Path(media_path)
    r_pr = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=codec_name,sample_rate,channels,duration", "-of", "json", str(p)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True,
    )
    streams = (json.loads(r_pr.stdout).get("streams") or [{}])
    st = streams[0] if streams else {}

    r_vd = subprocess.run(
        [ffmpeg, "-i", str(p), "-af", "volumedetect", "-f", "null", "-"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    max_v = -99.0
    mean_v = -99.0
    m_max = re.search(r"max_volume:\s*(-?\d+(?:\.\d+)?)\s*dB", r_vd.stderr)
    m_mean = re.search(r"mean_volume:\s*(-?\d+(?:\.\d+)?)\s*dB", r_vd.stderr)
    if m_max:
        max_v = float(m_max.group(1))
    if m_mean:
        mean_v = float(m_mean.group(1))

    return {
        "codec_name": str(st.get("codec_name", "")),
        "sample_rate": int(st.get("sample_rate") or 0),
        "channels": int(st.get("channels") or 0),
        "duration_sec": float(st.get("duration") or 0.0),
        "max_volume_db": max_v,
        "mean_volume_db": mean_v,
        "zero_clipping": bool(max_v <= -0.1),
    }


def audit_rendered_mp4_silence(
    mp4_path: Path | str,
    max_silence_sec: float = 0.65,
    max_climax_silence_sec: float = 0.85,
    noise_db: float = -38.0,
    climax_window_s: Optional[Tuple[float, float]] = None,
) -> Dict[str, Any]:
    """
    Audits a final rendered MP4 (or audio WAV) via FFmpeg `silencedetect` to verify
    there are zero unintended dead-air voids > `max_silence_sec` (`0.65s`), allowing
    up to `max_climax_silence_sec` (`0.85s`) ONLY when overlapping `climax_window_s`.
    """
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required for rendered MP4 silence auditing.")
    p = Path(mp4_path)
    if not p.is_file():
        raise FileNotFoundError(f"Rendered media not found for silence audit: {p}")

    probe = probe_audio_stream(p)
    total_dur = float(probe.get("duration_sec") or 0.0)

    res = subprocess.run(
        [
            ffmpeg, "-hide_banner", "-i", str(p),
            "-af", f"silencedetect=noise={float(noise_db):.1f}dB:d=0.15",
            "-f", "null", "-",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    silences: List[Dict[str, Any]] = []
    open_start: Optional[float] = None
    for line in res.stderr.splitlines():
        m_st = re.search(r"silence_start:\s*(-?\d+(?:\.\d+)?)", line)
        if m_st:
            open_start = max(0.0, float(m_st.group(1)))
            continue
        m_end = re.search(
            r"silence_end:\s*(-?\d+(?:\.\d+)?)\s*\|\s*silence_duration:\s*(-?\d+(?:\.\d+)?)",
            line,
        )
        if m_end:
            e_s = float(m_end.group(1))
            d_s = float(m_end.group(2))
            s_s = open_start if open_start is not None else max(0.0, e_s - d_s)
            open_start = None
            silences.append({"start_s": round(s_s, 4), "end_s": round(e_s, 4), "duration_s": round(d_s, 4)})

    if open_start is not None and total_dur > open_start:
        d_tail = total_dur - open_start
        if d_tail >= 0.15:
            silences.append({"start_s": round(open_start, 4), "end_s": round(total_dur, 4), "duration_s": round(d_tail, 4)})

    violations: List[str] = []
    max_sil = 0.0
    for s_item in silences:
        s_s = float(s_item["start_s"])
        e_s = float(s_item["end_s"])
        d_s = float(s_item["duration_s"])
        if d_s > max_sil:
            max_sil = d_s
        in_climax = False
        if climax_window_s is not None:
            cw0, cw1 = float(climax_window_s[0]), float(climax_window_s[1])
            in_climax = (e_s >= cw0 and s_s <= cw1)
        allowed = float(max_climax_silence_sec) if in_climax else float(max_silence_sec)
        s_item["in_climax_window"] = in_climax
        s_item["allowed_sec"] = allowed
        if d_s > allowed + 1e-3:
            violations.append(
                f"dead-air void [{s_s:.2f}s..{e_s:.2f}s] duration={d_s:.2f}s > {allowed:.2f}s"
            )

    return {
        "passed": len(violations) == 0,
        "mp4_path": str(p),
        "noise_db": float(noise_db),
        "max_silence_sec": float(max_silence_sec),
        "max_climax_silence_sec": float(max_climax_silence_sec),
        "total_duration_sec": round(total_dur, 4),
        "silences": silences,
        "max_detected_silence_sec": round(max_sil, 4),
        "violations": violations,
    }
