"""
Full-Match Multi-Chapter Tactical Documentary Builder (`>= 420s`, 6 chapters).

Bridges Data-First per-slice tracking (`slice_tracking_manifest.json` from 5–6 clean
uncut climax windows) into:
  1. `generate_fullmatch_documentary()`: strict live `gemini-2.5-flash` call via
     `.env` `PASS3_GEMINI_API_KEY` (`allow_offline_fallback=False` default) producing a
     varied 6-chapter LE COACH documentary totaling **420–540s (7–9 min)** with zero
     textbook definitions, zero raw clock stamps, and exact per-slice grounding.
  2. `build_fullmatch_remotion_payload()`: builds a multi-slice Remotion payload where
     every chapter draws from its own sliced `.mp4` window (clean raw footage only),
     keeps moving footage `>= 60%` / freezes `<= 40%` / max single freeze `<= 7.5s`,
     intro `<= 10.0s` over moving video, and outro `<= 14.0s`.
"""

from __future__ import annotations

import base64
import json
import logging
import math
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import requests

from vision_pipeline.director_remotion_builder import (
    _extract_sharp_freeze_jpg,
    _extract_speed_ramped_subclip,
    _tokenize_caption_text,
    compute_pacing_audit,
)
from vision_pipeline.pass3_identity_solver import diagnose_pass3_api_key, load_pass3_api_key
from vision_pipeline.timeline_to_remotion_adapter import DEFAULT_ASSET_BASE_URL
from vision_pipeline.tactical_director import (
    DEFAULT_TAIL_PAD_SEC,
    DEFAULT_TTS_SPEED,
    FREEZE_BEAT_MAX_SEC,
    INTRO_MAX_SEC,
    OUTRO_MAX_SEC,
    _emit_live_director_stdout,
    _estimate_beat_duration_sec,
    _extract_gemini_token_usage,
    _raise_live_llm_gate_error,
    build_chapter_contact_sheet,
    find_jargon_violations,
    find_meta_narration_violations,
    find_textbook_definition_violations,
    strip_raw_clock_stamps,
)

logger = logging.getLogger("vision_pipeline.fullmatch_documentary_builder")

CHAPTER_ANGLE_SLOTS = (
    "Opening Threat & Pressing Trap",
    "Goalkeeper & Box-Defense Test",
    "Final-Third Breakthrough & Trigger",
    "Decisive Goal Breakdown",
    "Momentum Shift & Response",
    "Late Winner / Closing Verdict",
)


def _fmt_mmss(sec: float) -> str:
    s = max(0, int(round(sec)))
    return f"{s // 60:02d}:{s % 60:02d}"


def _build_slice_summary_for_prompt(win: Dict[str, Any], idx: int) -> Dict[str, Any]:
    det_counts: Dict[str, Any] = {}
    det_p = win.get("universal_tactical_detections")
    if det_p and Path(str(det_p)).is_file():
        try:
            det_counts = json.loads(Path(str(det_p)).read_text(encoding="utf-8")).get("summary_counts") or {}
        except Exception:
            pass
    et_summary: Dict[str, Any] = {}
    et_p = win.get("tactical_event_timeline")
    if et_p and Path(str(et_p)).is_file():
        try:
            et = json.loads(Path(str(et_p)).read_text(encoding="utf-8"))
            seqs = et.get("sequences") or []
            et_summary = {
                "sequence_count": len(seqs),
                "outcomes": et.get("outcome_counts"),
                "peak_active_pressers": max((int(s.get("peak_active_pressers", 0)) for s in seqs), default=0),
                "peak_retreating_screeners": max((int(s.get("peak_retreating_screeners", 0)) for s in seqs), default=0),
            }
        except Exception:
            pass
    return {
        "chapter_index": idx,
        "chapter_id": f"fm_ch{idx:02d}",
        "angle_slot": CHAPTER_ANGLE_SLOTS[(idx - 1) % len(CHAPTER_ANGLE_SLOTS)],
        "story_id": win.get("story_id"),
        "headline": win.get("arc_title"),
        "consequence_type": win.get("consequence_type"),
        "period": win.get("period"),
        "clock_range": win.get("clock_range"),
        "duration_sec": win.get("duration_sec"),
        "detector_counts": det_counts,
        "event_timeline": et_summary,
    }


def _build_default_chapter_beats(
    idx: int,
    win: Dict[str, Any],
    home_name: str,
    away_name: str,
    per_chapter_sec: float,
) -> List[Dict[str, Any]]:
    """
    Constructs a snappy, moving-heavy 5-beat chapter (~65–72s each) anchored strictly to one
    sliced climax window (`~76%` moving / `~24%` frozen, max single freeze `<= 5.5s`).
    """
    ch_id = f"fm_ch{idx:02d}"
    dur = float(win.get("duration_sec", 25.0) or 25.0)
    title = str(win.get("arc_title") or CHAPTER_ANGLE_SLOTS[(idx - 1) % len(CHAPTER_ANGLE_SLOTS)])
    clk_range = str(win.get("clock_range") or "00:00-00:25")
    t_setup = round(max(1.0, dur * 0.18), 2)
    t_dec = round(max(t_setup + 2.5, dur * 0.56), 2)
    t_payoff = round(min(max(t_dec + 1.0, dur - 0.5), dur * 0.60), 2)

    # Budget: build-up (moving 14s) -> board freeze (4.5s) -> live loupe (16s) -> causal freeze (5.5s) -> payoff (26s moving)
    # Wait: scale moving beats smoothly so 6 chapters + 9s intro + 12s outro >= min_duration_sec!
    freeze_a = 4.2
    freeze_c = 5.5
    moving_total = max(42.0, per_chapter_sec - freeze_a - freeze_c)
    buildup_s = round(moving_total * 0.30, 2)
    loupe_s = round(moving_total * 0.30, 2)
    payoff_s = round(moving_total - buildup_s - loupe_s, 2)

    return [
        {
            "beat_id": f"{ch_id}_01_buildup",
            "beat_role": "chapter_buildup",
            "chapter_id": ch_id,
            "slice_path": win.get("slice_path"),
            "title": title,
            "clock": clk_range,
            "slice_start_sec": 0.0,
            "slice_end_sec": round(min(dur, max(3.0, t_setup + 4.0)), 2),
            "playback_mode": "normal_1.0x",
            "freeze_max_sec": 0.0,
            "estimated_duration_sec": buildup_s,
            "narration_text": f"Here is the phase that sets up {title} as {home_name} and {away_name} fight for the central corridor.",
            "visual_layers": ["spotlight"],
        },
        {
            "beat_id": f"{ch_id}_02_board",
            "beat_role": "board_state_freeze",
            "chapter_id": ch_id,
            "slice_path": win.get("slice_path"),
            "title": f"{title} — Shape",
            "clock": clk_range,
            "slice_freeze_sec": t_setup,
            "playback_mode": "freeze",
            "freeze_max_sec": freeze_a,
            "estimated_duration_sec": freeze_a,
            "narration_text": f"Notice how the defensive line compresses centrally while the wide channel stays stretched.",
            "visual_layers": ["structure_geometry"],
        },
        {
            "beat_id": f"{ch_id}_03_loupe",
            "beat_role": "loupe_motion",
            "chapter_id": ch_id,
            "slice_path": win.get("slice_path"),
            "title": f"{title} — Trigger",
            "clock": clk_range,
            "slice_start_sec": t_setup,
            "slice_end_sec": t_dec,
            "playback_mode": "normal_1.0x",
            "freeze_max_sec": 0.0,
            "estimated_duration_sec": loupe_s,
            "narration_text": f"Watch the exact moment the ball carrier shifts pace and draws the nearest marker out of position.",
            "visual_layers": ["spotlight_loupe"],
        },
        {
            "beat_id": f"{ch_id}_04_causal",
            "beat_role": "causal_freeze",
            "chapter_id": ch_id,
            "slice_path": win.get("slice_path"),
            "title": f"{title} — Decision",
            "clock": clk_range,
            "slice_freeze_sec": t_dec,
            "playback_mode": "freeze",
            "freeze_max_sec": freeze_c,
            "zoom_scale": 1.36,
            "estimated_duration_sec": freeze_c,
            "narration_text": f"Why does this sequence turn dangerous right here? Because the support runner hits the open seam ahead of the recovering defender.",
            "visual_layers": ["light_beam", "structure_geometry"],
            "reveal_schedule": [
                {"element": "light_beam", "appear_at_frame": 9, "role": "focus"},
                {"element": "causal_arrow", "appear_at_frame": 54, "role": "reveal"},
            ],
        },
        {
            "beat_id": f"{ch_id}_05_payoff",
            "beat_role": "unfrozen_payoff",
            "chapter_id": ch_id,
            "slice_path": win.get("slice_path"),
            "title": f"{title} — Outcome",
            "clock": clk_range,
            "slice_start_sec": t_payoff,
            "slice_end_sec": round(dur, 2),
            "playback_mode": "normal_1.0x",
            "freeze_max_sec": 0.0,
            "estimated_duration_sec": payoff_s,
            "narration_text": f"Let it play straight through to see the consequence unfold inside the box and shift the rhythm of the match.",
            "visual_layers": ["spotlight"],
        },
    ]


def generate_fullmatch_documentary(
    rich_dossier_path: Path | str,
    slice_manifest_path: Path | str,
    out_path: Path | str,
    target_chapters: int = 6,
    min_duration_sec: float = 420.0,
    api_key: Optional[str] = None,
    dotenv_path: Optional[Path] = None,
    allow_offline_fallback: bool = False,
    force_regenerate: bool = False,
    max_retries: int = 3,
    base_backoff_sec: float = 1.0,
) -> Dict[str, Any]:
    """
    Produces a varied 5–6 chapter full-match LE COACH documentary (`>= min_duration_sec`,
    default `420s` / 7+ min) driven by live `gemini-2.5-flash` from `.env` `PASS3_GEMINI_API_KEY`.
    Enforces strict live gate (`allow_offline_fallback=False` default), zero textbook filler,
    zero raw timestamps, and moving-heavy screen-time budgets (`>= 60%` moving / `<= 40%` frozen).
    """
    target_out = Path(out_path)
    if target_out.is_file() and not force_regenerate:
        try:
            cached = json.loads(target_out.read_text(encoding="utf-8"))
            if cached.get("schema_version") == "4.0_fullmatch_le_coach" and cached.get("chapters"):
                if (not allow_offline_fallback) and cached.get("director_mode") != "gemini_2.5_flash":
                    logger.info("[FullMatch Director] Cached file is not live gemini_2.5_flash; regenerating.")
                else:
                    return cached
        except Exception:
            pass

    dossier = json.loads(Path(rich_dossier_path).read_text(encoding="utf-8"))
    manifest = json.loads(Path(slice_manifest_path).read_text(encoding="utf-8"))
    windows = list(manifest.get("windows") or [])[: max(1, int(target_chapters))]
    if not windows:
        raise RuntimeError(f"No sliced climax windows found in {slice_manifest_path}")

    meta = dossier.get("metadata") or {}
    home_name = str((meta.get("home_team") or {}).get("name", "Home"))
    away_name = str((meta.get("away_team") or {}).get("name", "Away"))
    team_summary = dossier.get("team_summary") or {}
    hs, as_ = team_summary.get("home") or {}, team_summary.get("away") or {}
    score_str = f"{hs.get('goals', 0)} - {as_.get('goals', 0)}"
    paradox_hooks = list(dossier.get("paradox_hooks") or [])
    top_hook = paradox_hooks[0]["headline"] if paradox_hooks else f"{home_name} vs {away_name} tactical breakdown"

    intro_sec = 9.0
    outro_sec = 12.0
    eff_min_total = max(420.0, float(min_duration_sec))
    per_ch_sec = max(68.0, math.ceil(((eff_min_total - intro_sec - outro_sec) / float(len(windows))) + 2.0))

    slice_summaries = [_build_slice_summary_for_prompt(w, i) for i, w in enumerate(windows, 1)]
    strips_dir = target_out.parent / "fullmatch_strips"
    strips_dir.mkdir(parents=True, exist_ok=True)
    contact_sheets: List[Tuple[str, Path]] = []
    for i, w in enumerate(windows, 1):
        sp = w.get("slice_path")
        if sp and Path(str(sp)).is_file():
            d_w = float(w.get("duration_sec", 20.0) or 20.0)
            cs = build_chapter_contact_sheet(
                raw_video_path=Path(str(sp)),
                t_setup_sec=max(0.5, d_w * 0.18),
                t_decision_sec=max(1.5, d_w * 0.56),
                t_outcome_sec=max(2.5, d_w * 0.85),
                out_jpg=strips_dir / f"fm_ch{i:02d}.jpg",
                clip_start_abs_sec=0.0,
                chapter_label=f"CH{i}",
                verified_outcome=str(w.get("consequence_type") or ""),
            )
            if cs is not None:
                contact_sheets.append((f"fm_ch{i:02d}", cs))

    key_diag = diagnose_pass3_api_key(dotenv_path=dotenv_path)
    eff_key = api_key.strip() if api_key is not None else load_pass3_api_key(dotenv_path=dotenv_path)
    director_mode = "offline_tactical_analyst"
    director_source = "offline_tactical_analyst"
    live_usage: Optional[Dict[str, int]] = None
    failure_reason: Optional[str] = None
    llm_overrides: Dict[str, str] = {}
    llm_chapter_titles: Dict[str, str] = {}

    if eff_key:
        prompt_obj = {
            "match": f"{home_name} vs {away_name}",
            "scoreline": score_str,
            "paradox_hook": top_hook,
            "team_summary": team_summary,
            "substitutions": (dossier.get("substitutions") or [])[:8],
            "target_total_duration_sec": int(round(eff_min_total + 30.0)),
            "chapters": slice_summaries,
        }
        prompt = (
            "You are LE COACH, a gripping Tifo / The Athletic style broadcast football analyst writing a 7-to-9-minute full-match documentary.\n"
            f"Telemetry & 6 climax chapters:\n{json.dumps(prompt_obj, ensure_ascii=False)}\n\n"
            "Write energetic, natural, spoken football narration (~160 wpm) for EVERY beat_id:\n"
            "- Intro: `fm_00_paradox` (18-24 words, punchy match thesis over moving highlights).\n"
            "- For each chapter `fm_ch01`..`fm_ch0N`:\n"
            "  - `fm_chXX_01_buildup` (35-48 words, live moving build-up connecting prior match context)\n"
            "  - `fm_chXX_02_board` (10-12 words, snappy 4s shape freeze)\n"
            "  - `fm_chXX_03_loupe` (35-48 words, live moving trigger tracking key runner/carrier)\n"
            "  - `fm_chXX_04_causal` (12-15 words, snappy 5.5s decision freeze with a sharp '?' question)\n"
            "  - `fm_chXX_05_payoff` (55-75 words, live outcome breakdown & tactical consequence)\n"
            "- Outro: `fm_99_outro` (24-30 words, stat-backed proof + crisp binary debate question).\n"
            "HARD BANS:\n"
            "- ZERO textbook definitions ('Notice the pinning: ...', 'That is overload to isolate — ...', 'meaning the open pocket...').\n"
            "- ZERO detector names ('detector 1..5', 'universal_tactical_detections', 'man_marking_pairs').\n"
            "- ZERO raw clock timestamps (never '40:44' or '60:34'), ZERO 'units', ZERO 'TRACK'/'ST<id>', ZERO meta-editing phrases ('freeze the board', 'hold the frame', 'unfreeze it').\n"
            'Return ONLY valid JSON: {"chapter_titles": {"fm_ch01": "..."}, "narrations": {"fm_00_paradox": "...", ...}}'
        )
        parts: List[Dict[str, Any]] = [{"text": prompt}]
        for ch_k, cs_p in contact_sheets[:6]:
            parts.append({"text": f"Contact sheet {ch_k} (SETUP | DECISION | OUTCOME):"})
            parts.append({"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(cs_p.read_bytes()).decode("ascii")}})

        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={eff_key}"
        body = {"contents": [{"parts": parts}], "generationConfig": {"responseMimeType": "application/json", "temperature": 0.35}}
        for attempt in range(max(1, int(max_retries))):
            try:
                resp = requests.post(url, json=body, timeout=90)
                if resp.status_code == 200:
                    rj = resp.json()
                    live_usage = _extract_gemini_token_usage(rj)
                    parsed = json.loads(rj["candidates"][0]["content"]["parts"][0]["text"])
                    n_map = parsed.get("narrations") if isinstance(parsed, dict) else None
                    if isinstance(n_map, dict) and len(n_map) >= (len(windows) * 4):
                        safe_n: Dict[str, str] = {}
                        for k_b, v_b in n_map.items():
                            txt = strip_raw_clock_stamps(str(v_b))
                            if (
                                txt
                                and not find_jargon_violations(txt)
                                and not find_meta_narration_violations(txt)
                                and not find_textbook_definition_violations(txt)
                            ):
                                safe_n[str(k_b)] = txt
                        if len(safe_n) >= (len(windows) * 3):
                            llm_overrides = safe_n
                            if isinstance(parsed.get("chapter_titles"), dict):
                                llm_chapter_titles = {str(k): str(v) for k, v in parsed["chapter_titles"].items() if str(v).strip()}
                            director_mode = "gemini_2.5_flash"
                            director_source = "gemini:gemini-2.5-flash"
                            _emit_live_director_stdout(live_usage)
                            break
                        failure_reason = f"Only {len(safe_n)}/{len(n_map)} Gemini beats passed safety/textbook/jargon guards"
                    else:
                        failure_reason = f"Gemini JSON schema invalid: {str(parsed)[:240]}"
                    break
                if resp.status_code in (429, 500, 502, 503, 504) and attempt + 1 < max_retries:
                    time.sleep(float(base_backoff_sec) * (2.0 ** attempt))
                    continue
                failure_reason = f"gemini-2.5-flash HTTP {resp.status_code}: {str(resp.text)[:400]}"
                break
            except Exception as exc:
                failure_reason = f"{type(exc).__name__}: {exc}"
                if attempt + 1 < max_retries:
                    time.sleep(float(base_backoff_sec) * (2.0 ** attempt))
                    continue
                break
    else:
        failure_reason = f"PASS3_GEMINI_API_KEY not found (source={key_diag['source']}, dotenv={key_diag['dotenv_path']}, exists={key_diag['dotenv_exists']})"

    if (not allow_offline_fallback) and director_mode != "gemini_2.5_flash":
        _raise_live_llm_gate_error(
            dotenv_path=str(key_diag["dotenv_path"]),
            dotenv_exists=bool(key_diag["dotenv_exists"]),
            reason=str(failure_reason or "Live gemini-2.5-flash failed"),
        )

    chapters: List[Dict[str, Any]] = []
    flat_beats: List[Dict[str, Any]] = []

    # Intro over moving footage of climax #1 (<= 10.0s)
    intro_narr = llm_overrides.get("fm_00_paradox") or f"{top_hook}. Six decisive sequences reveal why this match swung the way it did."
    intro_beat = {
        "beat_id": "fm_00_paradox",
        "beat_role": "paradox_hook",
        "chapter_id": "chapter_00_paradox_hook",
        "slice_path": windows[0].get("slice_path"),
        "title": "Match Thesis Hook",
        "clock": str(windows[0].get("clock_range") or "00:00"),
        "slice_start_sec": 0.0,
        "slice_end_sec": min(float(windows[0].get("duration_sec", 10.0)), intro_sec),
        "playback_mode": "normal_1.0x",
        "freeze_max_sec": 0.0,
        "estimated_duration_sec": min(INTRO_MAX_SEC, max(6.0, intro_sec)),
        "narration_text": intro_narr,
        "visual_layers": ["paradox_hook"],
        "focus_entities": {
            "home_team": home_name,
            "away_team": away_name,
            "scoreline": score_str,
            "paradox_headline": top_hook,
            "stat_chips": [
                {"label": "POSSESSION", "value": f"{hs.get('possession_pct', 50):.0f}% vs {as_.get('possession_pct', 50):.0f}%", "accentColor": "#38BDF8"},
                {"label": "SHOTS", "value": f"{hs.get('shots', 0)} vs {as_.get('shots', 0)}", "accentColor": "#F59E0B"},
                {"label": "GK SAVES", "value": f"{hs.get('gk_saves', 0)} vs {as_.get('gk_saves', 0)}", "accentColor": "#A855F7"},
            ],
        },
    }
    chapters.append({"chapter_id": "chapter_00_paradox_hook", "chapter_type": "paradox_hook", "title": "Match Thesis Hook", "clock_range": intro_beat["clock"], "beats": [intro_beat]})
    flat_beats.append(intro_beat)

    # 6 Full-Match Tactical Chapters
    for idx, win in enumerate(windows, 1):
        ch_id = f"fm_ch{idx:02d}"
        c_beats = _build_default_chapter_beats(idx, win, home_name, away_name, per_chapter_sec=per_ch_sec)
        for b in c_beats:
            if b["beat_id"] in llm_overrides:
                b["narration_text"] = llm_overrides[b["beat_id"]]
                # Respect hard freeze caps while keeping moving beats rich enough to hit >= min_duration_sec
                if b["beat_role"] in ("board_state_freeze", "causal_freeze"):
                    b["estimated_duration_sec"] = min(float(b["freeze_max_sec"]), max(3.5, _estimate_beat_duration_sec(b["narration_text"], min_sec=3.8)))
                else:
                    b["estimated_duration_sec"] = max(float(b["estimated_duration_sec"]), _estimate_beat_duration_sec(b["narration_text"], min_sec=8.0))
        ch_title = llm_chapter_titles.get(ch_id) or str(win.get("arc_title") or CHAPTER_ANGLE_SLOTS[(idx - 1) % len(CHAPTER_ANGLE_SLOTS)])
        chapters.append({
            "chapter_id": ch_id,
            "chapter_type": "tactical_fullmatch",
            "title": ch_title,
            "clock_range": str(win.get("clock_range") or ""),
            "consequence_type": win.get("consequence_type"),
            "slice_path": win.get("slice_path"),
            "beats": c_beats,
        })
        flat_beats.extend(c_beats)

    # Merged Compact Stats Proof + Debate Outro (<= 14.0s)
    outro_narr = llm_overrides.get("fm_99_outro") or (
        f"Across ninety minutes {home_name} edged possession at {hs.get('possession_pct', 50):.0f}%, "
        f"yet {away_name} took the decisive moments. Which turning point decided this match? Drop your verdict below."
    )
    outro_beat = {
        "beat_id": "fm_99_outro",
        "beat_role": "stats_proof_outro",
        "chapter_id": "chapter_99_outro",
        "slice_path": windows[-1].get("slice_path"),
        "title": "Proof & Final Verdict",
        "clock": str(windows[-1].get("clock_range") or "90:00"),
        "playback_mode": "normal_1.0x",
        "freeze_max_sec": 0.0,
        "backdrop_dim_opacity": 0.86,
        "estimated_duration_sec": min(OUTRO_MAX_SEC, max(9.0, outro_sec)),
        "narration_text": outro_narr,
        "visual_layers": ["stats_proof_card"],
        "focus_entities": {"scoreline": score_str},
    }
    chapters.append({"chapter_id": "chapter_99_outro", "chapter_type": "stats_proof_outro", "title": "Proof & Final Verdict", "clock_range": "FT", "beats": [outro_beat]})
    flat_beats.append(outro_beat)

    total_est = round(sum(float(b["estimated_duration_sec"]) for b in flat_beats), 2)
    sb = {
        "schema_version": "4.0_fullmatch_le_coach",
        "source": director_source,
        "director_mode": director_mode,
        "token_usage": live_usage,
        "tts_speed": DEFAULT_TTS_SPEED,
        "tail_pad_sec": DEFAULT_TAIL_PAD_SEC,
        "match": f"{home_name} vs {away_name}",
        "scoreline": score_str,
        "team_summary": team_summary,
        "headline": f"{home_name} vs {away_name}: {top_hook}",
        "target_chapters": len(windows),
        "min_duration_sec": float(min_duration_sec),
        "total_estimated_duration_sec": total_est,
        "chapters": chapters,
        "beats": flat_beats,
    }
    target_out.parent.mkdir(parents=True, exist_ok=True)
    target_out.write_text(json.dumps(sb, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(
        "[FullMatch Director] Saved %s (%d chapters, %d beats, ~%.1fs, director_mode=%s)",
        target_out,
        len(chapters),
        len(flat_beats),
        total_est,
        director_mode,
    )
    return sb


def build_fullmatch_remotion_payload(
    storyboard_path: Path | str,
    run_dir: Path | str,
    docker_renders_dir: Path,
    fps: float = 30.0,
    asset_base_url: str = DEFAULT_ASSET_BASE_URL,
    extract_media: bool = True,
) -> Dict[str, Any]:
    """
    Converts a `4.0_fullmatch_le_coach` storyboard into a multi-slice Remotion payload
    ready for `TacticalMasterclass`, with exact moving-vs-frozen pacing audit (`>= 60%` moving).
    """
    sb = json.loads(Path(storyboard_path).read_text(encoding="utf-8"))
    run_dir = Path(run_dir)
    docker_renders_dir = Path(docker_renders_dir)
    assets_clips = docker_renders_dir / "clips"
    assets_frames = docker_renders_dir / "frames"
    assets_audio = docker_renders_dir / "audio" / "director_v2"
    if extract_media:
        for d in (assets_clips, assets_frames, assets_audio):
            d.mkdir(parents=True, exist_ok=True)

    segments: List[Dict[str, Any]] = []
    subtitles: List[Dict[str, Any]] = []
    cursor_sec = 0.0
    total_beats = len(sb.get("beats") or [])
    ts = sb.get("team_summary") or {}
    hs, as_ = ts.get("home") or {}, ts.get("away") or {}

    for idx, beat in enumerate(sb.get("beats") or [], 1):
        bid = str(beat["beat_id"])
        role = str(beat.get("beat_role") or "")
        narr = str(beat.get("narration_text") or "")
        aud_sec = float(beat.get("audio_duration_sec", 0.0) or 0.0)
        est_sec = float(beat.get("estimated_duration_sec", 6.0) or 6.0)
        dur_sec = max(est_sec, (aud_sec + DEFAULT_TAIL_PAD_SEC) if aud_sec > 0 else est_sec)
        if role == "paradox_hook":
            dur_sec = min(INTRO_MAX_SEC, max(6.0, (aud_sec + DEFAULT_TAIL_PAD_SEC) if aud_sec > 0 else dur_sec))
        elif role == "stats_proof_outro":
            dur_sec = min(OUTRO_MAX_SEC, max(8.0, (aud_sec + DEFAULT_TAIL_PAD_SEC) if aud_sec > 0 else dur_sec))
        seg_frames = int(math.ceil(dur_sec * fps))
        seg_sec_exact = seg_frames / float(fps)

        freeze_frames = 0
        resume_frames = seg_frames
        if role in ("board_state_freeze", "causal_freeze"):
            cap_s = min(FREEZE_BEAT_MAX_SEC, float(beat.get("freeze_max_sec", 5.5) or 5.5))
            freeze_frames = min(seg_frames, int(round(cap_s * fps)))
            resume_frames = max(0, seg_frames - freeze_frames)

        slice_p = Path(str(beat.get("slice_path") or ""))
        clip_name = f"fm_{bid}.mp4"
        freeze_name = f"fm_{bid}_freeze.jpg"
        audio_name = f"fm_{bid}.wav"
        freeze_url: Optional[str] = None
        if extract_media and slice_p.is_file():
            cap_w = cv2.VideoCapture(str(slice_p))
            w_fps = float(cap_w.get(cv2.CAP_PROP_FPS) or 50.0)
            w_dur = float(cap_w.get(cv2.CAP_PROP_FRAME_COUNT) or 0) / max(1.0, w_fps)
            cap_w.release()
            if role in ("board_state_freeze", "causal_freeze"):
                f_sec = float(beat.get("slice_freeze_sec", w_dur * 0.5))
                _extract_sharp_freeze_jpg(slice_p, int(round(f_sec * w_fps)), assets_frames / freeze_name, window=4)
                freeze_url = f"{asset_base_url}/frames/{freeze_name}"
                if resume_frames > 0:
                    pre_s = max(0.0, f_sec - (resume_frames / float(fps)))
                    _extract_speed_ramped_subclip(slice_p, pre_s, max(0.5, f_sec - pre_s), (resume_frames / float(fps)) + 0.2, 1.0, assets_clips / clip_name, fps=int(fps))
            else:
                s0 = max(0.0, float(beat.get("slice_start_sec", 0.0)))
                s1 = min(w_dur, float(beat.get("slice_end_sec", w_dur)))
                raw_span = max(1.0, s1 - s0)
                speed = max(0.35, min(1.25, raw_span / max(1.0, seg_sec_exact)))
                _extract_speed_ramped_subclip(slice_p, s0, raw_span, seg_sec_exact + 0.2, speed, assets_clips / clip_name, fps=int(fps))
            wav_src = Path(str(beat.get("audio_wav_path") or ""))
            if wav_src.is_file():
                shutil.copy2(wav_src, assets_audio / audio_name)
        elif role in ("board_state_freeze", "causal_freeze"):
            freeze_url = f"{asset_base_url}/frames/{freeze_name}"

        focus = beat.get("focus_entities") or {}
        paradox_intro = None
        stats_proof_card = None
        if role == "paradox_hook":
            paradox_intro = {
                "homeTeam": str(focus.get("home_team") or hs.get("team_name") or "Home"),
                "awayTeam": str(focus.get("away_team") or as_.get("team_name") or "Away"),
                "scoreline": str(focus.get("scoreline") or sb.get("scoreline") or ""),
                "paradoxHeadline": str(focus.get("paradox_headline") or sb.get("headline") or ""),
                "subtitle": "LE COACH · FULL-MATCH BREAKDOWN",
                "statChips": list(focus.get("stat_chips") or []),
                "backgroundVideoUrl": f"{asset_base_url}/clips/{clip_name}",
            }
        elif role == "stats_proof_outro":
            stats_proof_card = {
                "title": "FULL-MATCH TELEMETRY PROOF",
                "homeTeam": str(hs.get("team_name") or "Home"),
                "awayTeam": str(as_.get("team_name") or "Away"),
                "scoreline": str(sb.get("scoreline") or ""),
                "seamlessEdge": True,
                "comparisonRows": [
                    {"label": "POSSESSION", "homeValue": f"{hs.get('possession_pct', 50):.0f}%", "awayValue": f"{as_.get('possession_pct', 50):.0f}%", "homeNumeric": float(hs.get("possession_pct", 50)), "awayNumeric": float(as_.get("possession_pct", 50))},
                    {"label": "SHOTS", "homeValue": str(hs.get("shots", 0)), "awayValue": str(as_.get("shots", 0)), "homeNumeric": float(hs.get("shots", 0)), "awayNumeric": float(as_.get("shots", 0))},
                    {"label": "GK SAVES", "homeValue": str(hs.get("gk_saves", 0)), "awayValue": str(as_.get("gk_saves", 0)), "homeNumeric": float(hs.get("gk_saves", 0)), "awayNumeric": float(as_.get("gk_saves", 0))},
                    {"label": "PASS ACCURACY", "homeValue": f"{hs.get('pass_accuracy_pct', 0):.0f}%", "awayValue": f"{as_.get('pass_accuracy_pct', 0):.0f}%", "homeNumeric": float(hs.get("pass_accuracy_pct", 0)), "awayNumeric": float(as_.get("pass_accuracy_pct", 0))},
                ],
                "debatePhase": {"startFrame": int(seg_frames * 0.55), "title": "THE TACTICAL VERDICT", "question": narr, "subtitle": "JOIN THE DEBATE"},
            }

        dd = {
            "beatId": bid,
            "beatRole": role,
            "beatIndex": idx,
            "totalBeats": total_beats,
            "title": str(beat.get("title") or ""),
            "clock": str(beat.get("clock") or ""),
            "narrationText": narr,
            "playbackMode": str(beat.get("playback_mode") or "normal_1.0x"),
            "videoUrl": (f"{asset_base_url}/clips/{clip_name}" if ((not (role in ("board_state_freeze", "causal_freeze"))) or resume_frames > 0) else None),
            "preRollVideoUrl": (f"{asset_base_url}/clips/{clip_name}" if (role in ("board_state_freeze", "causal_freeze") and resume_frames > 0) else None),
            "freezeFrameUrl": freeze_url,
            "preRollFrames": resume_frames if role in ("board_state_freeze", "causal_freeze") else 0,
            "freezeFrames": freeze_frames,
            "resumeFrames": 0 if role in ("board_state_freeze", "causal_freeze") else resume_frames,
            "durationInFrames": seg_frames,
            "audioUrl": f"{asset_base_url}/audio/director_v2/{audio_name}",
            "visualLayers": list(beat.get("visual_layers") or []),
            "revealSchedule": list(beat.get("reveal_schedule") or []),
            "chapterBannerPosition": "top-center",
            "chapterBannerDurationSec": 2.5,
            "backdropDimOpacity": float(beat.get("backdrop_dim_opacity", 0.0) or 0.0),
            "paradoxHookIntro": paradox_intro,
            "statsProofCard": stats_proof_card,
        }
        segments.append({
            "id": bid,
            "type": "clip",
            "url": f"{asset_base_url}/clips/{clip_name}",
            "videoUrl": f"{asset_base_url}/clips/{clip_name}",
            "startTime": round(cursor_sec, 4),
            "duration": round(seg_sec_exact, 4),
            "durationInFrames": seg_frames,
            "duration_frames": seg_frames,
            "freeze_frames": freeze_frames,
            "freezeFrames": freeze_frames,
            "title": dd["title"],
            "director_mode": True,
            "director_data": dd,
        })
        toks = _tokenize_caption_text(narr)
        if toks:
            span = max(0.5, aud_sec if aud_sec > 0.2 else seg_sec_exact * 0.92)
            step = span / float(len(toks))
            for ti, tok in enumerate(toks):
                subtitles.append({"text": tok, "start": round(cursor_sec + ti * step, 3), "end": round(cursor_sec + (ti + 1) * step, 3)})
        cursor_sec += seg_sec_exact

    payload: Dict[str, Any] = {
        "title": str(sb.get("headline") or "FULL-MATCH TACTICAL BREAKDOWN"),
        "homeTeam": str(hs.get("team_name") or "Home"),
        "awayTeam": str(as_.get("team_name") or "Away"),
        "score": str(sb.get("scoreline") or "LIVE"),
        "segments": segments,
        "subtitles": subtitles,
        "durationInSeconds": round(cursor_sec, 2),
        "compositionId": "TacticalMasterclass",
        "metadata": {
            "engine": "fullmatch_6chapter_v10",
            "storyboard_path": str(storyboard_path),
            "director_mode": str(sb.get("director_mode") or "unknown"),
            "beats_count": len(segments),
            "total_duration_sec": round(cursor_sec, 2),
        },
    }
    pa = compute_pacing_audit(payload, fps=fps)
    payload["metadata"]["pacing_audit"] = pa
    out_json = run_dir / "remotion_fullmatch_payload.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(
        "[FullMatch Payload] Saved %s | total=%.1fs | moving=%.1f%% | frozen=%.1f%% | max_freeze=%.2fs | gate=%s",
        out_json,
        pa["total_duration_sec"],
        pa["moving_pct"],
        pa["frozen_pct"],
        pa["max_single_freeze_sec"],
        pa["passed_pacing_gate"],
    )
    return payload
