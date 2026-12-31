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
import re
import shutil
import subprocess
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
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
    _find_clean_freeze_sec,
    _normalize_ascii,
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
            _append_kinetic_subtitle_words(subtitles, narr, cursor_sec, span)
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


# ---------------------------------------------------------------------------
# Broadcast Kinetic Subtitles, Layered Telestrator & Pre-Render Gates (G3–G7)
# ---------------------------------------------------------------------------

_HIGHLIGHT_SUBTITLE_TOKENS = {
    "mbappe", "camavinga", "guler", "bellingham", "cubarsi", "garcia", "yamal", "raphinha",
    "pedri", "valverde", "real", "madrid", "barcelona", "clasico", "through-ball", "throughball",
    "cut-back", "cutback", "1v1", "corridor", "lane", "pocket", "winner", "tap-in", "assist",
    "turnover", "counter", "isolated", "unmarked", "high", "line", "finish", "goal",
}

_BANNED_PUBLIC_DEBUG_RE = re.compile(
    r"(?:GOLDEN\s+PLATE|DETERMINISTIC\s+PROOF|MATCH\s+RECEIPT|GEMINI\s+2\.5|CLIMAX\s+PIN|DETECTED\s+ARCHETYPES|CAUSAL\s+CHAIN\s+VERIFIED)",
    re.IGNORECASE,
)


OUTRO_TAIL_PAD_SEC = 0.35  # V5 Audio-First: 0.15s lead-in + 0.20s breath tail after silence trimming


def _append_kinetic_subtitle_words(
    subtitles: List[Dict[str, Any]],
    text: str,
    start_sec: float,
    span_sec: float,
    beat_id: Optional[str] = None,
    beat_end_ms: Optional[int] = None,
) -> None:
    """
    Appends word-level kinetic subtitles matching `DynamicSubtitles.tsx` exact schema:
      `{ word: string, startMs: number, endMs: number, highlight?: boolean, beatId?: string, beatEndMs?: number }`.
    """
    toks = _tokenize_caption_text(text)
    if not toks:
        return
    eff_span = max(0.45, float(span_sec))
    # Weight each word slightly by character length so longer names stay highlighted naturally
    weights = [max(2.0, float(len(re.sub(r"[^A-Za-z0-9]", "", t)))) for t in toks]
    total_w = sum(weights) or float(len(toks))
    t_cur = float(start_sec)
    cap_end_ms = int(beat_end_ms) if beat_end_ms is not None else int(round((float(start_sec) + eff_span) * 1000.0))
    for tok, w in zip(toks, weights):
        dur_w = eff_span * (w / total_w)
        s_ms = int(round(t_cur * 1000.0))
        e_ms = max(s_ms + 60, int(round((t_cur + dur_w) * 1000.0)))
        if beat_end_ms is not None:
            e_ms = min(max(s_ms + 60, cap_end_ms), e_ms)
        norm_tok = re.sub(r"[^a-z0-9\-]", "", _normalize_ascii(tok))
        item: Dict[str, Any] = {
            "word": tok,
            "startMs": s_ms,
            "endMs": e_ms,
            "highlight": bool(norm_tok in _HIGHLIGHT_SUBTITLE_TOKENS),
        }
        if beat_id:
            item["beatId"] = str(beat_id)
        if beat_end_ms is not None:
            item["beatEndMs"] = int(beat_end_ms)
        subtitles.append(item)
        t_cur += dur_w


def _px_to_pct(px: Sequence[float], src_w: int = 1920, src_h: int = 1080) -> List[float]:
    """Converts source pixel (x, y) to full-frame screen % without clipping lower-frame feet (Gate G3)."""
    xp = max(3.0, min(97.0, (float(px[0]) / max(1.0, float(src_w))) * 100.0))
    yp = max(6.0, min(94.0, (float(px[1]) / max(1.0, float(src_h))) * 100.0))
    return [round(xp, 2), round(yp, 2)]


def _meter_to_pct_fallback(x_m: float, y_m: float) -> List[float]:
    xp = max(6.0, min(94.0, (float(x_m) / 105.0) * 100.0))
    yp = max(10.0, min(88.0, (float(y_m) / 68.0) * 100.0))
    return [round(xp, 2), round(yp, 2)]


def _archetype_coords_pct(arch: Dict[str, Any], src_w: int = 1920, src_h: int = 1080) -> List[List[float]]:
    """Extracts crisp screen-% coordinates from `involved_players` pixel anchors first, falling back to meter coords."""
    pts: List[List[float]] = []
    for ip in (arch.get("involved_players") or []):
        px = ip.get("px")
        if isinstance(px, (list, tuple)) and len(px) >= 2 and px[0] is not None:
            pts.append(_px_to_pct(px, src_w, src_h))
        elif ip.get("x_m") is not None and ip.get("y_m") is not None:
            pts.append(_meter_to_pct_fallback(float(ip["x_m"]), float(ip["y_m"])))
    if not pts:
        for cm in ((arch.get("overlay_spec") or {}).get("coords_m") or []):
            if isinstance(cm, (list, tuple)) and len(cm) >= 2:
                pts.append(_meter_to_pct_fallback(float(cm[0]), float(cm[1])))
    return pts


def _inflate_quad_pct(pts: List[List[float]], pad_x: float = 5.5, pad_y: float = 5.0) -> List[List[float]]:
    if not pts:
        return []
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x0 = max(4.0, min(xs) - pad_x)
    x1 = min(96.0, max(xs) + pad_x)
    y0 = max(10.0, min(ys) - pad_y)
    y1 = min(88.0, max(ys) + pad_y)
    return [[round(x0, 2), round(y0, 2)], [round(x1, 2), round(y0, 2)], [round(x1, 2), round(y1, 2)], [round(x0, 2), round(y1, 2)]]


def _dense_px_at_time(
    dense_tracks: Dict[str, List[List[float]]],
    tid: int,
    t_sec: float,
    max_gap_s: float = 0.85,
) -> Optional[List[float]]:
    pts = dense_tracks.get(str(int(tid))) or []
    if not pts:
        return None
    best = min(pts, key=lambda p: abs(float(p[0]) - float(t_sec)))
    if abs(float(best[0]) - float(t_sec)) > max_gap_s:
        return None
    return [float(best[1]), float(best[2])]


def _snapshot_players_at_time(
    timeline: Optional[Dict[str, Any]],
    t_sec: float,
    verified_name_by_tid: Dict[int, Dict[str, Any]],
    src_w: int = 1920,
    src_h: int = 1080,
    frame_bgr: Optional[np.ndarray] = None,
    roster_allowlist: Optional[Dict[str, Any]] = None,
    team_kit_map: Optional[Dict[str, str]] = None,
    audit_events: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """
    Extracts dense-interpolated player positions (feet in screen %) at an exact freeze timestamp,
    enforcing:
      1. Referee exclusion (metadata team label + HSV kit-color referee cluster check).
      2. Strict match-roster allowlist (rejects non-squad names like `RODRI` in BAR vs REA).
      3. Kit-color team lock (a Barcelona player like `CUBARSÍ` can NEVER attach to a white-kit track).
    """
    if not isinstance(timeline, dict):
        return []
    from vision_pipeline.pass3_identity_solver import (
        is_player_in_roster_allowlist,
        verify_track_kit_color_and_referee,
    )

    dense_tracks = timeline.get("dense_tracks") if isinstance(timeline.get("dense_tracks"), dict) else {}
    kfs = timeline.get("keyframes_1hz") or []
    if not kfs:
        return []
    nearest_kf = min(kfs, key=lambda k: abs(float(k.get("sec", 0.0)) - float(t_sec)))
    out: List[Dict[str, Any]] = []
    seen: set[int] = set()
    for p in (nearest_kf.get("players") or []):
        tid = int(p.get("track_id", -1))
        if tid < 0 or tid in seen:
            continue
        seen.add(tid)
        dpx = _dense_px_at_time(dense_tracks, tid, t_sec)
        bbox = p.get("bbox")
        if dpx is None:
            if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
                dpx = [0.5 * (float(bbox[0]) + float(bbox[2])), float(bbox[3])]
            else:
                continue
        eff_bbox = (
            [float(v) for v in bbox[:4]]
            if (isinstance(bbox, (list, tuple)) and len(bbox) == 4)
            else [float(dpx[0]) - 18.0, float(dpx[1]) - 72.0, float(dpx[0]) + 18.0, float(dpx[1])]
        )
        pct = _px_to_pct(dpx, src_w, src_h)
        meta_p = verified_name_by_tid.get(tid) or {}
        p_name = meta_p.get("name") or p.get("name")
        p_team = meta_p.get("team") or p.get("team")
        team_u = str(p_team or "").strip().upper()
        if team_u in ("REF", "REFEREE", "OFFICIAL"):
            if audit_events is not None:
                audit_events.append({"track_id": tid, "kind": "referee_excluded_meta", "team": team_u})
            continue

        # Kit-color verification & referee color-cluster exclusion on real freeze-frame pixels
        if frame_bgr is not None and frame_bgr.size > 0:
            kit_ver = verify_track_kit_color_and_referee(
                frame_bgr,
                eff_bbox,
                expected_team=p_team,
                team_kit_map=team_kit_map,
            )
            if kit_ver.get("is_referee"):
                if audit_events is not None:
                    audit_events.append({"track_id": tid, "kind": "referee_excluded_hsv", "reason": kit_ver.get("reason")})
                continue
            if not kit_ver.get("matches_team", True):
                if audit_events is not None:
                    audit_events.append({
                        "track_id": tid,
                        "kind": "kit_color_mismatch_dropped",
                        "name": p_name,
                        "expected_team": p_team,
                        "reason": kit_ver.get("reason"),
                    })
                # Clear mismatched player identity and drop from wrong-team overlays!
                p_name = None
                det_pol = kit_ver.get("detected_kit")
                corrected_team = next((t_k for t_k, pol in (team_kit_map or {}).items() if pol == det_pol), None)
                if corrected_team:
                    p_team = corrected_team
                else:
                    continue

        # Strict match-roster allowlist check (zero out-of-squad names like RODRI)
        if p_name and roster_allowlist and roster_allowlist.get("enforced"):
            ok_r, r_reason = is_player_in_roster_allowlist(p_name, p_team, roster_allowlist)
            if not ok_r:
                if audit_events is not None:
                    audit_events.append({"track_id": tid, "kind": "out_of_roster_dropped", "name": p_name, "reason": r_reason})
                p_name = None

        out.append({
            "track_id": tid,
            "name": p_name,
            "team": p_team,
            "is_gk": bool(p.get("is_gk")),
            "is_referee": False,
            "bbox": [round(v, 1) for v in eff_bbox],
            "px": [round(dpx[0], 1), round(dpx[1], 1)],
            "pct": pct,
        })
    return out


def derive_pitch_zone_label(x_m: Optional[float]) -> str:
    """
    Football-accurate pitch-coordinate-driven zone labeler (105m x 68m normalized pitch, attack -> +X):
      - `x >= 99.0m` -> `6-YARD POCKET` (true 6-yard box starts at 99.5m)
      - `91.0m <= x < 99.0m` -> `PENALTY SPOT POCKET` (92.5..96.5m) or `CENTRAL CUT-BACK ZONE`
      - `x < 91.0m` -> `EXPOSED CHANNEL`
    Never labels a zone near the 18-yard line / penalty spot as a 6-yard pocket.
    """
    if x_m is None:
        return "CENTRAL CUT-BACK ZONE"
    xv = float(x_m)
    if xv >= 99.0:
        return "6-YARD POCKET"
    if 92.5 <= xv <= 96.5:
        return "PENALTY SPOT POCKET"
    if xv >= 91.0:
        return "CENTRAL CUT-BACK ZONE"
    return "EXPOSED CHANNEL"


def detect_bottom_broadcast_bar_in_frame(image_path: Path | str) -> bool:
    """
    Detects whether a freeze keyframe JPG still contains a high-contrast rectangular
    broadcast lower-third bar mid-wipe in the bottom 14% of the frame so DirectorBeatView
    can apply a sleek soft bottom-12% dark gradient mask.
    """
    p = Path(image_path)
    if not p.is_file():
        return False
    fr = cv2.imread(str(p))
    if fr is None or fr.size == 0:
        return False
    h, w = fr.shape[:2]
    if h < 180 or w < 320:
        return False
    bc = fr[int(h * 0.86):h, int(w * 0.22):int(w * 0.78)]
    hsv_bc = cv2.cvtColor(bc, cv2.COLOR_BGR2HSV)
    banner_px = (hsv_bc[:, :, 1] < 48) & ((hsv_bc[:, :, 2] < 42) | (hsv_bc[:, :, 2] > 200))
    gray_bc = cv2.cvtColor(bc, cv2.COLOR_BGR2GRAY)
    edges_bc = cv2.Canny(gray_bc, 60, 150)
    return bool(float(banner_px.mean()) >= 0.035 or float((edges_bc > 0).mean()) >= 0.045)


def _frame_has_bottom_score_banner(fr: np.ndarray) -> bool:
    """
    Detects high-contrast bottom-center broadcast lower-third / score-wipe boxes
    in `y in [78%, 95%]`, `x in [30%, 70%]` (e.g., La Liga `FC BARCELONA 1-1 REAL MADRID` banner).
    Combines low-saturation dark/white ratio with horizontal edge density so slim dark
    banners over grass are caught reliably without false-triggering on plain turf.
    """
    h, w = fr.shape[:2]
    if h < 180 or w < 320:
        return False
    bc = fr[int(h * 0.78):int(h * 0.95), int(w * 0.30):int(w * 0.70)]
    hsv = cv2.cvtColor(bc, cv2.COLOR_BGR2HSV)
    # Non-green pixels (broadcast graphics are black/white/blue/red/gold, never pitch green)
    non_green = ~((hsv[:, :, 0] >= 28) & (hsv[:, :, 0] <= 95) & (hsv[:, :, 1] >= 35) & (hsv[:, :, 2] >= 35))
    bw = (hsv[:, :, 1] < 45) & ((hsv[:, :, 2] > 195) | (hsv[:, :, 2] < 46))
    gray = cv2.cvtColor(bc, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 55, 150)
    bw_frac = float(bw.mean())
    ng_frac = float(non_green.mean())
    edge_frac = float((edges > 0).mean())
    return bool(bw_frac > 0.032 or (ng_frac > 0.095 and edge_frac > 0.018))


def detect_bottom_banner_lift_px(
    media_path: Path | str,
    lift_px: int = 148,
    sample_count: int = 24,
) -> int:
    """
    Scans a live subclip `.mp4` or freeze `.jpg` for active bottom-center TV score-wipe /
    lower-third graphics (`y: 78%..95%, x: 30%..70%`).
    Returns `lift_px` (default `148px` on 1080p -> lifts subtitles into safe `bottom: 16%` band)
    when active, otherwise `0`.
    """
    mp = Path(media_path)
    if not mp.is_file():
        return 0

    if mp.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
        img = cv2.imread(str(mp))
        return int(lift_px) if (img is not None and _frame_has_bottom_score_banner(img)) else 0

    cap = cv2.VideoCapture(str(mp))
    if not cap.isOpened():
        return 0
    try:
        total_f = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1))
        step = max(1, total_f // max(1, int(sample_count)))
        idx = 0
        while True:
            ok, fr = cap.read()
            if not ok or fr is None:
                break
            if idx % step == 0 and _frame_has_bottom_score_banner(fr):
                return int(lift_px)
            idx += 1
        return 0
    finally:
        cap.release()


def detect_bottom_banner_lift_windows(
    media_path: Path | str,
    lift_px: int = 148,
    sample_fps: float = 2.5,
    pad_ms: float = 250.0,
) -> List[Dict[str, Any]]:
    """
    Scans a live `.mp4` (at `sample_fps`) or freeze `.jpg` and returns exact merged time windows
    `[{"startMs": ..., "endMs": ..., "liftPx": lift_px}]` where a bottom-center broadcast
    lower-third score-wipe box (`y in [78%, 95%]`, `x in [30%, 70%]`) is active so Remotion
    automatically lifts subtitles cleanly into `bottom: 16%` during those exact frames!
    """
    mp = Path(media_path)
    if not mp.is_file():
        return []
    if mp.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
        img = cv2.imread(str(mp))
        if img is not None and _frame_has_bottom_score_banner(img):
            return [{"startMs": 0, "endMs": 60000, "liftPx": int(lift_px)}]
        return []

    cap = cv2.VideoCapture(str(mp))
    if not cap.isOpened():
        return []
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        total_f = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1))
        dur_ms = (total_f / max(1.0, fps)) * 1000.0
        step = max(1, int(round(fps / max(0.5, float(sample_fps)))))
        hit_times_ms: List[float] = []
        idx = 0
        while True:
            ok, fr = cap.read()
            if not ok or fr is None:
                break
            if idx % step == 0 and _frame_has_bottom_score_banner(fr):
                hit_times_ms.append((idx / max(1.0, fps)) * 1000.0)
            idx += 1
        if not hit_times_ms:
            return []
        step_ms = (step / max(1.0, fps)) * 1000.0
        merge_tol = max(700.0, step_ms * 1.8)
        windows: List[Dict[str, Any]] = []
        cur_s = max(0.0, hit_times_ms[0] - pad_ms)
        cur_e = min(dur_ms, hit_times_ms[0] + step_ms + pad_ms)
        for t_ms in hit_times_ms[1:]:
            if t_ms - cur_e <= merge_tol:
                cur_e = min(dur_ms, t_ms + step_ms + pad_ms)
            else:
                windows.append({"startMs": int(round(cur_s)), "endMs": int(round(cur_e)), "liftPx": int(lift_px)})
                cur_s = max(0.0, t_ms - pad_ms)
                cur_e = min(dur_ms, t_ms + step_ms + pad_ms)
        windows.append({"startMs": int(round(cur_s)), "endMs": int(round(cur_e)), "liftPx": int(lift_px)})
        return windows
    finally:
        cap.release()


_FREEZE_YOLO_SINGLETON: Any = None


def _snap_freeze_snapshot_to_frame_detections(
    frame_bgr: np.ndarray,
    freeze_snap: List[Dict[str, Any]],
    team_kit_map: Dict[str, str],
    attack_team: str,
    defend_team: str,
    src_w: int = 1920,
    src_h: int = 1080,
) -> List[Dict[str, Any]]:
    """
    Runs local OpenVINO YOLOv8n directly on a freeze frame BGR image (`< 60ms` on CPU) to:
      1. Snap every `freeze_snap` player's `(px, pct, bbox)` onto pixel-exact detected feet
         so NO spotlight ring or arrow origin EVER sits on empty grass!
      2. Drop stale 1Hz `nearest_kf` ghosts that no longer correspond to any real person on `frame_bgr`.
      3. Harvest any real non-referee players visible on `frame_bgr` (e.g. Mbappé/Camavinga in box)
         missed by 1Hz keyframes, strictly classified by `verify_track_kit_color_and_referee()`.
    """
    global _FREEZE_YOLO_SINGLETON
    if frame_bgr is None or frame_bgr.size == 0:
        return list(freeze_snap)
    repo_root = Path(__file__).resolve().parent.parent
    ov_dir = repo_root / "models" / "yolov8n_openvino_model"
    if not ov_dir.is_dir():
        return list(freeze_snap)
    try:
        if _FREEZE_YOLO_SINGLETON is None:
            from ultralytics import YOLO
            _FREEZE_YOLO_SINGLETON = YOLO(str(ov_dir), task="detect")
        res = _FREEZE_YOLO_SINGLETON.predict(frame_bgr, classes=[0], conf=0.22, iou=0.55, verbose=False)
    except Exception as exc:
        logger.debug("[FreezeSnap] Local YOLO freeze snap skipped: %s", exc)
        return list(freeze_snap)

    if not res or res[0].boxes is None or len(res[0].boxes) == 0:
        return list(freeze_snap)

    from vision_pipeline.pass3_identity_solver import verify_track_kit_color_and_referee

    fh, fw = frame_bgr.shape[:2]
    det_boxes: List[Dict[str, Any]] = []
    for box in res[0].boxes.xyxy.cpu().numpy():
        x1, y1, x2, y2 = [float(v) for v in box[:4]]
        cx = 0.5 * (x1 + x2)
        cy = y2
        # Exclude crowd/stadium stands above pitch top or bottom graphics bar
        if cy < 0.17 * fh or cy > 0.96 * fh or (y2 - y1) < 24.0:
            continue
        kv = verify_track_kit_color_and_referee(frame_bgr, [x1, y1, x2, y2], expected_team=None, team_kit_map=team_kit_map)
        if kv.get("is_referee"):
            continue
        det_pol = kv.get("detected_kit")
        inferred_tm = next((tk for tk, pol in (team_kit_map or {}).items() if pol == det_pol), None)
        det_boxes.append({
            "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
            "px": [round(cx, 1), round(cy, 1)],
            "pct": _px_to_pct([cx, cy], fw, fh),
            "team": inferred_tm,
            "detected_kit": det_pol,
            "used": False,
        })

    if not det_boxes:
        return list(freeze_snap)

    # 1) Snap existing snapshot players to nearest matching real detection within <= 6.5% screen distance
    snapped: List[Dict[str, Any]] = []
    for sp in freeze_snap:
        sp_pct = sp.get("pct")
        if not (isinstance(sp_pct, (list, tuple)) and len(sp_pct) >= 2):
            continue
        sp_tm = str(sp.get("team") or "")
        best_di: Optional[int] = None
        best_d = 6.5
        for di, db in enumerate(det_boxes):
            if db["used"]:
                continue
            d = math.hypot(db["pct"][0] - float(sp_pct[0]), db["pct"][1] - float(sp_pct[1]))
            # Prefer matching team kit polarity when available
            if db["team"] and sp_tm and db["team"] != sp_tm:
                continue
            if d < best_d:
                best_d = d
                best_di = di
        if best_di is not None:
            db = det_boxes[best_di]
            db["used"] = True
            sp_new = dict(sp)
            sp_new["bbox"] = db["bbox"]
            sp_new["px"] = db["px"]
            sp_new["pct"] = db["pct"]
            snapped.append(sp_new)
        # If no real person detection exists near this stale 1Hz position, drop it (prevents empty-grass rings!)

    # 2) Harvest any real visible players on the freeze frame missed by 1Hz keyframes
    synth_tid = 90000
    for db in det_boxes:
        if db["used"] or not db["team"]:
            continue
        if db["team"] not in (attack_team, defend_team):
            continue
        synth_tid += 1
        snapped.append({
            "track_id": synth_tid,
            "name": None,
            "team": db["team"],
            "is_gk": False,
            "is_referee": False,
            "bbox": db["bbox"],
            "px": db["px"],
            "pct": db["pct"],
        })

    return snapped if snapped else list(freeze_snap)


def _clean_topleft_black_box_clip(clip_path: Path | str) -> int:
    """
    Eliminates brief opaque black-box transition artifacts in the top-left scoreboard
    corner (e.g., DAZN/LaLiga scorebug re-entry black wipe rectangle `[0:16% H, 0:15% W]`
    appearing on Freeze-to-Live cuts). Patches ONLY affected frames using the nearest clean
    frame's top-left corner with a soft feathered edge; leaves clean clips untouched (0 cost).
    """
    cp = Path(clip_path)
    if not cp.is_file():
        return 0
    cap = cv2.VideoCapture(str(cp))
    if not cap.isOpened():
        return 0
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    frames: List[np.ndarray] = []
    while True:
        ok, fr = cap.read()
        if not ok or fr is None:
            break
        frames.append(fr)
    cap.release()
    if len(frames) < 3:
        return 0

    h, w = frames[0].shape[:2]
    bh, bw = int(h * 0.24), int(w * 0.16)
    y_det0 = int(h * 0.08)
    if bh < 20 or bw < 16:
        return 0

    black_ratios: List[float] = []
    for fr in frames:
        # Check lower band of top-left corner (over bright LED ad-board / grass) so normal dark crowd
        # never false-triggers while DAZN/LaLiga opaque black wipe squares spike to 0.25..0.95!
        roi_det = fr[y_det0:bh, 0:bw]
        max_ch = roi_det.max(axis=2)
        black_ratios.append(float((max_ch < 16).mean()))

    # Identify frames with solid/partial opaque top-left black wipe (> 0.18) vs clean frames (< 0.08)
    bad_idxs = [i for i, r in enumerate(black_ratios) if r > 0.18]
    clean_idxs = [i for i, r in enumerate(black_ratios) if r < 0.08]
    if not bad_idxs or not clean_idxs:
        # Fallback for synthetic narrow-box frames covering y=0..16%
        full_ratios = [float((fr[0:int(h * 0.16), 0:int(w * 0.15)].max(axis=2) < 18).mean()) for fr in frames]
        bad_idxs = [i for i, r in enumerate(full_ratios) if r > 0.48]
        clean_idxs = [i for i, r in enumerate(full_ratios) if r < 0.32]
        if not bad_idxs or not clean_idxs:
            return 0

    # Build smooth feathered alpha mask for [0:bh, 0:bw]
    mask = np.ones((bh, bw), dtype=np.float32)
    feather = min(10, bh // 4, bw // 4)
    if feather > 1:
        ramp = np.linspace(1.0, 0.0, feather, dtype=np.float32)
        mask[bh - feather :, :] *= ramp[:, None]
        mask[:, bw - feather :] *= ramp[None, :]
    mask3 = mask[:, :, None]

    for bi in bad_idxs:
        nearest_clean = min(clean_idxs, key=lambda ci: abs(ci - bi))
        patch = frames[nearest_clean][0:bh, 0:bw].astype(np.float32)
        cur = frames[bi][0:bh, 0:bw].astype(np.float32)
        blended = np.clip(patch * mask3 + cur * (1.0 - mask3), 0, 255).astype(np.uint8)
        frames[bi][0:bh, 0:bw] = blended

    # Write cleaned clip via OpenCV -> FFmpeg H.264 (+faststart)
    tmp_raw = cp.with_suffix(".clean_raw.mp4")
    tmp_h264 = cp.with_suffix(".clean_h264.mp4")
    vw = cv2.VideoWriter(str(tmp_raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for fr in frames:
        vw.write(fr)
    vw.release()
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        subprocess.run(
            [
                ffmpeg, "-y", "-i", str(tmp_raw),
                "-c:v", "libx264", "-preset", "fast", "-crf", "18",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an",
                str(tmp_h264),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        tmp_raw.unlink(missing_ok=True)
        shutil.move(str(tmp_h264), str(cp))
    else:
        shutil.move(str(tmp_raw), str(cp))
    logger.info("[VisualHygiene] Cleaned %d top-left black-box transition frame(s) in %s", len(bad_idxs), cp.name)
    return len(bad_idxs)


def _deduplicate_and_route_arrows(
    arrows: List[Dict[str, Any]],
    zones: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    V5 Visual Clutter Reducer:
      - Eliminates stacked overlapping parallel arrows cutting across the same pocket
        (angular separation < 28 deg and midpoints within 16% screen distance).
      - Routes arrow tips cleanly to the entry edge/centroid without stacking multiple
        redundant trajectories across a single tactical zone.
    """
    if len(arrows) <= 1:
        return list(arrows)
    kept: List[Dict[str, Any]] = []
    for arr in arrows:
        fx, fy = float(arr["fromXPct"]), float(arr["fromYPct"])
        tx, ty = float(arr["toXPct"]), float(arr["toYPct"])
        dx, dy = tx - fx, ty - fy
        ang = math.degrees(math.atan2(dy, dx))
        mx, my = 0.5 * (fx + tx), 0.5 * (fy + ty)
        is_dup = False
        for prev in kept:
            pfx, pfy = float(prev["fromXPct"]), float(prev["fromYPct"])
            ptx, pty = float(prev["toXPct"]), float(prev["toYPct"])
            pang = math.degrees(math.atan2(pty - pfy, ptx - pfx))
            diff_ang = abs((ang - pang + 180.0) % 360.0 - 180.0)
            pmx, pmy = 0.5 * (pfx + ptx), 0.5 * (pfy + pty)
            mid_dist = math.hypot(mx - pmx, my - pmy)
            if diff_ang < 28.0 and mid_dist < 16.0:
                is_dup = True
                break
        if not is_dup:
            kept.append(arr)
    return kept


def _enforce_grounded_discs_and_arrows(
    discs: List[Dict[str, Any]],
    arrows: List[Dict[str, Any]],
    snap: Sequence[Dict[str, Any]],
    max_dist_pct: float = 2.5,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Snaps EVERY spotlight ring (`GroundDisc`) and EVERY movement/pass arrow origin strictly
    to a tracked player's `(foot_x, foot_y)` within `<= max_dist_pct` (2.5% screen distance).
    Drops any orphan ring or arrow origin on empty grass when `snap` is populated.
    """
    player_feet: List[Tuple[float, float]] = [
        (float(sp["pct"][0]), float(sp["pct"][1]))
        for sp in (snap or [])
        if isinstance(sp.get("pct"), (list, tuple)) and len(sp["pct"]) >= 2
    ]
    if not player_feet:
        return list(discs), _enforce_grounded_arrow_origins(arrows, discs, snap, max_snap_dist_pct=max_dist_pct)

    grounded_discs: List[Dict[str, Any]] = []
    for d in (discs or []):
        dx, dy = float(d.get("xPct", -999.0)), float(d.get("yPct", -999.0))
        best_f = min(player_feet, key=lambda f: math.hypot(f[0] - dx, f[1] - dy))
        if math.hypot(best_f[0] - dx, best_f[1] - dy) <= float(max_dist_pct):
            dc = dict(d)
            dc["xPct"] = round(best_f[0], 2)
            dc["yPct"] = round(best_f[1], 2)
            grounded_discs.append(dc)

    grounded_arrows = _enforce_grounded_arrow_origins(arrows, grounded_discs, snap, max_snap_dist_pct=max_dist_pct)
    return grounded_discs, grounded_arrows


def _enforce_grounded_arrow_origins(
    arrows: List[Dict[str, Any]],
    discs: Sequence[Dict[str, Any]],
    snap: Sequence[Dict[str, Any]],
    max_snap_dist_pct: float = 2.5,
) -> List[Dict[str, Any]]:
    """
    Guarantees every movement/pass arrow starts at an actual tracked player's foot
    position (never empty grass) and terminates at a distinct verified target space or teammate.
    """
    anchors: List[Tuple[float, float]] = []
    for d in (discs or []):
        if d.get("xPct") is not None and d.get("yPct") is not None:
            anchors.append((float(d["xPct"]), float(d["yPct"])))
    for sp in (snap or []):
        pct = sp.get("pct")
        if isinstance(pct, (list, tuple)) and len(pct) >= 2:
            anchors.append((float(pct[0]), float(pct[1])))
    if not anchors:
        return list(arrows)

    grounded: List[Dict[str, Any]] = []
    for arr in arrows:
        fx, fy = float(arr["fromXPct"]), float(arr["fromYPct"])
        tx, ty = float(arr["toXPct"]), float(arr["toYPct"])
        best_a = min(anchors, key=lambda a: math.hypot(a[0] - fx, a[1] - fy))
        dist = math.hypot(best_a[0] - fx, best_a[1] - fy)
        if dist > float(max_snap_dist_pct):
            # Origin sits on empty grass far from any tracked player -> drop!
            continue
        arr_c = dict(arr)
        arr_c["fromXPct"] = round(best_a[0], 2)
        arr_c["fromYPct"] = round(best_a[1], 2)
        if math.hypot(tx - arr_c["fromXPct"], ty - arr_c["fromYPct"]) < 2.5:
            continue
        grounded.append(arr_c)
    return grounded


def map_golden_plate_overlays_to_beat(
    beat_type: str,
    player_tags: Sequence[Dict[str, Any]],
    archetype: Optional[Dict[str, Any]],
    seg_frames: int,
    beat_play_start_s: float,
    beat_play_end_s: float,
    fps: float = 30.0,
    src_w: int = 1920,
    src_h: int = 1080,
    freeze_snapshot_players: Optional[Sequence[Dict[str, Any]]] = None,
    causal_context: Optional[Dict[str, Any]] = None,
    attack_team: str = "REA",
    defend_team: str = "BAR",
    beat_subtitle_words: Optional[Sequence[Dict[str, Any]]] = None,
    beat_start_ms: float = 0.0,
    freeze_ball_pct: Optional[List[float]] = None,
    zone_x_m: Optional[float] = None,
    is_climax_beat: bool = False,
    t_climax_s: Optional[float] = None,
    freeze_homography_H: Optional[np.ndarray] = None,
    frame_bgr: Optional[np.ndarray] = None,
    roster_allowlist: Optional[Dict[str, Any]] = None,
    team_kit_map: Optional[Dict[str, str]] = None,
    freeze_homography_valid: bool = True,
    freeze_homography_err_deg: Optional[float] = None,
    freeze_vlm_grounding: Optional[Dict[str, Any]] = None,
    attack_dir_x: float = 1.0,
) -> Dict[str, Any]:
    """
    Maps tactical overlays + dense per-frame `playerTags` into Remotion `DirectorBeatView.tsx` props:
      - Live moving beats (`beat_type == "live"`): ONLY dense per-frame tracked player rings/pills
        (`spokenTags`), triggered AT the spoken word's exact `startMs` (zero 3–6s lag!) and dropped
        immediately when the player leaves the frame (zero floating screen-locked arrows).
      - Freeze beats (`beat_type == "freeze"`): full broadcast DK FALCON pitch-grounded neon
        composition with strict roster allowlist, kit-color team lock, referee exclusion, and
        minimum 2 real players anchored per tactical zone.
    """
    from vision_pipeline.pass3_identity_solver import (
        is_player_in_roster_allowlist,
        verify_track_kit_color_and_referee,
    )

    visual_layers: List[str] = []
    spoken_tags_out: List[Dict[str, Any]] = []
    overlay_count = 0

    beat_dur_s = max(0.25, float(beat_play_end_s) - float(beat_play_start_s))
    has_snap_arg = freeze_snapshot_players is not None
    # Filter referees out of freeze_snapshot_players unconditionally
    snap_list: List[Dict[str, Any]] = []
    for sp in (freeze_snapshot_players or []):
        sp_tm = str(sp.get("team") or "").strip().upper()
        if sp.get("is_referee") or sp_tm in ("REF", "REFEREE", "OFFICIAL"):
            continue
        if frame_bgr is not None and frame_bgr.size > 0:
            sp_bbox = sp.get("bbox")
            if not (isinstance(sp_bbox, (list, tuple)) and len(sp_bbox) == 4):
                sp_px = sp.get("px")
                if not (isinstance(sp_px, (list, tuple)) and len(sp_px) >= 2) and isinstance(sp.get("pct"), (list, tuple)) and len(sp["pct"]) >= 2:
                    sp_px = [float(sp["pct"][0]) * src_w / 100.0, float(sp["pct"][1]) * src_h / 100.0]
                if isinstance(sp_px, (list, tuple)) and len(sp_px) >= 2:
                    sp_bbox = [float(sp_px[0]) - 18.0, float(sp_px[1]) - 72.0, float(sp_px[0]) + 18.0, float(sp_px[1])]
            if sp_bbox is not None:
                kv = verify_track_kit_color_and_referee(frame_bgr, sp_bbox, expected_team=sp_tm, team_kit_map=team_kit_map)
                if kv.get("is_referee"):
                    continue
                if not kv.get("matches_team", True):
                    # Drop mismatched team player identity so e.g. CUBARSÍ never attaches to white-kit player
                    sp = dict(sp)
                    sp["name"] = None
                    det_pol = kv.get("detected_kit")
                    corr_t = next((tk for tk, pol in (team_kit_map or {}).items() if pol == det_pol), None)
                    if corr_t:
                        sp["team"] = corr_t
                    else:
                        continue
        if sp.get("name") and roster_allowlist and roster_allowlist.get("enforced"):
            ok_r, _ = is_player_in_roster_allowlist(sp.get("name"), sp.get("team"), roster_allowlist)
            if not ok_r:
                sp = dict(sp)
                sp["name"] = None
        snap_list.append(sp)

    snap_tids = {int(sp.get("track_id", -1)) for sp in snap_list if int(sp.get("track_id", -1)) >= 0}
    snap_names = {_normalize_ascii(sp.get("name") or "") for sp in snap_list if sp.get("name")}
    prev_passer_norm = _normalize_ascii((causal_context or {}).get("passer") or "")

    def _find_spoken_word_rel_sec(player_name: str, label: str) -> Optional[float]:
        if not beat_subtitle_words:
            return None
        p_norm = _normalize_ascii(player_name)
        p_parts = [p for p in p_norm.split() if len(p) >= 3]
        lbl_norm = _normalize_ascii(label)
        targets = set(p_parts)
        if lbl_norm:
            targets.add(lbl_norm)
        for sw in beat_subtitle_words:
            w_clean = re.sub(r"[^a-z0-9]", "", _normalize_ascii(str(sw.get("word") or "")))
            if not w_clean:
                continue
            if w_clean in targets or any(t and len(t) >= 4 and w_clean.startswith(t) for t in targets):
                return max(0.0, (float(sw.get("startMs", beat_start_ms)) - float(beat_start_ms)) / 1000.0)
        return None

    for pt in (player_tags or []):
        anc_px = pt.get("anchor_px")
        if not (isinstance(anc_px, (list, tuple)) and len(anc_px) >= 2 and anc_px[0] is not None):
            continue
        pt_tid = int(pt.get("track_id", -1))
        pt_name = str(pt.get("name") or "")
        pt_team = str(pt.get("team") or "")
        pt_team_u = pt_team.strip().upper()
        if pt.get("is_referee") or pt_team_u in ("REF", "REFEREE", "OFFICIAL"):
            continue
        if pt_name and roster_allowlist and roster_allowlist.get("enforced"):
            ok_r, _ = is_player_in_roster_allowlist(pt_name, pt_team, roster_allowlist)
            if not ok_r:
                continue
        if frame_bgr is not None and frame_bgr.size > 0 and beat_type == "freeze":
            pt_bbox = [float(anc_px[0]) - 18.0, float(anc_px[1]) - 72.0, float(anc_px[0]) + 18.0, float(anc_px[1])]
            kv_pt = verify_track_kit_color_and_referee(frame_bgr, pt_bbox, expected_team=pt_team, team_kit_map=team_kit_map)
            if kv_pt.get("is_referee") or not kv_pt.get("matches_team", True):
                continue
        pt_norm = _normalize_ascii(pt_name)
        pt_label = str(pt.get("label") or (pt_name.split()[-1].upper() if pt_name.split() else ""))

        # STRICT ZERO-STALE-PILL GUARD ON FREEZE BEATS:
        # Never leak a previous passer's pill onto a freeze duel if the player is NOT in freeze_snapshot_players!
        if beat_type == "freeze" and snap_list:
            in_snap = (pt_tid in snap_tids) or (pt_norm and pt_norm in snap_names)
            if not in_snap:
                continue
            # Even if passer's old track exists weakly in freeze, drop previous passer pill once ball
            # is already past him / spotlighting target duel unless passer is explicitly spotlighted
            if prev_passer_norm and pt_norm == prev_passer_norm and not any(
                _normalize_ascii(sp.get("name") or "") == prev_passer_norm for sp in snap_list
            ):
                continue

        axp, ayp = _px_to_pct(anc_px, src_w, src_h)

        # Build dense per-composition-frame trajectory from >=15Hz dense_tracks inside tag
        kf_pts = pt.get("trajectory") or []
        dense_src: List[Tuple[float, float, float]] = []
        for kp in kf_pts:
            kpx = kp.get("px")
            if isinstance(kpx, (list, tuple)) and len(kpx) >= 2 and kpx[0] is not None:
                kpct = _px_to_pct(kpx, src_w, src_h)
                dense_src.append((float(kp.get("t_s", beat_play_start_s)), kpct[0], kpct[1]))
        dense_src.sort(key=lambda x: x[0])

        # Live-Tag Confidence Gate:
        # 1) Reject live tags whose dense trajectory jumps > 10% screen width in a single step (ID swap during fast pan/crowd).
        # 2) On climax box-finish beats, cap live tags cleanly BEFORE crowded net-mouth impact (`t_climax_s - 0.65s`)
        #    so a scorer's tag NEVER flashes onto a goalkeeper or opposing defender at the far post!
        if beat_type == "live" and len(dense_src) >= 2:
            cleaned_dense: List[Tuple[float, float, float]] = [dense_src[0]]
            for nxt_pt in dense_src[1:]:
                prev_pt = cleaned_dense[-1]
                dt_pt = max(0.03, nxt_pt[0] - prev_pt[0])
                step_pct = math.hypot(nxt_pt[1] - prev_pt[1], nxt_pt[2] - prev_pt[2])
                if step_pct > max(10.0, 26.0 * dt_pt):
                    # Sudden tracker ID teleport -> truncate trajectory cleanly here
                    break
                cleaned_dense.append(nxt_pt)
            dense_src = cleaned_dense

        # Exact spoken-word `startMs` synchronization (zero 3-6s lag after name is spoken!)
        spoken_rel_s = _find_spoken_word_rel_sec(pt_name, pt_label)
        if spoken_rel_s is not None:
            raw_s = spoken_rel_s
            raw_e = min(
                beat_dur_s if beat_type == "live" else (seg_frames / fps),
                max(raw_s + 1.2, raw_s + 2.8),
            )
            # Immediately drop live pill when the player actually leaves the frame!
            if beat_type == "live" and dense_src:
                t_vis_end_rel = max(0.0, float(dense_src[-1][0]) - float(beat_play_start_s))
                t_vis_start_rel = max(0.0, float(dense_src[0][0]) - float(beat_play_start_s))
                if raw_s > t_vis_end_rel + 0.50:
                    # Player left frame before name was spoken -> skip stale pill!
                    continue
                if raw_s < t_vis_start_rel:
                    raw_s = t_vis_start_rel
                raw_e = min(raw_e, max(raw_s + 0.5, t_vis_end_rel))
        else:
            raw_s = max(0.0, float(pt.get("start_sec", beat_play_start_s)) - float(beat_play_start_s))
            raw_e = min(beat_dur_s if beat_type == "live" else (seg_frames / fps), max(raw_s + 1.0, float(pt.get("end_sec", beat_play_end_s)) - float(beat_play_start_s)))

        if beat_type == "live" and is_climax_beat and t_climax_s is not None:
            # Drop/cap tags during chaotic goal-mouth finish (t >= t_climax - 0.65s) where tracker swaps onto GK/CB
            climax_cutoff_rel = max(0.0, (float(t_climax_s) - 0.65) - float(beat_play_start_s))
            if raw_s >= climax_cutoff_rel - 0.15:
                continue
            raw_e = min(raw_e, climax_cutoff_rel)
            if raw_e <= raw_s + 0.25:
                continue

        sf = max(0, min(seg_frames - 1, int(round(raw_s * fps))))
        ef = max(sf + 1, min(seg_frames - 1, int(round(raw_e * fps))))

        traj: List[List[float]] = []
        vis: List[float] = []
        t_vis_min = dense_src[0][0] if dense_src else -1e9
        t_vis_max = dense_src[-1][0] if dense_src else 1e9
        for fi in range(seg_frames):
            if beat_type == "freeze" or len(dense_src) < 2:
                traj.append([axp, ayp])
                vis.append(1.0 if sf <= fi <= ef else 0.0)
            else:
                t_abs = float(beat_play_start_s) + (fi / float(fps))
                in_track_bounds = (t_vis_min - 0.20) <= t_abs <= (t_vis_max + 0.20)
                if t_abs <= dense_src[0][0]:
                    traj.append([dense_src[0][1], dense_src[0][2]])
                elif t_abs >= dense_src[-1][0]:
                    traj.append([dense_src[-1][1], dense_src[-1][2]])
                else:
                    placed = False
                    for j in range(len(dense_src) - 1):
                        t0, x0, y0 = dense_src[j]
                        t1, x1, y1 = dense_src[j + 1]
                        if t0 <= t_abs <= t1:
                            u = (t_abs - t0) / max(1e-6, t1 - t0)
                            traj.append([round(x0 + u * (x1 - x0), 2), round(y0 + u * (y1 - y0), 2)])
                            placed = True
                            break
                    if not placed:
                        traj.append([axp, ayp])
                vis.append(1.0 if (sf <= fi <= ef and in_track_bounds) else 0.0)

        spoken_tags_out.append({
            "trackId": pt_tid,
            "playerName": pt_name,
            "label": pt_label,
            "team": str(pt.get("team") or ""),
            "color": "#FACC15" if beat_type == "freeze" else "#38BDF8",
            "startFrame": sf,
            "endFrame": ef,
            "wordStartFrame": sf,
            "wordEndFrame": max(sf, ef - 12),
            "xPct": axp,
            "yPct": ayp,
            "trajectory": traj,
            "visibility": vis,
        })
        overlay_count += 1

    dk_falcon: Optional[Dict[str, Any]] = None
    zoom_target: Optional[Dict[str, Any]] = None
    spotlight_actors: List[Dict[str, Any]] = []
    backdrop_dim: float = 0.0

    # DK FALCON Pitch-Grounded Neon Editorial Freeze Composition
    # Strict 3-Color Semantic Palette: Lemon-Yellow (#EEFF41), Pure White (#FFFFFF), Crimson-Red (#FF2E2E).
    # ZERO vertical beams, ZERO diagonally hatched polygons, ZERO dark rectangular pill boxes!
    if beat_type == "freeze" and (archetype is not None or causal_context is not None):
        discs: List[Dict[str, Any]] = []
        zones: List[Dict[str, Any]] = []
        webs: List[Dict[str, Any]] = []
        arrows: List[Dict[str, Any]] = []
        radars: List[Dict[str, Any]] = []
        tags: List[Dict[str, Any]] = []

        # Smooth staggered animation cadence across 0% -> 56% of freeze duration
        f_t1 = 4
        f_t2 = max(14, int(round(seg_frames * 0.20)))
        f_t3 = max(25, int(round(seg_frames * 0.36)))
        f_t4 = max(38, int(round(seg_frames * 0.52)))

        snap = list(snap_list)
        phase = str((causal_context or {}).get("phase") or "")
        att_outfield = [p for p in snap if str(p.get("team") or "") == attack_team and not p.get("is_gk")]
        def_outfield = [p for p in snap if str(p.get("team") or "") == defend_team and not p.get("is_gk")]

        def _safe_tag_label(candidate_name: Optional[str], expected_team: Optional[str]) -> Optional[str]:
            nm = str(candidate_name or "").strip()
            if not nm:
                return None
            if roster_allowlist and roster_allowlist.get("enforced"):
                ok_r, _ = is_player_in_roster_allowlist(nm, expected_team, roster_allowlist)
                if not ok_r:
                    return None
            parts = nm.split()
            return parts[-1].upper() if parts else None

        def _find_snap_by_name(target_name: Optional[str]) -> Optional[Dict[str, Any]]:
            if not target_name:
                return None
            tn = _normalize_ascii(target_name)
            t_last = tn.split()[-1] if tn.split() else tn
            for sp in snap:
                sn = _normalize_ascii(sp.get("name") or "")
                if sn and (sn == tn or sn.endswith(t_last)):
                    return sp
            return None

        def _bearing_deg(from_pct: Sequence[float], to_pct: Sequence[float]) -> float:
            dx = (float(to_pct[0]) - float(from_pct[0])) * float(src_w) / 100.0
            dy = (float(to_pct[1]) - float(from_pct[1])) * float(src_h) / 100.0
            return round(math.degrees(math.atan2(dy, dx)), 1)

        from vision_pipeline.pitch_homography import (
            PitchHomographyEstimator,
            build_metric_pitch_grid_zone,
            estimate_freeze_homography,
        )

        H_freeze = (
            np.asarray(freeze_homography_H, dtype=np.float64)
            if freeze_homography_H is not None
            else estimate_freeze_homography(None, src_w=src_w, src_h=src_h)
        )
        _homog_helper = PitchHomographyEstimator(frame_w=src_w, frame_h=src_h)

        def _pct_to_metric_m(pct_xy: Sequence[float]) -> Tuple[float, float]:
            px_x = (float(pct_xy[0]) / 100.0) * float(src_w)
            px_y = (float(pct_xy[1]) / 100.0) * float(src_h)
            return _homog_helper.project_point(px_x, px_y, attack_dir=1, H=H_freeze)

        def _metric_dist_m(pct_a: Sequence[float], pct_b: Sequence[float]) -> float:
            axm, aym = _pct_to_metric_m(pct_a)
            bxm, bym = _pct_to_metric_m(pct_b)
            return math.hypot(axm - bxm, aym - bym)

        def _closest_defender_to(ref_pct: Sequence[float], max_m: Optional[float] = None) -> Optional[Dict[str, Any]]:
            if not def_outfield:
                return None
            ranked = sorted(def_outfield, key=lambda p: _metric_dist_m(p["pct"], ref_pct))
            best_d = ranked[0]
            if max_m is not None and _metric_dist_m(best_d["pct"], ref_pct) > float(max_m):
                return None
            return best_d

        # Determine active focal reference point (ball or primary carrier) for <= 22m defensive-line relevance
        focal_ref_pct: Optional[List[float]] = (
            list(freeze_ball_pct[:2])
            if (isinstance(freeze_ball_pct, (list, tuple)) and len(freeze_ball_pct) >= 2)
            else None
        )
        if focal_ref_pct is None and att_outfield:
            lead_att = max(att_outfield, key=lambda p: float(p["pct"][0]))
            focal_ref_pct = list(lead_att["pct"])

        # 1) Threat Back-Line Link (`PitchWeb` variant="threat_link") strictly between actual backline
        #    defenders within <= 22m of the ball/carrier (NEVER connect back to distant midfielders!)
        relevant_defenders = (
            [p for p in def_outfield if _metric_dist_m(p["pct"], focal_ref_pct) <= 22.0]
            if focal_ref_pct is not None
            else list(def_outfield)
        )
        if len(relevant_defenders) >= 2:
            deepest_x = max(float(p["pct"][0]) for p in relevant_defenders)
            backline_only = [p for p in relevant_defenders if (deepest_x - float(p["pct"][0])) <= 14.0]
            if len(backline_only) < 2:
                backline_only = sorted(relevant_defenders, key=lambda p: -float(p["pct"][0]))[:3]
            deepest = sorted(backline_only, key=lambda p: -float(p["pct"][0]))[:4]
            deepest.sort(key=lambda p: float(p["pct"][1]))
            chain_pts = [p["pct"] for p in deepest]
            webs.append({
                "id": "def_threat_line",
                "pointsPct": chain_pts,
                "variant": "threat_link",
                "dashed": True,
                "appearAtFrame": f_t1 + 2,
            })
            for di, dp in enumerate(deepest):
                discs.append({
                    "id": f"def_disc_{di}",
                    "trackId": dp["track_id"],
                    "team": dp.get("team"),
                    "isReferee": False,
                    "xPct": dp["pct"][0],
                    "yPct": dp["pct"][1],
                    "variant": "threat",
                    "appearAtFrame": f_t1 + di * 2,
                    "radiusScale": 0.92,
                })
            overlay_count += 1

        # Helper: verify an open-space screen-% coordinate has NO defending player sitting on top of it
        eff_atk_sign = -1.0 if float(attack_dir_x) < 0.0 else 1.0

        def _is_clear_of_defenders(xy_pct: Sequence[float], min_clear_pct: float = 5.5) -> bool:
            for dp in def_outfield:
                if math.hypot(float(dp["pct"][0]) - float(xy_pct[0]), float(dp["pct"][1]) - float(xy_pct[1])) < min_clear_pct:
                    return False
            return True

        def _find_open_space_ahead(
            ref_pct: Sequence[float],
            preferred_pct: Optional[Sequence[float]] = None,
            min_clear_pct: float = 5.5,
        ) -> List[float]:
            rx, ry = float(ref_pct[0]), float(ref_pct[1])
            cands: List[List[float]] = []
            if isinstance(preferred_pct, (list, tuple)) and len(preferred_pct) >= 2:
                px_v, py_v = float(preferred_pct[0]), float(preferred_pct[1])
                if (px_v - rx) * eff_atk_sign >= 1.5 and _is_clear_of_defenders([px_v, py_v], min_clear_pct=min_clear_pct):
                    return [round(max(10.0, min(90.0, px_v)), 2), round(max(20.0, min(72.0, py_v)), 2)]
                cands.append([px_v, py_v])
            for dx_step in (9.0, 14.0, 6.0, 18.0):
                for dy_step in (0.0, -7.0, 7.0, -13.0, 13.0):
                    cx_c = max(10.0, min(90.0, rx + eff_atk_sign * dx_step))
                    cy_c = max(20.0, min(72.0, ry + dy_step))
                    if (cx_c - rx) * eff_atk_sign >= 2.5:
                        cands.append([round(cx_c, 2), round(cy_c, 2)])
            # Prefer candidates completely clear of defenders; otherwise pick max clearance from nearest defender
            clear_cands = [c for c in cands if _is_clear_of_defenders(c, min_clear_pct=min_clear_pct)]
            if clear_cands:
                return clear_cands[0]
            if def_outfield and cands:
                return max(
                    cands,
                    key=lambda c: min(math.hypot(float(dp["pct"][0]) - c[0], float(dp["pct"][1]) - c[1]) for dp in def_outfield),
                )
            return [round(max(10.0, min(90.0, rx + eff_atk_sign * 10.0)), 2), round(max(22.0, min(70.0, ry)), 2)]

        def _resolve_ball_locked_carrier(preferred_name: Optional[str] = None) -> Optional[Dict[str, Any]]:
            # Priority 1: VLM freeze-grounded carrier_track_id (verified on exact freeze frame)
            vlm_car_tid = (freeze_vlm_grounding or {}).get("carrier_track_id")
            if vlm_car_tid is not None:
                vlm_car = next((p for p in att_outfield if int(p["track_id"]) == int(vlm_car_tid)), None)
                if vlm_car is not None:
                    return vlm_car
            # Priority 2: Closest attacking player within <= 6.0% screen distance of detected ball!
            eff_ball = (freeze_vlm_grounding or {}).get("ball_xy_pct") or freeze_ball_pct
            if att_outfield and isinstance(eff_ball, (list, tuple)) and len(eff_ball) >= 2:
                nearest_c = min(
                    att_outfield,
                    key=lambda p: math.hypot(float(p["pct"][0]) - float(eff_ball[0]), float(p["pct"][1]) - float(eff_ball[1])),
                )
                d_pct = math.hypot(float(nearest_c["pct"][0]) - float(eff_ball[0]), float(nearest_c["pct"][1]) - float(eff_ball[1]))
                if d_pct <= 6.0:
                    return nearest_c
            # Priority 3: Named carrier/runner if present on freeze frame
            named_sp = _find_snap_by_name(preferred_name)
            if named_sp is not None and str(named_sp.get("team") or "") == attack_team:
                return named_sp
            # Priority 4: Closest attacking player to ball (even if >6%), else most central-forward attacker
            if att_outfield and isinstance(eff_ball, (list, tuple)) and len(eff_ball) >= 2:
                return min(att_outfield, key=lambda p: _metric_dist_m(p["pct"], eff_ball))
            if att_outfield:
                return sorted(att_outfield, key=lambda q: -eff_atk_sign * float(q["pct"][0]))[0]
            return None

        def _find_forward_teammate(carrier_sp: Dict[str, Any], preferred_name: Optional[str] = None) -> Optional[Dict[str, Any]]:
            # Priority 1: VLM-verified forward target_track_id
            vlm_tgt_tid = (freeze_vlm_grounding or {}).get("target_track_id")
            if vlm_tgt_tid is not None and int(vlm_tgt_tid) != int(carrier_sp["track_id"]):
                t_sp = next((p for p in att_outfield if int(p["track_id"]) == int(vlm_tgt_tid)), None)
                if t_sp is not None and (float(t_sp["pct"][0]) - float(carrier_sp["pct"][0])) * eff_atk_sign >= -1.0:
                    return t_sp
            # Priority 2: Named unmarked runner strictly ahead of (or level with) carrier in attack_dir_x
            nm_sp = _find_snap_by_name(preferred_name)
            if (
                nm_sp is not None
                and int(nm_sp["track_id"]) != int(carrier_sp["track_id"])
                and str(nm_sp.get("team") or "") == attack_team
                and (float(nm_sp["pct"][0]) - float(carrier_sp["pct"][0])) * eff_atk_sign >= -1.0
            ):
                return nm_sp
            # Priority 3: Nearest open attacking teammate strictly AHEAD of carrier in attack_dir_x!
            cx_ref, cy_ref = float(carrier_sp["pct"][0]), float(carrier_sp["pct"][1])
            fwd_mates = [
                p for p in att_outfield
                if int(p["track_id"]) != int(carrier_sp["track_id"])
                and (float(p["pct"][0]) - cx_ref) * eff_atk_sign >= 2.0
                and 3.0 <= _metric_dist_m(p["pct"], [cx_ref, cy_ref]) <= 30.0
            ]
            if fwd_mates:
                # Prefer teammate furthest into open space (clear of defenders, forward in attack_dir_x)
                fwd_mates.sort(
                    key=lambda p: (
                        0 if _is_clear_of_defenders(p["pct"], min_clear_pct=4.5) else 1,
                        _metric_dist_m(p["pct"], [cx_ref, cy_ref]),
                    )
                )
                return fwd_mates[0]
            return None

        # 2) Rich DK FALCON Causal Freeze Compositions (True Metric 3D Pitch-Grid Projected Zones!)
        if phase == "factual_tactical_freeze" and snap:
            car_sp = _resolve_ball_locked_carrier()
            tgt_sp = _find_forward_teammate(car_sp) if car_sp is not None else None
            close_def = None
            vlm_def_tid = (freeze_vlm_grounding or {}).get("closest_defender_track_id")
            if vlm_def_tid is not None:
                close_def = next((p for p in def_outfield if int(p["track_id"]) == int(vlm_def_tid)), None)
            if close_def is None and car_sp is not None:
                close_def = _closest_defender_to(car_sp["pct"], max_m=18.0)

            if car_sp is not None:
                cx_p, cy_p = float(car_sp["pct"][0]), float(car_sp["pct"][1])
                open_pct = _find_open_space_ahead(
                    [cx_p, cy_p],
                    preferred_pct=(freeze_vlm_grounding or {}).get("open_space_xy_pct"),
                    min_clear_pct=5.5,
                )
                ox_m, oy_m = _pct_to_metric_m(open_pct)
                from vision_pipeline.action_anchor import sanitize_tactical_zone_label
                raw_z_lbl_fact = (
                    str((freeze_vlm_grounding or {}).get("zone_label") or "").strip().upper()
                    or str((causal_context or {}).get("zone_label") or "").strip().upper()
                )
                z_lbl_fact = sanitize_tactical_zone_label(
                    raw_z_lbl_fact,
                    x_pct=open_pct[0],
                    attack_dir_x=eff_atk_sign,
                    is_final_third_freeze=(open_pct[0] >= 65.0 if eff_atk_sign > 0 else open_pct[0] <= 35.0),
                )
                if len(att_outfield) >= 2 or len(def_outfield) >= 2:
                    z_fact = build_metric_pitch_grid_zone(
                        origin_x_m=max(10.0, min(88.0, ox_m - 6.0)),
                        origin_y_m=max(8.0, min(52.0, oy_m - 5.0)),
                        grid_cells=[(0, 0), (1, 0), (2, 0)],
                        cell_w_m=5.0,
                        cell_h_m=10.5,
                        H_img_to_world=H_freeze,
                        src_w=src_w,
                        src_h=src_h,
                        label=z_lbl_fact,
                        zone_id="factual_open_space_zone",
                        appear_at_frame=f_t2,
                        corner_radius_px=10,
                        grid_shape="1x3_strip",
                        label_placement="above",
                    )
                    z_fact["anchoredPlayerCount"] = max(len(att_outfield), len(def_outfield))
                    zones.append(z_fact)
                    overlay_count += 1

                # Carrier disc (real roster name pill ONLY if verified — NEVER generic 'CARRIER'!)
                discs.append({
                    "id": "carrier_focus_disc",
                    "trackId": car_sp["track_id"],
                    "team": car_sp.get("team"),
                    "isReferee": False,
                    "xPct": cx_p,
                    "yPct": cy_p,
                    "variant": "carrier",
                    "appearAtFrame": f_t1,
                    "radiusScale": 1.12,
                })
                car_lbl = _safe_tag_label(car_sp.get("name"), attack_team)
                if car_lbl:
                    tags.append({
                        "id": "carrier_player_tag",
                        "trackId": car_sp["track_id"],
                        "playerName": car_sp.get("name"),
                        "team": car_sp.get("team"),
                        "isReferee": False,
                        "xPct": cx_p,
                        "yPct": cy_p,
                        "label": car_lbl,
                        "variant": "player",
                        "appearAtFrame": f_t1 + 3,
                    })

                # Forward attacking target teammate (strictly ahead in attack_dir_x!)
                if tgt_sp is not None:
                    tx_p, ty_p = float(tgt_sp["pct"][0]), float(tgt_sp["pct"][1])
                    discs.append({
                        "id": "forward_target_disc",
                        "trackId": tgt_sp["track_id"],
                        "team": tgt_sp.get("team"),
                        "isReferee": False,
                        "xPct": tx_p,
                        "yPct": ty_p,
                        "variant": "focus",
                        "appearAtFrame": f_t3,
                        "radiusScale": 1.06,
                    })
                    tgt_lbl = _safe_tag_label(tgt_sp.get("name"), attack_team)
                    if tgt_lbl:
                        tags.append({
                            "id": "forward_target_tag",
                            "trackId": tgt_sp["track_id"],
                            "playerName": tgt_sp.get("name"),
                            "team": tgt_sp.get("team"),
                            "isReferee": False,
                            "xPct": tx_p,
                            "yPct": ty_p,
                            "label": tgt_lbl,
                            "variant": "player",
                            "appearAtFrame": f_t3 + 3,
                        })
                    # +1 overload badge STRICTLY ON an unmarked attacking-team player (kit-verified, dist=0.0% <= 2.5%, NEVER on defender or empty grass!)
                    tgt_kit_ok = True
                    if frame_bgr is not None and frame_bgr.size > 0 and team_kit_map:
                        t_bbox = tgt_sp.get("bbox")
                        if not (isinstance(t_bbox, (list, tuple)) and len(t_bbox) == 4):
                            t_px = [tx_p * src_w / 100.0, ty_p * src_h / 100.0]
                            t_bbox = [t_px[0] - 18.0, t_px[1] - 72.0, t_px[0] + 18.0, t_px[1]]
                        kv_t = verify_track_kit_color_and_referee(frame_bgr, t_bbox, attack_team, team_kit_map=team_kit_map)
                        tgt_kit_ok = bool(kv_t["matches_team"] and not kv_t["is_referee"])
                    if (
                        tgt_kit_ok
                        and str(tgt_sp.get("team") or "").upper() == str(attack_team).upper()
                        and _is_clear_of_defenders([tx_p, ty_p], min_clear_pct=5.5)
                        and _metric_dist_m([tx_p, ty_p], [cx_p, cy_p]) <= 20.0
                    ):
                        tags.append({
                            "id": "att_overload_callout",
                            "trackId": tgt_sp["track_id"],
                            "team": attack_team,
                            "isReferee": False,
                            "xPct": tx_p,
                            "yPct": ty_p,
                            "label": "+1",
                            "variant": "callout",
                            "appearAtFrame": f_t3 + 8,
                            "headOffsetPx": 86,
                        })
                    arrows.append({
                        "id": "forward_pass_option_arrow",
                        "fromXPct": cx_p,
                        "fromYPct": cy_p,
                        "toXPct": round(tx_p + (cx_p - tx_p) * 0.14, 2),
                        "toYPct": round(ty_p + (cy_p - ty_p) * 0.14, 2),
                        "curveLiftPx": 18,
                        "dashed": True,
                        "attackDirX": eff_atk_sign,
                        "appearAtFrame": f_t3,
                    })
                    webs.append({
                        "id": "att_progression_web",
                        "pointsPct": [[cx_p, cy_p], [tx_p, ty_p]],
                        "variant": "focus_web",
                        "dashed": False,
                        "appearAtFrame": f_t3,
                    })
                else:
                    # Clean forward progression arrow into verified open space ahead of carrier
                    arrows.append({
                        "id": "open_space_progression_arrow",
                        "fromXPct": cx_p,
                        "fromYPct": cy_p,
                        "toXPct": open_pct[0],
                        "toYPct": open_pct[1],
                        "curveLiftPx": 12,
                        "dashed": False,
                        "attackDirX": eff_atk_sign,
                        "appearAtFrame": f_t3,
                    })

                # Closest defender (threat disc + VisionRadar + real name if known — ZERO +1 or 1V1 on defender!)
                if close_def is not None:
                    discs.append({
                        "id": "close_def_disc",
                        "trackId": close_def["track_id"],
                        "team": close_def.get("team"),
                        "isReferee": False,
                        "xPct": close_def["pct"][0],
                        "yPct": close_def["pct"][1],
                        "variant": "threat",
                        "appearAtFrame": f_t2,
                        "radiusScale": 0.98,
                    })
                    radars.append({
                        "id": "close_def_radar",
                        "trackId": close_def["track_id"],
                        "team": close_def.get("team"),
                        "isReferee": False,
                        "xPct": close_def["pct"][0],
                        "yPct": close_def["pct"][1],
                        "facingDeg": _bearing_deg(close_def["pct"], [cx_p, cy_p]),
                        "fovDeg": 80,
                        "blindDeg": 120,
                        "radiusPx": 128,
                        "appearAtFrame": f_t2,
                    })
                    cd_lbl = _safe_tag_label(close_def.get("name"), defend_team)
                    if cd_lbl:
                        tags.append({
                            "id": "close_def_tag",
                            "trackId": close_def["track_id"],
                            "playerName": close_def.get("name"),
                            "team": close_def.get("team"),
                            "isReferee": False,
                            "xPct": close_def["pct"][0],
                            "yPct": close_def["pct"][1],
                            "label": cd_lbl,
                            "variant": "player",
                            "appearAtFrame": f_t2 + 2,
                        })

                overlay_count += len(discs) + len(arrows) + len(radars) + len(webs)
                zx_f = round(min(76.0, max(26.0, (cx_p + open_pct[0]) * 0.5)), 1)
                zy_f = round(min(68.0, max(30.0, (cy_p + open_pct[1]) * 0.5)), 1)
                zoom_target = {"xPct": zx_f, "yPct": zy_f, "maxScale": 1.30}

        elif phase == "throughball_splits_high_line" and snap:
            cam_sp = _resolve_ball_locked_carrier(preferred_name=(causal_context or {}).get("runner"))
            # Pick the defender CLOSEST to the ball / carrier (never an arbitrary trailing player 35yds behind!)
            cub_ref_pct = (cam_sp["pct"] if cam_sp is not None else focal_ref_pct)
            cub_named = _find_snap_by_name((causal_context or {}).get("beaten_defender"))
            if cub_named is not None and cub_ref_pct is not None and _metric_dist_m(cub_named["pct"], cub_ref_pct) <= 20.0:
                cub_sp = cub_named
            else:
                cub_sp = _closest_defender_to(cub_ref_pct, max_m=20.0) if cub_ref_pct is not None else None
            mbp_sp = _find_snap_by_name("Kylian Mbappé") or (
                _find_forward_teammate(cam_sp) if cam_sp is not None else None
            )
            gul_sp = _find_snap_by_name((causal_context or {}).get("passer"))

            if cam_sp is not None:
                cx_p, cy_p = float(cam_sp["pct"][0]), float(cam_sp["pct"][1])
                open_f1_pct = _find_open_space_ahead(
                    [cx_p, cy_p],
                    preferred_pct=(freeze_vlm_grounding or {}).get("open_space_xy_pct"),
                    min_clear_pct=5.5,
                )
                ox1_m, oy1_m = _pct_to_metric_m(open_f1_pct)
                z1_lbl = (
                    str((freeze_vlm_grounding or {}).get("zone_label") or "").strip().upper()
                    or str((causal_context or {}).get("zone_label") or "").strip().upper()
                    or "EXPOSED CHANNEL"
                )
                # NEVER draw a tactical zone unless at least 2 real non-referee players of the relevant team are anchored to it!
                if len(def_outfield) >= 2 or len(att_outfield) >= 2:
                    z1_obj = build_metric_pitch_grid_zone(
                        origin_x_m=min(86.0, max(12.0, ox1_m - 4.0)),
                        origin_y_m=max(6.0, min(52.0, oy1_m - 6.0)),
                        grid_cells=[(0, 0), (1, 0), (2, 0)],
                        cell_w_m=5.5,
                        cell_h_m=12.0,
                        H_img_to_world=H_freeze,
                        src_w=src_w,
                        src_h=src_h,
                        label=z1_lbl,
                        zone_id="exposed_channel_zone",
                        appear_at_frame=f_t2,
                        corner_radius_px=10,
                        grid_shape="1x3_strip",
                        label_placement="above",
                    )
                    z1_obj["anchoredPlayerCount"] = max(len(def_outfield), len(att_outfield))
                    zones.append(z1_obj)
                    overlay_count += 1

                # Always spotlight primary ball carrier on Freeze 1 — real name pill ONLY (ZERO 'CARRIER' placeholder!)
                discs.append({"id": "cam_focus_disc", "trackId": cam_sp["track_id"], "team": cam_sp.get("team"), "isReferee": False, "xPct": cx_p, "yPct": cy_p, "variant": "focus", "appearAtFrame": f_t1, "radiusScale": 1.12})
                cam_lbl = (
                    _safe_tag_label(cam_sp.get("name"), attack_team)
                    or _safe_tag_label((causal_context or {}).get("runner"), attack_team)
                )
                if cam_lbl:
                    tags.append({
                        "id": "cam_tag",
                        "trackId": cam_sp["track_id"],
                        "playerName": cam_sp.get("name") or (causal_context or {}).get("runner") or "",
                        "team": cam_sp.get("team"),
                        "isReferee": False,
                        "xPct": cx_p,
                        "yPct": cy_p,
                        "label": cam_lbl,
                        "variant": "player",
                        "appearAtFrame": f_t1 + 3,
                    })
                focus_nodes = [[cx_p, cy_p]]

                if mbp_sp is not None and mbp_sp["track_id"] != cam_sp["track_id"]:
                    discs.append({"id": "mbp_focus_disc", "trackId": mbp_sp["track_id"], "team": mbp_sp.get("team"), "isReferee": False, "xPct": mbp_sp["pct"][0], "yPct": mbp_sp["pct"][1], "variant": "focus", "appearAtFrame": f_t3, "radiusScale": 1.05})
                    mbp_lbl = _safe_tag_label(mbp_sp.get("name"), attack_team)
                    if mbp_lbl:
                        tags.append({"id": "mbp_tag", "trackId": mbp_sp["track_id"], "playerName": mbp_sp.get("name"), "team": mbp_sp.get("team"), "isReferee": False, "xPct": mbp_sp["pct"][0], "yPct": mbp_sp["pct"][1], "label": mbp_lbl, "variant": "player", "appearAtFrame": f_t3 + 3})
                    # +1 overload badge STRICTLY ON an attacking-team teammate (dist=0.0% <= 2.5%, NEVER on a defender or empty grass!)
                    if _metric_dist_m(mbp_sp["pct"], [cx_p, cy_p]) <= 20.0 and _is_clear_of_defenders(mbp_sp["pct"], min_clear_pct=5.0):
                        tags.append({
                            "id": "att_overload_callout",
                            "trackId": mbp_sp["track_id"],
                            "team": attack_team,
                            "isReferee": False,
                            "xPct": mbp_sp["pct"][0],
                            "yPct": mbp_sp["pct"][1],
                            "label": "+1",
                            "variant": "callout",
                            "appearAtFrame": f_t3 + 8,
                            "headOffsetPx": 86,
                        })
                    focus_nodes.append(mbp_sp["pct"])
                    webs.append({"id": "att_focus_web", "pointsPct": focus_nodes, "variant": "focus_web", "dashed": False, "appearAtFrame": f_t3})
                    overlay_count += 1

                # Relevance Filter for VisionRadar: ONLY attach to a defender within <= 20m of the active carrier/ball (NEVER +1 on defender!)
                if cub_sp is not None and _metric_dist_m(cub_sp["pct"], [cx_p, cy_p]) <= 20.0:
                    p_origin = gul_sp["pct"] if gul_sp is not None else [max(16.0, cx_p - eff_atk_sign * 22.0), min(78.0, cy_p + 10.0)]
                    face_deg = _bearing_deg(cub_sp["pct"], p_origin)
                    radars.append({
                        "id": "cubarsi_dilemma_radar",
                        "trackId": cub_sp["track_id"],
                        "team": cub_sp.get("team"),
                        "isReferee": False,
                        "xPct": cub_sp["pct"][0],
                        "yPct": cub_sp["pct"][1],
                        "facingDeg": face_deg,
                        "fovDeg": 82,
                        "blindDeg": 120,
                        "radiusPx": 136,
                        "appearAtFrame": f_t2,
                    })
                    cub_lbl = _safe_tag_label(cub_sp.get("name"), defend_team)
                    if cub_lbl:
                        tags.append({"id": "cub_tag", "trackId": cub_sp["track_id"], "playerName": cub_sp.get("name"), "team": cub_sp.get("team"), "isReferee": False, "xPct": cub_sp["pct"][0], "yPct": cub_sp["pct"][1], "label": cub_lbl, "variant": "player", "appearAtFrame": f_t2 + 2})
                    overlay_count += 2

                # Grounded Arrow Origins: EVERY arrow starts on an actual tracked player's foot and aims into VERIFIED OPEN SPACE in attack_dir_x!
                if gul_sp is not None and (cx_p - float(gul_sp["pct"][0])) * eff_atk_sign >= 1.0:
                    p_from = gul_sp["pct"]
                    arrows.append({
                        "id": "throughball_arrow",
                        "fromXPct": p_from[0],
                        "fromYPct": p_from[1],
                        "toXPct": open_f1_pct[0],
                        "toYPct": open_f1_pct[1],
                        "curveLiftPx": 34,
                        "dashed": True,
                        "attackDirX": eff_atk_sign,
                        "appearAtFrame": f_t3,
                    })
                arrows.append({
                    "id": "runner_sprint_arrow",
                    "fromXPct": cx_p,
                    "fromYPct": cy_p,
                    "toXPct": open_f1_pct[0],
                    "toYPct": open_f1_pct[1],
                    "curveLiftPx": 0,
                    "dashed": False,
                    "attackDirX": eff_atk_sign,
                    "appearAtFrame": f_t3 + 4,
                })
                overlay_count += len(arrows) + 1
                zoom_target = {"xPct": round(min(78.0, max(28.0, (cx_p + open_f1_pct[0]) * 0.5)), 1), "yPct": round(min(68.0, max(32.0, (cy_p + open_f1_pct[1]) * 0.5)), 1), "maxScale": 1.32}

        elif phase == "box_1v1_cutback_lane" and snap:
            # Resolve ALL 3 dilemma actors: (1) ball-locked carrier, (2) closest defender, (3) free target runner!
            cam_sp = _resolve_ball_locked_carrier(preferred_name=(causal_context or {}).get("carrier"))
            # In a box cut-back (`box_1v1_cutback_lane`), the central penalty-spot striker may sit square/slightly pulled back from the byline winger!
            mbp_sp = _find_snap_by_name((causal_context or {}).get("unmarked_runner")) or _find_snap_by_name("Kylian Mbappé")
            if mbp_sp is not None and cam_sp is not None and mbp_sp["track_id"] == cam_sp["track_id"]:
                mbp_sp = None
            if mbp_sp is None and cam_sp is not None:
                mbp_sp = _find_forward_teammate(cam_sp)
            if mbp_sp is None and cam_sp is not None:
                # Allow central penalty-box cutback teammate within <= 22m (NEVER a trailing midfield player 30m behind!)
                box_mates = [
                    p for p in att_outfield
                    if int(p["track_id"]) != int(cam_sp["track_id"])
                    and float(p["pct"][0]) >= 50.0
                    and _metric_dist_m(p["pct"], cam_sp["pct"]) <= 22.0
                ]
                if box_mates:
                    box_mates.sort(key=lambda p: abs(float(p["pct"][1]) - 44.0) + 0.5 * abs(float(p["pct"][0]) - 62.0))
                    mbp_sp = box_mates[0]

            # Closest defender to carrier (within <= 20m — NEVER distant midfielder!)
            cub_named = _find_snap_by_name((causal_context or {}).get("beaten_defender"))
            if cub_named is not None and cam_sp is not None and _metric_dist_m(cub_named["pct"], cam_sp["pct"]) <= 20.0:
                cub_sp = cub_named
            elif cam_sp is not None:
                cub_sp = _closest_defender_to(cam_sp["pct"], max_m=20.0)
            else:
                cub_sp = def_outfield[0] if def_outfield else None
            gk_sp = next((p for p in snap if p.get("is_gk")), None)

            if cam_sp is not None and mbp_sp is not None:
                cx_c, cy_c = float(cam_sp["pct"][0]), float(cam_sp["pct"][1])
                mx_p, my_p = float(mbp_sp["pct"][0]), float(mbp_sp["pct"][1])
                open_f2_pct = _find_open_space_ahead(
                    [cx_c, cy_c],
                    preferred_pct=(freeze_vlm_grounding or {}).get("open_space_xy_pct") or [round((mx_p + cx_c) * 0.54, 2), round((my_p + cy_c) * 0.50, 2)],
                    min_clear_pct=5.0,
                )
                tgt_xm, tgt_ym = _pct_to_metric_m(open_f2_pct)
                # NEVER draw a tactical zone unless at least 2 real non-referee players of the relevant team are anchored to it!
                if len(att_outfield) >= 2:
                    eff_zone_lbl = (
                        str((freeze_vlm_grounding or {}).get("zone_label") or "").strip().upper()
                        or str((causal_context or {}).get("zone_label") or "").strip().upper()
                        or derive_pitch_zone_label(zone_x_m if zone_x_m is not None else tgt_xm)
                    )
                    z2_obj = build_metric_pitch_grid_zone(
                        origin_x_m=max(48.0, min(94.0, tgt_xm - 4.5)),
                        origin_y_m=max(10.0, min(50.0, tgt_ym - 6.0)),
                        grid_cells=[(0, 0), (1, 0), (1, 1), (1, 2)],
                        cell_w_m=4.5,
                        cell_h_m=4.5,
                        H_img_to_world=H_freeze,
                        src_w=src_w,
                        src_h=src_h,
                        label=eff_zone_lbl,
                        zone_id="cutback_pocket_zone",
                        appear_at_frame=f_t2,
                        corner_radius_px=10,
                        grid_shape="l_shape",
                        label_placement="above",
                    )
                    z2_obj["anchoredPlayerCount"] = len(att_outfield)
                    zones.append(z2_obj)

                # Highlight ALL 3 dilemma actors (real roster names ONLY — ZERO 'CARRIER'/'RUNNER'/'1V1' placeholders!)
                discs.append({"id": "cam_carrier_disc", "trackId": cam_sp["track_id"], "team": cam_sp.get("team"), "isReferee": False, "xPct": cx_c, "yPct": cy_c, "variant": "carrier", "appearAtFrame": f_t1, "radiusScale": 1.15})
                cam_lbl2 = (
                    _safe_tag_label(cam_sp.get("name"), attack_team)
                    or _safe_tag_label((causal_context or {}).get("carrier"), attack_team)
                )
                if cam_lbl2:
                    tags.append({
                        "id": "cam_tag",
                        "trackId": cam_sp["track_id"],
                        "playerName": cam_sp.get("name") or (causal_context or {}).get("carrier") or "",
                        "team": cam_sp.get("team"),
                        "isReferee": False,
                        "xPct": cx_c,
                        "yPct": cy_c,
                        "label": cam_lbl2,
                        "variant": "player",
                        "appearAtFrame": f_t1 + 3,
                    })

                discs.append({"id": "mbp_focus_disc", "trackId": mbp_sp["track_id"], "team": mbp_sp.get("team"), "isReferee": False, "xPct": mx_p, "yPct": my_p, "variant": "focus", "appearAtFrame": f_t3, "radiusScale": 1.12})
                mbp_lbl2 = (
                    _safe_tag_label(mbp_sp.get("name"), attack_team)
                    or _safe_tag_label((causal_context or {}).get("unmarked_runner"), attack_team)
                )
                if mbp_lbl2:
                    tags.append({
                        "id": "mbp_tag",
                        "trackId": mbp_sp["track_id"],
                        "playerName": mbp_sp.get("name") or (causal_context or {}).get("unmarked_runner") or "",
                        "team": mbp_sp.get("team"),
                        "isReferee": False,
                        "xPct": mx_p,
                        "yPct": my_p,
                        "label": mbp_lbl2,
                        "variant": "player",
                        "appearAtFrame": f_t3 + 3,
                    })

                # Dashed white sightline connecting carrier -> free target runner
                webs.append({"id": "cutback_sightline", "pointsPct": [[cx_c, cy_c], [mx_p, my_p]], "variant": "sightline", "dashed": True, "appearAtFrame": f_t2 + 4})

                # Closest dilemma defender: threat disc + 360° VisionRadar + real name tag if verified!
                dilemma_sp = cub_sp or gk_sp
                if dilemma_sp is not None:
                    discs.append({"id": "def_dilemma_disc", "trackId": dilemma_sp["track_id"], "team": dilemma_sp.get("team"), "isReferee": False, "xPct": dilemma_sp["pct"][0], "yPct": dilemma_sp["pct"][1], "variant": "threat", "appearAtFrame": f_t2, "radiusScale": 1.04})
                    d_lbl = (
                        _safe_tag_label(dilemma_sp.get("name"), defend_team)
                        or _safe_tag_label((causal_context or {}).get("beaten_defender"), defend_team)
                    )
                    face_deg = _bearing_deg(dilemma_sp["pct"], [cx_c, cy_c])
                    radars.append({
                        "id": "box_dilemma_radar",
                        "trackId": dilemma_sp["track_id"],
                        "team": dilemma_sp.get("team"),
                        "isReferee": False,
                        "xPct": dilemma_sp["pct"][0],
                        "yPct": dilemma_sp["pct"][1],
                        "facingDeg": face_deg,
                        "fovDeg": 80,
                        "blindDeg": 122,
                        "radiusPx": 134,
                        "appearAtFrame": f_t2,
                    })
                    if d_lbl:
                        tags.append({"id": "def_dilemma_tag", "trackId": dilemma_sp["track_id"], "playerName": dilemma_sp.get("name") or (causal_context or {}).get("beaten_defender") or "", "team": dilemma_sp.get("team"), "isReferee": False, "xPct": dilemma_sp["pct"][0], "yPct": dilemma_sp["pct"][1], "label": d_lbl, "variant": "player", "appearAtFrame": f_t2 + 2})

                # BOTH Dilemma Option Arrows (strictly grounded on carrier's feet!):
                # Option A: Dashed cut-back pass arrow to free target runner (inside box cutback may pull square/back to penalty spot!)
                is_box_cutback_arrow = bool(float(cx_c) >= 58.0 and (mx_p - cx_c) * eff_atk_sign < 0.0)
                if (mx_p - cx_c) * eff_atk_sign >= -1.5 or is_box_cutback_arrow:
                    arrows.append({
                        "id": "cutback_pass_option_arrow",
                        "fromXPct": cx_c,
                        "fromYPct": cy_c,
                        "toXPct": round(mx_p + (cx_c - mx_p) * 0.14, 2),
                        "toYPct": round(my_p + (cy_c - my_p) * 0.14, 2),
                        "curveLiftPx": 16,
                        "dashed": True,
                        "attackDirX": eff_atk_sign,
                        "isBackwardReset": is_box_cutback_arrow,
                        "appearAtFrame": f_t3,
                    })
                goal_tx = round(max(8.0, min(92.0, cx_c + eff_atk_sign * 10.5)), 2)
                goal_ty = round(max(22.0, cy_c - 10.0), 2)
                arrows.append({
                    "id": "carrier_shot_option_arrow",
                    "fromXPct": cx_c,
                    "fromYPct": cy_c,
                    "toXPct": goal_tx,
                    "toYPct": goal_ty,
                    "curveLiftPx": 0,
                    "dashed": False,
                    "attackDirX": eff_atk_sign,
                    "appearAtFrame": f_t4,
                })
                overlay_count += 7
                zx = round(min(76.0, max(36.0, (mx_p + cx_c) * 0.5)), 1)
                zy = round(min(64.0, max(36.0, (my_p + cy_c) * 0.5)), 1)
                zoom_target = {"xPct": zx, "yPct": zy, "maxScale": 1.32}

            elif mbp_sp is not None or cam_sp is not None:
                # Single visible attacking focal player in box -> grounded spotlight + defender radar + zoomTarget
                pri_sp = cam_sp or mbp_sp
                assert pri_sp is not None
                px_c, py_c = pri_sp["pct"]
                discs.append({"id": "box_focus_disc", "trackId": pri_sp["track_id"], "team": pri_sp.get("team"), "isReferee": False, "xPct": px_c, "yPct": py_c, "variant": "focus", "appearAtFrame": f_t1, "radiusScale": 1.15})
                pri_lbl = _safe_tag_label(pri_sp.get("name"), attack_team)
                if pri_lbl:
                    tags.append({"id": "box_pri_tag", "trackId": pri_sp["track_id"], "playerName": pri_sp.get("name"), "team": pri_sp.get("team"), "isReferee": False, "xPct": px_c, "yPct": py_c, "label": pri_lbl, "variant": "player", "appearAtFrame": f_t1 + 3})
                dilemma_sp = cub_sp or gk_sp
                if dilemma_sp is not None:
                    d_lbl = _safe_tag_label(dilemma_sp.get("name"), defend_team)
                    face_deg = _bearing_deg(dilemma_sp["pct"], [px_c, py_c])
                    radars.append({
                        "id": "box_dilemma_radar",
                        "trackId": dilemma_sp["track_id"],
                        "team": dilemma_sp.get("team"),
                        "isReferee": False,
                        "xPct": dilemma_sp["pct"][0],
                        "yPct": dilemma_sp["pct"][1],
                        "facingDeg": face_deg,
                        "fovDeg": 80,
                        "blindDeg": 122,
                        "radiusPx": 134,
                        "appearAtFrame": f_t2,
                    })
                    if d_lbl:
                        tags.append({"id": "def_dilemma_tag", "trackId": dilemma_sp["track_id"], "playerName": dilemma_sp.get("name"), "team": dilemma_sp.get("team"), "isReferee": False, "xPct": dilemma_sp["pct"][0], "yPct": dilemma_sp["pct"][1], "label": d_lbl, "variant": "player", "appearAtFrame": f_t2 + 2})
                overlay_count += 3
                zoom_target = {"xPct": round(min(78.0, max(38.0, px_c)), 1), "yPct": round(min(66.0, max(34.0, py_c)), 1), "maxScale": 1.32}

        else:
            # Generic DK FALCON archetype freeze (zero hardcoding, 100% perspective-projected neon editorial!)
            spec = (archetype or {}).get("overlay_spec") or {}
            prim = str(spec.get("primitive") or "")
            lbl = str(spec.get("label") or (archetype or {}).get("archetype_id") or "").upper()
            pts = _archetype_coords_pct(archetype or {}, src_w, src_h)

            if pts:
                # Enforce minimum 2 real non-referee players anchored to a zone whenever freeze_snapshot_players is supplied
                allow_generic_zone = (not has_snap_arg) or (len(att_outfield) >= 2) or (len(def_outfield) >= 2)

                def _append_zone_if_anchored(ref_pct: Sequence[float], z_id: str, z_lbl: str, z_frame: int) -> None:
                    if not allow_generic_zone:
                        return
                    rx_m, ry_m = _pct_to_metric_m(ref_pct)
                    z_gen = build_metric_pitch_grid_zone(
                        origin_x_m=max(6.0, min(88.0, rx_m - 6.0)),
                        origin_y_m=max(6.0, min(54.0, ry_m - 5.0)),
                        grid_cells=[(0, 0), (1, 0), (2, 0)],
                        cell_w_m=4.5,
                        cell_h_m=10.0,
                        H_img_to_world=H_freeze,
                        src_w=src_w,
                        src_h=src_h,
                        label=z_lbl,
                        zone_id=z_id,
                        appear_at_frame=z_frame,
                        corner_radius_px=10,
                        grid_shape="1x3_strip",
                        label_placement="above",
                    )
                    z_gen["anchoredPlayerCount"] = max(len(att_outfield), len(def_outfield)) if has_snap_arg else len(pts)
                    zones.append(z_gen)

                if prim == "pressing_cage" and len(pts) >= 3:
                    webs.append({"id": "press_web", "pointsPct": pts + [pts[0]], "variant": "threat_link", "dashed": False, "appearAtFrame": f_t2})
                    _append_zone_if_anchored(pts[0], "press_zone", lbl, f_t2)
                    overlay_count += 2
                elif prim == "cover_shadow_cone" and len(pts) >= 2:
                    p0, p1 = pts[0], pts[1]
                    p2 = pts[2] if len(pts) >= 3 else [min(92.0, p1[0] + 10.0), max(12.0, p1[1] - 4.0)]
                    radars.append({"id": "shadow_radar", "xPct": p1[0], "yPct": p1[1], "facingDeg": _bearing_deg(p1, p0), "fovDeg": 82, "blindDeg": 116, "radiusPx": 130, "appearAtFrame": f_t2})
                    webs.append({"id": "shadow_sightline", "pointsPct": [p0, p2], "variant": "sightline", "dashed": True, "appearAtFrame": f_t3})
                    arrows.append({"id": "shadow_pass_arrow", "fromXPct": p0[0], "fromYPct": p0[1], "toXPct": p2[0], "toYPct": p2[1], "curveLiftPx": 0, "appearAtFrame": f_t4})
                    overlay_count += 3
                elif prim in ("pass_vector", "curved_arrow") and len(pts) >= 2:
                    p0, p1 = pts[0], pts[-1]
                    _append_zone_if_anchored(p1, "target_neon_zone", lbl or "TARGET ZONE", f_t2)
                    arrows.append({"id": "vector_arrow", "fromXPct": p0[0], "fromYPct": p0[1], "toXPct": p1[0], "toYPct": p1[1], "curveLiftPx": 38 if prim == "curved_arrow" else 0, "appearAtFrame": f_t3})
                    overlay_count += 2
                elif prim in ("pass_vector", "curved_arrow"):
                    _append_zone_if_anchored(pts[0], "target_neon_zone", lbl, f_t2)
                    arrows.append({"id": "vector_arrow", "fromXPct": pts[0][0], "fromYPct": pts[0][1], "toXPct": min(92.0, pts[0][0] + 10.0), "toYPct": max(14.0, pts[0][1] - 3.0), "curveLiftPx": 0, "appearAtFrame": f_t3})
                    overlay_count += 2
                elif prim == "hatched_zone":
                    _append_zone_if_anchored(pts[0], "neon_pocket_zone", lbl, f_t2)
                    if len(pts) >= 2:
                        webs.append({"id": "pocket_link", "pointsPct": pts, "variant": "focus_web", "dashed": False, "appearAtFrame": f_t3})
                    overlay_count += 2
                elif prim in ("formation_line", "offside_line") and len(pts) >= 2:
                    webs.append({"id": "formation_web", "pointsPct": pts, "variant": "focus_web", "dashed": False, "appearAtFrame": f_t2})
                    _append_zone_if_anchored(pts[0], "formation_zone", lbl, f_t3)
                    overlay_count += 2
                else:
                    _append_zone_if_anchored(pts[0], "iso_neon_zone", lbl, f_t2)
                    if len(pts) >= 2:
                        arrows.append({"id": "iso_arrow", "fromXPct": pts[0][0], "fromYPct": pts[0][1], "toXPct": pts[-1][0], "toYPct": pts[-1][1], "curveLiftPx": 22, "appearAtFrame": f_t3})
                    overlay_count += 2

                inv_pl = (archetype or {}).get("involved_players") or []
                disc_variants = ["focus", "threat", "focus"]
                disc_frames = [f_t1, f_t2, f_t3]
                for bi_idx, pt_b in enumerate(pts[:3]):
                    inv_i = inv_pl[bi_idx] if bi_idx < len(inv_pl) else {}
                    b_tm = str(inv_i.get("team") or "").strip().upper()
                    if inv_i.get("is_referee") or b_tm in ("REF", "REFEREE", "OFFICIAL"):
                        continue
                    b_nm = str(inv_i.get("name") or "").strip()
                    b_lbl = _safe_tag_label(b_nm, b_tm or None)
                    discs.append({
                        "id": f"arch_disc_{bi_idx}",
                        "team": b_tm or None,
                        "isReferee": False,
                        "xPct": pt_b[0],
                        "yPct": pt_b[1],
                        "variant": disc_variants[bi_idx],
                        "appearAtFrame": disc_frames[bi_idx],
                    })
                    if b_lbl:
                        tags.append({
                            "id": f"arch_tag_{bi_idx}",
                            "playerName": b_nm,
                            "team": b_tm or None,
                            "isReferee": False,
                            "xPct": pt_b[0],
                            "yPct": pt_b[1],
                            "label": b_lbl,
                            "variant": "player",
                            "appearAtFrame": disc_frames[bi_idx] + 2,
                        })
                # Guarantee at least 2 ground discs for DK FALCON structural balance
                if len(discs) < 2 and len(pts) >= 1:
                    discs.append({"id": "arch_disc_anchor", "xPct": min(92.0, pts[0][0] + 8.0), "yPct": pts[0][1], "variant": "carrier", "appearAtFrame": f_t2})
                overlay_count += len(discs)
                zx = round(sum(p[0] for p in pts) / float(len(pts)), 1)
                zy = round(sum(p[1] for p in pts) / float(len(pts)), 1)
                zoom_target = {"xPct": max(24.0, min(76.0, zx)), "yPct": max(24.0, min(72.0, zy)), "maxScale": 1.32}

        # Pitch-line alignment gate (<= 3.0 deg): if H failed calibration on this freeze frame,
        # REFUSE to draw a crooked 3D grid box and switch cleanly to grounded player-to-player spotlight/corridor!
        if not freeze_homography_valid and zones:
            logger.warning(
                "[HomographyGate] Suppressing %d 3D metric zone(s) on freeze (max_angle_err_deg=%s > 3.0 deg); "
                "using grounded player-to-player corridor/spotlight instead.",
                len(zones),
                freeze_homography_err_deg,
            )
            zones = []
            if not webs and len(discs) >= 2:
                webs.append({
                    "id": "grounded_corridor_web",
                    "pointsPct": [[d["xPct"], d["yPct"]] for d in discs[:3]],
                    "variant": "focus_web",
                    "dashed": False,
                    "appearAtFrame": f_t2,
                })

        # Snap EVERY spotlight ring (`discs`) and arrow origin strictly to a tracked player's foot (<= 2.5% dist!)
        discs, arrows = _enforce_grounded_discs_and_arrows(discs, arrows, snap, max_dist_pct=2.5)
        # Hard Attack-Direction + Anti-Defender-Termination Filter on arrows:
        #   1) NEVER render a forward arrow pointing backwards opposite attack_dir_x!
        #   2) NEVER terminate an arrow directly on top of a defending-team player (unless tackle/interception)!
        dir_checked_arrows: List[Dict[str, Any]] = []
        for arr_a in arrows:
            if not bool(arr_a.get("isBackwardReset")):
                dx_a = float(arr_a.get("toXPct", 0.0)) - float(arr_a.get("fromXPct", 0.0))
                if dx_a * eff_atk_sign < -2.5:
                    logger.info(
                        "[ArrowDirGuard] Dropping backward arrow '%s' (dx=%.1f%% opposite attack_dir_x=%.0f)",
                        arr_a.get("id"), dx_a, eff_atk_sign,
                    )
                    continue
                arr_a.setdefault("attackDirX", eff_atk_sign)
            if not bool(arr_a.get("isTackleOrInterception")) and def_outfield:
                tx_a, ty_a = float(arr_a.get("toXPct", 0.0)), float(arr_a.get("toYPct", 0.0))
                fx_a, fy_a = float(arr_a.get("fromXPct", 0.0)), float(arr_a.get("fromYPct", 0.0))
                hit_def = next(
                    (dp for dp in def_outfield if math.hypot(float(dp["pct"][0]) - tx_a, float(dp["pct"][1]) - ty_a) < 4.5),
                    None,
                )
                if hit_def is not None:
                    # Deflect arrow cleanly into verified open space ahead of carrier rather than into defender!
                    safe_open = _find_open_space_ahead([fx_a, fy_a], min_clear_pct=5.5)
                    arr_a = dict(arr_a)
                    arr_a["toXPct"] = safe_open[0]
                    arr_a["toYPct"] = safe_open[1]
            dir_checked_arrows.append(arr_a)
        arrows = dir_checked_arrows
        # Deduplicate overlapping parallel arrows so pockets stay crisp and uncluttered
        arrows = _deduplicate_and_route_arrows(arrows, zones)

        # Sanitize ALL freeze zone labels so generic geographic regions ('DEFENSIVE THIRD', 'ATTACKING MIDFIELD') never slip through
        from vision_pipeline.action_anchor import sanitize_tactical_zone_label as _san_z_lbl
        for z_it in zones:
            if isinstance(z_it, dict) and z_it.get("label"):
                z_it["label"] = _san_z_lbl(z_it.get("label"), attack_dir_x=eff_atk_sign)

        # Deduplicate player tags by (trackId, label) so the same player NEVER gets two pills!
        dedup_tags: List[Dict[str, Any]] = []
        seen_tag_keys: set[Tuple[Any, str]] = set()
        for tg in tags:
            tk = (tg.get("trackId"), str(tg.get("label") or "").upper())
            if tk in seen_tag_keys:
                continue
            seen_tag_keys.add(tk)
            dedup_tags.append(tg)
        tags = dedup_tags

        if discs or zones or webs or arrows or radars or tags:
            dk_falcon = {
                "discs": discs,
                "zones": zones,
                "webs": webs,
                "arrows": arrows,
                "radars": radars,
                "tags": tags,
            }
            visual_layers.append("dk_falcon_pitch")
        backdrop_dim = 0.33  # Mild 33% grass dim preserving mowed zebra stripes

    return {
        "spokenTags": spoken_tags_out,
        "dkFalcon": dk_falcon,
        "structureGeometry": None,  # Legacy hatched polygons & flat bars permanently discarded
        "lightBeams": None,  # Legacy vertical yellow spotlight columns permanently discarded
        "spotlightActors": spotlight_actors,
        "zoomTarget": zoom_target,
        "backdropDimOpacity": backdrop_dim,
        "visualLayers": visual_layers,
        "overlayCount": int(overlay_count),
    }


def _collect_viewer_facing_strings(payload: Dict[str, Any]) -> List[str]:
    """Extracts all viewer-visible UI strings (titles, headlines, badges, chips, outro cards) for Gate G7."""
    out: List[str] = []
    for k in ("title", "score"):
        if payload.get(k):
            out.append(str(payload[k]))
    for raw_idx, seg in enumerate(payload.get("segments") or []):
        if seg.get("title"):
            out.append(str(seg["title"]))
        dd = seg.get("director_data") or {}
        for k in ("title", "clock", "narrationText"):
            if dd.get(k):
                out.append(str(dd[k]))
        phi = dd.get("paradoxHookIntro") or {}
        for k in ("paradoxHeadline", "subtitle", "scoreline"):
            if phi.get(k):
                out.append(str(phi[k]))
        for ch in (phi.get("statChips") or []):
            out.append(f"{ch.get('label', '')} {ch.get('value', '')}")
        spc = dd.get("statsProofCard") or {}
        for k in ("title", "scoreline"):
            if spc.get(k):
                out.append(str(spc[k]))
        dp = spc.get("debatePhase") or {}
        for k in ("title", "question", "subtitle"):
            if dp.get(k):
                out.append(str(dp[k]))
    return out


def compute_audio_first_beat_duration(
    beat_type: str,
    tts_dur_s: float,
    fallback_dur_s: float,
    max_dur_s: float = 7.0,
) -> Tuple[float, float]:
    """
    V5 Audio-First Beat Sizing (No Clipping, No Dead Air):
      - For freeze-frame beats, intro, and outro with measured `tts_dur_s > 0`:
        sets `beat_duration = tts_dur_s + 0.35s` (0.15s lead-in + 0.20s breath tail).
      - NEVER returns a beat container shorter than `tts_dur_s + 0.20s`.
      - Returns `(beat_duration_s, audio_lead_in_s)`.
    """
    from vision_pipeline.audio_mastering import (
        AUDIO_FIRST_PAD_SEC,
        AUDIO_LEAD_IN_SEC,
        MIN_BEAT_AUDIO_MARGIN_SEC,
    )

    tts_d = max(0.0, float(tts_dur_s or 0.0))
    if tts_d <= 0.05:
        return max(0.5, float(fallback_dur_s)), 0.0

    lead_in = AUDIO_LEAD_IN_SEC
    desired = tts_d + AUDIO_FIRST_PAD_SEC
    min_allowed = tts_d + MIN_BEAT_AUDIO_MARGIN_SEC
    dur = max(min_allowed, min(float(max_dur_s), desired))
    # Never allow container to be shorter than tts_dur_s + 0.20s even if tts_d is long
    if dur < min_allowed:
        dur = min_allowed
    # Ensure at least 0.15s trailing breath margin after speech ends
    if dur - (lead_in + tts_d) < 0.15:
        lead_in = max(0.05, dur - tts_d - 0.15)
    return round(dur, 4), round(lead_in, 4)


def align_live_beat_audio_to_event(
    text: str,
    tts_dur_s: float,
    live_dur_s: float,
    event_local_s: Optional[float] = None,
    max_lead_silence_s: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Aligns a live-beat TTS start offset so its key action verb lands within `±0.25s`
    of `event_local_s` (e.g. turnover recovery or goal finish) while guaranteeing zero
    clipped tails (`audio_start + tts_dur_s <= live_dur_s - 0.20s`).
    """
    from vision_pipeline.audio_mastering import (
        AUDIO_LEAD_IN_SEC,
        MAX_INTER_BEAT_SILENCE_SEC,
        MIN_BEAT_AUDIO_MARGIN_SEC,
        compute_action_verb_offset_sec,
    )

    tts_d = max(0.0, float(tts_dur_s or 0.0))
    live_d = max(0.5, float(live_dur_s))
    verb_info = compute_action_verb_offset_sec(text, tts_d)
    verb_off = float(verb_info.get("offset_sec") or 0.0)
    max_start = max(0.0, live_d - tts_d - MIN_BEAT_AUDIO_MARGIN_SEC)
    lead_cap = float(max_lead_silence_s) if max_lead_silence_s is not None else MAX_INTER_BEAT_SILENCE_SEC

    if event_local_s is not None and tts_d > 0.05:
        ideal_start = float(event_local_s) - verb_off
        audio_start = max(0.0, min(max_start, ideal_start))
        # Avoid dead-air leading void > lead_cap unless needed to hit the event within ±0.25s
        if audio_start > lead_cap and abs((lead_cap + verb_off) - float(event_local_s)) <= 0.25:
            audio_start = lead_cap
    else:
        audio_start = min(AUDIO_LEAD_IN_SEC, max_start)

    verb_local = audio_start + verb_off
    sync_err = abs(verb_local - float(event_local_s)) if event_local_s is not None else 0.0
    return {
        "audio_start_s": round(audio_start, 4),
        "action_verb": verb_info.get("verb"),
        "action_verb_offset_s": round(verb_off, 4),
        "action_verb_local_s": round(verb_local, 4),
        "event_sync_err_s": round(sync_err, 4),
    }


def audit_payload_audio_sync_and_silence(
    payload: Dict[str, Any],
    max_silence_gap_s: float = 0.60,
    min_tail_margin_s: float = 0.10,
    max_climax_crowd_gap_s: float = 0.80,
) -> Dict[str, Any]:
    """
    V5 Automated Audio/Silence Audit Gate:
      (a) Zero clipped TTS tails: `audio_end_s <= beat_end_s - 0.10s` on every narrated beat.
      (b) Zero unintended silence gaps > `0.60s` between consecutive narrated beats
          (allowing up to `0.80s` ONLY for an intentional crowd-roar moment right after a goal).
    """
    errors: List[str] = []
    narrated: List[Dict[str, Any]] = []
    min_margin_seen: Optional[float] = None
    max_gap_seen = 0.0

    for raw_idx, seg in enumerate(payload.get("segments") or []):
        dd = seg.get("director_data") or {}
        at = dd.get("audioTiming")
        if not isinstance(at, dict) or float(at.get("tts_dur_s") or 0.0) <= 0.05:
            continue
        bid = str(dd.get("beatId") or seg.get("id") or "beat")
        b_end = float(at.get("beat_end_s", float(seg.get("startTime", 0.0)) + float(seg.get("duration", 0.0))))
        a_start = float(at.get("audio_start_s", float(seg.get("startTime", 0.0))))
        a_end = float(at.get("audio_end_s", a_start + float(at.get("tts_dur_s", 0.0))))
        tail_margin = b_end - a_end
        if min_margin_seen is None or tail_margin < min_margin_seen:
            min_margin_seen = tail_margin
        if not at.get("spans_into_next_beat") and tail_margin < float(min_tail_margin_s) - 1e-3:
            errors.append(
                f"{bid}: clipped TTS tail (audio_end={a_end:.3f}s > beat_end - {min_tail_margin_s:.2f}s = {b_end - min_tail_margin_s:.3f}s)"
            )
        # Check internal sub-segment silence gaps when present
        sub_list = at.get("sub_segments") or []
        for si in range(len(sub_list) - 1):
            igap = float(sub_list[si + 1].get("actual_start_s", 0.0)) - float(sub_list[si].get("actual_end_s", 0.0))
            if igap > max_gap_seen:
                max_gap_seen = igap
            if igap > float(max_silence_gap_s) + 1e-3:
                errors.append(
                    f"{bid}: internal sub-segment silence gap={igap:.3f}s > {max_silence_gap_s:.2f}s"
                )
        narrated.append({
            "seg_idx": len(narrated),
            "raw_seg_idx": raw_idx,
            "beat_id": bid,
            "audio_start_s": a_start,
            "audio_end_s": a_end,
            "beat_end_s": b_end,
            "is_climax_crowd_moment": bool(at.get("is_climax_crowd_moment")),
        })

    for idx in range(len(narrated) - 1):
        prev = narrated[idx]
        curr = narrated[idx + 1]
        gap = curr["audio_start_s"] - prev["audio_end_s"]
        if gap > max_gap_seen:
            max_gap_seen = gap
        allowed = float(max_climax_crowd_gap_s) if prev["is_climax_crowd_moment"] else float(max_silence_gap_s)
        if gap > allowed + 1e-3:
            errors.append(
                f"silence gap {prev['beat_id']}->{curr['beat_id']}={gap:.3f}s > {allowed:.2f}s"
            )

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "narrated_beats": len(narrated),
        "min_tail_margin_s": round(min_margin_seen, 4) if min_margin_seen is not None else None,
        "max_silence_gap_s": round(max_gap_seen, 4),
    }


def validate_golden_plate_render_gate(
    payload: Dict[str, Any],
    fps: float = 30.0,
    public_mode: bool = True,
    require_kokoro: bool = False,
    require_active_xi: bool = False,
) -> Dict[str, Any]:
    """
    Hard Pre-Render Safety Gate (Gates G5, G6, G7 + Pacing + V5 Factual Grounding & Kokoro Gates):
      1. `overlay_count == 0` on any tactical chapter/segment
      2. Any live beat has `playbackRate < 0.90`
      3. `t_climax` is outside the sliced clip window `[0, slice_duration_s]`
      4. `director_mode != "gemini_2.5_flash"`
      5. Any single freeze exceeds `7.0s` OR total frozen ratio exceeds `45.0%`
      6. Gate G6 (Subtitle Schema): every subtitle entry must use `{word, startMs, endMs}` (ms, `endMs > startMs`)
      7. Gate G7 (Broadcast Hygiene): when `public_mode=True`, zero internal engineering strings leaked on-screen
      8. V5 Gate (a) TTS Engine: fails if TTS fell back to Windows SAPI (`"sapi"`/`"fallback"`/`"error"`),
         or if `require_kokoro=True` and `tts_engine != "kokoro"`.
      9. V5 Gate (b) Roster Allowlist & Kit-Color Team Lock: fails if any rendered player tag is outside
         the active match roster (e.g., `RODRI` in BAR vs REA) or mismatches its track's team kit.
     10. V5 Gate (c) Referee Exclusion: fails if any zone, arrow, disc, radar, or tag targets a referee track.
     11. V5 Gate (d) Climax Goal-Finish Sync: fails if the goal-finish phrase lands > 0.50s early/late
         relative to `goal_impact_sec`.
    """
    from vision_pipeline.pass3_identity_solver import (
        build_match_roster_allowlist,
        find_out_of_active_xi_names_in_text,
        is_player_in_roster_allowlist,
    )
    from vision_pipeline.action_anchor import is_generic_zone_label

    meta = payload.get("metadata") or {}
    errors: List[str] = []

    if str(meta.get("director_mode") or "") != "gemini_2.5_flash":
        errors.append(f"director_mode must be 'gemini_2.5_flash', got '{meta.get('director_mode')}'")

    t_climax = meta.get("climax_event_sec")
    if t_climax is None:
        t_climax = meta.get("t_climax_s")
    slice_dur = meta.get("slice_duration_s")
    if t_climax is None or slice_dur is None or not (0.0 <= float(t_climax) <= float(slice_dur)):
        errors.append(f"climax_event_sec/t_climax_s={t_climax} is outside sliced clip window [0, {slice_dur}]")

    is_goal_payload = bool(meta.get("is_goal", str(meta.get("action_type") or "goal").lower() == "goal"))
    from vision_pipeline.tactical_director import (
        find_placeholder_role_violations,
        find_turnover_hallucination_violations,
    )

    # Hard Gate (a) ClockMinuteGate: match_minute and Intro/Outro badges MUST match broadcast scoreboard clock!
    sb_clock_meta = meta.get("scoreboard_clock") if isinstance(meta.get("scoreboard_clock"), dict) else None
    if sb_clock_meta and sb_clock_meta.get("match_minute") is not None:
        sb_min_expected = int(sb_clock_meta["match_minute"])
        meta_min_actual = meta.get("match_minute")
        if meta_min_actual is not None and int(meta_min_actual) != sb_min_expected:
            errors.append(
                f"ClockMinuteGate failed: payload.metadata.match_minute={meta_min_actual} != "
                f"broadcast scoreboard clock minute {sb_min_expected} ({sb_clock_meta.get('start_clock_mmss')})"
            )

    had_turnover_meta = meta.get("had_turnover")
    att_team_meta = str(meta.get("attack_team") or "").strip().upper()
    atk_dir_meta = str(meta.get("attack_direction") or "").strip().lower()
    atk_dir_sign_gate: Optional[float] = (
        -1.0 if atk_dir_meta == "right_to_left" else (1.0 if atk_dir_meta == "left_to_right" else None)
    )
    sb_home_expected = str(meta.get("scoreboard_home_team") or "").strip().upper()
    sb_away_expected = str(meta.get("scoreboard_away_team") or "").strip().upper()

    # V5 Gate (a): Ban silent SAPI fallback
    meta_tts = str(meta.get("tts_engine") or "").strip().lower()
    if any(bad in meta_tts for bad in ("sapi", "fallback", "error")):
        errors.append(f"TTSGate failed: silent SAPI/fallback TTS banned (metadata.tts_engine='{meta.get('tts_engine')}')")
    if require_kokoro and meta_tts != "kokoro":
        errors.append(f"TTSGate failed: require_kokoro=True but metadata.tts_engine='{meta.get('tts_engine')}'")

    # Build/load roster allowlist for Gate (b)
    raw_al = meta.get("roster_allowlist")
    if isinstance(raw_al, dict) and raw_al.get("enforced") and isinstance(raw_al.get("by_norm_name"), dict):
        gate_allowlist = raw_al
    elif isinstance(raw_al, dict) and raw_al.get("enforced") and isinstance(raw_al.get("team_rosters"), dict):
        # Rehydrate lookup maps from compact serialized team_rosters
        re_norm: Dict[str, Dict[str, str]] = {}
        re_last: Dict[str, List[Dict[str, str]]] = {}
        for t_code, names_list in (raw_al.get("team_rosters") or {}).items():
            for nm_item in (names_list or []):
                nk = _normalize_ascii(nm_item)
                ent = {"name": str(nm_item), "team": str(t_code).upper()}
                re_norm[nk] = ent
                pts_n = [p for p in nk.split() if len(p) >= 3]
                if pts_n:
                    re_last.setdefault(pts_n[-1], []).append(ent)
        gate_allowlist = {
            "enforced": bool(re_norm),
            "active_xi_locked": bool(raw_al.get("active_xi_locked")),
            "source": raw_al.get("source"),
            "source_path": raw_al.get("source_path"),
            "by_norm_name": re_norm,
            "by_last_name": re_last,
            "team_rosters": raw_al.get("team_rosters") or {},
            "out_of_xi_norm": list(raw_al.get("out_of_xi_norm") or []),
        }
    else:
        gate_allowlist = build_match_roster_allowlist(
            home_team=str(payload.get("homeTeam") or ""),
            away_team=str(payload.get("awayTeam") or ""),
        )

    if require_active_xi and not gate_allowlist.get("active_xi_locked"):
        errors.append(
            "ActiveXIGate failed: require_active_xi=True but no locked Active-XI match lineup JSON was loaded "
            "(pass lineup_json_path / --lineup-json before rendering)."
        )

    def _is_ref_obj(obj: Dict[str, Any]) -> bool:
        if bool(obj.get("isReferee")) or bool(obj.get("is_referee")):
            return True
        for k_tm in ("team", "targetTeam", "sourceTeam", "role"):
            if str(obj.get(k_tm) or "").strip().upper() in ("REF", "REFEREE", "OFFICIAL"):
                return True
        return False

    total_overlays = 0
    is_v2_broadcast = str(meta.get("engine") or "") == "broadcast_tactical_v2"
    prev_freeze_src_s: Optional[float] = None
    prev_live_end_src_s: Optional[float] = None
    for raw_idx, seg in enumerate(payload.get("segments") or []):
        dd = seg.get("director_data") or {}
        bid_cur = str(dd.get("beatId") or seg.get("id") or f"seg_{raw_idx}")

        # Hard Bidirectional Monotonic Video Continuity Gate:
        #   1) prev_live_beat.sourceEndSec <= freeze.freezeSourceSec (catches 23:24 -> 23:23 rewinds!)
        #   2) freeze.freezeSourceSec <= next_live_beat.sourceStartSec
        btype_cur = str(dd.get("beatType") or "")
        role_cur = str(dd.get("beatRole") or "")
        if btype_cur == "freeze" and dd.get("freezeSourceSec") is not None:
            fz_src_cur = float(dd["freezeSourceSec"])
            if prev_live_end_src_s is not None and fz_src_cur < prev_live_end_src_s - 0.05:
                errors.append(
                    f"ContinuityGate failed: {bid_cur} freezeSourceSec={fz_src_cur:.3f}s < "
                    f"prev live sourceEndSec={prev_live_end_src_s:.3f}s (backward rewind of {prev_live_end_src_s - fz_src_cur:.2f}s!)"
                )
            prev_freeze_src_s = fz_src_cur
        elif btype_cur == "live" and role_cur not in ("paradox_hook", "stats_proof_outro"):
            if prev_freeze_src_s is not None and dd.get("sourceStartSec") is not None:
                src_s = float(dd["sourceStartSec"])
                if src_s < prev_freeze_src_s - 0.05:
                    errors.append(
                        f"ContinuityGate failed: {bid_cur} sourceStartSec={src_s:.3f}s < "
                        f"prev freezeSourceSec={prev_freeze_src_s:.3f}s (backward rewind of {prev_freeze_src_s - src_s:.2f}s!)"
                    )
            if dd.get("sourceEndSec") is not None:
                prev_live_end_src_s = float(dd["sourceEndSec"])

        # Per-beat TTS check (Gate a)
        beat_tts = str(dd.get("ttsEngine") or "").strip().lower()
        if any(bad in beat_tts for bad in ("sapi", "fallback", "error")):
            errors.append(f"TTSGate failed: {bid_cur} used forbidden TTS engine '{dd.get('ttsEngine')}'")

        # Per-beat Roster / Kit / Referee checks (Gates b & c)
        for st in (dd.get("spokenTags") or []):
            if not isinstance(st, dict):
                continue
            if _is_ref_obj(st):
                errors.append(f"RefereeExclusionGate failed: {bid_cur} spokenTag targets referee ({st.get('label') or st.get('trackId')})")
            if bool(st.get("kitMismatch")):
                errors.append(f"KitColorGate failed: {bid_cur} spokenTag '{st.get('playerName') or st.get('label')}' mismatches track kit color")
            st_nm = str(st.get("playerName") or st.get("label") or "").strip()
            if st_nm and gate_allowlist.get("enforced"):
                ok_r, r_rsn = is_player_in_roster_allowlist(st_nm, st.get("team"), gate_allowlist)
                if not ok_r:
                    errors.append(f"RosterGate failed: {bid_cur} spokenTag '{st_nm}' rejected ({r_rsn})")

        dkf_check = dd.get("dkFalcon") if isinstance(dd.get("dkFalcon"), dict) else {}
        for k_grp in ("tags", "discs", "arrows", "zones", "radars"):
            for item in (dkf_check.get(k_grp) or []):
                if not isinstance(item, dict):
                    continue
                if _is_ref_obj(item):
                    errors.append(f"RefereeExclusionGate failed: {bid_cur} dkFalcon.{k_grp} targets referee ({item.get('id') or item.get('label')})")
                if bool(item.get("kitMismatch")):
                    errors.append(f"KitColorGate failed: {bid_cur} dkFalcon.{k_grp} '{item.get('playerName') or item.get('label') or item.get('id')}' mismatches track kit color")
                if k_grp == "tags" and str(item.get("variant") or "player") == "player":
                    t_nm = str(item.get("playerName") or item.get("label") or "").strip()
                    if t_nm and gate_allowlist.get("enforced"):
                        ok_r, r_rsn = is_player_in_roster_allowlist(t_nm, item.get("team"), gate_allowlist)
                        if not ok_r:
                            errors.append(f"RosterGate failed: {bid_cur} dkFalcon.tag '{t_nm}' rejected ({r_rsn})")

        # Gate (d): Climax phrase sync check (must land within ±0.50s of climax_event_sec)
        at_cur = dd.get("audioTiming") if isinstance(dd.get("audioTiming"), dict) else {}
        climax_ref_ts = meta.get("climax_rendered_video_ts_s")
        if climax_ref_ts is None:
            climax_ref_ts = meta.get("goal_rendered_video_ts_s")
        if at_cur.get("is_climax_crowd_moment") or dd.get("climaxPunchIn"):
            g_err = at_cur.get("goal_finish_sync_err_s")
            if g_err is not None and abs(float(g_err)) > 0.50 + 1e-6:
                errors.append(
                    f"ClimaxSyncGate failed: {bid_cur} climax phrase error {abs(float(g_err)):.2f}s > 0.50s"
                )
            elif (
                at_cur.get("goal_finish_call_s") is not None
                and climax_ref_ts is not None
                and abs(float(at_cur["goal_finish_call_s"]) - float(climax_ref_ts)) > 0.50 + 1e-6
            ):
                diff_g = abs(float(at_cur["goal_finish_call_s"]) - float(climax_ref_ts))
                errors.append(
                    f"ClimaxSyncGate failed: {bid_cur} climax call={float(at_cur['goal_finish_call_s']):.2f}s "
                    f"vs climax_event={float(climax_ref_ts):.2f}s (err={diff_g:.2f}s > 0.50s)"
                )

        # Non-goal honesty check: never leak hardcoded "WINNER" / "87' WINNER" badges onto non-goal Intro/Outro cards!
        if not is_goal_payload:
            phi_chk = dd.get("paradoxHookIntro") if isinstance(dd.get("paradoxHookIntro"), dict) else {}
            spc_chk = dd.get("statsProofCard") if isinstance(dd.get("statsProofCard"), dict) else {}
            for ui_k, ui_v in (
                ("paradoxHookIntro.scoreline", phi_chk.get("scoreline")),
                ("statsProofCard.scoreline", spc_chk.get("scoreline")),
                ("statsProofCard.debatePhase.question", (spc_chk.get("debatePhase") or {}).get("question")),
            ):
                if ui_v and re.search(r"\bWINNER\b|\bCLINICAL FINISH\b", str(ui_v), re.I):
                    errors.append(f"NonGoalCardGate failed: {bid_cur} {ui_k} leaked goal label '{ui_v}'")

        # Hard Gate (a2) ClockMinuteGate on Intro/Outro badges + ScoreboardOrderGate on StatsProofCard
        phi_chk2 = dd.get("paradoxHookIntro") if isinstance(dd.get("paradoxHookIntro"), dict) else {}
        spc_chk2 = dd.get("statsProofCard") if isinstance(dd.get("statsProofCard"), dict) else {}
        if sb_clock_meta and sb_clock_meta.get("match_minute") is not None:
            exp_min_s = f"{int(sb_clock_meta['match_minute'])}'"
            for card_k, card_val in (("paradoxHookIntro.scoreline", phi_chk2.get("scoreline")), ("statsProofCard.scoreline", spc_chk2.get("scoreline"))):
                if card_val and re.search(r"\b\d{1,3}'", str(card_val)) and exp_min_s not in str(card_val):
                    errors.append(f"ClockMinuteGate failed: {bid_cur} {card_k}='{card_val}' does not match scoreboard minute {exp_min_s}")
        if sb_home_expected and sb_away_expected and spc_chk2:
            spc_h = str(spc_chk2.get("homeTeam") or "").strip().upper()
            spc_a = str(spc_chk2.get("awayTeam") or "").strip().upper()
            if spc_h and spc_a and (spc_h != sb_home_expected or spc_a != sb_away_expected):
                errors.append(
                    f"ScoreboardOrderGate failed: StatsProofCard has ({spc_h} vs {spc_a}) != scoreboard ({sb_home_expected} vs {sb_away_expected})"
                )

        # Hard Gate (b) TurnoverFactGate: when had_turnover == False, ban turnover/steal/counter-attack claims in narration!
        narr_cur = str(dd.get("narrationText") or "")
        if had_turnover_meta is False and narr_cur:
            tv_v = find_turnover_hallucination_violations(narr_cur, False)
            if tv_v:
                errors.append(f"TurnoverFactGate failed: {bid_cur} hallucinated turnover {tv_v} when had_turnover=False")

        # Hard Gate (b2) ActiveXIGate: when Active-XI is locked, fail if ANY out-of-XI player appears in VO or Outro!
        if gate_allowlist.get("active_xi_locked"):
            if narr_cur:
                xi_vo_errs = find_out_of_active_xi_names_in_text(narr_cur, gate_allowlist)
                if xi_vo_errs:
                    errors.append(f"ActiveXIGate failed: {bid_cur} narration contains out-of-XI player(s) {xi_vo_errs}")
            outro_q = str(((spc_chk2.get("debatePhase") or {}).get("question")) or "")
            if outro_q:
                for step_txt in re.split(r"→|->", outro_q):
                    toks_st = [t for t in re.findall(r"[A-Za-zÀ-ÿ']+", step_txt) if len(t) >= 3]
                    if toks_st:
                        first_tok = toks_st[0]
                        if first_tok.isupper() and first_tok.lower() not in (
                            "line", "decisive", "big", "high", "box", "clinical", "press", "midfield",
                            "final", "touchline", "passing", "turnover", "offside", "recovery", "clean", "sharp",
                        ):
                            ok_st, rsn_st = is_player_in_roster_allowlist(first_tok, None, gate_allowlist)
                            if not ok_st:
                                errors.append(f"ActiveXIGate failed: Outro chain credits out-of-XI player '{first_tok}' ({rsn_st})")

        # Hard Gate (c) PlaceholderBanGate: zero 'CARRIER', 'RUNNER', '1V1', 'the carrier', 'the runner' in VO or pills!
        if narr_cur and role_cur not in ("paradox_hook", "stats_proof_outro"):
            ph_v = find_placeholder_role_violations(narr_cur)
            if ph_v:
                errors.append(f"PlaceholderBanGate failed: {bid_cur} VO contains placeholder(s) {ph_v}")
        for st_ph in (dd.get("spokenTags") or []):
            if isinstance(st_ph, dict):
                lbl_ph = str(st_ph.get("label") or "").strip()
                if lbl_ph.upper() in ("CARRIER", "RUNNER", "1V1"):
                    errors.append(f"PlaceholderBanGate failed: {bid_cur} spokenTag has placeholder label '{lbl_ph}'")
        att_discs_cur = [
            d_c for d_c in (dkf_check.get("discs") or [])
            if isinstance(d_c, dict) and (not att_team_meta or str(d_c.get("team") or "").strip().upper() == att_team_meta)
        ]
        for tg_ph in (dkf_check.get("tags") or []):
            if not isinstance(tg_ph, dict):
                continue
            lbl_ph = str(tg_ph.get("label") or "").strip()
            if lbl_ph.upper() in ("CARRIER", "RUNNER", "1V1"):
                errors.append(f"PlaceholderBanGate failed: {bid_cur} dkFalcon.tag has placeholder label '{lbl_ph}'")
            # Hard Gate (d) OverloadTeamGate: NEVER allow '+1' badge on a defending-team player OR empty grass (>2.5% from attacking disc)!
            if lbl_ph == "+1" and att_team_meta:
                tg_tm = str(tg_ph.get("team") or "").strip().upper()
                if not tg_tm or tg_tm != att_team_meta:
                    errors.append(f"OverloadTeamGate failed: {bid_cur} '+1' badge attached to team='{tg_tm}' != attack_team '{att_team_meta}'")
                if tg_ph.get("xPct") is not None and tg_ph.get("yPct") is not None and att_discs_cur:
                    d_min_att = min(
                        math.hypot(float(d_c["xPct"]) - float(tg_ph["xPct"]), float(d_c["yPct"]) - float(tg_ph["yPct"]))
                        for d_c in att_discs_cur
                        if d_c.get("xPct") is not None and d_c.get("yPct") is not None
                    )
                    if d_min_att > 2.5 + 1e-6:
                        errors.append(f"OverloadTeamGate failed: {bid_cur} '+1' badge sits on empty grass ({d_min_att:.1f}% > 2.5% from nearest attacking player)")

        # Hard Gate (e2) GenericZoneTitleGate: ban vague region titles ('DEFENSIVE THIRD', 'ATTACKING MIDFIELD', 'MIDFIELD')!
        for z_g in (dkf_check.get("zones") or []):
            if isinstance(z_g, dict) and z_g.get("label") and is_generic_zone_label(z_g.get("label")):
                errors.append(f"GenericZoneTitleGate failed: {bid_cur} zone label '{z_g.get('label')}' is a banned generic pitch region")

        # Hard Gate (e) ArrowDirectionGate: every non-reset arrow must align with attack_direction!
        for arr_g in (dkf_check.get("arrows") or []):
            if not isinstance(arr_g, dict) or bool(arr_g.get("isBackwardReset")):
                continue
            arr_dir_s = arr_g.get("attackDirX")
            eff_dir_s = float(arr_dir_s) if arr_dir_s is not None else atk_dir_sign_gate
            if eff_dir_s is not None and arr_g.get("fromXPct") is not None and arr_g.get("toXPct") is not None:
                dx_g = float(arr_g["toXPct"]) - float(arr_g["fromXPct"])
                if dx_g * eff_dir_s < -3.0:
                    errors.append(
                        f"ArrowDirectionGate failed: {bid_cur} arrow '{arr_g.get('id')}' points backwards "
                        f"(dx={dx_g:.1f}% opposite attack_dir={eff_dir_s:+.0f})"
                    )

        role = str(dd.get("beatRole") or "")
        if role in ("paradox_hook", "stats_proof_outro"):
            continue
        ov_c = int(dd.get("overlayCount", 0) or 0)
        total_overlays += ov_c
        if ov_c <= 0:
            errors.append(f"{dd.get('beatId')}: overlay_count == 0 (no naked broadcast video allowed!)")
        p_rate = dd.get("playbackRate")
        if dd.get("beatType") == "live" and p_rate is not None and float(p_rate) < 0.90:
            errors.append(f"{dd.get('beatId')}: live playbackRate={p_rate} < 0.90")
        fz_s = float(dd.get("freezeFrames", 0) or 0) / max(1.0, float(fps))
        if fz_s > 7.0 + 1e-6:
            errors.append(f"{dd.get('beatId')}: single freeze={fz_s:.2f}s > 7.0s")
        # Gate G5 (DK FALCON): Zero tolerance for legacy beams/hatches; verify zoom + mild grass dim + >=2 pitch primitives + >=2 discs
        if dd.get("lightBeams"):
            errors.append(f"{dd.get('beatId')}: DK FALCON zero-tolerance violated — legacy lightBeams must be removed")
        if isinstance(dd.get("structureGeometry"), dict) and len((dd["structureGeometry"].get("hatchedPockets") or [])) > 0:
            errors.append(f"{dd.get('beatId')}: DK FALCON zero-tolerance violated — legacy hatchedPockets must be removed")
        if is_v2_broadcast and dd.get("beatType") == "freeze":
            zt = dd.get("zoomTarget") or {}
            if float(zt.get("maxScale", 1.0) or 1.0) < 1.25:
                errors.append(f"{dd.get('beatId')}: Gate G5 failed — freeze zoomTarget.maxScale < 1.25")
            dim_val = float(dd.get("backdropDimOpacity", 0.0) or 0.0)
            if dim_val < 0.25 or dim_val > 0.45:
                errors.append(f"{dd.get('beatId')}: Gate G5 failed — freeze backdropDimOpacity={dim_val:.2f} outside [0.25, 0.45]")
            dkf = dd.get("dkFalcon") or {}
            active_dk_layers = sum(
                1 for k in ("discs", "zones", "webs", "arrows", "radars")
                if len(dkf.get(k) or []) > 0
            )
            if active_dk_layers < 2:
                errors.append(f"{dd.get('beatId')}: Gate G5 failed — DK FALCON freeze has only {active_dk_layers} floor layer(s) (< 2)")
            discs_n = len(dkf.get("discs") or [])
            if discs_n < 2:
                errors.append(f"{dd.get('beatId')}: Gate G5 failed — DK FALCON freeze has only {discs_n} ground disc(s) (< 2)")

    if total_overlays <= 0:
        errors.append("Chapter overlay_count == 0 (no rendered archetype shapes or playerTags)")

    # Gate G6: Kinetic Subtitle Schema Validation (`word`, `startMs`, `endMs`)
    subs = payload.get("subtitles")
    if is_v2_broadcast and not subs:
        errors.append("Gate G6 failed: payload.subtitles is empty")
    if isinstance(subs, list):
        for si, s_item in enumerate(subs):
            if not isinstance(s_item, dict) or "word" not in s_item or "startMs" not in s_item or "endMs" not in s_item:
                errors.append(f"Gate G6 failed: subtitle[{si}] missing word/startMs/endMs schema: {s_item}")
                break
            if int(s_item["endMs"]) <= int(s_item["startMs"]):
                errors.append(f"Gate G6 failed: subtitle[{si}] endMs <= startMs")
                break

    # Gate G7: Broadcast Hygiene — zero internal debug strings leaked into viewer-facing UI
    if public_mode:
        for txt in _collect_viewer_facing_strings(payload):
            m = _BANNED_PUBLIC_DEBUG_RE.search(txt)
            if m:
                errors.append(f"Gate G7 failed: internal debug string '{m.group(0)}' leaked in '{txt}'")

    pa = compute_pacing_audit(payload, fps=fps)
    if pa["frozen_pct"] > 45.0:
        errors.append(f"Total frozen_pct={pa['frozen_pct']:.1f}% > 45.0%")
    if pa["max_single_freeze_sec"] > 7.0:
        errors.append(f"max_single_freeze_sec={pa['max_single_freeze_sec']:.2f}s > 7.0s")

    # V5 Audio-First Tail & Silence Audit Gate
    audio_audit = audit_payload_audio_sync_and_silence(payload)
    if not audio_audit["passed"]:
        errors.extend([f"AudioSyncGate failed: {e}" for e in audio_audit["errors"]])

    # V5 Strict Script-to-Outro Continuity Gate: every player credited on StatsProofCard MUST appear in narrated beats
    from vision_pipeline.tactical_director import validate_outro_chain_continuity
    outro_seg_v = next((s for s in (payload.get("segments") or []) if s.get("id") == "gp_99_outro"), None)
    if outro_seg_v is not None:
        odd = outro_seg_v.get("director_data") or {}
        oc_meta = odd.get("outroChain")
        if isinstance(oc_meta, dict) and oc_meta.get("players"):
            narr_beats_for_check = [
                {"narration_text": str((s.get("director_data") or {}).get("narrationText") or "")}
                for s in (payload.get("segments") or [])
                if s.get("id") not in ("gp_00_intro", "gp_99_outro")
            ]
            oc_errs = validate_outro_chain_continuity({"beats": narr_beats_for_check, "outro_chain": oc_meta})
            if oc_errs:
                errors.extend([f"OutroContinuityGate failed: {e}" for e in oc_errs])

    if errors:
        raise RuntimeError("HARD PRE-RENDER SAFETY GATE FAILED: " + " | ".join(errors))
    return {
        "passed": True,
        "total_overlay_count": int(total_overlays),
        "pacing_audit": pa,
        "audio_sync_audit": audio_audit,
    }


def build_golden_plate_proof_payload(
    director_script_path: Path | str,
    golden_plate_path: Path | str,
    slice_video_path: Path | str,
    run_dir: Path | str,
    docker_renders_dir: Path,
    fps: float = 30.0,
    asset_base_url: str = DEFAULT_ASSET_BASE_URL,
    include_intro_sec: float = 2.4,
    include_outro_sec: float = 3.0,
    extract_media: bool = True,
    intro_audio_wav_path: Optional[Path | str] = None,
    intro_narration_text: Optional[str] = None,
    outro_audio_wav_path: Optional[Path | str] = None,
    outro_narration_text: Optional[str] = None,
    public_mode: bool = True,
    timeline_path: Optional[Path | str] = None,
    asset_prefix: str = "gpv2_",
    lineup_json_path: Optional[Path | str] = None,
    require_active_xi: bool = False,
) -> Dict[str, Any]:
    """
    Builds a crisp ~38s broadcast-grade 1-chapter Remotion tactical payload with:
      - Tight moving Hook Intro (`2.4s`, clean broadcast copy, zero debug chrome)
      - Exact `1.0x` real-time live beats with dense >=15Hz tracked `playerTags` (zero floating arrows!)
      - Surgical `5.0s–5.5s` freeze beats with `1.32x` focal zoom, 42% pitch spotlight dimming,
        2–3 spotlighted players, connected red dashed back-line chains, pulsing open-space corridor
        polygons, and VO-synced staggered pass/run arrows!
      - Kinetic word-highlighted subtitles matching `DynamicSubtitles.tsx` (`{word, startMs, endMs}`)
      - Clean 3.0s Broadcast Verdict Outro (`comparisonRows=[]`, closing VO)
      - Hard Pre-Render Safety Gate (G5–G7 + pacing) enforced before returning!
    """
    sc = json.loads(Path(director_script_path).read_text(encoding="utf-8"))
    gp = json.loads(Path(golden_plate_path).read_text(encoding="utf-8"))
    vid_p = Path(slice_video_path)
    run_p = Path(run_dir)
    renders_p = Path(docker_renders_dir)
    assets_clips = renders_p / "clips"
    assets_frames = renders_p / "frames"
    assets_audio = renders_p / "audio" / "director_v2"
    if extract_media:
        for d in (assets_clips, assets_frames, assets_audio):
            d.mkdir(parents=True, exist_ok=True)

    # Auto-discover sibling tactical_timeline.json for dense freeze-frame defender lines & multi-actor positions
    eff_tl_p = Path(timeline_path) if timeline_path else (
        Path(str(sc.get("timeline_path"))) if sc.get("timeline_path") else (Path(director_script_path).parent / "track" / "tactical_timeline.json")
    )
    timeline_data: Optional[Dict[str, Any]] = None
    if eff_tl_p.is_file():
        try:
            timeline_data = json.loads(eff_tl_p.read_text(encoding="utf-8"))
        except Exception:
            timeline_data = None

    cap = cv2.VideoCapture(str(vid_p))
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1920)
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1080)
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 50.0)
    src_dur = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) / max(1.0, src_fps)
    cap.release()

    arch_by_id = {str(a.get("archetype_id")): a for a in (gp.get("archetypes") or [])}
    t_climax_s = float(sc.get("t_climax_s", 20.0))
    finish_type = str(sc.get("finish_type") or "finish")
    att_team = str(gp.get("attack_team") or "REA")
    def_team = str(gp.get("defend_team") or "BAR")
    tl_meta = (timeline_data or {}).get("metadata") or {}
    home_tm_meta = tl_meta.get("home_team") or {}
    away_tm_meta = tl_meta.get("away_team") or {}
    _tl_name_map: Dict[str, str] = {}
    if home_tm_meta.get("short") and home_tm_meta.get("name"):
        _tl_name_map[str(home_tm_meta["short"]).upper()] = str(home_tm_meta["name"])
    if away_tm_meta.get("short") and away_tm_meta.get("name"):
        _tl_name_map[str(away_tm_meta["short"]).upper()] = str(away_tm_meta["name"])
    att_name = _tl_name_map.get(att_team.upper()) or str(away_tm_meta.get("name") or att_team)
    def_name = _tl_name_map.get(def_team.upper()) or str(home_tm_meta.get("name") or def_team)
    home_nm_roster = str(home_tm_meta.get("name") or def_name)
    away_nm_roster = str(away_tm_meta.get("name") or att_name)
    home_sh_roster = str(home_tm_meta.get("short") or def_team)
    away_sh_roster = str(away_tm_meta.get("short") or att_team)
    excluded_norm = {_normalize_ascii(x) for x in (sc.get("out_of_roster_excluded") or []) if x}

    # Build strict match-roster / Active-XI allowlist (fails loudly when require_active_xi=True and missing!)
    from vision_pipeline.pass3_identity_solver import (
        build_match_roster_allowlist,
        infer_team_kit_lightness_map,
        is_player_in_roster_allowlist,
        load_active_xi_for_minute,
    )
    sc_al_meta = sc.get("roster_allowlist") if isinstance(sc.get("roster_allowlist"), dict) else {}
    eff_lineup_json = lineup_json_path or sc_al_meta.get("source_path")
    eff_xi_min = int(
        (sc.get("scoreboard_clock") or {}).get("match_minute")
        or sc.get("match_minute")
        or (sc.get("match_context") or {}).get("minute")
        or 24
    )
    if require_active_xi or (eff_lineup_json and Path(str(eff_lineup_json)).is_file()):
        roster_allowlist = load_active_xi_for_minute(
            lineup_json_path=eff_lineup_json,
            match_minute=eff_xi_min,
            home_short=home_sh_roster,
            away_short=away_sh_roster,
        )
    else:
        roster_allowlist = build_match_roster_allowlist(
            home_team=home_nm_roster,
            away_team=away_nm_roster,
            home_short=home_sh_roster,
            away_short=away_sh_roster,
        )

    # Build verified track_id -> player metadata map from script playerTags + timeline keyframes (strictly roster-filtered!)
    verified_by_tid: Dict[int, Dict[str, Any]] = {}
    for b_tmp in (sc.get("beats") or []):
        for pt in (b_tmp.get("playerTags") or []):
            tid_i = int(pt.get("track_id", -1))
            if tid_i >= 0 and pt.get("name") and _normalize_ascii(pt.get("name")) not in excluded_norm:
                ok_r, _ = is_player_in_roster_allowlist(pt.get("name"), pt.get("team"), roster_allowlist)
                if ok_r:
                    verified_by_tid[tid_i] = {"name": pt["name"], "team": pt.get("team")}
    if isinstance(timeline_data, dict):
        for kf_v in (timeline_data.get("keyframes_1hz") or []):
            for pl_v in (kf_v.get("players") or []):
                tid_i = int(pl_v.get("track_id", -1))
                if tid_i >= 0 and tid_i not in verified_by_tid and pl_v.get("name") and _normalize_ascii(pl_v.get("name")) not in excluded_norm:
                    ok_r, _ = is_player_in_roster_allowlist(pl_v.get("name"), pl_v.get("team"), roster_allowlist)
                    if ok_r:
                        verified_by_tid[tid_i] = {"name": pl_v["name"], "team": pl_v.get("team")}

    freeze_homography_sources: Dict[str, str] = {}
    freeze_homography_audit: Dict[str, Dict[str, Any]] = {}
    freeze_vlm_audit: Dict[str, Dict[str, Any]] = {}
    kit_audit_events: List[Dict[str, Any]] = []

    ws_sum = sc.get("whoscored_chain_summary") or {}
    raw_beats = list(sc.get("beats") or [])
    from vision_pipeline.tactical_director import build_verified_outro_chain, get_action_type_spec
    action_type_val = str(sc.get("action_type") or "goal").strip().lower()
    is_goal_val = bool(sc.get("is_goal", action_type_val == "goal"))
    action_spec = get_action_type_spec(action_type=action_type_val, is_goal=is_goal_val)
    action_type_val = str(action_spec["action_type"])
    is_goal_val = bool(action_spec["is_goal"])
    sb_clock_sc = sc.get("scoreboard_clock") if isinstance(sc.get("scoreboard_clock"), dict) else (
        (sc.get("vlm_event_anchors") or {}).get("scoreboard_clock")
        if isinstance((sc.get("vlm_event_anchors") or {}).get("scoreboard_clock"), dict)
        else None
    )
    # Exact scoreboard left=home, right=away ordering (NEVER flipped when home team attacks!)
    sb_home_name = str(
        sc.get("scoreboard_home_team")
        or (sb_clock_sc or {}).get("scoreboard_home_team")
        or home_nm_roster
    ).strip()
    sb_away_name = str(
        sc.get("scoreboard_away_team")
        or (sb_clock_sc or {}).get("scoreboard_away_team")
        or away_nm_roster
    ).strip()
    attack_dir_str = str(
        sc.get("attack_direction")
        or (sc.get("vlm_event_anchors") or {}).get("attack_direction")
        or "left_to_right"
    ).strip().lower()
    attack_dir_x_val = -1.0 if attack_dir_str == "right_to_left" else 1.0
    had_turnover_val = sc.get("had_turnover")
    if had_turnover_val is None and isinstance(sc.get("vlm_event_anchors"), dict):
        had_turnover_val = sc["vlm_event_anchors"].get("had_turnover")
    start_zone_val = sc.get("start_zone") or (sc.get("vlm_event_anchors") or {}).get("start_zone")
    actual_pattern_val = sc.get("actual_tactical_pattern") or (sc.get("vlm_event_anchors") or {}).get("actual_tactical_pattern")

    match_min_val = (
        (sb_clock_sc or {}).get("match_minute")
        or sc.get("match_minute")
        or (sc.get("match_context") or {}).get("minute")
    )
    match_min_int = int(match_min_val) if match_min_val is not None else (87 if (is_goal_val and {att_team.upper(), def_team.upper()} == {"BAR", "REA"}) else 30)

    t_climax_s = float(sc.get("climax_event_sec", sc.get("t_climax_s", 20.0)))
    verified_outro_chain = (
        sc.get("outro_chain")
        if isinstance(sc.get("outro_chain"), dict) and sc["outro_chain"].get("steps")
        else build_verified_outro_chain(
            beats=raw_beats,
            ws_chain_summary=ws_sum,
            climax_scorer=sc.get("climax_scorer") if is_goal_val else None,
            action_type=action_type_val,
            is_goal=is_goal_val,
        )
    )
    passer_nm = str((ws_sum.get("throughball") or {}).get("player") or "Arda Güler")
    assister_nm = str((ws_sum.get("assist") or ws_sum.get("takeon") or {}).get("player") or "Eduardo Camavinga")
    scorer_nm = str((sc.get("climax_scorer") or ws_sum.get("goal") or {}).get("name") or (ws_sum.get("goal") or {}).get("player") or "Kylian Mbappé")
    tb_dist_m = int(round(float((ws_sum.get("throughball") or {}).get("dist_m") or 30.0)))
    is_el_clasico = ({att_team.upper(), def_team.upper()} == {"BAR", "REA"})
    match_eyebrow = "EL CLÁSICO · TACTICAL BREAKDOWN" if is_el_clasico else f"{def_name.upper()} VS {att_name.upper()} · TACTICAL BREAKDOWN"

    if is_goal_val:
        action_badge = f"{match_min_int}' WINNER" if (is_el_clasico and match_min_int >= 85) else f"{match_min_int}' GOAL"
        intro_headline = str(sc.get("headline") or "").strip().upper() or action_spec["headline_template"].format(att=att_name.upper(), def_=def_name.upper())
        outro_phase_title = action_spec["outro_title"]
        intro_beat_title = f"EL CLÁSICO · {action_badge}" if is_el_clasico else f"{action_badge} · BREAKDOWN"
        chip_labels = ("KEY PLAY", "ASSIST", "FINISH")
    else:
        action_badge = f"{match_min_int}' · {action_spec['badge_default']}"
        intro_headline = str(sc.get("headline") or "").strip().upper() or action_spec["headline_template"].format(att=att_name.upper(), def_=def_name.upper())
        outro_phase_title = action_spec["outro_title"]
        intro_beat_title = action_badge
        chip_labels = ("SETUP", "TURNING POINT", "OUTCOME")

    segments: List[Dict[str, Any]] = []
    subtitles: List[Dict[str, Any]] = []
    cursor_s = 0.0
    goal_video_ts_s: Optional[float] = None
    total_overlay_count = 0

    total_segs = len(raw_beats) + (1 if include_intro_sec > 0 else 0) + (1 if include_outro_sec > 0 else 0)
    seg_idx = 0

    # Auto-discover intro/outro Kokoro audio files next to director_script if not explicitly passed
    sc_dir = Path(director_script_path).parent
    eff_intro_wav = Path(intro_audio_wav_path) if intro_audio_wav_path else (
        Path(str(sc.get("intro_audio_wav_path"))) if sc.get("intro_audio_wav_path") else (sc_dir / "proof_audio" / "gp_00_intro.wav")
    )
    if not eff_intro_wav.is_file():
        eff_intro_wav = None
    eff_intro_text = str(intro_narration_text or sc.get("intro_narration_text") or "").strip()

    eff_outro_wav = Path(outro_audio_wav_path) if outro_audio_wav_path else (
        Path(str(sc.get("outro_audio_wav_path"))) if sc.get("outro_audio_wav_path") else (sc_dir / "proof_audio" / "gp_99_outro.wav")
    )
    if not eff_outro_wav.is_file():
        eff_outro_wav = None
    eff_outro_text = str(outro_narration_text or sc.get("outro_narration_text") or "").strip()

    # 1) Audio-First Moving Hook Intro (V5: sized to trimmed TTS + 0.35s; NEVER clips mid-word or leaves dead air!)
    prev_audio_end_global_s: Optional[float] = None
    prev_was_climax = False
    if include_intro_sec > 0:
        seg_idx += 1
        intro_aud_d = float(sc.get("intro_tts_dur_s") or sc.get("intro_audio_duration_sec") or 0.0)
        if eff_intro_wav is not None and eff_intro_wav.is_file():
            try:
                from vision_pipeline.audio_mastering import measure_trimmed_wav_duration_sec, trim_wav_silence
                if extract_media:
                    tr_i = trim_wav_silence(eff_intro_wav)
                    if float(tr_i.get("duration_sec") or 0.0) > 0.05:
                        intro_aud_d = float(tr_i["duration_sec"])
                else:
                    md_i = measure_trimmed_wav_duration_sec(eff_intro_wav)
                    if md_i > 0.05:
                        intro_aud_d = md_i
            except Exception:
                pass
        if intro_aud_d > 0.05:
            intro_dur, intro_lead_s = compute_audio_first_beat_duration("intro", intro_aud_d, float(include_intro_sec), max_dur_s=6.5)
        else:
            intro_dur, intro_lead_s = max(2.0, min(6.5, float(include_intro_sec))), 0.0
        intro_f = int(round(intro_dur * fps))
        intro_dur_exact = intro_f / float(fps)
        intro_lead_f = int(round(intro_lead_s * fps))
        intro_clip = f"{asset_prefix}proof_intro.mp4"
        if extract_media and vid_p.is_file():
            _extract_speed_ramped_subclip(vid_p, 0.0, min(src_dur, intro_dur_exact), intro_dur_exact + 0.15, 1.0, assets_clips / intro_clip, fps=int(fps))
        intro_aud_url: Optional[str] = None
        if eff_intro_wav is not None:
            intro_aud_name = f"{asset_prefix}00_intro.wav"
            if extract_media:
                try:
                    from vision_pipeline.audio_mastering import master_audio_wav
                    # NEVER pass a clipping target_max_duration_sec — beat container is already Audio-First sized!
                    master_audio_wav(str(eff_intro_wav), assets_audio / intro_aud_name, sfx_cues=[], target_max_duration_sec=None)
                except Exception:
                    shutil.copy2(str(eff_intro_wav), assets_audio / intro_aud_name)
            intro_aud_url = f"{asset_base_url}/audio/director_v2/{intro_aud_name}"
        intro_audio_timing = {
            "beat_start_s": round(cursor_s, 4),
            "beat_end_s": round(cursor_s + intro_dur_exact, 4),
            "audio_start_s": round(cursor_s + intro_lead_s, 4),
            "audio_end_s": round(cursor_s + intro_lead_s + intro_aud_d, 4),
            "tts_dur_s": round(intro_aud_d, 4),
            "lead_in_s": round(intro_lead_s, 4),
            "tail_margin_s": round(intro_dur_exact - (intro_lead_s + intro_aud_d), 4),
            "is_climax_crowd_moment": False,
        }
        segments.append({
            "id": "gp_00_intro",
            "type": "clip",
            "url": f"{asset_base_url}/clips/{intro_clip}",
            "videoUrl": f"{asset_base_url}/clips/{intro_clip}",
            "startTime": 0.0,
            "duration": round(intro_dur_exact, 4),
            "durationInFrames": intro_f,
            "duration_frames": intro_f,
            "freeze_frames": 0,
            "freezeFrames": 0,
            "title": intro_beat_title,
            "director_mode": True,
            "director_data": {
                "beatId": "gp_00_intro",
                "beatRole": "paradox_hook",
                "beatType": "live",
                "beatIndex": seg_idx,
                "totalBeats": total_segs,
                "title": intro_beat_title,
                "clock": f"{match_min_int}'",
                "narrationText": eff_intro_text,
                "playbackMode": "normal_1.0x",
                "playbackRate": 1.0,
                "videoUrl": f"{asset_base_url}/clips/{intro_clip}",
                "audioUrl": intro_aud_url,
                "audioStartOffsetFrames": intro_lead_f,
                "audioTiming": intro_audio_timing,
                "freezeFrames": 0,
                "resumeFrames": intro_f,
                "durationInFrames": intro_f,
                "visualLayers": ["paradox_hook"],
                "overlayCount": 1,
                "chapterBannerPosition": "top-center",
                "chapterBannerDurationSec": 2.0,
                "paradoxHookIntro": {
                    "homeTeam": sb_home_name.upper(),
                    "awayTeam": sb_away_name.upper(),
                    "scoreline": action_badge,
                    "actionType": action_type_val,
                    "isGoal": is_goal_val,
                    "paradoxHeadline": intro_headline,
                    "subtitle": match_eyebrow,
                    "statChips": [
                        {
                            "label": chip_labels[min(idx_c, 2)],
                            "value": str(st_c.get("label") or ""),
                            "accentColor": ("#FACC15" if idx_c == 0 else ("#38BDF8" if idx_c == 1 else "#10B981")),
                        }
                        for idx_c, st_c in enumerate((verified_outro_chain.get("steps") or [])[:3])
                    ],
                    "backgroundVideoUrl": f"{asset_base_url}/clips/{intro_clip}",
                },
            },
        })
        if eff_intro_text:
            eff_i_span = intro_aud_d if intro_aud_d > 0.2 else max(0.5, intro_dur_exact - intro_lead_s - 0.15)
            _append_kinetic_subtitle_words(
                subtitles,
                eff_intro_text,
                cursor_s + intro_lead_s,
                eff_i_span,
                beat_id="gp_00_intro",
                beat_end_ms=int(round((cursor_s + intro_dur_exact) * 1000.0)),
            )
        if intro_aud_d > 0.05:
            prev_audio_end_global_s = cursor_s + intro_lead_s + intro_aud_d
            prev_was_climax = False
        cursor_s += intro_dur_exact

    # 2) Chronological 1.0x Real-Time Beats with Strict Bidirectional Monotonic Continuity (Beat1_end <= Freeze1_t == Beat2_start!)
    last_freeze_source_s: Optional[float] = None
    last_live_end_source_s: Optional[float] = None
    for bi, beat in enumerate(raw_beats):
        seg_idx += 1
        bid = str(beat["beat_id"])
        btype = str(beat.get("beat_type") or "live")
        narr = str(beat.get("narration_text") or "")
        p_start = float(beat.get("play_start_s", 0.0))
        p_end = float(beat.get("play_end_s", p_start))
        p_rate = float(beat.get("playbackRate", 1.0 if btype == "live" else 0.0))
        aud_sec = float(beat.get("tts_dur_s") or beat.get("audio_duration_sec") or 0.0)
        wav_path_raw = beat.get("audio_wav_path")
        sub_segs = beat.get("sub_segments") if isinstance(beat.get("sub_segments"), list) else []
        if wav_path_raw and Path(str(wav_path_raw)).is_file() and not sub_segs:
            try:
                from vision_pipeline.audio_mastering import measure_trimmed_wav_duration_sec, trim_wav_silence
                if extract_media:
                    tr_b = trim_wav_silence(str(wav_path_raw))
                    if float(tr_b.get("duration_sec") or 0.0) > 0.05:
                        aud_sec = float(tr_b["duration_sec"])
                else:
                    md_b = measure_trimmed_wav_duration_sec(str(wav_path_raw))
                    if md_b > 0.05:
                        aud_sec = md_b
            except Exception:
                pass
        causal_ctx = beat.get("causal_context") if isinstance(beat.get("causal_context"), dict) else None
        freeze_snap: Optional[List[Dict[str, Any]]] = None
        cap_lift_px: int = 0
        cap_lift_windows: List[Dict[str, Any]] = []
        audio_start_local_s = 0.0
        verb_align_info: Dict[str, Any] = {}
        effective_tts_dur_s = aud_sec
        is_climax_beat_flag = bool(beat.get("is_climax_beat") and btype == "live" and p_start <= t_climax_s <= p_end)

        freeze_fg_cutout_url: Optional[str] = None
        freeze_bottom_mask = False
        freeze_ball_pct_val: Optional[List[float]] = None
        beat_zone_x_m: Optional[float] = None
        freeze_homog_H: Optional[np.ndarray] = None
        freeze_homog_valid: bool = True
        freeze_homog_err_deg: Optional[float] = None
        freeze_vlm_g: Optional[Dict[str, Any]] = None
        fz_bgr: Optional[np.ndarray] = None
        team_kit_map_fz: Dict[str, str] = {}
        beat_freeze_source_s: Optional[float] = None
        beat_source_start_s: Optional[float] = None
        beat_source_end_s: Optional[float] = None
        if btype == "freeze":
            fallback_fz = max(4.5, min(6.5, float(beat.get("freeze_duration_s", 5.3))))
            f_dur, audio_start_local_s = compute_audio_first_beat_duration("freeze", aud_sec, fallback_fz, max_dur_s=7.0)
            # Enforce hard inter-beat silence <= 0.45s from previous narrated beat
            if aud_sec > 0.05 and prev_audio_end_global_s is not None:
                allowed_gap = 0.80 if prev_was_climax else 0.45
                cur_gap = (cursor_s + audio_start_local_s) - prev_audio_end_global_s
                if cur_gap > allowed_gap and audio_start_local_s > 0.0:
                    audio_start_local_s = max(0.0, audio_start_local_s - (cur_gap - allowed_gap))
                    f_dur = max(aud_sec + 0.20, audio_start_local_s + aud_sec + 0.20)
            seg_f = int(round(f_dur * fps))
            freeze_f = seg_f
            resume_f = 0
            arch_obj = arch_by_id.get(str(beat.get("archetype_id") or ""))
            freeze_name = f"{asset_prefix}{bid}_freeze.jpg"
            cutout_name = f"{asset_prefix}{bid}_fg_cutout.png"
            freeze_url = f"{asset_base_url}/frames/{freeze_name}"
            clean_fz_s = float(beat.get("freeze_at_s", p_start))
            min_fz_mono = max(
                float(last_freeze_source_s) if last_freeze_source_s is not None else 0.0,
                float(last_live_end_source_s) if last_live_end_source_s is not None else 0.0,
            )
            if clean_fz_s < min_fz_mono:
                clean_fz_s = min_fz_mono
            t_pr_cap = (float(causal_ctx["t_pass_release_s"]) + 0.50) if (causal_ctx and causal_ctx.get("t_pass_release_s") is not None) else None
            if extract_media and vid_p.is_file():
                # Strictly scan forward-or-equal offsets (>= 0.0) when clean_fz_s sits at min_fz_mono so
                # _find_clean_freeze_sec NEVER rewinds backwards before prev_live_beat.source_end_s!
                fwd_offsets = (0.0, 0.08, 0.16, 0.24, 0.32, 0.40) if clean_fz_s <= min_fz_mono + 0.05 else None
                clean_fz_s = _find_clean_freeze_sec(vid_p, clean_fz_s, offsets=fwd_offsets, max_target_s=t_pr_cap)
                if clean_fz_s < min_fz_mono:
                    clean_fz_s = min_fz_mono
                _extract_sharp_freeze_jpg(vid_p, int(round(clean_fz_s * src_fps)), assets_frames / freeze_name, window=3)
                cap_lift_px = detect_bottom_banner_lift_px(assets_frames / freeze_name, lift_px=148)
                cap_lift_windows = detect_bottom_banner_lift_windows(assets_frames / freeze_name, lift_px=148)
                freeze_bottom_mask = False
                fz_bgr = cv2.imread(str(assets_frames / freeze_name))
                if fz_bgr is not None:
                    from vision_pipeline.pitch_homography import (
                        detect_pitch_geometry_from_frame,
                    )
                    geom_fz = detect_pitch_geometry_from_frame(fz_bgr, max_angle_err_deg=3.0)
                    freeze_homog_H = np.asarray(geom_fz["H"], dtype=np.float64)
                    freeze_homog_valid = bool(geom_fz.get("alignment_passed", False))
                    freeze_homog_err_deg = geom_fz.get("max_angle_err_deg")
                    freeze_homography_sources[bid] = str(geom_fz.get("homography_source") or "fallback_prior")
                    freeze_homography_audit[bid] = {
                        "homography_source": freeze_homography_sources[bid],
                        "landmark": geom_fz.get("landmark"),
                        "alignment_passed": freeze_homog_valid,
                        "max_angle_err_deg": freeze_homog_err_deg,
                        "vert_angle_err_deg": geom_fz.get("vert_angle_err_deg"),
                        "horiz_angle_err_deg": geom_fz.get("horiz_angle_err_deg"),
                        "line_counts": geom_fz.get("line_counts"),
                    }
            beat_freeze_source_s = round(clean_fz_s, 3)
            last_freeze_source_s = clean_fz_s
            raw_snap_for_kit = _snapshot_players_at_time(timeline_data, clean_fz_s, verified_by_tid, src_w=src_w, src_h=src_h)
            if fz_bgr is not None and raw_snap_for_kit:
                team_kit_map_fz = infer_team_kit_lightness_map(fz_bgr, raw_snap_for_kit)
            freeze_snap = _snapshot_players_at_time(
                timeline_data,
                clean_fz_s,
                verified_by_tid,
                src_w=src_w,
                src_h=src_h,
                frame_bgr=fz_bgr,
                roster_allowlist=roster_allowlist,
                team_kit_map=team_kit_map_fz,
                audit_events=kit_audit_events,
            )
            if fz_bgr is not None and extract_media:
                freeze_snap = _snap_freeze_snapshot_to_frame_detections(
                    frame_bgr=fz_bgr,
                    freeze_snap=freeze_snap,
                    team_kit_map=team_kit_map_fz,
                    attack_team=att_team,
                    defend_team=def_team,
                    src_w=src_w,
                    src_h=src_h,
                )
            # Resolve visible ball screen-% at freeze time (for grounded arrow origin)
            if isinstance(timeline_data, dict):
                kfs_tl = timeline_data.get("keyframes_1hz") or []
                if kfs_tl:
                    nkf = min(kfs_tl, key=lambda k: abs(float(k.get("sec", 0.0)) - clean_fz_s))
                    bxy = nkf.get("ball_xy")
                    if isinstance(bxy, (list, tuple)) and len(bxy) >= 2 and bxy[0] is not None:
                        freeze_ball_pct_val = _px_to_pct(bxy, src_w, src_h)
            # Freeze-Frame VLM Ball, Carrier, Open-Space & Real Player Identification
            if extract_media and fz_bgr is not None and freeze_snap:
                try:
                    from vision_pipeline.action_anchor import ground_freeze_ball_carrier_and_players_vlm
                    freeze_vlm_g = ground_freeze_ball_carrier_and_players_vlm(
                        frame_bgr=fz_bgr,
                        freeze_snap=freeze_snap,
                        roster_allowlist=roster_allowlist,
                        attack_team=att_team,
                        defend_team=def_team,
                        attack_direction=attack_dir_str,
                        freeze_truth=str((causal_ctx or {}).get("freeze_truth") or ""),
                        out_dir=run_p,
                        cache_tag=bid,
                    )
                    if freeze_vlm_g.get("ball_xy_pct"):
                        freeze_ball_pct_val = list(freeze_vlm_g["ball_xy_pct"])
                    id_by_tid = {int(x["track_id"]): x for x in (freeze_vlm_g.get("identified_players") or []) if x.get("name")}
                    if id_by_tid:
                        for sp_i in freeze_snap:
                            tid_i = int(sp_i.get("track_id", -1))
                            if tid_i in id_by_tid and not sp_i.get("name"):
                                sp_i["name"] = id_by_tid[tid_i]["name"]
                                verified_by_tid[tid_i] = {"name": id_by_tid[tid_i]["name"], "team": sp_i.get("team")}
                    freeze_vlm_audit[bid] = freeze_vlm_g
                except Exception as exc:
                    logger.warning("[FreezeVLM] Non-fatal skip for %s: %s", bid, exc)
            # Resolve real pitch X-coordinate (meters, 0..105) for football-accurate zone naming!
            ass_end_x = (ws_sum.get("assist") or {}).get("endX")
            goal_x_ws = (ws_sum.get("goal") or {}).get("x")
            if ass_end_x is not None:
                beat_zone_x_m = round(float(ass_end_x) * 1.05, 1)
            elif goal_x_ws is not None:
                beat_zone_x_m = round(float(goal_x_ws) * 1.05, 1)
            if extract_media and (assets_frames / freeze_name).is_file():
                try:
                    from vision_pipeline.freeze_rotoscope import extract_freeze_player_cutout_png
                    extract_freeze_player_cutout_png(
                        freeze_jpg_path=assets_frames / freeze_name,
                        out_png_path=assets_frames / cutout_name,
                        snapshot_players=freeze_snap,
                    )
                    freeze_fg_cutout_url = f"{asset_base_url}/frames/{cutout_name}"
                except Exception as exc:
                    logger.warning("[Rotoscope] Could not generate freeze foreground cutout for %s: %s", bid, exc)
            else:
                freeze_fg_cutout_url = f"{asset_base_url}/frames/{cutout_name}"
            video_url = None
            audio_name = f"{asset_prefix}{bid}.wav"
        else:
            # Strict Monotonic Video Continuity: live beat MUST resume at or after the previous freeze's exact source frame!
            if last_freeze_source_s is not None and p_start < last_freeze_source_s:
                logger.info(
                    "[Continuity] Clamping %s source start %.3fs -> %.3fs to match previous freeze (zero backward rewind!)",
                    bid,
                    p_start,
                    last_freeze_source_s,
                )
                p_start = last_freeze_source_s
            raw_span = max(1.0, p_end - p_start)
            eff_rate = max(0.90, min(1.05, p_rate))
            dur_s = raw_span / eff_rate

            if sub_segs:
                # Sub-segmented live beat: use exact trimmed sub-segment speech bounds and eliminate trailing dead air
                s_starts = [max(0.0, float(ss.get("actual_start_s", ss.get("start_s", 0.0)) or 0.0)) for ss in sub_segs]
                s_ends = [float(ss.get("actual_end_s", ss.get("end_s", 0.0)) or 0.0) for ss in sub_segs]
                sp_start = min(s_starts) if s_starts else 0.0
                sp_end = max(s_ends) if s_ends else aud_sec
                has_sub_audio = bool(aud_sec > 0.05 or (wav_path_raw and Path(str(wav_path_raw)).is_file()))
                audio_start_local_s = sp_start
                effective_tts_dur_s = max(0.0, sp_end - sp_start) if has_sub_audio else 0.0
                if sp_end + 0.20 > dur_s:
                    # Never hard-cut WAV mid-word: slow slightly within [0.90, 1.05] or extend cleanly
                    needed = sp_end + 0.22
                    if raw_span / 0.90 >= needed:
                        eff_rate = max(0.90, raw_span / needed)
                        dur_s = raw_span / eff_rate
                    else:
                        dur_s = needed
                elif sp_end > 0.2 and (dur_s - sp_end) > 0.30:
                    # Eliminate trailing dead air at end of live build-up (keep 0.22s breath so gap + next lead-in <= 0.45s)
                    dur_s = max(1.0, sp_end + 0.22)
                    raw_span = min(raw_span, dur_s * eff_rate)
            elif aud_sec > 0.05:
                # Single-track live beat: NEVER clip WAV mid-word, anchor key action verb within ±0.25s, eliminate dead air!
                if aud_sec + 0.20 > dur_s:
                    needed = aud_sec + 0.25
                    if raw_span / 0.90 >= needed:
                        eff_rate = max(0.90, raw_span / needed)
                        dur_s = raw_span / eff_rate
                    else:
                        dur_s = needed
                event_local: Optional[float] = None
                if is_climax_beat_flag:
                    event_local = (t_climax_s - p_start) / eff_rate
                elif causal_ctx and causal_ctx.get("t_turnover_s") is not None:
                    tv_s = float(causal_ctx["t_turnover_s"])
                    if p_start <= tv_s <= p_end:
                        event_local = (tv_s - p_start) / eff_rate
                max_lead = 0.45
                if prev_audio_end_global_s is not None:
                    prev_trail = max(0.0, cursor_s - prev_audio_end_global_s)
                    allowed_g = 0.80 if prev_was_climax else 0.45
                    max_lead = max(0.0, allowed_g - prev_trail)
                verb_align_info = align_live_beat_audio_to_event(
                    text=narr,
                    tts_dur_s=aud_sec,
                    live_dur_s=dur_s,
                    event_local_s=event_local,
                    max_lead_silence_s=max_lead,
                )
                audio_start_local_s = float(verb_align_info["audio_start_s"])
                # Enforce inter-beat silence <= 0.45s (or 0.80s after climax)
                if prev_audio_end_global_s is not None:
                    allowed_g = 0.80 if prev_was_climax else 0.45
                    cur_gap = (cursor_s + audio_start_local_s) - prev_audio_end_global_s
                    if cur_gap > allowed_g and audio_start_local_s > 0.0:
                        audio_start_local_s = max(0.0, audio_start_local_s - (cur_gap - allowed_g))
                aud_end_local = audio_start_local_s + aud_sec
                # Eliminate trailing dead air at end of live beat (allow <= 0.55s crowd-roar ONLY on goal climaxes; crisp 0.22s on non-goal climaxes!)
                if is_climax_beat_flag and is_goal_val:
                    goal_loc = (t_climax_s - p_start) / eff_rate
                    max_climax_dur = max(goal_loc + 0.55, aud_end_local + 0.55)
                    if dur_s > max_climax_dur:
                        dur_s = max_climax_dur
                        raw_span = min(raw_span, dur_s * eff_rate)
                elif (dur_s - aud_end_local) > 0.30:
                    dur_s = max(aud_end_local + 0.22, 1.0)
                    raw_span = min(raw_span, dur_s * eff_rate)

            p_rate = round(eff_rate, 4)
            seg_f = int(round(dur_s * fps))
            freeze_f = 0
            resume_f = seg_f
            # Never attach static screen-locked arrows/polygons on multi-second live moving beats!
            arch_obj = None
            clip_name = f"{asset_prefix}{bid}.mp4"
            freeze_url = None
            video_url = f"{asset_base_url}/clips/{clip_name}"
            if extract_media and vid_p.is_file():
                _extract_speed_ramped_subclip(vid_p, p_start, raw_span, (seg_f / float(fps)) + 0.15, p_rate, assets_clips / clip_name, fps=int(fps))
                _clean_topleft_black_box_clip(assets_clips / clip_name)
                cap_lift_px = detect_bottom_banner_lift_px(assets_clips / clip_name, lift_px=148)
                cap_lift_windows = detect_bottom_banner_lift_windows(assets_clips / clip_name, lift_px=148)
            beat_source_start_s = round(p_start, 3)
            beat_source_end_s = round(p_start + raw_span, 3)
            last_live_end_source_s = beat_source_end_s
            audio_name = f"{asset_prefix}{bid}.wav"
            if p_start <= t_climax_s <= p_end:
                goal_video_ts_s = round(cursor_s + ((t_climax_s - p_start) / max(0.90, min(1.05, p_rate))), 2)

        # Lock word-level kinetic subtitles directly to trimmed WAV timestamps so highlight timing NEVER drifts!
        beat_sub_words: List[Dict[str, Any]] = []
        seg_dur_s = seg_f / float(fps)
        beat_end_ms_val = int(round((cursor_s + seg_dur_s) * 1000.0))
        if sub_segs:
            for si, ss in enumerate(sub_segs):
                s_txt = str(ss.get("text") or ss.get("narration_text") or "").strip()
                if not s_txt:
                    continue
                s_off = max(0.0, float(ss.get("actual_start_s", ss.get("start_s", 0.0)) or 0.0))
                e_off = float(ss.get("actual_end_s", ss.get("end_s", s_off + 2.0)) or (s_off + 2.0))
                e_off = min(seg_dur_s - 0.04, max(s_off + 0.45, e_off))
                s_span = max(0.45, e_off - s_off)
                sub_end_ms = min(beat_end_ms_val, int(round((cursor_s + e_off + 0.15) * 1000.0)))
                _append_kinetic_subtitle_words(
                    beat_sub_words,
                    s_txt,
                    cursor_s + s_off,
                    s_span,
                    beat_id=f"{bid}_sub{si}",
                    beat_end_ms=sub_end_ms,
                )
            subtitles.extend(beat_sub_words)
        elif narr:
            sub_start = cursor_s + audio_start_local_s
            span = aud_sec if aud_sec > 0.2 else max(0.5, seg_dur_s - audio_start_local_s - 0.15)
            _append_kinetic_subtitle_words(
                beat_sub_words,
                narr,
                sub_start,
                span,
                beat_id=bid,
                beat_end_ms=beat_end_ms_val,
            )
            subtitles.extend(beat_sub_words)

        beat_tags = [
            pt for pt in (beat.get("playerTags") or [])
            if _normalize_ascii(pt.get("name") or "") not in excluded_norm
        ]
        ov = map_golden_plate_overlays_to_beat(
            beat_type=btype,
            player_tags=beat_tags,
            archetype=arch_obj,
            seg_frames=seg_f,
            beat_play_start_s=p_start,
            beat_play_end_s=p_end,
            fps=fps,
            src_w=src_w,
            src_h=src_h,
            freeze_snapshot_players=freeze_snap,
            causal_context=causal_ctx,
            attack_team=att_team,
            defend_team=def_team,
            beat_subtitle_words=beat_sub_words,
            beat_start_ms=cursor_s * 1000.0,
            freeze_ball_pct=freeze_ball_pct_val,
            zone_x_m=beat_zone_x_m,
            is_climax_beat=bool(beat.get("is_climax_beat")),
            t_climax_s=t_climax_s,
            freeze_homography_H=freeze_homog_H,
            frame_bgr=fz_bgr,
            roster_allowlist=roster_allowlist,
            team_kit_map=team_kit_map_fz,
            freeze_homography_valid=freeze_homog_valid,
            freeze_homography_err_deg=freeze_homog_err_deg,
            freeze_vlm_grounding=freeze_vlm_g,
            attack_dir_x=attack_dir_x_val,
        )
        # Universal fallback: if a live beat's spoken name left frame (e.g., off-screen passer),
        # track the primary visible attacking carrier/runner in this window so no live beat is naked!
        if btype == "live" and ov["overlayCount"] == 0 and isinstance(timeline_data, dict):
            dense_tracks_fb = timeline_data.get("dense_tracks") if isinstance(timeline_data.get("dense_tracks"), dict) else {}
            best_fb_tag: Optional[Dict[str, Any]] = None
            best_fb_score = -1e9
            for tid_k, meta_v in verified_by_tid.items():
                if str(meta_v.get("team") or "") != att_team:
                    continue
                pts_d = dense_tracks_fb.get(str(int(tid_k))) or []
                in_win = [pt for pt in pts_d if (p_start - 0.3) <= float(pt[0]) <= (p_end + 0.3)]
                if len(in_win) < 3:
                    continue
                # Prefer the most advanced attacking runner/carrier visible in the window
                mean_x = sum(float(pt[1]) for pt in in_win) / float(len(in_win))
                if mean_x > best_fb_score:
                    best_fb_score = mean_x
                    mid_pt = in_win[len(in_win) // 2]
                    best_fb_tag = {
                        "track_id": int(tid_k),
                        "name": str(meta_v["name"]),
                        "team": att_team,
                        "start_sec": float(in_win[0][0]),
                        "end_sec": float(in_win[-1][0]),
                        "anchor_px": [float(mid_pt[1]), float(mid_pt[2])],
                        "trajectory": [{"t_s": float(pt[0]), "px": [float(pt[1]), float(pt[2])]} for pt in in_win],
                    }
            if best_fb_tag is None:
                # Fall back to the longest visible unnamed attacking-team track (pulsing ground ring ONLY, zero fabricated label!)
                att_tids_in_win: set[int] = set()
                for kf_fb in (timeline_data.get("keyframes_1hz") or []):
                    kf_s = float(kf_fb.get("sec", -1.0))
                    if (p_start - 1.0) <= kf_s <= (p_end + 1.0):
                        for pl_fb in (kf_fb.get("players") or []):
                            if str(pl_fb.get("team") or "") == att_team and not pl_fb.get("is_gk"):
                                att_tids_in_win.add(int(pl_fb.get("track_id", -1)))
                best_un_score = -1e9
                for tid_k in att_tids_in_win:
                    if tid_k < 0:
                        continue
                    pts_d = dense_tracks_fb.get(str(int(tid_k))) or []
                    in_win = [pt for pt in pts_d if (p_start - 0.3) <= float(pt[0]) <= (p_end + 0.3)]
                    if len(in_win) < 3:
                        continue
                    mean_x = sum(float(pt[1]) for pt in in_win) / float(len(in_win))
                    sc_un = mean_x + len(in_win) * 40.0
                    if sc_un > best_un_score:
                        best_un_score = sc_un
                        mid_pt = in_win[len(in_win) // 2]
                        best_fb_tag = {
                            "track_id": int(tid_k),
                            "name": "",
                            "label": "",
                            "team": att_team,
                            "start_sec": float(in_win[0][0]),
                            "end_sec": float(in_win[-1][0]),
                            "anchor_px": [float(mid_pt[1]), float(mid_pt[2])],
                            "trajectory": [{"t_s": float(pt[0]), "px": [float(pt[1]), float(pt[2])]} for pt in in_win],
                        }
            if best_fb_tag is not None:
                ov = map_golden_plate_overlays_to_beat(
                    beat_type=btype,
                    player_tags=[best_fb_tag],
                    archetype=None,
                    seg_frames=seg_f,
                    beat_play_start_s=p_start,
                    beat_play_end_s=p_end,
                    fps=fps,
                    src_w=src_w,
                    src_h=src_h,
                    attack_team=att_team,
                    defend_team=def_team,
                    beat_subtitle_words=None,
                    beat_start_ms=cursor_s * 1000.0,
                )
        total_overlay_count += ov["overlayCount"]

        # Master each beat WAV to -14 LUFS with synchronized broadcast SFX (NEVER hard-trim WAV mid-word!)
        if extract_media and beat.get("audio_wav_path") and Path(str(beat["audio_wav_path"])).is_file():
            beat_sfx: List[Dict[str, Any]] = []
            sfx_offset_ms = int(round(audio_start_local_s * 1000.0))
            if btype == "freeze":
                beat_sfx.append({"sfx_key": "freeze_whoosh", "time_ms": 0, "beat_id": bid})
                beat_sfx.append({"sfx_key": "spotlight_swell", "time_ms": 140, "beat_id": bid})
                dk_ov = ov.get("dkFalcon") or {}
                draw_fs = sorted({
                    int(item.get("appearAtFrame", 24) or 24)
                    for key_g in ("zones", "arrows", "radars")
                    for item in (dk_ov.get(key_g) or [])
                })[:2]
                for df in draw_fs:
                    beat_sfx.append({"sfx_key": "draw_tick", "time_ms": max(0, int(round((df / max(1.0, fps)) * 1000.0)) - sfx_offset_ms), "beat_id": bid})
            elif is_climax_beat_flag:
                g_off_ms = int(round(((t_climax_s - p_start) / max(0.90, min(1.05, p_rate))) * 1000.0)) - sfx_offset_ms
                if is_goal_val:
                    if g_off_ms >= 920:
                        beat_sfx.append({"sfx_key": "tension_riser", "time_ms": g_off_ms - 900, "beat_id": bid})
                    beat_sfx.append({"sfx_key": "goal_impact", "time_ms": max(0, g_off_ms), "beat_id": bid})
                    # Delay climax crowd-roar swell by >= 120ms after the final spoken syllable so it NEVER crowds the final word!
                    spoken_end_ms = int(round(effective_tts_dur_s * 1000.0))
                    crowd_ms = max(0, g_off_ms + 40, spoken_end_ms + 120)
                    beat_sfx.append({"sfx_key": "crowd_swell", "time_ms": crowd_ms, "beat_id": bid})
                else:
                    # Non-goal tactical climax: clean analytical accent cue (zero artificial goal impact or crowd roar!)
                    beat_sfx.append({"sfx_key": "draw_tick", "time_ms": max(0, g_off_ms), "beat_id": bid})
            try:
                from vision_pipeline.audio_mastering import master_audio_wav
                master_audio_wav(
                    voice_wav=str(beat["audio_wav_path"]),
                    out_wav=assets_audio / audio_name,
                    sfx_cues=beat_sfx,
                    target_max_duration_sec=None,
                )
            except Exception as exc:
                logger.warning("[AudioMaster] Fallback raw copy for %s: %s", bid, exc)
                shutil.copy2(str(beat["audio_wav_path"]), assets_audio / audio_name)

        # Clean broadcast chapter titles (100% universal across goal & non-goal sequences!)
        phase_key = str((causal_ctx or {}).get("phase") or "")
        if phase_key == "throughball_splits_high_line":
            beat_title = f"{tb_dist_m}M THROUGH-BALL" if is_goal_val else "STRUCTURAL SETUP"
        elif phase_key == "box_1v1_cutback_lane":
            beat_title = "CUT-BACK CORRIDOR" if is_goal_val else "DECISIVE DILEMMA"
        elif beat.get("is_climax_beat"):
            beat_title = (f"{match_min_int}' DECISIVE FINISH" if is_el_clasico else "DECISIVE FINISH") if is_goal_val else action_spec["climax_title"]
        elif btype == "freeze":
            beat_title = str((arch_obj or {}).get("archetype_id") or "TACTICAL KEY").replace("_", " ")
        elif bi == 0:
            beat_title = "HIGH LINE & TURNOVER" if is_goal_val else "TACTICAL BUILD-UP"
        else:
            beat_title = "ATTACKING TRANSITION" if is_goal_val else "PROGRESSION PHASE"

        beat_audio_offset_f = 0 if sub_segs else int(round(audio_start_local_s * fps))
        beat_audio_timing: Dict[str, Any] = {
            "beat_start_s": round(cursor_s, 4),
            "beat_end_s": round(cursor_s + seg_dur_s, 4),
            "audio_start_s": round(cursor_s + audio_start_local_s, 4),
            "audio_end_s": round(cursor_s + audio_start_local_s + effective_tts_dur_s, 4),
            "tts_dur_s": round(effective_tts_dur_s, 4),
            "lead_in_s": round(audio_start_local_s, 4),
            "tail_margin_s": round(seg_dur_s - (audio_start_local_s + effective_tts_dur_s), 4),
            "is_climax_crowd_moment": bool(is_climax_beat_flag and is_goal_val),
            "action_verb": verb_align_info.get("action_verb"),
            "action_verb_time_s": (
                round(cursor_s + float(verb_align_info["action_verb_local_s"]), 4)
                if verb_align_info.get("action_verb_local_s") is not None
                else None
            ),
            "event_sync_err_s": verb_align_info.get("event_sync_err_s"),
        }
        if sub_segs:
            beat_audio_timing["sub_segments"] = [
                {
                    "sub_id": ss.get("sub_id"),
                    "actual_start_s": float(ss.get("actual_start_s", ss.get("start_s", 0.0)) or 0.0),
                    "actual_end_s": float(ss.get("actual_end_s", ss.get("end_s", 0.0)) or 0.0),
                    "action_verb_time_s": ss.get("action_verb_time_s"),
                    "event_sync_err_s": ss.get("event_sync_err_s"),
                }
                for ss in sub_segs
            ]
        if is_climax_beat_flag:
            if beat.get("goal_finish_call_local_s") is not None:
                beat_audio_timing["goal_finish_call_s"] = round(cursor_s + float(beat["goal_finish_call_local_s"]), 4)
            elif verb_align_info.get("action_verb_local_s") is not None:
                beat_audio_timing["goal_finish_call_s"] = round(cursor_s + float(verb_align_info["action_verb_local_s"]), 4)
            if beat.get("goal_finish_sync_err_s") is not None:
                beat_audio_timing["goal_finish_sync_err_s"] = round(float(beat["goal_finish_sync_err_s"]), 4)
            elif verb_align_info.get("event_sync_err_s") is not None:
                beat_audio_timing["goal_finish_sync_err_s"] = round(float(verb_align_info["event_sync_err_s"]), 4)

        dd = {
            "beatId": bid,
            "beatRole": "causal_freeze" if btype == "freeze" else "unfrozen_payoff",
            "beatType": btype,
            "beatIndex": seg_idx,
            "totalBeats": total_segs,
            "title": beat_title,
            "clock": f"{match_min_int}'" if is_el_clasico else f"{p_start:.0f}s",
            "narrationText": narr,
            "ttsEngine": beat.get("tts_engine") or sc.get("tts_engine"),
            "homographySource": freeze_homography_sources.get(bid),
            "homographyAudit": freeze_homography_audit.get(bid),
            "playbackMode": "freeze" if btype == "freeze" else "normal_1.0x",
            "playbackRate": p_rate,
            "videoUrl": video_url,
            "preRollVideoUrl": None,
            "freezeFrameUrl": freeze_url,
            "freezeFgCutoutUrl": freeze_fg_cutout_url,
            "freezeBottomMask": bool(freeze_bottom_mask),
            "climaxPunchIn": (
                {
                    "peakFrame": max(15, int(round(((t_climax_s - p_start) / max(0.90, min(1.05, p_rate))) * fps))),
                    "maxScale": 1.06,
                    "xPct": 72.0,
                    "yPct": 44.0,
                }
                if is_climax_beat_flag
                else None
            ),
            "preRollFrames": 0,
            "freezeFrames": freeze_f,
            "resumeFrames": resume_f,
            "durationInFrames": seg_f,
            "audioUrl": f"{asset_base_url}/audio/director_v2/{audio_name}" if beat.get("audio_wav_path") else None,
            "audioStartOffsetFrames": beat_audio_offset_f,
            "audioTiming": beat_audio_timing,
            "visualLayers": ov["visualLayers"],
            "overlayCount": ov["overlayCount"],
            "spokenTags": ov["spokenTags"],
            "dkFalcon": ov["dkFalcon"],
            "spotlightActors": ov["spotlightActors"],
            "structureGeometry": None,
            "lightBeams": None,
            "zoomTarget": ov["zoomTarget"],
            "chapterBannerPosition": "top-center",
            "chapterBannerDurationSec": 2.2,
            "captionBottomOffsetPx": int(cap_lift_px),
            "captionLiftWindows": cap_lift_windows,
            "freezeSourceSec": beat_freeze_source_s,
            "sourceStartSec": beat_source_start_s,
            "sourceEndSec": beat_source_end_s,
            "backdropDimOpacity": ov["backdropDimOpacity"],
        }
        segments.append({
            "id": bid,
            "type": "clip",
            "url": video_url or freeze_url,
            "videoUrl": video_url or freeze_url,
            "startTime": round(cursor_s, 4),
            "duration": round(seg_dur_s, 4),
            "durationInFrames": seg_f,
            "duration_frames": seg_f,
            "freeze_frames": freeze_f,
            "freezeFrames": freeze_f,
            "title": dd["title"],
            "director_mode": True,
            "director_data": dd,
        })
        if effective_tts_dur_s > 0.05:
            prev_audio_end_global_s = cursor_s + audio_start_local_s + effective_tts_dur_s
            prev_was_climax = bool(is_climax_beat_flag)
        cursor_s += seg_dur_s

    # 3) Audio-First Broadcast Verdict Outro over dimmed 0.5x slow-motion goal footage (`tts_dur_s + 0.35s`)
    if include_outro_sec > 0:
        seg_idx += 1
        outro_aud_d = float(sc.get("outro_tts_dur_s") or sc.get("outro_audio_duration_sec") or 0.0)
        if eff_outro_wav is not None and eff_outro_wav.is_file():
            try:
                from vision_pipeline.audio_mastering import measure_trimmed_wav_duration_sec, trim_wav_silence
                if extract_media:
                    tr_o = trim_wav_silence(eff_outro_wav)
                    if float(tr_o.get("duration_sec") or 0.0) > 0.05:
                        outro_aud_d = float(tr_o["duration_sec"])
                else:
                    md_o = measure_trimmed_wav_duration_sec(eff_outro_wav)
                    if md_o > 0.05:
                        outro_aud_d = md_o
            except Exception:
                pass
        if outro_aud_d > 0.05:
            outro_dur, outro_lead_s = compute_audio_first_beat_duration("outro", outro_aud_d, float(include_outro_sec), max_dur_s=6.8)
            if prev_audio_end_global_s is not None:
                allowed_g = 0.80 if prev_was_climax else 0.45
                cur_gap = (cursor_s + outro_lead_s) - prev_audio_end_global_s
                if cur_gap > allowed_g and outro_lead_s > 0.0:
                    outro_lead_s = max(0.0, outro_lead_s - (cur_gap - allowed_g))
                    outro_dur = max(outro_aud_d + 0.20, outro_lead_s + outro_aud_d + 0.20)
        else:
            outro_dur, outro_lead_s = max(2.5, min(4.0, float(include_outro_sec))), 0.0
        out_f = int(round(outro_dur * fps))
        outro_dur_exact = out_f / float(fps)
        outro_lead_f = int(round(outro_lead_s * fps))
        outro_clip = f"{asset_prefix}proof_outro.mp4"
        if extract_media:
            dst_outro = assets_clips / outro_clip
            if vid_p.is_file():
                # Extract 0.5x slow-motion goal/celebration footage right around t_climax_s!
                slow_start = max(0.0, min(src_dur - 1.8, t_climax_s - 0.30))
                slow_span = min(src_dur - slow_start, max(1.2, outro_dur_exact * 0.52))
                _extract_speed_ramped_subclip(vid_p, slow_start, slow_span, outro_dur_exact + 0.15, 0.50, dst_outro, fps=int(fps))
            elif (assets_clips / f"{asset_prefix}proof_intro.mp4").is_file():
                shutil.copy2(assets_clips / f"{asset_prefix}proof_intro.mp4", dst_outro)
        outro_aud_url: Optional[str] = None
        if eff_outro_wav is not None:
            outro_aud_name = f"{asset_prefix}99_outro.wav"
            if extract_media:
                try:
                    from vision_pipeline.audio_mastering import master_audio_wav
                    master_audio_wav(str(eff_outro_wav), assets_audio / outro_aud_name, sfx_cues=[], target_max_duration_sec=None)
                except Exception:
                    shutil.copy2(str(eff_outro_wav), assets_audio / outro_aud_name)
            outro_aud_url = f"{asset_base_url}/audio/director_v2/{outro_aud_name}"
        elif extract_media:
            outro_aud_url = f"{asset_base_url}/audio/impact.mp3"
        outro_audio_timing = {
            "beat_start_s": round(cursor_s, 4),
            "beat_end_s": round(cursor_s + outro_dur_exact, 4),
            "audio_start_s": round(cursor_s + outro_lead_s, 4),
            "audio_end_s": round(cursor_s + outro_lead_s + outro_aud_d, 4),
            "tts_dur_s": round(outro_aud_d, 4),
            "lead_in_s": round(outro_lead_s, 4),
            "tail_margin_s": round(outro_dur_exact - (outro_lead_s + outro_aud_d), 4),
            "is_climax_crowd_moment": False,
        }
        verdict_chain = str(verified_outro_chain.get("display_text") or "HIGH LINE BROKEN  →  BOX 1v1  →  FINISH")
        segments.append({
            "id": "gp_99_outro",
            "type": "clip",
            "url": f"{asset_base_url}/clips/{outro_clip}",
            "videoUrl": f"{asset_base_url}/clips/{outro_clip}",
            "startTime": round(cursor_s, 4),
            "duration": round(outro_dur_exact, 4),
            "durationInFrames": out_f,
            "duration_frames": out_f,
            "freeze_frames": 0,
            "freezeFrames": 0,
            "title": "TACTICAL VERDICT",
            "director_mode": True,
            "director_data": {
                "beatId": "gp_99_outro",
                "beatRole": "stats_proof_outro",
                "beatType": "outro",
                "beatIndex": seg_idx,
                "totalBeats": total_segs,
                "title": "TACTICAL VERDICT",
                "clock": "FT",
                "narrationText": eff_outro_text,
                "playbackMode": "normal_1.0x",
                "playbackRate": 1.0,
                "videoUrl": f"{asset_base_url}/clips/{outro_clip}",
                "audioUrl": outro_aud_url,
                "audioStartOffsetFrames": outro_lead_f,
                "audioTiming": outro_audio_timing,
                "outroChain": verified_outro_chain,
                "freezeFrames": 0,
                "resumeFrames": out_f,
                "durationInFrames": out_f,
                "visualLayers": ["stats_proof_card"],
                "overlayCount": 1,
                "chapterBannerPosition": "top-center",
                "backdropDimOpacity": 0.88,
                "statsProofCard": {
                    "title": "TACTICAL VERDICT",
                    "homeTeam": sb_home_name.upper(),
                    "awayTeam": sb_away_name.upper(),
                    "scoreline": action_badge,
                    "actionType": action_type_val,
                    "isGoal": is_goal_val,
                    "seamlessEdge": True,
                    "backgroundVideoUrl": f"{asset_base_url}/clips/{outro_clip}",
                    "comparisonRows": [],
                    "debatePhase": {
                        "startFrame": 0,
                        "title": outro_phase_title,
                        "question": verdict_chain,
                        "subtitle": match_eyebrow,
                    },
                },
            },
        })
        if eff_outro_text:
            eff_o_span = outro_aud_d if outro_aud_d > 0.2 else max(0.5, outro_dur_exact - outro_lead_s - 0.15)
            _append_kinetic_subtitle_words(
                subtitles,
                eff_outro_text,
                cursor_s + outro_lead_s,
                eff_o_span,
                beat_id="gp_99_outro",
                beat_end_ms=int(round((cursor_s + outro_dur_exact) * 1000.0)),
            )
        cursor_s += outro_dur_exact

    payload: Dict[str, Any] = {
        "title": f"{'EL CLÁSICO' if is_el_clasico else f'{sb_home_name} vs {sb_away_name}'} · TACTICAL BREAKDOWN",
        "homeTeam": sb_home_name,
        "awayTeam": sb_away_name,
        "score": f"{match_min_int}'" if is_el_clasico else "LIVE",
        "segments": segments,
        "subtitles": subtitles,
        "durationInSeconds": round(cursor_s, 2),
        "compositionId": "TacticalMasterclass",
        "metadata": {
            "engine": "broadcast_tactical_v2",
            "action_type": action_type_val,
            "is_goal": is_goal_val,
            "match_minute": match_min_int,
            "scoreboard_clock": sb_clock_sc,
            "scoreboard_home_team": sb_home_name,
            "scoreboard_away_team": sb_away_name,
            "attack_team": att_team,
            "defend_team": def_team,
            "attack_direction": attack_dir_str,
            "start_zone": start_zone_val,
            "had_turnover": had_turnover_val,
            "actual_tactical_pattern": actual_pattern_val,
            "public_mode": bool(public_mode),
            "director_mode": str(sc.get("director_mode") or "unknown"),
            "tts_engine": sc.get("tts_engine"),
            "roster_allowlist": {
                "enforced": bool(roster_allowlist.get("enforced")),
                "active_xi_locked": bool(roster_allowlist.get("active_xi_locked")),
                "source": roster_allowlist.get("source"),
                "source_path": roster_allowlist.get("source_path"),
                "match_minute": roster_allowlist.get("match_minute"),
                "team_rosters": roster_allowlist.get("team_rosters") or {},
                "active_xi_by_team": roster_allowlist.get("active_xi_by_team") or {},
                "out_of_xi_norm": roster_allowlist.get("out_of_xi_norm") or [],
            },
            "freeze_homography_sources": freeze_homography_sources,
            "freeze_homography_audit": freeze_homography_audit,
            "freeze_vlm_grounding": freeze_vlm_audit,
            "kit_and_referee_audit_drops": kit_audit_events,
            "climax_event_sec": round(t_climax_s, 2),
            "t_climax_s": round(t_climax_s, 2),
            "climax_scorer": sc.get("climax_scorer") if is_goal_val else None,
            "slice_duration_s": round(src_dur, 2),
            "climax_rendered_video_ts_s": goal_video_ts_s,
            "goal_rendered_video_ts_s": goal_video_ts_s,
            "total_overlay_count": int(total_overlay_count),
            "archetypes_detected": [str(a.get("archetype_id")) for a in (gp.get("archetypes") or [])],
            "total_duration_sec": round(cursor_s, 2),
        },
    }
    gate = validate_golden_plate_render_gate(
        payload,
        fps=fps,
        public_mode=public_mode,
        require_active_xi=require_active_xi,
    )
    payload["metadata"]["pacing_audit"] = gate["pacing_audit"]
    payload["metadata"]["render_gate"] = gate

    out_json = run_p / "remotion_golden_plate_proof_payload.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(
        "[Broadcast Proof] Saved %s | total=%.1fs | goal_ts=%ss | overlays=%d | subtitles=%d | moving=%.1f%% | frozen=%.1f%%",
        out_json,
        cursor_s,
        goal_video_ts_s,
        total_overlay_count,
        len(subtitles),
        gate["pacing_audit"]["moving_pct"],
        gate["pacing_audit"]["frozen_pct"],
    )
    return payload
