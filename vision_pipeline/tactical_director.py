"""
Broadcast-Quality AI Tactical Director & Cached Storyboard Generator (Milestone B4).

Upgrades commentary & visual choreography into a sharp, Tifo / The Athletic style
storyboard (`director_storyboard.json`) grounded strictly in `match_dossier.json` and
`tactical_analysis_enriched.json`:
  - Hard ban list removes raw data jargon (`"52 units"`, `"37 pitch units"`, `"Minute 11:15"`,
    `"TRACK"`, `"ST142"`, `"seg=0"`), converting measurements into natural football language.
  - Live `gemini-2.5-flash` Director (1 call per video via `.env` `PASS3_GEMINI_API_KEY`,
    never machine-level `GEMINI_API_KEY`), cached to `director_storyboard.json`.
  - Clean offline fallback producing equally natural football English with zero jargon.
  - Optional local CPU Kokoro TTS synthesis locking every beat's `segment_duration_sec`
    strictly to `audio_wav_sec + 0.45s` (`assert segment_duration_sec >= audio_wav_sec + 0.30`).
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import requests

from vision_pipeline.pass3_identity_solver import load_pass3_api_key

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("vision_pipeline.tactical_director")

ALLOWED_PLAYBACK_MODES = {"speed_1.4x", "normal_1.0x", "slowmo_0.4x", "freeze"}
ALLOWED_VISUAL_LAYERS = {
    "spotlight",
    "pass_network",
    "pass_arrow",
    "press_zone",
    "ghost_simulation",
    "stat_card",
    "heatmap_card",
    "zoom_target",
}

_BANNED_PATTERNS = [
    re.compile(r"\bpitch\s+units?\b", re.I),
    re.compile(r"\bunits?\b", re.I),
    re.compile(r"\bminute\s+\d{1,2}:\d{2}\b", re.I),
    re.compile(r"\bTRACK\b"),
    re.compile(r"\bST\d+\b"),
    re.compile(r"\bseg=\d+\b", re.I),
]


def sanitize_football_narration(text: str) -> str:
    """Strips/rewrites any raw data jargon into clean, natural broadcast football English."""
    s = str(text or "").strip()
    if not s:
        return ""
    # Replace pitch units / units with natural football spatial language
    s = re.sub(r"\bacross\s+(\d+(?:\.\d+)?)\s+(?:pitch\s+)?units?\b", "across the width of the pitch", s, flags=re.I)
    s = re.sub(r"\bfor\s+(\d+(?:\.\d+)?)\s+(?:pitch\s+)?units?\b", "straight into the open half-space", s, flags=re.I)
    s = re.sub(r"\b(\d+(?:\.\d+)?)\s+pitch\s+units?\b", "a huge stretch of open grass", s, flags=re.I)
    s = re.sub(r"\b(\d+(?:\.\d+)?)\s+units?\b", "yards of space", s, flags=re.I)
    s = re.sub(r"\b[Mm]inute\s+(\d{1,2}:\d{2})\b", r"At \1", s)
    s = re.sub(r"\bTRACK:?\s*", "", s)
    s = re.sub(r"\bST\d+\b", "", s)
    s = re.sub(r"\bseg=\d+\b", "", s, flags=re.I)
    s = re.sub(r"\s*;\s*", ", ", s)
    s = re.sub(r"\s+([.,!?;:])", r"\1", s)
    s = re.sub(r"\s{2,}", " ", s).strip()
    if s and s[-1] not in ".!?":
        s += "."
    return s


def find_jargon_violations(text: str) -> List[str]:
    """Returns any banned jargon substrings detected inside `text`."""
    hits: List[str] = []
    for pat in _BANNED_PATTERNS:
        for m in pat.finditer(str(text or "")):
            hits.append(m.group(0))
    return hits


def _validate_and_normalize_storyboard(
    parsed: Any,
    fallback_meta: Dict[str, Any],
    source: str,
) -> Tuple[bool, Optional[Dict[str, Any]]]:
    """Validates strict storyboard JSON schema and applies hard jargon + freeze guards."""
    if not isinstance(parsed, dict) or not isinstance(parsed.get("beats"), list) or not parsed["beats"]:
        return False, None

    clean_beats: List[Dict[str, Any]] = []
    for idx, b in enumerate(parsed["beats"], 1):
        if not isinstance(b, dict):
            return False, None
        narr = sanitize_football_narration(str(b.get("narration_text", "")))
        if not narr:
            return False, None
        if find_jargon_violations(narr):
            return False, None

        layers = [
            str(ly).strip() for ly in (b.get("visual_layers") or [])
            if str(ly).strip() in ALLOWED_VISUAL_LAYERS
        ]
        mode = str(b.get("playback_mode", "normal_1.0x")).strip()
        if mode not in ALLOWED_PLAYBACK_MODES:
            mode = "normal_1.0x"
        # Hard guard: never freeze without an active visual layer!
        if mode == "freeze" and not layers:
            mode = "slowmo_0.4x"

        freeze_max = min(4.5, max(0.0, float(b.get("freeze_max_sec", 4.0 if mode == "freeze" else 0.0))))
        if mode != "freeze":
            freeze_max = 0.0

        clean_beats.append({
            "beat_id": str(b.get("beat_id") or f"director_beat_{idx:02d}"),
            "title": str(b.get("title") or f"Beat {idx}"),
            "clock": str(b.get("clock") or "11:00"),
            "t_sec": round(float(b.get("t_sec", 660.0)), 2),
            "playback_mode": mode,
            "freeze_max_sec": round(freeze_max, 2),
            "narration_text": narr,
            "visual_layers": layers,
            "focus_entities": b.get("focus_entities") if isinstance(b.get("focus_entities"), dict) else {},
            "stat_backing": str(b.get("stat_backing") or ""),
            "audio_wav_path": None,
            "audio_duration_sec": None,
            "segment_duration_sec": None,
        })

    return True, {
        "schema_version": "1.0",
        "source": source,
        "headline": sanitize_football_narration(str(parsed.get("headline") or fallback_meta.get("headline", "Tactical Breakdown"))),
        "story_arc": str(parsed.get("story_arc") or fallback_meta.get("story_arc", "")),
        "match": fallback_meta.get("match", ""),
        "beats": clean_beats,
    }


def _build_offline_director_storyboard(
    dossier: Dict[str, Any],
    enriched: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Sharp, natural Tifo / The Athletic style offline director grounded strictly in real
    WhoScored stats, pressing classifications, passing-lane %, and counterfactual ghost math.
    """
    meta = enriched.get("metadata", {})
    home_name = str((meta.get("home_team") or {}).get("name", "Home"))
    away_name = str((meta.get("away_team") or {}).get("name", "Away"))
    team_names = {
        str((meta.get("home_team") or {}).get("short", "HOM")): home_name,
        str((meta.get("away_team") or {}).get("short", "AWY")): away_name,
    }

    top_story = (dossier.get("top_stories") or [{}])[0]
    pressing_list = list(enriched.get("pressing_analysis") or [])
    pass_nets = list(enriched.get("passing_networks") or [])
    ghosts = list(enriched.get("counterfactual_ghosts") or [])
    profiles = dossier.get("player_profiles") or {}

    # Pick strongest pressing trigger (prefer COUNTER_PRESS / HIGH_TRAP with named carrier)
    best_press = next(
        (p for p in pressing_list if p.get("press_class") == "COUNTER_PRESS"),
        pressing_list[0] if pressing_list else None,
    )
    # Pick best counterfactual ghost (>= 25% drop, prefer named defender & passer)
    best_ghost = next(
        (g for g in ghosts if g.get("defender_name") and g.get("target_label") and g.get("prob_drop_pct", 0) >= 25),
        ghosts[0] if ghosts else None,
    )
    # Pick matching passing network (preferably at the ghost's clock)
    best_net = None
    if best_ghost is not None:
        best_net = next((n for n in pass_nets if n.get("clock") == best_ghost.get("clock")), None)
    if best_net is None and pass_nets:
        best_net = max(pass_nets, key=lambda n: n["top_options"][0]["openness_pct"])

    # Pick a standout 90-minute stat receipt (long balls lost or high turnovers)
    lb_standouts = sorted(
        (v for v in profiles.values() if int(v.get("long_balls_attempted", 0)) >= 5 and int(v.get("long_balls_lost", 0)) >= 3),
        key=lambda x: (-float(x.get("long_ball_loss_pct", 0.0)), -int(x.get("long_balls_attempted", 0))),
    )
    stat_player = lb_standouts[0] if lb_standouts else (
        max(profiles.values(), key=lambda x: int(x.get("turnovers", 0))) if profiles else None
    )

    beats: List[Dict[str, Any]] = []

    # Beat 1: Hook / Build-up Setup (1.4x speed)
    s_clk = str(top_story.get("start_clock", meta.get("match_clock_range", {}).get("start_clock", "11:00")))
    s_sec = float(top_story.get("start_sec", meta.get("match_clock_range", {}).get("start_sec", 660.0)))
    beats.append({
        "beat_id": "director_beat_01_setup",
        "title": "The Tactical Picture",
        "clock": s_clk,
        "t_sec": round(s_sec, 2),
        "playback_mode": "speed_1.4x",
        "freeze_max_sec": 0.0,
        "narration_text": sanitize_football_narration(
            f"Watch how {home_name} and {away_name} turn one loose sequence into a battle over the middle of the pitch. "
            f"The moment possession flips, space opens fast."
        ),
        "visual_layers": ["spotlight"],
        "focus_entities": {"home": home_name, "away": away_name},
        "stat_backing": str(top_story.get("arc_title", "Possession transition")),
    })

    # Beat 2: Pressing Trigger & Laggard (freeze <= 4.5s)
    if best_press is not None:
        pt_name = team_names.get(best_press["pressing_team"], best_press["pressing_team"])
        ct_name = team_names.get(best_press["carrier_team"], best_press["carrier_team"])
        carrier_lbl = best_press.get("carrier_label") or f"the {ct_name} ball carrier"
        closers = int(best_press.get("counter_press_closers", 0))
        laggards = best_press.get("laggards") or []
        lag_line = (
            f" behind them, {laggards[0]['label']} is a fraction late stepping up."
            if laggards else " leaving almost no easy outlet on the near side."
        )
        press_phrase = (
            "immediate counter-press" if best_press["press_class"] == "COUNTER_PRESS"
            else ("high pressing trap" if best_press["press_class"] == "HIGH_TRAP" else "mid-block drop-off")
        )
        beats.append({
            "beat_id": "director_beat_02_press",
            "title": f"{pt_name} {press_phrase.title()}",
            "clock": str(best_press.get("clock", "11:37")),
            "t_sec": round(float(best_press.get("t_sec", 697.0)), 2),
            "playback_mode": "freeze",
            "freeze_max_sec": 4.2,
            "narration_text": sanitize_football_narration(
                f"Here is the trigger at {best_press.get('clock', '')}: as {carrier_lbl} receives, {pt_name} snaps into an {press_phrase} "
                f"with {max(2, closers)} defenders closing hard—{lag_line.lstrip()}"
            ),
            "visual_layers": ["spotlight", "press_zone", "zoom_target"],
            "focus_entities": {
                "carrier_track_id": best_press.get("carrier_track_id"),
                "carrier_label": carrier_lbl,
                "pressing_team": best_press.get("pressing_team"),
                "laggards": [lg.get("label") for lg in laggards[:2]],
            },
            "stat_backing": f"{best_press['press_class']}: {best_press['defenders_within_12m']} defenders within 12m",
        })

    # Beat 3: Open Passing Lane / Switch (slow-mo 0.4x)
    if best_net is not None and best_net.get("top_options"):
        opt0 = best_net["top_options"][0]
        c_lbl = best_net.get("carrier_label") or "the ball carrier"
        r_lbl = opt0.get("receiver_label") or "a teammate in space"
        open_pct = int(opt0.get("openness_pct", 80))
        dist_m = float(opt0.get("pass_distance_m", 20.0))
        pass_desc = "a sweeping diagonal switch across the pitch" if dist_m >= 24.0 else "a crisp vertical ball into the half-space"
        beats.append({
            "beat_id": "director_beat_03_lane",
            "title": "The Wide-Open Lane",
            "clock": str(best_net.get("clock", "12:07")),
            "t_sec": round(float(best_net.get("abs_sec", 727.0)), 2),
            "playback_mode": "slowmo_0.4x",
            "freeze_max_sec": 0.0,
            "narration_text": sanitize_football_narration(
                f"Slow it down and look at the passing window for {c_lbl}. With defenders drawn narrow, "
                f"{pass_desc} to {r_lbl} sits {open_pct} percent open."
            ),
            "visual_layers": ["spotlight", "pass_network", "pass_arrow"],
            "focus_entities": {
                "carrier_track_id": best_net.get("carrier_track_id"),
                "carrier_label": c_lbl,
                "receiver_track_id": opt0.get("receiver_track_id"),
                "receiver_label": r_lbl,
                "openness_pct": open_pct,
            },
            "stat_backing": f"Passing-lane openness: {open_pct}% ({dist_m:.1f}m)",
        })

    # Beat 4: Counterfactual Ghost What-If Fix (freeze <= 4.5s)
    if best_ghost is not None:
        d_lbl = best_ghost.get("defender_label") or "the nearest defender"
        c_lbl = best_ghost.get("carrier_label") or "the passer"
        t_lbl = best_ghost.get("target_label") or "the target"
        sh_m = float(best_ghost.get("shift_distance_m", 3.5))
        p_bef = int(best_ghost.get("lane_prob_before", 90))
        p_aft = int(best_ghost.get("lane_prob_after", 10))
        beats.append({
            "beat_id": "director_beat_04_ghost",
            "title": "The What-If Fix",
            "clock": str(best_ghost.get("clock", "12:07")),
            "t_sec": round(float(best_ghost.get("abs_sec", 727.0)), 2),
            "playback_mode": "freeze",
            "freeze_max_sec": 4.4,
            "narration_text": sanitize_football_narration(
                f"So how do you kill that ball? Watch the ghost shift: if {d_lbl} tucks just {sh_m:.1f} meters inside, "
                f"{c_lbl}'s lane to {t_lbl} collapses from {p_bef} percent down to {p_aft} percent, forcing a hopeful long ball."
            ),
            "visual_layers": ["ghost_simulation", "pass_arrow", "zoom_target"],
            "focus_entities": {
                "defender_track_id": best_ghost.get("defender_track_id"),
                "defender_label": d_lbl,
                "start_screen_xy": best_ghost.get("start_screen_xy"),
                "ghost_screen_xy": best_ghost.get("ghost_screen_xy"),
                "lane_prob_before": p_bef,
                "lane_prob_after": p_aft,
            },
            "stat_backing": f"Ghost shift {sh_m:.1f}m: {p_bef}% -> {p_aft}%",
        })

    # Beat 5: Full-Match Stat Receipt (normal 1.0x)
    if stat_player is not None:
        p_name = str(stat_player.get("name", "The defender"))
        p_team = str(stat_player.get("team_name", ""))
        lb_lost = int(stat_player.get("long_balls_lost", 0))
        lb_att = int(stat_player.get("long_balls_attempted", 0))
        lb_pct = int(round(float(stat_player.get("long_ball_loss_pct", 0.0))))
        if lb_att >= 5 and lb_lost >= 3:
            stat_line = (
                f"Zooming out to the full ninety minutes, that forced direct play matches the numbers: "
                f"{p_name} lost {lb_lost} of {lb_att} long balls for {p_team}, giving possession straight back {lb_pct} percent of the time."
            )
            backing = stat_player.get("long_ball_summary", "")
        else:
            tov = int(stat_player.get("turnovers", 0))
            stat_line = (
                f"Over the full match, that pressure told the story: {p_name} was turned over {tov} times under pressure, "
                f"repeatedly handing momentum straight back."
            )
            backing = f"{tov} turnovers"
        beats.append({
            "beat_id": "director_beat_05_receipt",
            "title": "The Match Evidence",
            "clock": str((dossier.get("receipt_clips_index") or [{}])[0].get("clock", "12:20")),
            "t_sec": round(float((dossier.get("receipt_clips_index") or [{}])[0].get("start_sec", 735.0)), 2),
            "playback_mode": "normal_1.0x",
            "freeze_max_sec": 0.0,
            "narration_text": sanitize_football_narration(stat_line),
            "visual_layers": ["stat_card", "heatmap_card"],
            "focus_entities": {
                "player_name": p_name,
                "team_short": stat_player.get("team_short"),
                "shirt_no": stat_player.get("shirt_no"),
            },
            "stat_backing": backing,
        })

    return {
        "schema_version": "1.0",
        "source": "offline_tifo_director",
        "headline": f"How Space, Pressing & One Missing Shift Decided This {home_name} vs {away_name} Sequence",
        "story_arc": str(top_story.get("arc_title", "Build-up -> Press -> Counterfactual Fix")),
        "match": f"{home_name} vs {away_name}",
        "beats": beats,
    }


def generate_director_storyboard(
    dossier_path: Path | str,
    enriched_path: Path | str,
    out_path: Optional[Path | str] = None,
    force_regenerate: bool = False,
    dotenv_path: Optional[Path] = None,
    api_key: Optional[str] = None,
    max_retries: int = 3,
    base_backoff_sec: float = 1.0,
) -> Dict[str, Any]:
    """
    Produces a broadcast-grade `director_storyboard.json` (1 live `gemini-2.5-flash` call
    via `.env` `PASS3_GEMINI_API_KEY`, cached to disk so re-runs cost `0` API calls).
    Falls back cleanly to the natural-English offline director when no key is set.
    """
    dossier_p = Path(dossier_path)
    enriched_p = Path(enriched_path)
    target_out = Path(out_path) if out_path is not None else (enriched_p.parent / "director_storyboard.json")

    if target_out.is_file() and not force_regenerate:
        try:
            cached = json.loads(target_out.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and cached.get("beats"):
                logger.info("[Director] Reusing cached storyboard %s (0 API calls)", target_out.name)
                return cached
        except Exception as exc:
            logger.warning("[Director] Could not read cached storyboard %s (%s); regenerating.", target_out, exc)

    dossier = json.loads(dossier_p.read_text(encoding="utf-8"))
    enriched = json.loads(enriched_p.read_text(encoding="utf-8"))
    meta = enriched.get("metadata", {})
    home_name = str((meta.get("home_team") or {}).get("name", "Home"))
    away_name = str((meta.get("away_team") or {}).get("name", "Away"))
    fallback_meta = {
        "match": f"{home_name} vs {away_name}",
        "headline": f"{home_name} vs {away_name}: Tactical Story",
        "story_arc": str((dossier.get("top_stories") or [{}])[0].get("arc_title", "")),
    }

    eff_key = api_key if api_key is not None else load_pass3_api_key(dotenv_path=dotenv_path)
    if eff_key:
        # Compact structured facts only (keeps token footprint tiny!)
        compact_facts = {
            "match": fallback_meta["match"],
            "top_story": (dossier.get("top_stories") or [{}])[0],
            "pressing_events": (enriched.get("pressing_analysis") or [])[:3],
            "passing_networks": (enriched.get("passing_networks") or [])[:3],
            "counterfactual_ghosts": (enriched.get("counterfactual_ghosts") or [])[:2],
            "standout_stats": [
                {
                    "name": v["name"],
                    "team": v["team_name"],
                    "long_ball_summary": v["long_ball_summary"],
                    "turnovers": v["turnovers"],
                    "pressing_recoveries": v["pressing_recoveries"],
                    "pass_accuracy_pct": v["pass_accuracy_pct"],
                }
                for v in sorted(dossier.get("player_profiles", {}).values(), key=lambda x: -x.get("long_balls_lost", 0))[:5]
            ],
        }
        prompt = (
            "You are a sharp football tactical analyst writing narration in The Athletic / Tifo style.\n"
            "Write a 4-to-5 beat video storyboard JSON grounded ONLY in these verified match facts:\n"
            f"{json.dumps(compact_facts, ensure_ascii=False)}\n\n"
            "STRICT RULES:\n"
            "1. HARD BAN LIST: NEVER write 'units', 'pitch units', 'Minute MM:SS', 'TRACK', 'ST<id>', or 'seg='. "
            "Use natural football phrasing ('a sweeping diagonal switch across the pitch', 'into the half-space').\n"
            "2. Keep each beat's narration_text to 1-2 crisp, engaging sentences explaining WHY it happened "
            "(trigger -> mistake/laggard -> open lane -> ghost what-if fix -> real match stat).\n"
            "3. playback_mode MUST be one of: speed_1.4x, normal_1.0x, slowmo_0.4x, freeze (freeze max 4.5s and ONLY with visual_layers).\n"
            "4. visual_layers entries MUST come from: spotlight, pass_network, pass_arrow, press_zone, ghost_simulation, stat_card, heatmap_card, zoom_target.\n\n"
            "Return ONLY valid JSON:\n"
            '{"headline":"...","story_arc":"...","beats":[{"beat_id":"...","title":"...","clock":"MM:SS","t_sec":697.0,'
            '"playback_mode":"freeze","freeze_max_sec":4.2,"narration_text":"...","visual_layers":["spotlight","press_zone"],'
            '"focus_entities":{},"stat_backing":"..."}]}'
        )
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={eff_key}"
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0.3},
        }
        for attempt in range(max(1, int(max_retries))):
            try:
                resp = requests.post(url, json=payload, timeout=45)
                if resp.status_code in (429, 500, 502, 503, 504):
                    if attempt + 1 < max_retries:
                        time.sleep(float(base_backoff_sec) * (2.0 ** attempt))
                    continue
                if resp.status_code != 200:
                    logger.warning("[Director] gemini-2.5-flash HTTP %s; falling back to offline director.", resp.status_code)
                    break
                raw_txt = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
                parsed = json.loads(raw_txt)
                ok, clean_sb = _validate_and_normalize_storyboard(parsed, fallback_meta, source="gemini:gemini-2.5-flash")
                if ok and clean_sb is not None:
                    target_out.parent.mkdir(parents=True, exist_ok=True)
                    target_out.write_text(json.dumps(clean_sb, indent=2, ensure_ascii=False), encoding="utf-8")
                    logger.info("[Director] Saved live Gemini storyboard (%d beats) -> %s", len(clean_sb["beats"]), target_out)
                    return clean_sb
            except Exception as exc:
                logger.warning("[Director] Live call error (attempt %d/%d): %s", attempt + 1, max_retries, exc)
                if attempt + 1 < max_retries:
                    time.sleep(float(base_backoff_sec) * (2.0 ** attempt))
    else:
        logger.warning("[Director] PASS3_GEMINI_API_KEY not configured; using natural-English offline director.")

    sb = _build_offline_director_storyboard(dossier, enriched)
    target_out.parent.mkdir(parents=True, exist_ok=True)
    target_out.write_text(json.dumps(sb, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("[Director] Saved offline storyboard (%d beats) -> %s", len(sb["beats"]), target_out)
    return sb


def synthesize_storyboard_audio(
    storyboard_path: Path | str,
    audio_out_dir: Path | str,
    kokoro_endpoint: str = "http://127.0.0.1:8880/v1/audio/speech",
    voice: str = "bm_george",
    tail_pad_sec: float = 0.45,
) -> Dict[str, Any]:
    """Synthesizes local CPU Kokoro TTS `.wav` files for every beat and locks segment durations."""
    from src.rendering.audio_engine import AudioEngine

    sb_path = Path(storyboard_path)
    sb = json.loads(sb_path.read_text(encoding="utf-8"))
    out_dir = Path(audio_out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = AudioEngine(endpoint=kokoro_endpoint, voice=voice)
    total_sec = 0.0
    for idx, beat in enumerate(sb.get("beats", []), 1):
        wav_p = out_dir / f"{beat['beat_id']}.wav"
        dur_sec = float(engine.synthesize_commentary_clip(beat["narration_text"], wav_p, voice=voice, response_format="wav"))
        seg_dur = math.ceil((dur_sec + float(tail_pad_sec)) * 30.0) / 30.0
        assert seg_dur >= dur_sec + 0.30, f"Beat {idx} audio lock failed: {seg_dur:.2f}s < {dur_sec:.2f}s + 0.30s"
        beat["audio_wav_path"] = str(wav_p)
        beat["audio_duration_sec"] = round(dur_sec, 3)
        beat["segment_duration_sec"] = round(seg_dur, 3)
        total_sec += seg_dur

    sb["total_duration_sec"] = round(total_sec, 2)
    sb["kokoro_voice"] = voice
    sb_path.write_text(json.dumps(sb, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("[Director TTS] Synthesized %d beat WAVs (total=%.2fs, voice=%s) -> %s", len(sb["beats"]), total_sec, voice, out_dir)
    return sb


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Broadcast-Quality AI Tactical Director (Milestone B4)")
    ap.add_argument("--dossier", default="output/screen_rec_171709_v13_prod/match_dossier.json")
    ap.add_argument("--enriched", default="output/screen_rec_171709_v13_prod/tactical_analysis_enriched.json")
    ap.add_argument("--out", default=None)
    ap.add_argument("--synth-tts", action="store_true")
    ap.add_argument("--audio-dir", default=None)
    ap.add_argument("--voice", default="bm_george")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_p = Path(args.out) if args.out else (Path(args.enriched).parent / "director_storyboard.json")
    generate_director_storyboard(args.dossier, args.enriched, out_path=out_p, force_regenerate=args.force)
    if args.synth_tts:
        aud_dir = Path(args.audio_dir) if args.audio_dir else (out_p.parent / "director_audio")
        synthesize_storyboard_audio(out_p, aud_dir, voice=args.voice)
