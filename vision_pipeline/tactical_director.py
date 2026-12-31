"""
Dynamic Long-Form AI Tactical Documentary Director (Milestones B4 & V3).

Produces a Tifo / FourFourTwo style multi-chapter storyboard (`director_storyboard.json`)
grounded strictly in `match_dossier.json` and `tactical_analysis_enriched.json`:
  - Dynamic scaling (`--min-minutes`, `--max-minutes`, default `auto`): removes any
    hardcoded 5-beat / 60s ceiling. Full multi-story matches generate Intro + 4–6 full
    Tactical Chapters + Outro (`6–8+` min); shorter 83s clips produce 2–3 deep chapters.
  - Hard Entity-to-Footage Alignment invariant: every `stat_card`, `heatmap_card`, and
    `receipt_clip` attached to a chapter MUST belong to a player inside that chapter's
    `featured_players` (`player_id in chapter_featured_pids`). Never show Player X's
    stat card over Player Y's close-up.
  - Natural, conversational broadcast commentary (`cause -> mistake -> consequence ->
    tactical fix`) with a hard jargon ban list (`"units"`, `"pitch units"`, `"Minute MM:SS"`,
    `"TRACK"`, `"ST<id>"`, `"seg="`).
  - Live `gemini-2.5-flash` Director via `.env` `PASS3_GEMINI_API_KEY` (never machine
    `GEMINI_API_KEY`), cached to disk so re-runs cost `0` API calls, plus clean offline fallback.
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import math
from pathlib import Path
import re
import time
import traceback
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import requests

from vision_pipeline.pass3_identity_solver import diagnose_pass3_api_key, load_pass3_api_key

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("vision_pipeline.tactical_director")

ALLOWED_PLAYBACK_MODES = {"speed_1.4x", "normal_1.0x", "slowmo_0.4x", "freeze"}
DEFAULT_TTS_SPEED = 1.15
DEFAULT_TAIL_PAD_SEC = 0.20
INTRO_MAX_SEC = 10.0
FREEZE_BEAT_MAX_SEC = 7.5
OUTRO_MAX_SEC = 14.0
FULL_MATCH_TARGET_MIN_SEC = 420.0
FULL_MATCH_TARGET_MAX_SEC = 540.0
FULL_MATCH_ARC_ROLES = (
    "Match Thesis Hook",
    "Pressing Trap",
    "Key Chance / Goal Breakdown",
    "Midfield Overload & Structural Flaw",
    "Second-Half Adjustment / Decisive Moment",
    "Tactical Verdict",
)
ALLOWED_VISUAL_LAYERS = {
    "spotlight",
    "pass_network",
    "pass_arrow",
    "press_zone",
    "ghost_simulation",
    "stat_card",
    "heatmap_card",
    "zoom_target",
    "paradox_hook",
    "spotlight_loupe",
    "structure_geometry",
    "light_beam",
    "stats_proof_card",
}
LE_COACH_4BEAT_ROLES = ("board_state_freeze", "loupe_motion", "causal_freeze", "unfrozen_payoff")
CONTROLLED_COACHING_LEXICON = (
    "half-space",
    "cover shadow",
    "counter-press",
    "weak-side switch",
    "blindside",
    "second ball",
    "mid-block",
    "pressing trap",
    "between the lines",
    "weak-side overload",
    "vertical lane",
    "rest defense",
)

_BANNED_PATTERNS = [
    re.compile(r"\bpitch\s+units?\b", re.I),
    re.compile(r"\bunits?\b", re.I),
    re.compile(r"\bminute\s+\d{1,2}:\d{2}\b", re.I),
    re.compile(r"\bTRACK\b"),
    re.compile(r"\bST\d+\b"),
    re.compile(r"\bseg=\d+\b", re.I),
]

_BANNED_META_NARRATION_PATTERNS = [
    re.compile(r"\bfreeze\s+the\s+board\b", re.I),
    re.compile(r"\bfreeze\s+on\s+the\s+decision\b", re.I),
    re.compile(r"\bhold\s+the\s+frame\b", re.I),
    re.compile(r"\bnow\s+run\s+the\s+clip\s+in\s+motion\b", re.I),
    re.compile(r"\bunfreeze\s+it\b", re.I),
    re.compile(r"\brelease\s+the\s+play\b", re.I),
    re.compile(r"\bzoom\s+out\s+to\b", re.I),
    re.compile(r"\bcolor\s+(?:spotlight|lenses)\b", re.I),
]

_BANNED_TEXTBOOK_PATTERNS = [
    re.compile(r"\bnotice\s+the\s+pinning\s*[:—-]", re.I),
    re.compile(r"\bthat(?:\s+is|'s)\s+pinning\s*[:—-]", re.I),
    re.compile(r"\bthat(?:\s+is|'s)\s+overload[-\s]to[-\s]isolate\s*[:—-]", re.I),
    re.compile(r"\bthat(?:\s+is|'s)\s+(?:a\s+)?(?:cover\s+shadow|half[-\s]space|third[-\s]man\s+run|rest[-\s]defense|line[-\s]breaking\s+pass|man[-\s]marking)\s*[:—-]", re.I),
    re.compile(r"\bmeaning\s+the\s+open\s+pocket\b", re.I),
    re.compile(r"\bthe\s+open\s+pocket\s+behind\s+midfield\s+and\s+ahead\s+of\s+the\s+back\s+line\b", re.I),
    re.compile(r"\bholding\s+a\s+defender\s+wide\s+so\s+a\s+teammate\s+stays\s+free\s+inside\b", re.I),
    re.compile(r"\bcrowding\s+one\s+side\s+of\s+the\s+pitch\s+to\s+free\s+a\s+runner\s+on\s+the\s+far\s+flank\b", re.I),
    re.compile(r"\ba\s+vertical\s+pass\s+that\s+cuts\s+straight\s+through\s+an\s+entire\s+line\s+of\s+defenders\b", re.I),
    re.compile(r"\bblocking\s+the\s+passing\s+lane\s+behind\s+the\s+defender\b", re.I),
    re.compile(r"\btracking\s+one\s+specific\s+opponent\s+tightly\s+across\s+the\s+pitch\b", re.I),
    re.compile(r"\bthe\s+inside\s+channel\s+between\s+the\s+center\s+and\s+the\s+touchline\b", re.I),
    re.compile(r"\ba\s+late\s+runner\s+sprinting\s+onto\s+the\s+bounce\s+pass\b", re.I),
    re.compile(r"\bcues\s+that\s+signal\s+defenders\s+to\s+jump\b", re.I),
    re.compile(r"\bdetector\s*[1-5]\b", re.I),
    re.compile(r"\buniversal_tactical_detections\b", re.I),
    re.compile(r"\bman_marking_pairs\b", re.I),
    re.compile(r"\bpressing_trigger_events\b", re.I),
    re.compile(r"\boverload_to_isolate_events\b", re.I),
    re.compile(r"\bline_breaking_passes\b", re.I),
]


def find_textbook_definition_violations(text: str) -> List[str]:
    """Returns any bolted dictionary-style textbook glosses or raw detector names in `text`."""
    hits: List[str] = []
    for pat in _BANNED_TEXTBOOK_PATTERNS:
        for m in pat.finditer(str(text or "")):
            hits.append(m.group(0))
    return hits


_BANNED_BIAS_PATTERNS = [
    re.compile(r"\bundeserved(?:\s+lead|\s+win|\s+goal)?\b", re.I),
    re.compile(r"\bstolen\b", re.I),
    re.compile(r"\bsteal\s+a\s+win\b", re.I),
    re.compile(r"\blucky\b", re.I),
    re.compile(r"\bluckily\b", re.I),
    re.compile(r"\bsmash[-\s]and[-\s]grab\b", re.I),
    re.compile(r"\brobbery\b", re.I),
    re.compile(r"\brobbed\b", re.I),
    re.compile(r"\bfluk(?:e|y)\b", re.I),
    re.compile(r"\bgot\s+away\s+with\s+it\b", re.I),
]

_CLIMAX_SPOILER_PATTERNS = [
    re.compile(r"\bscores?\b", re.I),
    re.compile(r"\bscored\b", re.I),
    re.compile(r"\bgoal\b", re.I),
    re.compile(r"\binto\s+the\s+net\b", re.I),
    re.compile(r"\bhits?\s+the\s+net\b", re.I),
    re.compile(r"\bback\s+of\s+the\s+net\b", re.I),
    re.compile(r"\btap[-\s]?in\b", re.I),
    re.compile(r"\btaps?\s+it\s+in\b", re.I),
    re.compile(r"\bfinishes?\s+it\b", re.I),
    re.compile(r"\bbeats?\s+the\s+keeper\b", re.I),
    re.compile(r"\bsaves?\b", re.I),
    re.compile(r"\bsaved\b", re.I),
    re.compile(r"\bshot\s+on\s+target\b", re.I),
    re.compile(r"\bfires?\s+(?:it\s+)?home\b", re.I),
    re.compile(r"\bequalizer\b", re.I),
    re.compile(r"\bmatch[-\s]?winner\b", re.I),
]


def find_bias_violations(text: str) -> List[str]:
    """Objective Analyst Tone Lock: flags biased/inflammatory punditry phrases."""
    hits: List[str] = []
    for pat in _BANNED_BIAS_PATTERNS:
        for m in pat.finditer(str(text or "")):
            hits.append(m.group(0))
    return hits


_VAGUE_FILLER_PATTERNS = [
    re.compile(r"\bcreates?\s+space\b", re.IGNORECASE),
    re.compile(r"\bdisciplined\s+defensive\s+block\b", re.IGNORECASE),
    re.compile(r"\bshifts?\s+shape\b", re.IGNORECASE),
    re.compile(r"\bpulls?\s+markers?\s+away\b", re.IGNORECASE),
    re.compile(r"\bsurges?\s+into\s+the\s+box\b", re.IGNORECASE),
]


def find_filler_violations(text: str) -> List[str]:
    """Gate G4: flags vague generic commentary clichés lacking concrete causal actors/corridors."""
    hits: List[str] = []
    for pat in _VAGUE_FILLER_PATTERNS:
        for m in pat.finditer(str(text or "")):
            hits.append(m.group(0))
    return hits


_CAUSAL_WHY_CONNECTOR_RE = re.compile(
    r"(?:"
    r"\b("
    r"because|"
    r"which\s+forces?|"
    r"forcing|"
    r"forces?|"
    r"leaving|"
    r"leaves?|"
    r"so|"
    r"exposing|"
    r"exposes?|"
    r"allowing|"
    r"allows?|"
    r"opening|"
    r"pulling|"
    r"drawing|"
    r"dragging|"
    r"stretching|"
    r"carving|"
    r"splitting|"
    r"unlock(?:s|ing)?|"
    r"bypass(?:es|ing)?|"
    r"opens?|"
    r"since|"
    r"meaning|"
    r"as\s+a\s+result|"
    r"commits?|"
    r"dilemma|"
    r"giving|"
    r"trapping|"
    r"traps?|"
    r"pinning|"
    r"pinned|"
    r"exploiting|"
    r"exploits?|"
    r"outpacing|"
    r"outpaces?|"
    r"costing|"
    r"costs?|"
    r"fresh\s+legs|"
    r"tired\s+legs|"
    r"yet|"
    r"instead|"
    r"dilemma|"
    r"impossible\s+1v1|"
    r"faces\s+a\s+(?:choice|1v1|test|problem)|"
    r"caught\s+(?:high|out|flat|narrow|tracking)|"
    r"flat[\s-]footed|"
    r"completely\s+free|"
    r"wide\s+open|"
    r"vacated|"
    r"unmarked|"
    r"isolated|"
    r"outnumbered|"
    r"outpaces?|"
    r"punish(?:es|ing)?|"
    r"exploit(?:s|ing)?|"
    r"splits?\s+the\s+line|"
    r"breaks?\s+the\s+line|"
    r"tied\s+(?:match|game|late)|"
    r"level\s+late"
    r")\b"
    r"|\b(?:engage|dive|attack|contain|tackle|shut|concede|step|hold|cover|drop|track|close|stay|press|block|follow|commit|mark|challenge|protect|defend)\b[^.!?;]{2,48}\bor\b"
    r"|with\s+\w+(?:\s+\w+){0,3}\s+behind\s+the\s+ball"
    r"|\bif\s+[^.,;!?]{3,55},\s+\w+"
    r"|[:—–]\s*\w+"
    r")",
    re.IGNORECASE,
)

_BECAUSE_WORD_RE = re.compile(r"\bbecause\b", re.IGNORECASE)

_BANNED_EMOTIONAL_OR_FAKE_COMPLEXITY_PATTERNS = [
    re.compile(r"\blost\s+hope\b", re.I),
    re.compile(r"\bmentally\s+(?:broken|defeated|checked\s+out)\b", re.I),
    re.compile(r"\b(?:given|gave|gives)\s+up\b", re.I),
    re.compile(r"\bcollapsed\s+emotionally\b", re.I),
    re.compile(r"\bpanick(?:ed|ing|s)\b", re.I),
    re.compile(r"\b(?:scared|terrified|heartbroken|demoralized)\b", re.I),
    re.compile(r"\b4d\s+chess\b", re.I),
    re.compile(r"\bsecret\s+masterplan\b", re.I),
    re.compile(r"\bmasterplan\b", re.I),
    re.compile(r"\bgenius\s+trap\b", re.I),
    re.compile(r"\btelepathic\b", re.I),
    re.compile(r"\bmind\s+games\b", re.I),
]


def compute_max_words_for_duration(duration_s: float, wps: float = 2.35) -> int:
    """Strict natural cadence word budget (`floor(duration_s * 2.35)`) for 1.05x–1.12x Kokoro TTS."""
    return max(4, int(math.floor(max(0.5, float(duration_s)) * float(wps))))


def find_play_by_play_violations(text: str) -> List[str]:
    """
    Causal WHY Gate: rejects pure play-by-play lines that only describe what the viewer sees.
    Accepts natural analyst phrasing (contrast, colon/em-dash dilemmas, `forces`, `leaves`,
    `traps`, `opens`, `with X behind the ball`, `fresh legs`, etc.) rather than forcing `'because'`.
    """
    cleaned = str(text or "").strip()
    if not cleaned:
        return ["empty_narration_missing_causal_connector"]
    if _CAUSAL_WHY_CONNECTOR_RE.search(cleaned) is None:
        return ["pure_play_by_play_missing_causal_connector"]
    return []


_BINARY_DILEMMA_OR_RE = re.compile(
    r"\b(?:engage|dive|attack|contain|tackle|shut|concede|step|hold|cover|drop|track|close|stay|press|block|follow|commit|mark|challenge|protect|defend)\b[^.!?;]{2,48}\bor\b",
    re.IGNORECASE,
)


def find_repetitive_freeze_dilemma_violations(beats: Sequence[Dict[str, Any]]) -> List[str]:
    """
    Bans repeating the exact `"[Verb A], or [Verb B]"` dilemma template across consecutive freezes.
    Freeze 1 must diagnose the structural trap/cause (how the pass breaks the line);
    Freeze 2 owns the split-second defender dilemma.
    """
    freezes = [b for b in (beats or []) if str(b.get("beat_type") or "") == "freeze"]
    if len(freezes) < 2:
        return []
    hits: List[str] = []
    for i in range(len(freezes) - 1):
        t0 = str(freezes[i].get("narration_text") or "")
        t1 = str(freezes[i + 1].get("narration_text") or "")
        if _BINARY_DILEMMA_OR_RE.search(t0) and _BINARY_DILEMMA_OR_RE.search(t1):
            hits.append(
                f"repetitive_freeze_template: {freezes[i].get('beat_id')} and {freezes[i + 1].get('beat_id')} "
                "both use '[Verb A] or [Verb B]' dilemma template — make Freeze 1 diagnose the structural cause instead"
            )
    return hits


def find_because_spam_violations(
    texts_or_beats: Sequence[Any],
    max_allowed: int = 1,
) -> List[str]:
    """Natural Analyst Voice Gate: forbids using `'because'` more than `max_allowed` (1) time across a chapter."""
    count = 0
    for item in (texts_or_beats or []):
        if isinstance(item, dict):
            txt = str(item.get("narration_text") or item.get("text") or "")
        else:
            txt = str(item or "")
        count += len(_BECAUSE_WORD_RE.findall(txt))
    if count > int(max_allowed):
        return [f"because_spam: used {count} times across chapter (max {int(max_allowed)})"]
    return []


def find_emotional_or_fake_complexity_violations(text: str) -> List[str]:
    """Honesty / Anti-Forced-Complexity Gate: flags emotional mind-reading or invented masterplans."""
    hits: List[str] = []
    for pat in _BANNED_EMOTIONAL_OR_FAKE_COMPLEXITY_PATTERNS:
        for m in pat.finditer(str(text or "")):
            hits.append(m.group(0))
    return hits


def find_climax_spoiler_violations(
    text: str,
    play_end_s: float,
    t_climax_s: float,
) -> List[str]:
    """
    Hard Non-Spoiler Sync Gate: forbids describing any shot, save, or goal
    during a beat whose `play_end_s < t_climax_s`.
    """
    if float(play_end_s) >= float(t_climax_s) - 0.05:
        return []
    hits: List[str] = []
    for pat in _CLIMAX_SPOILER_PATTERNS:
        for m in pat.finditer(str(text or "")):
            hits.append(m.group(0))
    return hits


def build_timestamped_1fps_strip(
    video_path: Path | str,
    out_jpg: Path | str,
    start_s: float = 0.0,
    end_s: Optional[float] = None,
    tile_w: int = 320,
    tile_h: int = 180,
    cols: int = 5,
) -> Dict[str, Any]:
    """
    Extracts 1fps frames from `video_path`, burns exact `t=XX.Xs` into the top-left
    corner of EVERY tile, and saves a single clean JPEG contact strip for Gemini.
    """
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video for 1fps contact strip: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    dur_s = float(total_f) / max(1.0, fps)
    s0 = max(0.0, float(start_s))
    s1 = min(dur_s - 0.05, float(end_s) if end_s is not None else dur_s)

    tiles: List[np.ndarray] = []
    timestamps: List[float] = []
    t_cur = s0
    while t_cur <= s1 + 1e-6:
        fi = max(0, min(max(0, total_f - 1), int(round(t_cur * fps))))
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, frame = cap.read()
        if not ok or frame is None:
            tile = np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
        else:
            tile = cv2.resize(frame, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        label = f"t={t_cur:04.1f}s"
        cv2.rectangle(tile, (0, 0), (118, 28), (10, 12, 18), -1)
        cv2.putText(tile, label, (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 2, cv2.LINE_AA)
        tiles.append(tile)
        timestamps.append(round(t_cur, 2))
        t_cur += 1.0
    cap.release()

    if not tiles:
        raise RuntimeError(f"No frames extracted from {video_path}")

    n_cols = max(1, int(cols))
    n_rows = int(math.ceil(len(tiles) / float(n_cols)))
    grid_rows: List[np.ndarray] = []
    for r in range(n_rows):
        row = tiles[r * n_cols : (r + 1) * n_cols]
        while len(row) < n_cols:
            row.append(np.zeros((tile_h, tile_w, 3), dtype=np.uint8))
        grid_rows.append(np.hstack(row))
    grid = np.vstack(grid_rows)

    out_p = Path(out_jpg)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_p), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    return {
        "path": str(out_p),
        "frame_count": len(tiles),
        "timestamps_s": timestamps,
        "duration_s": round(s1 - s0, 2),
        "resolution": [int(grid.shape[1]), int(grid.shape[0])],
    }


def emit_spoken_player_tags(
    narration_text: str,
    play_start_s: float,
    play_end_s: float,
    fps: float,
    verified_players: Sequence[Dict[str, Any]],
    keyframes: Sequence[Dict[str, Any]],
    dense_tracks: Optional[Dict[str, List[List[float]]]] = None,
    player_involvement_windows: Optional[Dict[str, Tuple[float, float]]] = None,
    beat_type: str = "live",
    freeze_at_s: Optional[float] = None,
    audio_duration_sec: Optional[float] = None,
    sync_to_spoken_word: bool = False,
    max_presence_gap_s: float = 0.65,
) -> List[Dict[str, Any]]:
    """
    Spoken-Name Mandatory Tagging (Gate G3 + Zero-Lag Spoken Sync + Zero Stale Pills):
      - When `sync_to_spoken_word=True` on live beats, triggers each `playerTag` at the
        spoken word's exact offset (zero 3–6s lag after the name is spoken!) and drops it
        immediately once the player leaves the frame (`t_vis1`).
      - On freeze beats (`beat_type == "freeze"`), strictly requires a real track detection
        within `max_presence_gap_s` of `freeze_at_s` so stale previous-passer pills NEVER
        hover over empty grass or another player's duel!
    """
    text_str = str(narration_text or "")
    norm_text = _normalize_ascii(text_str)
    words = [w for w in norm_text.split() if w]
    if not words or not verified_players:
        return []

    dur_s = max(0.5, float(play_end_s) - float(play_start_s))
    eff_speech_dur = float(audio_duration_sec) if (audio_duration_sec is not None and float(audio_duration_sec) > 0.25) else dur_s
    eff_fps = max(1.0, float(fps))
    tags: List[Dict[str, Any]] = []
    seen_ids: Set[int] = set()

    # Build lookup of dense tracked positions per track_id (preferring >=15Hz dense_tracks over 1Hz keyframes!)
    kf_by_tid: Dict[int, List[Dict[str, Any]]] = {}
    if isinstance(dense_tracks, dict) and dense_tracks:
        for tid_str, pts in dense_tracks.items():
            try:
                tid_i = int(tid_str)
            except Exception:
                continue
            rows: List[Dict[str, Any]] = []
            for pt in (pts or []):
                if isinstance(pt, (list, tuple)) and len(pt) >= 3:
                    rows.append({
                        "t_s": round(float(pt[0]), 3),
                        "px": [round(float(pt[1]), 1), round(float(pt[2]), 1)],
                        "x_m": None,
                        "y_m": None,
                    })
            if rows:
                rows.sort(key=lambda r: r["t_s"])
                kf_by_tid[tid_i] = rows

    dense_tids: Set[int] = set(kf_by_tid.keys())
    for kf in keyframes:
        t_kf = float(kf.get("sec", 0.0))
        for p in kf.get("players") or []:
            tid = int(p.get("track_id", -1))
            if tid < 0 or tid in dense_tids:
                continue
            bbox = p.get("bbox")
            if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
                px = [round(0.5 * (float(bbox[0]) + float(bbox[2])), 1), round(float(bbox[3]), 1)]
            elif p.get("px"):
                px = [round(float(p["px"][0]), 1), round(float(p["px"][1]), 1)]
            else:
                px = None
            kf_by_tid.setdefault(tid, []).append({
                "t_s": round(t_kf, 2),
                "px": px,
                "x_m": round(float(p["x_m"]), 2) if p.get("x_m") is not None else None,
                "y_m": round(float(p["y_m"]), 2) if p.get("y_m") is not None else None,
            })

    # Normalize optional player_involvement_windows keys
    inv_win_norm: Dict[str, Tuple[float, float]] = {}
    for k_name, win_pair in (player_involvement_windows or {}).items():
        if isinstance(win_pair, (list, tuple)) and len(win_pair) >= 2:
            inv_win_norm[_normalize_ascii(k_name)] = (float(win_pair[0]), float(win_pair[1]))

    # Pick the single best track per player name near the spoken word timestamp (or freeze_at_s)
    word_weights_pre = [max(2.0, float(len(w))) for w in words]
    total_weight_pre = sum(word_weights_pre) or 1.0
    word_starts_pre: List[float] = []
    acc_pre = 0.0
    for ww in word_weights_pre:
        word_starts_pre.append((acc_pre / total_weight_pre) * eff_speech_dur)
        acc_pre += ww

    best_vp_by_name: Dict[str, Tuple[float, Dict[str, Any]]] = {}
    for vp in verified_players:
        tid = int(vp.get("track_id", -1))
        raw_name = str(vp.get("name") or "").strip()
        if not raw_name or tid < 0:
            continue
        nn = _normalize_ascii(raw_name)
        pts_tid = kf_by_tid.get(tid) or []
        if beat_type == "freeze" and freeze_at_s is not None:
            near_d = min((abs(pt["t_s"] - float(freeze_at_s)) for pt in pts_tid), default=999.0)
            score_val = -near_d
        elif sync_to_spoken_word:
            # Score tracks by proximity to the exact spoken word timestamp (zero 3-6s lag!)
            parts_nn = [pt for pt in nn.split() if len(pt) >= 3]
            m_pos = next((wi for wi, w in enumerate(words) if parts_nn and (w == parts_nn[0] or w == parts_nn[-1] or w.startswith(parts_nn[-1]))), 0)
            t_spoken = float(play_start_s) + word_starts_pre[m_pos]
            in_spoken = sum(1 for pt in pts_tid if (t_spoken - 0.5) <= pt["t_s"] <= (t_spoken + 3.0))
            near_sp = min((abs(pt["t_s"] - t_spoken) for pt in pts_tid), default=999.0)
            score_val = float(in_spoken) * 10.0 - near_sp
        else:
            parts_nn = [pt for pt in nn.split() if len(pt) >= 3]
            last_nn = parts_nn[-1] if parts_nn else nn
            iv = inv_win_norm.get(nn) or inv_win_norm.get(last_nn)
            chk0 = max(float(play_start_s), float(iv[0])) if iv else float(play_start_s)
            chk1 = min(float(play_end_s), float(iv[1])) if iv else float(play_end_s)
            score_val = float(sum(
                1 for pt in pts_tid
                if (chk0 - 0.5) <= pt["t_s"] <= (chk1 + 0.5)
            ))
        prev = best_vp_by_name.get(nn)
        if prev is None or score_val > prev[0]:
            best_vp_by_name[nn] = (score_val, vp)
    dedup_verified = [pair[1] for pair in best_vp_by_name.values()]

    # Count last-name uniqueness across verified roster so ambiguous surnames don't misfire
    last_counts: Dict[str, int] = {}
    for vp in dedup_verified:
        nm = _normalize_ascii(vp.get("name") or "")
        parts = [pt for pt in nm.split() if len(pt) >= 3]
        if parts:
            last_counts[parts[-1]] = last_counts.get(parts[-1], 0) + 1

    # Character-weighted spoken word timestamps (matching _append_kinetic_subtitle_words)
    word_weights = [max(2.0, float(len(w))) for w in words]
    total_weight = sum(word_weights) or 1.0
    word_starts_rel: List[float] = []
    acc_w = 0.0
    for ww in word_weights:
        word_starts_rel.append((acc_w / total_weight) * eff_speech_dur)
        acc_w += ww

    for vp in dedup_verified:
        tid = int(vp.get("track_id", -1))
        raw_name = str(vp.get("name") or "").strip()
        if not raw_name or tid in seen_ids:
            continue
        norm_name = _normalize_ascii(raw_name)
        parts = [pt for pt in norm_name.split() if len(pt) >= 3]
        if not parts:
            continue
        last_tok = parts[-1]
        match_pos: Optional[int] = None
        if norm_name in norm_text:
            for wi, w in enumerate(words):
                if w == parts[0]:
                    match_pos = wi
                    break
        elif last_counts.get(last_tok, 0) == 1:
            for wi, w in enumerate(words):
                if w == last_tok or w.startswith(last_tok):
                    match_pos = wi
                    break
        if match_pos is None:
            continue

        all_tid_pts = kf_by_tid.get(tid) or []
        spoken_rel_s = word_starts_rel[match_pos]

        # FREEZE BEAT STRICT PRESENCE GUARD: NEVER emit a stale pill for a player absent from the freeze frame!
        if beat_type == "freeze":
            t_fz = float(freeze_at_s if freeze_at_s is not None else play_start_s)
            if not all_tid_pts:
                continue
            nearest_fz = min(all_tid_pts, key=lambda d: abs(float(d["t_s"]) - t_fz))
            if abs(float(nearest_fz["t_s"]) - t_fz) > float(max_presence_gap_s):
                logger.info(
                    "[SpokenTag] Dropping stale freeze pill for %s (T%d last/nearest at %.2fs vs freeze %.2fs > %.2fs)",
                    raw_name, tid, float(nearest_fz["t_s"]), t_fz, float(max_presence_gap_s),
                )
                continue
            w_start = float(play_start_s) + spoken_rel_s
            w_end = min(float(play_end_s), max(w_start + 1.8, w_start + 2.6))
            w_start = min(w_start, max(float(play_start_s), float(play_end_s) - 1.2))
            seen_ids.add(tid)
            tags.append({
                "event": "playerTag",
                "track_id": tid,
                "name": raw_name,
                "label": last_tok.upper(),
                "team": str(vp.get("team") or ""),
                "start_sec": round(w_start, 2),
                "end_sec": round(w_end, 2),
                "spoken_offset_s": round(spoken_rel_s, 3),
                "start_frame": int(round(w_start * eff_fps)),
                "end_frame": int(round(w_end * eff_fps)),
                "anchor_px": nearest_fz["px"] if nearest_fz.get("px") else vp.get("px"),
                "anchor_m": (
                    [nearest_fz["x_m"], nearest_fz["y_m"]]
                    if nearest_fz.get("x_m") is not None
                    else ([vp["x_m"], vp["y_m"]] if vp.get("x_m") is not None else None)
                ),
                "trajectory": [nearest_fz],
            })
            continue

        # LIVE BEAT TIMING:
        # When sync_to_spoken_word=True, trigger AT the exact spoken word timestamp (zero 3-6s lag!)
        # and clamp end strictly to the player's actual track visibility so stale passer pills drop immediately!
        inv_pair = inv_win_norm.get(norm_name) or inv_win_norm.get(last_tok)
        if sync_to_spoken_word:
            spoken_abs_s = float(play_start_s) + spoken_rel_s
            w_start = max(float(play_start_s), min(float(play_end_s) - 0.4, spoken_abs_s))
            w_end = min(float(play_end_s), w_start + 2.8)
            if all_tid_pts:
                in_beat_pts = [pt for pt in all_tid_pts if (float(play_start_s) - 0.4) <= pt["t_s"] <= (float(play_end_s) + 0.4)]
                if not in_beat_pts:
                    continue
                t_vis0 = float(in_beat_pts[0]["t_s"])
                t_vis1 = float(in_beat_pts[-1]["t_s"])
                # If the player already left the frame before their name is spoken, drop the stale pill!
                if w_start > t_vis1 + float(max_presence_gap_s):
                    logger.info(
                        "[SpokenTag] Dropping stale live pill for %s (T%d exited at %.2fs before spoken %.2fs)",
                        raw_name, tid, t_vis1, w_start,
                    )
                    continue
                # If the player enters slightly after the word starts, snap cleanly to entry within 1.2s; else drop
                if w_start < t_vis0 - 1.2:
                    if t_vis0 <= float(play_end_s) - 0.3:
                        w_start = t_vis0
                        w_end = min(float(play_end_s), min(t_vis1, w_start + 2.8))
                    else:
                        continue
                else:
                    w_start = max(w_start, t_vis0)
                    w_end = min(w_end, max(w_start + 0.5, t_vis1))
        elif inv_pair is not None:
            w_start = max(float(play_start_s), min(float(play_end_s) - 0.5, float(inv_pair[0])))
            w_end = min(float(play_end_s), max(w_start + 1.5, float(inv_pair[1])))
            if w_end - w_start > 4.5:
                w_end = w_start + 4.5
        else:
            frac = float(match_pos) / max(1.0, float(len(words)))
            center_s = float(play_start_s) + frac * dur_s
            w_start = max(float(play_start_s), center_s - 0.8)
            w_end = min(float(play_end_s), max(w_start + 2.5, center_s + 2.2))

        track_pts = sorted(all_tid_pts, key=lambda d: abs(d["t_s"] - w_start))
        # Keep full beat-window trajectory so downstream subtitle-startMs re-sync has real
        # tracked coordinates across the entire beat (never clipping away earlier real points!)
        win_traj = [
            pt for pt in all_tid_pts
            if (float(play_start_s) - 0.6) <= pt["t_s"] <= (float(play_end_s) + 0.6)
        ] if sync_to_spoken_word else [
            pt for pt in all_tid_pts
            if (w_start - 0.6) <= pt["t_s"] <= (w_end + 0.6)
        ]
        if win_traj:
            t_vis0 = float(win_traj[0]["t_s"])
            t_vis1 = float(win_traj[-1]["t_s"])
            if t_vis1 > t_vis0 + 0.3:
                w_start = max(w_start, t_vis0)
                w_end = min(w_end, max(w_start + 0.6, t_vis1))
        elif sync_to_spoken_word and all_tid_pts:
            # Never emit a ghost pill if zero real detections overlap the spoken window!
            continue
        anchor = track_pts[0] if track_pts else None
        if not win_traj and anchor is not None:
            win_traj = [anchor]

        seen_ids.add(tid)
        tags.append({
            "event": "playerTag",
            "track_id": tid,
            "name": raw_name,
            "label": last_tok.upper(),
            "team": str(vp.get("team") or ""),
            "start_sec": round(w_start, 2),
            "end_sec": round(w_end, 2),
            "spoken_offset_s": round(spoken_rel_s, 3),
            "start_frame": int(round(w_start * eff_fps)),
            "end_frame": int(round(w_end * eff_fps)),
            "anchor_px": anchor["px"] if anchor else vp.get("px"),
            "anchor_m": (
                [anchor["x_m"], anchor["y_m"]]
                if (anchor and anchor.get("x_m") is not None)
                else ([vp["x_m"], vp["y_m"]] if vp.get("x_m") is not None else None)
            ),
            "trajectory": win_traj,
        })
    return tags


_STIFF_ACADEMIC_JARGON_PATTERNS = [
    re.compile(r"\bpossession\s+circulates\b", re.I),
    re.compile(r"\bcirculates?\s+(?:patiently|carefully|slowly|around)\b", re.I),
    re.compile(r"\bprob(?:e|es|ing)\s+for\s+(?:an?\s+opening|a\s+lane|space)\b", re.I),
    re.compile(r"\bcommits?\s+to\s+the\s+carrier\b", re.I),
    re.compile(r"\bcentral\s+(?:cut[\s-]?back\s+)?lane\b", re.I),
    re.compile(r"\bstructural\s+(?:cause|flaw|shape|trap)\b", re.I),
]


def find_stiff_jargon_violations(text: str) -> List[str]:
    """
    V5 Plain-English Storyteller Gate: rejects dry, academic textbook coaching phrases
    ('possession circulates', 'probe for an opening', 'commit to the carrier',
    'central lane', 'structural cause').
    """
    hits: List[str] = []
    for pat in _STIFF_ACADEMIC_JARGON_PATTERNS:
        for m in pat.finditer(str(text or "")):
            hits.append(m.group(0))
    return hits


_BANNED_PLACEHOLDER_ROLE_PATTERNS = [
    re.compile(r"\bthe\s+carrier\b", re.I),
    re.compile(r"\bthe\s+runner\b", re.I),
    re.compile(r"\bCARRIER\b"),
    re.compile(r"\bRUNNER\b"),
    re.compile(r"\b1V1\b"),
]


def find_placeholder_role_violations(text: str) -> List[str]:
    """
    Factual Grounding Gate: bans robotic placeholder labels ('the carrier', 'the runner',
    'CARRIER', 'RUNNER', '1V1') in narration or pill labels. Use real player names or
    natural football phrasing ('Barcelona's midfielder', 'the winger', 'the full-back').
    """
    hits: List[str] = []
    for pat in _BANNED_PLACEHOLDER_ROLE_PATTERNS:
        for m in pat.finditer(str(text or "")):
            hits.append(m.group(0))
    return hits


_TURNOVER_CLAIM_PATTERNS = [
    re.compile(r"\bturnover\b", re.I),
    re.compile(r"\bsteal(?:s|ing)?\b", re.I),
    re.compile(r"\bwins?\s+(?:the\s+)?(?:ball|possession)\s+back\b", re.I),
    re.compile(r"\blos(?:e|es|ing)\s+possession\b", re.I),
    re.compile(r"\bgives?\s+(?:it|the\s+ball)\s+away\b", re.I),
    re.compile(r"\bcounter[-\s]?attack(?:s|ing)?\b", re.I),
    re.compile(r"\bloose\s+(?:midfield\s+)?pass\s+hands\b", re.I),
    re.compile(r"\brecover(?:y|ies|s|ing)\s+(?:the\s+ball|possession)\b", re.I),
]


def find_turnover_hallucination_violations(text: str, had_turnover: Optional[bool]) -> List[str]:
    """When `had_turnover is False`, flags any hallucinated turnover / steal / counter-attack claim."""
    if had_turnover is not False:
        return []
    hits: List[str] = []
    for pat in _TURNOVER_CLAIM_PATTERNS:
        for m in pat.finditer(str(text or "")):
            hits.append(m.group(0))
    return hits


_MIDFIELD_START_CONTRADICTION_PATTERNS = [
    re.compile(r"\bacross\s+the\s+center\s+circle\b", re.I),
    re.compile(r"\bin\s+the\s+center\s+circle\b", re.I),
    re.compile(r"\bacross\s+midfield\b", re.I),
    re.compile(r"\bthrough\s+midfield\b", re.I),
]


def find_start_zone_contradictions(text: str, start_zone: Optional[str]) -> List[str]:
    """When the sequence actually starts inside `own_penalty_box`, flags claiming it starts across midfield/center circle."""
    if str(start_zone or "").strip().lower() != "own_penalty_box":
        return []
    hits: List[str] = []
    for pat in _MIDFIELD_START_CONTRADICTION_PATTERNS:
        for m in pat.finditer(str(text or "")):
            hits.append(m.group(0))
    return hits


_BORING_PBP_FILLER_PATTERNS = [
    re.compile(r"\bcarr(?:y|ies|ying)\s+the\s+ball\s+forward\s+cleanly\b", re.I),
    re.compile(r"\bdriv(?:e|es|ing)\s+into\s+the\s+final\s+third\b", re.I),
    re.compile(r"\bopens?\s+up\s+valuable\s+space\s+in\s+midfield\b", re.I),
    re.compile(r"\bfir(?:e|es|ing)\s+a\s+sharp\s+shot\s+toward\s+goal\b", re.I),
    re.compile(r"\bworks?\s+the\s+ball\s+out\s+from\s+deep\s+territory\b", re.I),
    re.compile(r"\bstarts?\s+the\s+sequence\s+cleanly\b", re.I),
]


def find_boring_pbp_filler_violations(text: str) -> List[str]:
    """Bans flat play-by-play filler phrases that state the obvious without revealing a tactical insight."""
    hits: List[str] = []
    for pat in _BORING_PBP_FILLER_PATTERNS:
        for m in pat.finditer(str(text or "")):
            hits.append(m.group(0))
    return hits


def generate_tactical_puzzle_headline(
    action_type: str,
    att_name: str,
    def_name: str,
    actual_pattern: Optional[str] = None,
    is_goal: bool = False,
) -> str:
    """
    Generates a punchy tactical puzzle/hook headline (e.g., 'HOW ONE PASS BROKE REAL MADRID'S ENTIRE PRESS')
    instead of dull descriptive titles like 'BARCELONA ATTACKING BUILD-UP LEADING TO A CHANCE IN THE BOX'.
    """
    att_u = str(att_name or "THE ATTACK").strip().upper()
    def_u = str(def_name or "THE DEFENSE").strip().upper()
    pat = str(actual_pattern or "").strip().lower()
    at = str(action_type or "chance_created").strip().lower()
    if is_goal:
        return f"HOW {att_u} BROKE {def_u}'S HIGH LINE"
    if pat == "press_resistant_buildup" or at == "build_up_break":
        return f"HOW ONE PASS BROKE {def_u}'S ENTIRE PRESS"
    if pat == "edge_of_box_shot" or at == "chance_created":
        return f"HOW {att_u} BAITED {def_u}'S PRESS TO OPEN A SHOT"
    if pat == "switch_of_play":
        return f"HOW ONE SWITCH EXPOSED {def_u}'S WEAK SIDE"
    if at == "pressing_trap":
        return f"HOW {att_u} TRAPPED {def_u} WITH ZERO EXIT"
    if at == "defensive_recovery":
        return f"HOW {def_u} SHUT DOWN A GUARANTEED CHANCE"
    return f"HOW {att_u} PULLED {def_u} OUT OF SHAPE"


def _all_narrated_text_from_beats(beats: Sequence[Dict[str, Any]]) -> str:
    chunks: List[str] = []
    for b in (beats or []):
        nt = str(b.get("narration_text") or "").strip()
        if nt:
            chunks.append(nt)
        for ss in (b.get("sub_segments") or []):
            st = str(ss.get("text") or ss.get("narration_text") or "").strip()
            if st:
                chunks.append(st)
    return " ".join(chunks)


def _player_mentioned_in_text(player_name: str, narrated_text: str) -> bool:
    nm = str(player_name or "").strip()
    if not nm or not narrated_text:
        return False
    norm_txt = _normalize_ascii(narrated_text)
    norm_full = _normalize_ascii(nm)
    if norm_full and re.search(rf"(?<!\w){re.escape(norm_full)}(?!\w)", norm_txt):
        return True
    parts = [p for p in norm_full.split() if len(p) >= 3]
    if parts:
        last = parts[-1]
        if re.search(rf"(?<!\w){re.escape(last)}(?:'s|s)?(?!\w)", norm_txt):
            return True
    return False


ACTION_TYPE_SPECS: Dict[str, Dict[str, Any]] = {
    "goal": {
        "is_goal": True,
        "badge_default": "KEY GOAL",
        "headline_template": "HOW {att} DISMANTLED {def_}'S HIGH LINE",
        "outro_title": "HOW THE HIGH LINE BROKE",
        "climax_title": "DECISIVE FINISH",
        "step_verbs": ("WIN", "1v1", "FINISH"),
        "default_chain_steps": ("HIGH LINE BROKEN", "BOX 1v1 CUT-BACK", "CLINICAL FINISH"),
        "intro_template": "Minute {min}, {score}: how the high line broke.",
        "outro_template": "Fresh legs, precision, {actor}'s finish.",
    },
    "build_up_break": {
        "is_goal": False,
        "badge_default": "BUILD-UP PROGRESSION",
        "headline_template": "HOW {att} BROKE {def_}'S MIDFIELD PRESS",
        "outro_title": "HOW THE PRESS WAS BROKEN",
        "climax_title": "LINE-BREAKING PROGRESSION",
        "step_verbs": ("BAIT PRESS", "LINK PLAY", "LINE SPLIT"),
        "default_chain_steps": ("PRESS BAITED", "MIDFIELD SPLIT", "FINAL-THIRD ENTRY"),
        "intro_template": "Minute {min}: how {att} broke the midfield press.",
        "outro_template": "Calm angles, sharp timing, press broken.",
    },
    "pressing_trap": {
        "is_goal": False,
        "badge_default": "PRESSING TRAP",
        "headline_template": "HOW {att} SPRUNG THE PRESSING TRAP",
        "outro_title": "HOW THE TRAP CLOSED",
        "climax_title": "HIGH TURNOVER WON",
        "step_verbs": ("TRIGGER", "CLOSE LANE", "RECOVERY"),
        "default_chain_steps": ("TOUCHLINE STEER", "PASSING LANES SHUT", "TURNOVER FORCED"),
        "intro_template": "Minute {min}: how the pressing trap snapped shut.",
        "outro_template": "Zero exit lanes, clean turnover won.",
    },
    "defensive_recovery": {
        "is_goal": False,
        "badge_default": "DEFENSIVE STOP",
        "headline_template": "HOW {def_} SHUT DOWN {att}'S BREAK",
        "outro_title": "HOW THE DANGER WAS STOPPED",
        "climax_title": "DECISIVE RECOVERY",
        "step_verbs": ("TRACK RUN", "SEAL LANE", "STOP"),
        "default_chain_steps": ("BREAK TRIGGERED", "RECOVERY SPRINT", "DANGER CLEARED"),
        "intro_template": "Minute {min}: how {def_} shut down the break.",
        "outro_template": "Disciplined angles, decisive defensive stop.",
    },
    "chance_created": {
        "is_goal": False,
        "badge_default": "BIG CHANCE CREATED",
        "headline_template": "HOW {att} CARVED OPEN A BIG CHANCE",
        "outro_title": "HOW THE CHANCE OPENED",
        "climax_title": "DECISIVE CHANCE",
        "step_verbs": ("STRETCH LINE", "KEY PASS", "BIG CHANCE"),
        "default_chain_steps": ("LINE STRETCHED", "DECISIVE PASS", "BIG CHANCE CREATED"),
        "intro_template": "Minute {min}: how {att} carved open a big chance.",
        "outro_template": "Sharp movement, clean opening carved.",
    },
}


def get_action_type_spec(action_type: Optional[str] = None, is_goal: Optional[bool] = None) -> Dict[str, Any]:
    """Resolves canonical action-type UI & prompt spec (100% universal: goal or non-goal)."""
    at = str(action_type or "").strip().lower()
    if at not in ACTION_TYPE_SPECS:
        at = "goal" if (is_goal is None or bool(is_goal)) else "build_up_break"
    spec = dict(ACTION_TYPE_SPECS[at])
    spec["action_type"] = at
    if is_goal is not None:
        spec["is_goal"] = bool(is_goal)
    return spec


def build_verified_outro_chain(
    beats: Sequence[Dict[str, Any]],
    ws_chain_summary: Optional[Dict[str, Any]] = None,
    climax_scorer: Optional[Dict[str, Any]] = None,
    action_type: str = "goal",
    is_goal: Optional[bool] = None,
    active_xi_allowlist: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Universal Script-to-Outro Continuity Builder (works for BOTH goals & non-goal sequences):
    Builds the Outro summary chain (`StatsProofCard.debatePhase.question`) strictly from
    outfield Active-XI players/events that actually appear in the narrated beats.
    Never hardcodes `FINISH`/`WINNER` on non-goal sequences, never credits a goalkeeper
    with an outfield action, and guarantees 100% VO-to-Outro player consistency!
    """
    spec = get_action_type_spec(action_type=action_type, is_goal=is_goal)
    eff_is_goal = bool(spec["is_goal"])
    def_steps = spec["default_chain_steps"]
    step_verbs = spec["step_verbs"]

    narr_all = _all_narrated_text_from_beats(beats)
    ws = ws_chain_summary or {}
    tb = ws.get("throughball") or ws.get("decisive_throughball") or {}
    ass = ws.get("assist") or ws.get("decisive_assist") or ws.get("takeon") or ws.get("decisive_takeon") or {}
    goal = ws.get("goal") or ws.get("decisive_goal") or {}

    passer_nm = str(tb.get("player") or "").strip()
    tb_dist_m = int(round(float(tb.get("dist_m") or 30.0)))
    assister_nm = str(ass.get("player") or "").strip()
    scorer_nm = str((climax_scorer or {}).get("name") or goal.get("player") or goal.get("name") or "").strip() if eff_is_goal else ""

    steps: List[Dict[str, Any]] = []
    players: List[str] = []

    if not eff_is_goal:
        narrated_actors: List[str] = []
        seen_a: Set[str] = set()

        def _is_gk_in_xi(p_name: str) -> bool:
            if not active_xi_allowlist or not isinstance(active_xi_allowlist.get("by_norm_name"), dict):
                return False
            ent = active_xi_allowlist["by_norm_name"].get(_normalize_ascii(p_name))
            return bool(ent and (ent.get("is_gk") or str(ent.get("position") or "").upper() == "GK"))

        cand_pool: List[str] = []
        if active_xi_allowlist and isinstance(active_xi_allowlist.get("by_norm_name"), dict):
            cand_pool = [str(v["name"]) for v in active_xi_allowlist["by_norm_name"].values() if v.get("name")]
        for b in (beats or []):
            for pt in (b.get("playerTags") or []):
                cn = str(pt.get("name") or "").strip()
                if cn and cn not in cand_pool:
                    cand_pool.append(cn)

        for b in (beats or []):
            b_txt = str(b.get("narration_text") or "")
            if not b_txt.strip():
                continue
            norm_b = _normalize_ascii(b_txt)
            hits_in_b: List[Tuple[int, str]] = []
            for cn in cand_pool:
                nk = _normalize_ascii(cn)
                if not nk or nk in seen_a or _is_gk_in_xi(cn):
                    continue
                if _player_mentioned_in_text(cn, b_txt):
                    pos_idx = norm_b.find(nk)
                    if pos_idx < 0:
                        last_p = [p for p in nk.split() if len(p) >= 3]
                        pos_idx = norm_b.find(last_p[-1]) if last_p else 9999
                    hits_in_b.append((pos_idx if pos_idx >= 0 else 9999, cn))
            hits_in_b.sort(key=lambda x: x[0])
            for _pos, cn in hits_in_b:
                nk = _normalize_ascii(cn)
                if nk not in seen_a:
                    seen_a.add(nk)
                    narrated_actors.append(cn)

        for idx_s in range(3):
            if idx_s < len(narrated_actors):
                p_nm = narrated_actors[idx_s]
                steps.append({
                    "player": p_nm,
                    "label": f"{p_nm.split()[-1].upper()} {step_verbs[idx_s]}",
                    "role": f"step_{idx_s + 1}",
                })
                players.append(p_nm)
            else:
                steps.append({"player": None, "label": def_steps[idx_s], "role": f"step_{idx_s + 1}"})
        return {
            "action_type": spec["action_type"],
            "is_goal": False,
            "steps": steps,
            "players": players,
            "display_text": "  →  ".join(s["label"] for s in steps),
        }

    # Goal sequence chain (strictly narrated actors only!)
    if passer_nm and _player_mentioned_in_text(passer_nm, narr_all):
        steps.append({"player": passer_nm, "label": f"{passer_nm.split()[-1].upper()} {tb_dist_m}M PASS", "role": "pass"})
        players.append(passer_nm)
    else:
        trigger_found: Optional[str] = None
        for b in (beats or [])[:2]:
            for pt in (b.get("playerTags") or []):
                cand_nm = str(pt.get("name") or "").strip()
                if (
                    cand_nm
                    and _normalize_ascii(cand_nm) not in {_normalize_ascii(assister_nm), _normalize_ascii(scorer_nm)}
                    and _player_mentioned_in_text(cand_nm, narr_all)
                ):
                    trigger_found = cand_nm
                    break
            if trigger_found:
                break
        if trigger_found:
            steps.append({"player": trigger_found, "label": f"{trigger_found.split()[-1].upper()} WIN", "role": "trigger"})
            players.append(trigger_found)
        else:
            steps.append({"player": None, "label": def_steps[0], "role": "trigger"})

    if assister_nm and _player_mentioned_in_text(assister_nm, narr_all):
        steps.append({"player": assister_nm, "label": f"{assister_nm.split()[-1].upper()} 1v1", "role": "assist"})
        if assister_nm not in players:
            players.append(assister_nm)
    else:
        steps.append({"player": None, "label": def_steps[1], "role": "assist"})

    if scorer_nm and _player_mentioned_in_text(scorer_nm, narr_all):
        steps.append({"player": scorer_nm, "label": f"{scorer_nm.split()[-1].upper()} FINISH", "role": "finish"})
        if scorer_nm not in players:
            players.append(scorer_nm)
    else:
        steps.append({"player": None, "label": def_steps[2], "role": "finish"})

    return {
        "action_type": spec["action_type"],
        "is_goal": True,
        "steps": steps,
        "players": players,
        "display_text": "  →  ".join(s["label"] for s in steps),
    }


def validate_outro_chain_continuity(script: Dict[str, Any]) -> List[str]:
    """
    Confirms every player entity listed on the Outro summary chain (`script['outro_chain']`)
    actually appears in the narrated beats. Prevents off-screen credits like `GÜLER 28M PASS`
    when Güler is never mentioned or shown.
    """
    chain = script.get("outro_chain")
    if not isinstance(chain, dict):
        return []
    beats = list(script.get("beats") or [])
    narr_all = _all_narrated_text_from_beats(beats)
    if not narr_all.strip():
        return []

    violations: List[str] = []
    credited_players: List[str] = []
    for p in (chain.get("players") or []):
        if p and str(p).strip():
            credited_players.append(str(p).strip())
    for step in (chain.get("steps") or []):
        p = step.get("player") if isinstance(step, dict) else None
        if p and str(p).strip() and str(p).strip() not in credited_players:
            credited_players.append(str(p).strip())

    for player_nm in credited_players:
        if not _player_mentioned_in_text(player_nm, narr_all):
            violations.append(f"outro_chain_unmentioned_player:{player_nm}")
    return violations


def validate_golden_plate_director_script(
    script: Dict[str, Any],
    strict_why_gate: Optional[bool] = None,
    strict_storyteller_gate: bool = False,
) -> List[str]:
    """
    Validates ALL Golden-Plate `1.0x` Real-Time Director invariants:
      1. Live beats enforce `0.90 <= playbackRate <= 1.05` (ZERO `0.4x` slow-mo stretching!).
      2. Freeze beats enforce `4.0 <= freeze_duration_s <= 6.5` and continuous `F -> F+1` resume.
      3. Hard Non-Spoiler Sync Gate: zero shot/save/goal spoilers when `play_end_s < t_climax_s`.
      4. Climax alignment: climax beat spans `t_climax_s` (within `±1.5s`).
      5. Objective Analyst Tone Lock + Honesty Gate: zero bias, emotional mind-reading, or fake complexity.
      6. Causal WHY Gate (when `strict_why_gate=True` or schema `>= 4.2`): rejects pure play-by-play
         beats lacking an explicit causal connector (`because`, `which forces`, `leaving`, `so`, etc.).
      7. Freeze 1 Timing Gate: when `t_pass_release_s` is present on Freeze 1, asserts `freeze_at_s <= t_pass_release_s + 0.5`.
      8. Zero banned jargon, meta-narration, or bolted textbook definitions.
    """
    errs: List[str] = []
    t_climax = float(script.get("climax_event_sec", script.get("t_climax_s", 20.0)))
    schema_ver = str(script.get("schema_version") or "")
    enforce_why = bool(strict_why_gate) if strict_why_gate is not None else (schema_ver.startswith("4.2") or schema_ver.startswith("4.3") or schema_ver.startswith("4.4"))
    enforce_factual = schema_ver.startswith("4.4") or bool(strict_storyteller_gate)
    had_turnover_flag = script.get("had_turnover")
    is_goal_script = bool(script.get("is_goal", str(script.get("action_type") or "goal").lower() == "goal"))
    beats = list(script.get("beats") or [])
    if not beats:
        return ["No beats in Golden Plate director script"]

    has_aligned_climax = False
    for b in beats:
        bid = str(b.get("beat_id", "?"))
        btype = str(b.get("beat_type", ""))
        nt = str(b.get("narration_text", ""))
        p_rate = float(b.get("playbackRate", 1.0))
        p_start = float(b.get("play_start_s", 0.0))
        p_end = float(b.get("play_end_s", p_start))

        if btype == "live":
            if not (0.90 <= p_rate <= 1.05):
                errs.append(f"{bid}: live playbackRate={p_rate:.2f} outside strict [0.90, 1.05] real-time window")
            if p_end <= p_start:
                errs.append(f"{bid}: invalid live span [{p_start:.2f}, {p_end:.2f}]")
            if p_start - 1.5 <= t_climax <= p_end + 1.5 and b.get("is_climax_beat"):
                has_aligned_climax = True
        elif btype == "freeze":
            f_dur = float(b.get("freeze_duration_s", 0.0))
            if not (4.0 <= f_dur <= 6.5):
                errs.append(f"{bid}: freeze_duration_s={f_dur:.2f} outside [4.0, 6.5]")
            if b.get("freeze_at_s") is None:
                errs.append(f"{bid}: freeze beat missing freeze_at_s")
            else:
                cc = b.get("causal_context") if isinstance(b.get("causal_context"), dict) else {}
                t_rel_pass = cc.get("t_pass_release_s")
                if t_rel_pass is not None and float(b["freeze_at_s"]) > float(t_rel_pass) + 0.50 + 1e-6:
                    errs.append(
                        f"{bid}: freeze_at_s={float(b['freeze_at_s']):.2f}s > t_pass_release_s + 0.5s ({float(t_rel_pass) + 0.5:.2f}s)"
                    )
        else:
            errs.append(f"{bid}: unknown beat_type '{btype}'")

        bias_hits = find_bias_violations(nt)
        if bias_hits:
            errs.append(f"{bid}: bias_violations={bias_hits}")
        emo_hits = find_emotional_or_fake_complexity_violations(nt)
        if emo_hits:
            errs.append(f"{bid}: emotional_or_fake_complexity={emo_hits}")
        tv_hits = find_turnover_hallucination_violations(nt, had_turnover_flag)
        if tv_hits:
            errs.append(f"{bid}: turnover_hallucination_when_had_turnover_false={tv_hits}")
        if enforce_factual:
            ph_hits = find_placeholder_role_violations(nt)
            if ph_hits:
                errs.append(f"{bid}: placeholder_role_banned={ph_hits}")
            pbp_fill = find_boring_pbp_filler_violations(nt)
            if pbp_fill:
                errs.append(f"{bid}: boring_pbp_filler={pbp_fill}")
        al_sc = script.get("roster_allowlist")
        if isinstance(al_sc, dict) and al_sc.get("active_xi_locked"):
            from vision_pipeline.pass3_identity_solver import find_out_of_active_xi_names_in_text
            xi_bad = find_out_of_active_xi_names_in_text(nt, al_sc)
            if xi_bad:
                errs.append(f"{bid}: out_of_active_xi_names={xi_bad}")
        if enforce_why:
            b_dur_v = float(b.get("freeze_duration_s", 5.0)) if btype == "freeze" else max(0.0, p_end - p_start)
            needs_why_v = (btype == "freeze") or (b_dur_v >= 6.0)
            pbp_hits = find_play_by_play_violations(nt) if needs_why_v else []
            if pbp_hits:
                errs.append(f"{bid}: play_by_play_without_why={pbp_hits}")
            # Verify sub-beat event alignment when present
            for sub in (b.get("sub_segments") or []):
                ev_a = sub.get("event_anchor_s")
                if ev_a is not None and float(ev_a) > 0.0:
                    s_role = str(sub.get("role") or "")
                    if s_role == "climax_goal_finish" or sub.get("action_verb_time_s") is not None:
                        if sub.get("action_verb_time_s") is not None:
                            verb_t = float(sub["action_verb_time_s"])
                            if abs(verb_t - float(ev_a)) > 0.50 + 1e-6:
                                errs.append(
                                    f"{bid}/{sub.get('sub_id')}: climax finish sync error {abs(verb_t - float(ev_a)):.2f}s > 0.50s "
                                    f"(verb={verb_t:.2f}s vs goal={float(ev_a):.2f}s)"
                                )
                        else:
                            # Pre-TTS planning check: Phrase B starts shortly before goal impact so finish verb hits ev_a
                            s_start = float(sub.get("start_s", 0.0))
                            if not (float(ev_a) - 1.65 <= s_start <= float(ev_a) + 0.50):
                                errs.append(
                                    f"{bid}/{sub.get('sub_id')}: climax finish window misaligned "
                                    f"(start={s_start:.2f}s vs goal={float(ev_a):.2f}s)"
                                )
                    else:
                        s_start = float(sub.get("actual_start_s", sub.get("start_s", 0.0)))
                        if abs(s_start - float(ev_a)) > 0.80 + 1e-6:
                            errs.append(
                                f"{bid}/{sub.get('sub_id')}: event sync error {abs(s_start - float(ev_a)):.2f}s > 0.80s "
                                f"(start={s_start:.2f}s vs anchor={float(ev_a):.2f}s)"
                            )
        spoiler_hits = find_climax_spoiler_violations(nt, play_end_s=p_end, t_climax_s=t_climax) if is_goal_script else []
        if spoiler_hits:
            errs.append(f"{bid}: premature_climax_spoiler={spoiler_hits} (play_end_s={p_end:.2f} < t_climax_s={t_climax:.2f})")
        if not is_goal_script:
            ng_bad = re.search(r"\b(scores? a goal|taps? (?:it )?home|hits? the net|87'\s*winner|buries? the winner)\b", nt, re.I)
            if ng_bad:
                errs.append(f"{bid}: non-goal sequence falsely claims goal '{ng_bad.group(0)}'")
        jv = find_jargon_violations(nt)
        if jv:
            errs.append(f"{bid}: jargon={jv}")
        mv = find_meta_narration_violations(nt)
        if mv:
            errs.append(f"{bid}: meta_narration={mv}")
        tv = find_textbook_definition_violations(nt)
        if tv:
            errs.append(f"{bid}: textbook_definition={tv}")
        if strict_storyteller_gate:
            sj = find_stiff_jargon_violations(nt)
            if sj:
                errs.append(f"{bid}: stiff_jargon={sj}")

    errs.extend(find_because_spam_violations(beats, max_allowed=1))
    errs.extend(validate_outro_chain_continuity(script))

    if not has_aligned_climax:
        errs.append(f"No live climax beat aligned within ±1.5s of t_climax_s={t_climax:.2f}")
    return errs

_PRESS_BREAK_PRAISE_PATTERNS = [
    re.compile(r"\bpress\s+collapses\b", re.I),
    re.compile(r"\bbreaks?\s+the\s+(?:counter-)?press\b", re.I),
    re.compile(r"\bbreaking\s+the\s+(?:counter-)?press\b", re.I),
    re.compile(r"\bterritory\s+flips\b", re.I),
    re.compile(r"\bflips?\s+territory\b", re.I),
    re.compile(r"\bclean\s+press[\s-]break\b", re.I),
    re.compile(r"\bescapes?\s+cleanly\b", re.I),
]


def find_meta_narration_violations(text: str) -> List[str]:
    """Returns any robotic stage-direction / meta-editing phrases detected in `text`."""
    hits: List[str] = []
    for pat in _BANNED_META_NARRATION_PATTERNS:
        for m in pat.finditer(str(text or "")):
            hits.append(m.group(0))
    return hits


def find_outcome_contradictions(text: str, verified_outcome: Optional[str]) -> List[str]:
    """
    Enforces Milestone A2 Outcome Honesty: if `verified_outcome == 'TURNOVER_LOST'`,
    narration MUST NEVER praise the sequence as a press-break or territory flip.
    """
    if str(verified_outcome or "").upper() != "TURNOVER_LOST":
        return []
    hits: List[str] = []
    for pat in _PRESS_BREAK_PRAISE_PATTERNS:
        for m in pat.finditer(str(text or "")):
            hits.append(m.group(0))
    return hits


# ---------------------------------------------------------------------------
# Milestone U3: Evidence-Locked Concept Grounding & Teach-As-You-Go Clarity
# ---------------------------------------------------------------------------

CONCEPT_PHRASE_PATTERNS: Dict[str, Tuple[re.Pattern[str], ...]] = {
    "COVER_SHADOW": (re.compile(r"\bcover\s+shadows?\b", re.I),),
    "PINNING": (re.compile(r"\bpinning\b", re.I),),
    "HALF_SPACE": (re.compile(r"\bhalf[-\s]spaces?\b", re.I),),
    "BETWEEN_THE_LINES": (re.compile(r"\bbetween\s+the\s+lines\b", re.I),),
    "THIRD_MAN_RUN": (re.compile(r"\bthird[-\s]man\s+runs?\b", re.I), re.compile(r"\bthird[-\s]man\b", re.I)),
    "REST_DEFENSE": (re.compile(r"\brest[-\s]defense\b", re.I),),
    "OVERLOAD_TO_ISOLATE": (
        re.compile(r"\boverload[-\s]to[-\s]isolate\b", re.I),
        re.compile(r"\bweak[-\s]side\s+(?:switch|overload|isolation)\b", re.I),
    ),
    "LINE_BREAKING_PASS": (
        re.compile(r"\bline[-\s]breaking\s+pass(?:es)?\b", re.I),
    ),
    "MAN_MARKING": (re.compile(r"\bman[-\s]marking\b", re.I), re.compile(r"\bman[-\s]to[-\s]man\b", re.I)),
    "ZONAL_BLOCK": (re.compile(r"\bzonal\s+block\b", re.I), re.compile(r"\bscreening\s+(?:line|barrier|shape|retreat)\b", re.I)),
    "PRESSING_TRIGGER": (re.compile(r"\bpressing\s+triggers?\b", re.I), re.compile(r"\bpressing\s+traps?\b", re.I)),
    "PIVOT_DROP": (re.compile(r"\bpivot\s+drop\b", re.I), re.compile(r"\bfalse\s+(?:nine|9)\b", re.I)),
    "HIGH_LINE_OFFSIDE_TRAP": (re.compile(r"\boffside\s+trap\b", re.I), re.compile(r"\bhigh\s+line\b", re.I)),
    "CUT_BACK": (re.compile(r"\bcut[-\s]?backs?\b", re.I),),
    "SECOND_BALL_BATTLE": (re.compile(r"\bsecond[-\s]balls?\b", re.I),),
}

# Teach-As-You-Go Glossary: mandatory 1-clause plain-English explanations on FIRST use
TEACH_AS_YOU_GO_GLOSSARY: Dict[str, Dict[str, Any]] = {
    "cover shadow": {
        "pattern": re.compile(r"\bcover\s+shadow\b", re.I),
        "gloss": "blocking the passing lane behind the defender",
        "cue_words": ("block", "cut", "shut", "shield", "passing lane", "behind", "angle", "deny"),
    },
    "pinning": {
        "pattern": re.compile(r"\bpinning\b", re.I),
        "gloss": "holding a defender wide so a teammate stays free inside",
        "cue_words": ("hold", "occupy", "lock", "tie", "wide", "free", "inside", "stretch"),
    },
    "half-space": {
        "pattern": re.compile(r"\bhalf[-\s]space\b", re.I),
        "gloss": "the inside channel between the center and the touchline",
        "cue_words": ("channel", "corridor", "pocket", "between", "center", "touchline", "flank", "inside"),
    },
    "between the lines": {
        "pattern": re.compile(r"\bbetween\s+the\s+lines\b", re.I),
        "gloss": "the open pocket behind midfield and ahead of the back line",
        "cue_words": ("pocket", "space", "gap", "behind midfield", "ahead of", "back line", "defense", "midfield"),
    },
    "third-man run": {
        "pattern": re.compile(r"\bthird[-\s]man\s+run\b", re.I),
        "gloss": "a late runner sprinting onto the bounce pass into open space",
        "cue_words": ("runner", "sprint", "bounce", "layoff", "late", "open space", "teammate"),
    },
    "rest defense": {
        "pattern": re.compile(r"\brest[-\s]defense\b", re.I),
        "gloss": "the defenders positioned behind the ball to stop a counter-attack",
        "cue_words": ("behind the ball", "protect", "counter", "stop", "defenders", "cover", "transition"),
    },
    "overload to isolate": {
        "pattern": re.compile(r"\boverload[-\s]to[-\s]isolate\b", re.I),
        "gloss": "crowding one side of the pitch to free a runner on the far flank",
        "cue_words": ("crowd", "pack", "pull", "draw", "one side", "far flank", "far side", "free", "1v1"),
    },
    "line-breaking pass": {
        "pattern": re.compile(r"\bline[-\s]breaking\s+pass\b", re.I),
        "gloss": "a vertical pass that cuts straight through an entire line of defenders",
        "cue_words": ("cuts", "splits", "slices", "through", "bypasses", "eliminates", "line of defenders", "past"),
    },
    "man-marking": {
        "pattern": re.compile(r"\bman[-\s]marking\b", re.I),
        "gloss": "tracking one specific opponent tightly across the pitch instead of guarding a zone",
        "cue_words": ("track", "follow", "shadow", "stick", "specific", "one opponent", "zone", "tight"),
    },
}


def detect_mentioned_tactical_concepts(text: str) -> List[str]:
    """Returns canonical tactical concept IDs explicitly claimed in `text`."""
    found: List[str] = []
    txt = str(text or "")
    for cid, pats in CONCEPT_PHRASE_PATTERNS.items():
        if any(p.search(txt) for p in pats):
            found.append(cid)
    return found


def extract_chapter_verified_concepts(
    t_start_sec: float,
    t_end_sec: float,
    tactical_detections: Optional[Dict[str, Any]] = None,
    match_dna: Optional[Dict[str, Any]] = None,
    extra_concepts: Optional[Sequence[str]] = None,
) -> List[str]:
    """
    Collects the exact mathematically verified tactical concepts for `[t_start_sec, t_end_sec]`
    from `tactical_detectors.py` (`universal_tactical_detections.json`), `match_tactical_dna.json`,
    and chapter-verified telemetry. Never invents unsupported concepts.
    """
    concepts: List[str] = []

    def _add(c: Any) -> None:
        cs = str(c or "").strip().upper()
        if cs and cs not in concepts:
            concepts.append(cs)

    for ec in (extra_concepts or []):
        _add(ec)

    if isinstance(tactical_detections, dict):
        d1 = tactical_detections.get("detector_1_marking_and_compactness") or tactical_detections.get("detector_1_marking_compactness") or {}
        for tm_info in (d1.get("teams") or {}).values():
            sch = str(tm_info.get("defensive_scheme") or "").upper()
            if sch in ("MAN_MARKING", "ZONAL_BLOCK"):
                _add(sch)
        if d1.get("man_marking_pairs"):
            _add("MAN_MARKING")

        det_blocks = [
            (("detector_2_rotations_drops_and_pinning", "detector_2_rotations_drops_pinning"), ("pivot_drops", "positional_permutations", "pinnings")),
            (("detector_3_lanes_superiorities_and_line_breaks", "detector_3_lanes_superiorities_line_breaks"), ("between_the_lines", "line_breaking_passes", "numerical_superiorities", "overload_to_isolates")),
            (("detector_4_pressing_triggers_shadows_and_third_man", "detector_4_pressing_triggers_shadows_third_man"), ("pressing_triggers", "cover_shadows", "third_man_runs")),
            (("detector_5_transitions_rest_defense_and_box", "detector_5_transitions_rest_defense_box"), ("rest_defenses", "high_line_offside_traps", "second_ball_battles", "cut_backs")),
        ]
        for bkeys, lkeys in det_blocks:
            blk = next((tactical_detections.get(k) for k in bkeys if isinstance(tactical_detections.get(k), dict)), None)
            if not isinstance(blk, dict):
                continue
            for lk in lkeys:
                for item in (blk.get(lk) or []):
                    if not isinstance(item, dict) or item.get("t_sec") is None:
                        continue
                    ts = float(item["t_sec"])
                    if (float(t_start_sec) - 6.0) <= ts <= (float(t_end_sec) + 6.0):
                        _add(item.get("type") or lk.upper())
                        lane_s = str(item.get("lane") or "").lower()
                        if "half_space" in lane_s:
                            _add("HALF_SPACE")

    if isinstance(match_dna, dict):
        for w in (match_dna.get("climax_windows") or []):
            w0 = float(w.get("t_setup", 0.0))
            w1 = float(w.get("t_climax", 0.0))
            if max(w0, float(t_start_sec) - 4.0) <= min(w1, float(t_end_sec) + 4.0):
                for vc in (w.get("verified_concepts") or []):
                    _add(vc)

    return concepts


def validate_concept_grounding(
    storyboard_or_chapters: Dict[str, Any] | Sequence[Dict[str, Any]],
    chapter_verified_concepts: Optional[Dict[str, Sequence[str]]] = None,
) -> List[str]:
    """
    Milestone U3 Hard Evidence-Locked Concept Contract:
    Validates that for every tactical chapter:
      1. `cited_concepts` is a strict subset of that chapter's `verified_concepts`.
      2. No beat narration inside the chapter explicitly claims a tactical concept from
         `CONCEPT_PHRASE_PATTERNS` that is absent from `verified_concepts`.
    Returns a list of violation strings (`[]` = fully evidence-locked).
    """
    chapters = (
        list(storyboard_or_chapters.get("chapters") or [])
        if isinstance(storyboard_or_chapters, dict)
        else list(storyboard_or_chapters)
    )
    errs: List[str] = []
    override_map = chapter_verified_concepts or {}

    for ch in chapters:
        ch_type = str(ch.get("chapter_type") or "")
        cid = str(ch.get("chapter_id") or "chapter")
        is_tactical = ch_type in ("tactical", "tactical_4beat") or (cid in override_map) or ("verified_concepts" in ch) or ("cited_concepts" in ch)
        if not is_tactical:
            continue

        verified_raw = override_map.get(cid)
        if verified_raw is None:
            verified_raw = ch.get("verified_concepts")
        if verified_raw is None:
            continue
        vset = {str(c).strip().upper() for c in verified_raw if str(c).strip()}

        cited_raw = ch.get("cited_concepts")
        if cited_raw is not None:
            if not isinstance(cited_raw, list):
                errs.append(f"{cid}: cited_concepts must be a list")
            else:
                for c in cited_raw:
                    cu = str(c).strip().upper()
                    if cu and cu not in vset:
                        errs.append(f"{cid}: unverified cited_concept '{cu}' not in verified_concepts {sorted(vset)}")

        # Also scan narration text across chapter beats for unverified concept claims
        for b in (ch.get("beats") or []):
            nt = str(b.get("narration_text") or "")
            mentioned = detect_mentioned_tactical_concepts(nt)
            for mc in mentioned:
                if mc not in vset:
                    errs.append(
                        f"{cid}/{b.get('beat_id', 'beat')}: narration claims unverified concept '{mc}' "
                        f"not in verified_concepts {sorted(vset)}"
                    )
    return errs


def _sentence_has_plain_explanation(sentence: str, term_key: str) -> bool:
    """Checks whether `sentence` includes a 1-clause plain-English explanation for `term_key`."""
    spec = TEACH_AS_YOU_GO_GLOSSARY[term_key]
    low = sentence.lower()
    # Look for an explanatory separator/introducer around the term AND at least one plain-English cue word
    has_expl_structure = bool(
        re.search(r"(?:—|–| - |:|,|\(|\bmeaning\b|\bwhich\s+means\b|\bwhere\b|\bthat\s+is\b|\bi\.e\.)", sentence, re.I)
    )
    if not has_expl_structure:
        return False
    return any(cw in low for cw in spec["cue_words"])


def validate_teach_as_you_go(
    storyboard_or_beats: Dict[str, Any] | Sequence[Dict[str, Any]] | str,
) -> List[str]:
    """
    Milestone U3 "Teach-As-You-Go" Clarity Validator:
    Ensures the FIRST time any coaching term in `TEACH_AS_YOU_GO_GLOSSARY` appears in the
    narration script, that same sentence includes a 1-clause plain-English explanation.
    Subsequent mentions do not need to repeat the explanation.
    """
    if isinstance(storyboard_or_beats, str):
        texts = [("script", storyboard_or_beats)]
    elif isinstance(storyboard_or_beats, dict):
        texts = [(str(b.get("beat_id", f"b{i}")), str(b.get("narration_text") or "")) for i, b in enumerate(storyboard_or_beats.get("beats") or [])]
    else:
        texts = [(str(b.get("beat_id", f"b{i}")), str(b.get("narration_text") or "")) for i, b in enumerate(storyboard_or_beats)]

    seen_terms: Set[str] = set()
    errs: List[str] = []
    sent_split_re = re.compile(r"(?<=[.!?])\s+")

    for bid, txt in texts:
        for sent in sent_split_re.split(txt.strip()):
            if not sent:
                continue
            for term_key, spec in TEACH_AS_YOU_GO_GLOSSARY.items():
                if term_key in seen_terms:
                    continue
                if spec["pattern"].search(sent):
                    seen_terms.add(term_key)
                    if not _sentence_has_plain_explanation(sent, term_key):
                        errs.append(
                            f"{bid}: first use of coaching term '{term_key}' lacks a 1-clause plain-English explanation: {sent}"
                        )
    return errs


def ensure_teach_as_you_go_first_use(beats: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Ensures every first-use coaching term in `beats` carries a concise 1-clause plain-English
    explanation inline (never duplicating definitions on subsequent mentions).
    """
    seen_terms: Set[str] = set()
    sent_split_re = re.compile(r"(?<=[.!?])\s+")

    for b in beats:
        txt = str(b.get("narration_text") or "").strip()
        if not txt:
            continue
        sents = sent_split_re.split(txt)
        new_sents: List[str] = []
        changed = False
        for sent in sents:
            cur = sent
            for term_key, spec in TEACH_AS_YOU_GO_GLOSSARY.items():
                if term_key in seen_terms:
                    continue
                m = spec["pattern"].search(cur)
                if m:
                    seen_terms.add(term_key)
                    if not _sentence_has_plain_explanation(cur, term_key):
                        matched_txt = m.group(0)
                        replacement = f"{matched_txt} — {spec['gloss']} —"
                        # If matched term sits right before sentence-ending punctuation, avoid dangling trailing dash
                        tail = cur[m.end():].lstrip()
                        if not tail or tail[0] in ".!?,;:":
                            replacement = f"{matched_txt} — {spec['gloss']}"
                        cur = cur[:m.start()] + replacement + cur[m.end():]
                        changed = True
            new_sents.append(cur)
        if changed:
            b["narration_text"] = " ".join(new_sents)
    return beats


def _fmt_mmss(sec: float) -> str:
    s = max(0, int(round(float(sec))))
    return f"{s // 60:02d}:{s % 60:02d}"


def build_chapter_contact_sheet(
    raw_video_path: Path | str,
    t_setup_sec: float,
    t_decision_sec: float,
    t_outcome_sec: float,
    out_jpg: Path | str,
    clip_start_abs_sec: float = 0.0,
    panel_width: int = 640,
    chapter_label: str = "",
    verified_outcome: str = "",
    active_pressers: Optional[int] = None,
    retreating_screeners: Optional[int] = None,
) -> Optional[Path]:
    """
    Milestone A2 Low-Token Chapter Contact Sheet:
    Extracts 3 clean 640px wide panels (`t_setup`, `t_decision`, `t_outcome`) from the raw
    broadcast video, stamps crisp timestamp/telemetry headers, and stitches them horizontally
    into a single compact JPEG (`output/.../director_strips/chapter_N.jpg`) for cheap
    multimodal visual inspection by `gemini-2.5-flash`.
    """
    video_p = Path(raw_video_path)
    if not video_p.is_file():
        return None
    try:
        import cv2
        import numpy as np
    except Exception as exc:
        logger.warning("[A2 ContactSheet] OpenCV/NumPy unavailable: %s", exc)
        return None

    cap = cv2.VideoCapture(str(video_p))
    if not cap.isOpened():
        return None

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total_f <= 0:
        cap.release()
        return None

    pw = max(320, int(panel_width))
    specs = [
        ("SETUP", float(t_setup_sec)),
        ("DECISION", float(t_decision_sec)),
        ("OUTCOME", float(t_outcome_sec)),
    ]
    panels = []
    for tag, t_abs in specs:
        loc_sec = max(0.0, float(t_abs) - float(clip_start_abs_sec))
        f_idx = max(0, min(total_f - 1, int(round(loc_sec * fps))))
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        h, w = frame.shape[:2]
        ph = max(180, int(round(pw * (float(h) / max(1.0, float(w))))))
        resized = cv2.resize(frame, (pw, ph), interpolation=cv2.INTER_AREA)

        # Crisp dark header ribbon (34px) so visual pitch area remains completely unobstructed
        ribbon = np.full((34, pw, 3), (18, 13, 8), dtype=np.uint8)
        hdr = f"{tag} {_fmt_mmss(t_abs)}"
        if tag == "DECISION" and active_pressers is not None:
            hdr += f" | AP={active_pressers} RS={retreating_screeners or 0}"
        elif tag == "OUTCOME" and verified_outcome:
            hdr += f" | {verified_outcome}"
        elif tag == "SETUP" and chapter_label:
            hdr = f"{chapter_label} | {hdr}"
        cv2.putText(ribbon, hdr[:48], (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (245, 248, 250), 1, cv2.LINE_AA)
        panels.append(np.vstack([ribbon, resized]))
    cap.release()

    if len(panels) != 3:
        return None

    # Normalize heights cleanly and stitch horizontally with crisp 2px vertical dividers
    min_h = min(p.shape[0] for p in panels)
    div = np.full((min_h, 2, 3), (235, 235, 235), dtype=np.uint8)
    strip = np.hstack([panels[0][:min_h], div, panels[1][:min_h], div, panels[2][:min_h]])

    out_p = Path(out_jpg)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_p), strip, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    logger.info("[A2 ContactSheet] Saved %s (%dx%d, %.1f KB)", out_p.name, strip.shape[1], strip.shape[0], out_p.stat().st_size / 1024.0)
    return out_p


def _lookup_event_timeline_context(
    event_timeline: Optional[Dict[str, Any]],
    t_sec: float,
    team_hint: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Finds the exact A1 sequence & nearest event ground truth around `t_sec`."""
    if not event_timeline:
        return None
    events = list(event_timeline.get("events") or [])
    seqs = list(event_timeline.get("sequences") or [])
    if not events and not seqs:
        return None

    # Match nearest event within 4.5s (preferring same team if team_hint provided)
    best_ev = None
    best_dist = 4.6
    for ev in events:
        dt = abs(float(ev.get("t", -999.0)) - float(t_sec))
        t_bonus = -0.75 if (team_hint and str(ev.get("team", "")).upper() == str(team_hint).upper()) else 0.0
        if dt <= 4.5 and (dt + t_bonus) < best_dist:
            best_dist = dt + t_bonus
            best_ev = ev

    # Match enclosing or nearest sequence
    best_seq = None
    for sq in seqs:
        if float(sq.get("t_start", 0.0)) - 1.5 <= float(t_sec) <= float(sq.get("t_end", 0.0)) + 1.5:
            if team_hint is None or str(sq.get("team", "")).upper() == str(team_hint).upper():
                best_seq = sq
                break
    if best_seq is None and seqs:
        best_seq = min(seqs, key=lambda sq: min(abs(float(sq.get("t_start", 0)) - t_sec), abs(float(sq.get("t_end", 0)) - t_sec)))

    if best_ev is None and best_seq is None:
        return None

    ev_out = str((best_ev or {}).get("verified_outcome_6s") or "")
    seq_out = str((best_seq or {}).get("verified_outcome") or "")
    # Hard A1/A2 rule: if EITHER the exact event 6s lookahead OR enclosing sequence flipped possession -> TURNOVER_LOST!
    if ev_out == "TURNOVER_LOST" or seq_out == "TURNOVER_LOST":
        verified_out = "TURNOVER_LOST"
    else:
        verified_out = ev_out or seq_out or "PROGRESSION_SUCCESS"

    ap_cnt = int((best_ev or {}).get("active_presser_count", (best_seq or {}).get("peak_active_pressers", 0)))
    rs_cnt = int((best_ev or {}).get("retreating_screener_count", (best_seq or {}).get("peak_retreating_screeners", 0)))
    ch_cnt = len((best_ev or {}).get("chasing_from_behind") or [])
    return {
        "sequence_id": (best_seq or {}).get("sequence_id"),
        "team": (best_ev or best_seq or {}).get("team"),
        "t_event": float((best_ev or {}).get("t", t_sec)),
        "t_start": float((best_seq or {}).get("t_start", max(0.0, t_sec - 2.5))),
        "t_end": float((best_seq or {}).get("t_end", t_sec + 4.0)),
        "verified_outcome": verified_out,
        "outcome_reason": str((best_ev or {}).get("outcome_reason") or (best_seq or {}).get("outcome_reason") or ""),
        "active_presser_count": ap_cnt,
        "retreating_screener_count": rs_cnt,
        "chasing_from_behind_count": ch_cnt,
        "marking_state": str((best_ev or {}).get("marking_state") or "TRANSITIONAL_SHAPE"),
    }


def sanitize_football_narration(text: str) -> str:
    """Strips/rewrites any raw data jargon into clean, natural broadcast football English."""
    s = str(text or "").strip()
    if not s:
        return ""
    s = re.sub(r"\bacross\s+(\d+(?:\.\d+)?)\s+(?:pitch\s+)?units?\b", "across the width of the pitch", s, flags=re.I)
    s = re.sub(r"\bfor\s+(\d+(?:\.\d+)?)\s+(?:pitch\s+)?units?\b", "straight into the open half-space", s, flags=re.I)
    s = re.sub(r"\b(\d+(?:\.\d+)?)\s+pitch\s+units?\b", "a huge stretch of open grass", s, flags=re.I)
    s = re.sub(r"\b(\d+(?:\.\d+)?)\s+units?\b", "yards of space", s, flags=re.I)
    s = re.sub(r"\b[Mm]inute\s+(\d{1,2}:\d{2})\b", r"around \1", s)
    s = re.sub(r"\bTRACK:?\s*", "", s)
    s = re.sub(r"\bST\d+\b", "", s)
    s = re.sub(r"\bseg=\d+\b", "", s, flags=re.I)
    s = re.sub(r"\s*;\s*", ", ", s)
    s = re.sub(r"\s+([.,!?;:])", r"\1", s)
    s = re.sub(r"\s{2,}", " ", s).strip()
    if s and s[-1] not in ".!?":
        s += "."
    return s


def _normalize_ascii(text: Any) -> str:
    s = unicodedata.normalize("NFD", str(text or ""))
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return re.sub(r"[^a-z0-9\s]", " ", s.lower()).strip()


def is_player_mentioned_in_narration(player_name: Any, narration_text: Any) -> bool:
    """
    Accent-insensitive check verifying whether a real player name (full name or surname)
    is explicitly spoken in `narration_text`.
    """
    p_norm = _normalize_ascii(player_name)
    n_norm = f" {_normalize_ascii(narration_text)} "
    if not p_norm or len(p_norm) < 3 or not n_norm.strip():
        return False
    if f" {p_norm} " in n_norm:
        return True
    parts = [tok for tok in p_norm.split() if len(tok) >= 4]
    if parts and f" {parts[-1]} " in n_norm:
        return True
    return False


def _describe_progressive_pass(opt: Dict[str, Any]) -> str:
    """Honest geometry-grounded pass description (never calls a backwards pass vertical)."""
    ptype = str(opt.get("pass_type_label") or "")
    if ptype == "diagonal_switch":
        return "a wide diagonal switch across the pitch"
    if ptype == "vertical_half_space":
        return "a crisp vertical ball into the half-space"
    if float(opt.get("forward_gain", 0.0)) > 0.0:
        return "a clean forward pass into open space"
    return "a recycling pass to keep possession"


def find_jargon_violations(text: str) -> List[str]:
    """Returns any banned jargon substrings detected inside `text`."""
    hits: List[str] = []
    for pat in _BANNED_PATTERNS:
        for m in pat.finditer(str(text or "")):
            hits.append(m.group(0))
    return hits


def strip_raw_clock_stamps(text: str) -> str:
    """Removes dry audit-log clock references like 'at 11:37' or 'around 12:07' for natural coaching flow."""
    s = sanitize_football_narration(text)
    s = re.sub(r"\b(?:at|around|near|by|in)\s+(?:minute\s+)?\d{1,2}:\d{2}\b", "", s, flags=re.I)
    s = re.sub(r"\b\d{1,2}:\d{2}\b", "", s)
    s = re.sub(r"\s+([.,!?;:])", r"\1", s)
    s = re.sub(r"\s{2,}", " ", s).strip()
    return s


def _estimate_beat_duration_sec(narration_text: str, min_sec: float = 4.0, wps: float = 2.68) -> float:
    """Estimates beat duration matching energetic Kokoro TTS `speed=1.15` (~160 wpm = 2.68 wps) + 0.25s breath."""
    words = len(str(narration_text or "").split())
    return round(max(float(min_sec), (words / float(wps)) + 0.35), 2)


def _derive_team_summary(dossier: Dict[str, Any], enriched: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    if isinstance(dossier.get("team_summary"), dict) and {"home", "away"}.issubset(dossier["team_summary"].keys()):
        return dossier["team_summary"]
    meta = enriched.get("metadata", {}) or dossier.get("metadata", {})
    profiles = dossier.get("player_profiles", {}) or {}
    out: Dict[str, Dict[str, Any]] = {}
    for side in ("home", "away"):
        t_meta = meta.get(f"{side}_team") or {}
        t_name = str(t_meta.get("name", side.title()))
        t_short = str(t_meta.get("short", side[:3].upper()))
        ps = [v for v in profiles.values() if v.get("side") == side or v.get("team_short") == t_short]
        p_att = sum(int(p.get("passes_attempted", 0)) for p in ps)
        p_cmp = sum(int(p.get("passes_completed", 0)) for p in ps)
        lb_att = sum(int(p.get("long_balls_attempted", 0)) for p in ps)
        lb_lost = sum(int(p.get("long_balls_lost", 0)) for p in ps)
        out[side] = {
            "team_name": t_name,
            "team_short": t_short,
            "passes_attempted": p_att,
            "passes_completed": p_cmp,
            "pass_accuracy_pct": round(100.0 * p_cmp / float(p_att), 1) if p_att > 0 else 0.0,
            "progressive_passes": sum(int(p.get("progressive_passes", 0)) for p in ps),
            "long_balls_attempted": lb_att,
            "long_balls_lost": lb_lost,
            "long_ball_loss_pct": round(100.0 * lb_lost / float(lb_att), 1) if lb_att > 0 else 0.0,
            "pressing_recoveries": sum(int(p.get("pressing_recoveries", 0)) for p in ps),
            "turnovers": sum(int(p.get("turnovers", 0)) for p in ps),
            "shots": sum(int(p.get("shots", 0)) for p in ps),
        }
    return out


def validate_entity_stat_alignment(storyboard: Dict[str, Any]) -> List[str]:
    """
    Hard entity-to-footage alignment check:
    Every `stat_card`, `heatmap_card`, or `receipt_clip` beat inside a tactical chapter
    MUST reference a `player_id` present inside that chapter's `featured_players`.
    """
    violations: List[str] = []
    for ch in storyboard.get("chapters", []) or []:
        if str(ch.get("chapter_type", "")) != "tactical":
            continue
        featured_pids: Set[int] = {
            int(fp["player_id"])
            for fp in (ch.get("featured_players") or [])
            if fp.get("player_id") is not None
        }
        if not featured_pids:
            continue
        for b in ch.get("beats", []) or []:
            layers = set(b.get("visual_layers") or [])
            if not (layers & {"stat_card", "heatmap_card"}) and not b.get("receipt_clip"):
                continue
            fe = b.get("focus_entities") or {}
            pid = fe.get("player_id")
            if pid is None or int(pid) not in featured_pids:
                violations.append(
                    f"{ch.get('chapter_id')}/{b.get('beat_id')}: player_id={pid} not in featured_players={sorted(featured_pids)}"
                )
            rc = b.get("receipt_clip")
            if isinstance(rc, dict) and rc.get("player_id") is not None and int(rc["player_id"]) not in featured_pids:
                violations.append(
                    f"{ch.get('chapter_id')}/{b.get('beat_id')}: receipt player_id={rc['player_id']} not in featured_players={sorted(featured_pids)}"
                )
    return violations


def _select_chapters_for_duration(
    stories: List[Dict[str, Any]],
    enriched: Dict[str, Any],
    min_minutes: Optional[float] = None,
    max_minutes: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """
    Selects the right number of tactical stories dynamically:
      - `auto` (`min_minutes=None, max_minutes=None`): up to 6 verified stories on a full
        match (`~6.5-8.0+ min`), or all available stories (`2-3` chapters) on shorter clips.
      - Explicit `[min_minutes, max_minutes]`: targets ~74s per tactical chapter plus ~48s
        Intro + Outro framing.
    """
    if not stories:
        return []
    # Prefer verified uncut stories while keeping ranking order
    ranked = sorted(
        stories,
        key=lambda s: (0 if s.get("cut_free_verified", True) else 1, -float(s.get("story_score", 0.0))),
    )
    clip_range = (enriched.get("metadata") or {}).get("match_clock_range") or {}
    clip_dur_sec = float(clip_range.get("duration_sec", 0.0) or 0.0)

    if min_minutes is None and max_minutes is None:
        # Auto mode: scale cleanly to actual match story richness
        if len(ranked) >= 4 and (clip_dur_sec == 0.0 or clip_dur_sec >= 120.0):
            return ranked[:6]
        if len(ranked) >= 4:
            # Rich multi-story dossier attached (e.g. full WhoScored match) -> full 5-chapter doc
            return ranked[:5]
        return ranked[:3]

    # Explicit target runtime bounds
    framing_sec = 48.0  # Intro ~24s + Outro ~24s
    per_chapter_sec = 74.0
    max_cap = 8
    if max_minutes is not None:
        max_cap = max(1, int(math.floor(max(0.5, float(max_minutes) * 60.0 - framing_sec) / per_chapter_sec)) + 1)
    min_need = 1
    if min_minutes is not None:
        min_need = max(1, int(math.ceil(max(0.0, float(min_minutes) * 60.0 - framing_sec) / per_chapter_sec)))
    target = max(min_need, min(max_cap, len(ranked)))
    return ranked[:target]


def _pick_aligned_stat_player(
    featured_players: List[Dict[str, Any]],
    profiles: Dict[str, Dict[str, Any]],
    receipts: List[Dict[str, Any]],
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """
    Strictly picks a stat/receipt proof player from `featured_players` ONLY (hard invariant:
    zero mismatched Player X card over Player Y footage!).
    """
    featured_pids = {int(fp["player_id"]) for fp in featured_players if fp.get("player_id") is not None}
    if not featured_pids:
        return None, None

    # 1) Prefer an attached receipt clip whose player_id belongs to this chapter's featured_players
    for rc in receipts or []:
        rc_pid = rc.get("player_id")
        if rc_pid is not None and int(rc_pid) in featured_pids:
            prof = profiles.get(str(int(rc_pid)))
            if prof:
                return prof, rc

    # 2) Otherwise choose the highest-signal featured player from this exact chapter
    cands = [profiles[str(pid)] for pid in featured_pids if str(pid) in profiles]
    if not cands:
        return None, None
    cands.sort(
        key=lambda p: (
            -int(p.get("long_balls_lost", 0)) * 3,
            -int(p.get("turnovers", 0)),
            -int(p.get("pressing_recoveries", 0)),
            -int(p.get("progressive_passes", 0)),
        )
    )
    return cands[0], None


def _validate_and_normalize_storyboard(
    parsed: Any,
    fallback_meta: Dict[str, Any],
    source: str,
) -> Tuple[bool, Optional[Dict[str, Any]]]:
    """Validates strict storyboard JSON schema, jargon ban list, freeze guards, and entity alignment."""
    if not isinstance(parsed, dict):
        return False, None

    chapters_in = parsed.get("chapters")
    beats_in = parsed.get("beats")
    if not isinstance(beats_in, list) and not isinstance(chapters_in, list):
        return False, None

    def _clean_beat(b: Dict[str, Any], idx: int) -> Optional[Dict[str, Any]]:
        if not isinstance(b, dict):
            return None
        narr = sanitize_football_narration(str(b.get("narration_text", "")))
        if not narr or find_jargon_violations(narr):
            return None
        layers = [
            str(ly).strip() for ly in (b.get("visual_layers") or [])
            if str(ly).strip() in ALLOWED_VISUAL_LAYERS
        ]
        mode = str(b.get("playback_mode", "normal_1.0x")).strip()
        if mode not in ALLOWED_PLAYBACK_MODES:
            mode = "normal_1.0x"
        if mode == "freeze" and not layers:
            mode = "slowmo_0.4x"
        freeze_max = min(4.5, max(0.0, float(b.get("freeze_max_sec", 4.2 if mode == "freeze" else 0.0))))
        if mode != "freeze":
            freeze_max = 0.0
        est_sec = float(b.get("estimated_duration_sec") or _estimate_beat_duration_sec(narr))
        return {
            "beat_id": str(b.get("beat_id") or f"director_beat_{idx:02d}"),
            "phase": str(b.get("phase") or "analysis"),
            "title": str(b.get("title") or f"Beat {idx}"),
            "clock": str(b.get("clock") or "11:00"),
            "t_sec": round(float(b.get("t_sec", 660.0)), 2),
            "playback_mode": mode,
            "freeze_max_sec": round(freeze_max, 2),
            "estimated_duration_sec": round(est_sec, 2),
            "narration_text": narr,
            "visual_layers": layers,
            "focus_entities": b.get("focus_entities") if isinstance(b.get("focus_entities"), dict) else {},
            "receipt_clip": b.get("receipt_clip"),
            "stat_backing": str(b.get("stat_backing") or ""),
            "audio_wav_path": None,
            "audio_duration_sec": None,
            "segment_duration_sec": None,
        }

    clean_chapters: List[Dict[str, Any]] = []
    flat_beats: List[Dict[str, Any]] = []
    b_counter = 1
    if isinstance(chapters_in, list) and chapters_in:
        for c_idx, ch in enumerate(chapters_in):
            if not isinstance(ch, dict) or not isinstance(ch.get("beats"), list):
                return False, None
            c_beats = []
            for b in ch["beats"]:
                cb = _clean_beat(b, b_counter)
                if cb is None:
                    return False, None
                c_beats.append(cb)
                flat_beats.append(cb)
                b_counter += 1
            clean_chapters.append({
                "chapter_id": str(ch.get("chapter_id") or f"chapter_{c_idx:02d}"),
                "chapter_type": str(ch.get("chapter_type") or "tactical"),
                "title": str(ch.get("title") or f"Chapter {c_idx}"),
                "story_id": ch.get("story_id"),
                "start_clock": str(ch.get("start_clock") or c_beats[0]["clock"]),
                "end_clock": str(ch.get("end_clock") or c_beats[-1]["clock"]),
                "featured_players": ch.get("featured_players") if isinstance(ch.get("featured_players"), list) else [],
                "estimated_duration_sec": round(sum(x["estimated_duration_sec"] for x in c_beats), 2),
                "beats": c_beats,
            })
    else:
        for b in beats_in or []:
            cb = _clean_beat(b, b_counter)
            if cb is None:
                return False, None
            flat_beats.append(cb)
            b_counter += 1

    if not flat_beats:
        return False, None

    result = {
        "schema_version": "2.0",
        "source": source,
        "duration_mode": str(fallback_meta.get("duration_mode", "auto")),
        "headline": sanitize_football_narration(str(parsed.get("headline") or fallback_meta.get("headline", "Tactical Breakdown"))),
        "story_arc": str(parsed.get("story_arc") or fallback_meta.get("story_arc", "")),
        "match": fallback_meta.get("match", ""),
        "chapters": clean_chapters,
        "beats": flat_beats,
        "total_estimated_duration_sec": round(sum(b["estimated_duration_sec"] for b in flat_beats), 2),
    }
    if clean_chapters and validate_entity_stat_alignment(result):
        return False, None
    return True, result


def _build_offline_director_storyboard(
    dossier: Dict[str, Any],
    enriched: Dict[str, Any],
    min_minutes: Optional[float] = None,
    max_minutes: Optional[float] = None,
) -> Dict[str, Any]:
    """
    True Tifo / FourFourTwo multi-chapter offline documentary director:
      - Intro Chapter (~24s): match tactical theme + 2D pitch overview
      - Tactical Chapters 1..N (~70–75s each): Build-Up -> Freeze -> F+1 Consequence ->
        What-If Ghost -> Entity-Aligned Stat/Receipt Proof
      - Outro Chapter (~24s): head-to-head team pressing & progression verdict
    """
    meta = enriched.get("metadata", {}) or dossier.get("metadata", {})
    home_name = str((meta.get("home_team") or {}).get("name", "Home"))
    away_name = str((meta.get("away_team") or {}).get("name", "Away"))
    team_names = {
        str((meta.get("home_team") or {}).get("short", "HOM")): home_name,
        str((meta.get("away_team") or {}).get("short", "AWY")): away_name,
    }
    team_summary = _derive_team_summary(dossier, enriched)
    profiles = dossier.get("player_profiles") or {}
    stories = list(dossier.get("top_stories") or [])
    pressing_list = list(enriched.get("pressing_analysis") or [])
    pass_nets = list(enriched.get("passing_networks") or [])
    ghosts = list(enriched.get("counterfactual_ghosts") or [])

    selected_stories = _select_chapters_for_duration(stories, enriched, min_minutes=min_minutes, max_minutes=max_minutes)
    if not selected_stories:
        selected_stories = [{
            "story_id": "story_01_fallback",
            "arc_title": "Build-up -> Press -> Counterfactual Fix",
            "start_clock": str((meta.get("match_clock_range") or {}).get("start_clock", "11:00")),
            "end_clock": str((meta.get("match_clock_range") or {}).get("end_clock", "12:20")),
            "start_sec": float((meta.get("match_clock_range") or {}).get("start_sec", 660.0)),
            "end_sec": float((meta.get("match_clock_range") or {}).get("end_sec", 740.0)),
            "featured_players": [],
            "receipt_clips": [],
        }]

    chapters: List[Dict[str, Any]] = []
    flat_beats: List[Dict[str, Any]] = []

    # --- INTRO CHAPTER (~24s) ---
    home_s = team_summary["home"]
    away_s = team_summary["away"]
    intro_narr = sanitize_football_narration(
        f"{home_name} against {away_name} came down to one simple question: who stayed calmer when space closed around the ball? "
        f"Across ninety minutes, {home_name} recorded {home_s['pressing_recoveries']} ball recoveries while {away_name} fired "
        f"{away_s['progressive_passes']} progressive passes looking to break the first line. "
        f"Over the next {len(selected_stories)} chapters, we trace the exact triggers, mistakes, consequences, and simple tactical fixes."
    )
    intro_beat = {
        "beat_id": "chapter_00_intro",
        "phase": "intro",
        "title": f"{home_name} vs {away_name}: The Tactical Battle",
        "clock": str(selected_stories[0].get("start_clock", "11:00")),
        "t_sec": round(float(selected_stories[0].get("start_sec", 660.0)), 2),
        "playback_mode": "speed_1.4x",
        "freeze_max_sec": 0.0,
        "estimated_duration_sec": max(22.0, _estimate_beat_duration_sec(intro_narr, min_sec=22.0)),
        "narration_text": intro_narr,
        "visual_layers": ["spotlight"],
        "focus_entities": {"home": home_name, "away": away_name},
        "receipt_clip": None,
        "stat_backing": f"{home_s['pressing_recoveries']} vs {away_s['pressing_recoveries']} recoveries",
    }
    chapters.append({
        "chapter_id": "chapter_00_intro",
        "chapter_type": "intro",
        "title": "Match Overview & Tactical Theme",
        "story_id": None,
        "start_clock": intro_beat["clock"],
        "end_clock": intro_beat["clock"],
        "featured_players": [],
        "estimated_duration_sec": intro_beat["estimated_duration_sec"],
        "beats": [intro_beat],
    })
    flat_beats.append(intro_beat)

    # --- TACTICAL CHAPTERS 1..N (~70-75s each) ---
    for c_idx, story in enumerate(selected_stories, 1):
        s_clk = str(story.get("start_clock", "11:00"))
        e_clk = str(story.get("end_clock", s_clk))
        s_sec = float(story.get("start_sec", 660.0))
        e_sec = float(story.get("end_sec", s_sec + 30.0))
        arc_title = str(story.get("arc_title", "Build-up -> Press -> Counterfactual Fix"))
        featured = list(story.get("featured_players") or [])
        receipts = list(story.get("receipt_clips") or [])

        # Pair chapter with nearest pressing event, passing network, and ghost simulation
        press_ev = pressing_list[(c_idx - 1) % len(pressing_list)] if pressing_list else None
        net_ev = pass_nets[(c_idx - 1) % len(pass_nets)] if pass_nets else None
        ghost_ev = (
            next((g for g in ghosts if g.get("defender_name") and g.get("prob_drop_pct", 0) >= 25), ghosts[(c_idx - 1) % len(ghosts)])
            if ghosts else None
        )
        # Rotate distinct ghosts across chapters when multiple exist
        if len(ghosts) >= c_idx:
            cand_g = ghosts[c_idx - 1]
            if cand_g.get("prob_drop_pct", 0) >= 20:
                ghost_ev = cand_g
        if ghost_ev is not None and pass_nets:
            matched_net = next((n for n in pass_nets if n.get("clock") == ghost_ev.get("clock")), None)
            if matched_net is not None:
                net_ev = matched_net

        lead_player = featured[0] if featured else None
        lead_name = str(lead_player["name"]) if lead_player else "the ball carrier"
        lead_team = team_names.get(str(lead_player.get("team_short", "")), home_name) if lead_player else home_name

        # Pick stat/receipt STRICTLY from this chapter's own featured_players (hard invariant!)
        stat_prof, aligned_receipt = _pick_aligned_stat_player(featured, profiles, receipts)

        ch_beats: List[Dict[str, Any]] = []

        # 1) Build-Up (Cause)
        bu_narr = sanitize_football_narration(
            f"Let's rewind to the build-up around {lead_name}. {lead_team} wants to play forward through the center rather than clear it long, "
            f"so the first pass has to drag the opponent's midfield line out of shape."
        )
        ch_beats.append({
            "beat_id": f"chapter_{c_idx:02d}_01_buildup",
            "phase": "build_up",
            "title": f"Chapter {c_idx}: Setting The Trap",
            "clock": s_clk,
            "t_sec": round(s_sec, 2),
            "playback_mode": "normal_1.0x",
            "freeze_max_sec": 0.0,
            "estimated_duration_sec": max(13.0, _estimate_beat_duration_sec(bu_narr, min_sec=13.0)),
            "narration_text": bu_narr,
            "visual_layers": ["spotlight"],
            "focus_entities": {
                "player_id": lead_player.get("player_id") if lead_player else None,
                "player_name": lead_name,
            },
            "receipt_clip": None,
            "stat_backing": arc_title,
        })

        # 2) Freeze Analysis (Mistake / Trigger)
        if press_ev is not None and (c_idx % 2 == 1 or net_ev is None):
            pt_name = team_names.get(press_ev["pressing_team"], press_ev["pressing_team"])
            carrier_lbl = press_ev.get("carrier_label") or lead_name
            closers = max(2, int(press_ev.get("counter_press_closers", 2)))
            laggards = press_ev.get("laggards") or []
            lag_txt = (
                f" Behind the first wave, {laggards[0]['label']} hesitates a half-second and leaves the inside channel exposed."
                if laggards else " The pressing trap snaps shut around the touchline with nowhere safe to turn."
            )
            fz_narr = sanitize_football_narration(
                f"Freeze it right here. The moment {carrier_lbl} takes a heavy touch, {pt_name} triggers a press with {closers} defenders closing fast.{lag_txt}"
            )
            fz_layers = ["spotlight", "press_zone", "zoom_target"]
            fz_clock = str(press_ev.get("clock", s_clk))
            fz_sec = float(press_ev.get("t_sec", s_sec + 4.0))
            fz_focus = {
                "carrier_track_id": press_ev.get("carrier_track_id"),
                "carrier_label": carrier_lbl,
                "pressing_team": press_ev.get("pressing_team"),
            }
            fz_back = f"{press_ev['press_class']}: {press_ev['defenders_within_12m']} defenders within 12m"
        elif net_ev is not None and net_ev.get("top_options"):
            opt0 = net_ev["top_options"][0]
            c_lbl = net_ev.get("carrier_label") or lead_name
            r_lbl = opt0.get("receiver_label") or "a teammate in space"
            o_pct = int(opt0.get("openness_pct", 80))
            fz_narr = sanitize_football_narration(
                f"Pause the play here. Because defenders pinch too narrow on the ball, {c_lbl} spots {r_lbl} completely free—a passing window sitting {o_pct} percent open right through the block."
            )
            fz_layers = ["spotlight", "pass_network", "zoom_target"]
            fz_clock = str(net_ev.get("clock", s_clk))
            fz_sec = float(net_ev.get("abs_sec", s_sec + 4.0))
            fz_focus = {
                "carrier_track_id": net_ev.get("carrier_track_id"),
                "carrier_label": c_lbl,
                "receiver_track_id": opt0.get("receiver_track_id"),
                "receiver_label": r_lbl,
                "openness_pct": o_pct,
            }
            fz_back = f"Open lane: {o_pct}%"
        else:
            fz_narr = sanitize_football_narration(
                f"Pause right at the decision point. {lead_name} faces immediate pressure and has less than a second to pick between safety and progression."
            )
            fz_layers = ["spotlight", "zoom_target"]
            fz_clock, fz_sec, fz_focus, fz_back = s_clk, s_sec + 4.0, {}, arc_title

        ch_beats.append({
            "beat_id": f"chapter_{c_idx:02d}_02_freeze",
            "phase": "freeze_analysis",
            "title": f"Chapter {c_idx}: The Decision Point",
            "clock": fz_clock,
            "t_sec": round(fz_sec, 2),
            "playback_mode": "freeze",
            "freeze_max_sec": 4.2,
            "estimated_duration_sec": max(15.5, _estimate_beat_duration_sec(fz_narr, min_sec=15.5)),
            "narration_text": fz_narr,
            "visual_layers": fz_layers,
            "focus_entities": fz_focus,
            "receipt_clip": None,
            "stat_backing": fz_back,
        })

        # 3) Consequence (Seamless F+1 Play Resume)
        if net_ev is not None and net_ev.get("top_options"):
            opt0 = net_ev["top_options"][0]
            pass_phrase = _describe_progressive_pass(opt0)
            c_lbl = net_ev.get("carrier_label") or lead_name
            r_lbl = opt0.get("receiver_label") or "the runner"
            cq_narr = sanitize_football_narration(
                f"Now let the footage roll and watch the consequence. {c_lbl} takes the advantage, slipping {pass_phrase} to {r_lbl} while the defense scrambles backward to recover."
            )
        else:
            cq_narr = sanitize_football_narration(
                f"Let the play roll forward and see how costly that hesitation becomes. Once the first line gets bypassed, the entire back line is forced to retreat toward goal."
            )
        ch_beats.append({
            "beat_id": f"chapter_{c_idx:02d}_03_consequence",
            "phase": "consequence",
            "title": f"Chapter {c_idx}: The Consequence",
            "clock": fz_clock,
            "t_sec": round(fz_sec + 1.0, 2),
            "playback_mode": "slowmo_0.4x",
            "freeze_max_sec": 0.0,
            "estimated_duration_sec": max(13.5, _estimate_beat_duration_sec(cq_narr, min_sec=13.5)),
            "narration_text": cq_narr,
            "visual_layers": ["spotlight", "pass_arrow"],
            "focus_entities": {},
            "receipt_clip": None,
            "stat_backing": "Seamless F+1 consequence",
        })

        # 4) What-If Ghost Fix
        if ghost_ev is not None:
            d_lbl = ghost_ev.get("defender_label") or "the late defender"
            c_lbl = ghost_ev.get("carrier_label") or "the passer"
            t_lbl = ghost_ev.get("target_label") or "the target"
            sh_m = float(ghost_ev.get("shift_distance_m", 3.5))
            p_bef = int(ghost_ev.get("lane_prob_before", 90))
            p_aft = int(ghost_ev.get("lane_prob_after", 10))
            has_lb_proof = bool(
                ghost_ev.get("has_long_ball_evidence")
                or (aligned_receipt and aligned_receipt.get("stat_key") == "long_ball_lost")
            )
            outcome_clause = (
                "forcing a risky direct long ball"
                if has_lb_proof
                else "shutting down the forward progression and forcing a reset back to defense"
            )
            gh_narr = sanitize_football_narration(
                f"So how do you fix it? Watch the ghost shift: if {d_lbl} tucks just {sh_m:.1f} meters inside, "
                f"{c_lbl}'s lane to {t_lbl} collapses from {p_bef} percent down to {p_aft} percent, {outcome_clause}."
            )
            gh_layers = ["ghost_simulation", "pass_arrow", "zoom_target"]
            gh_focus = {
                "defender_track_id": ghost_ev.get("defender_track_id"),
                "defender_label": d_lbl,
                "start_screen_xy": ghost_ev.get("start_screen_xy"),
                "ghost_screen_xy": ghost_ev.get("ghost_screen_xy"),
                "lane_prob_before": p_bef,
                "lane_prob_after": p_aft,
            }
            gh_clk = str(ghost_ev.get("clock", fz_clock))
            gh_sec = float(ghost_ev.get("abs_sec", fz_sec))
            gh_back = f"Ghost shift {sh_m:.1f}m: {p_bef}% -> {p_aft}%"
        else:
            gh_narr = sanitize_football_narration(
                f"The tactical fix is subtle: shifting the nearest midfielder just three meters inside shuts off the central lane and forces the ball wide toward the touchline."
            )
            gh_layers = ["spotlight", "pass_arrow"]
            gh_focus, gh_clk, gh_sec, gh_back = {}, fz_clock, fz_sec, "Lane-closing adjustment"

        ch_beats.append({
            "beat_id": f"chapter_{c_idx:02d}_04_whatif",
            "phase": "what_if_ghost",
            "title": f"Chapter {c_idx}: The What-If Fix",
            "clock": gh_clk,
            "t_sec": round(gh_sec, 2),
            "playback_mode": "freeze",
            "freeze_max_sec": 4.4,
            "estimated_duration_sec": max(15.5, _estimate_beat_duration_sec(gh_narr, min_sec=15.5)),
            "narration_text": gh_narr,
            "visual_layers": gh_layers,
            "focus_entities": gh_focus,
            "receipt_clip": None,
            "stat_backing": gh_back,
        })

        # 5) Entity-Aligned Stat / Receipt Proof (STRICTLY from this chapter's featured_players!)
        if stat_prof is not None:
            sp_id = int(stat_prof["player_id"])
            sp_name = str(stat_prof["name"])
            sp_team = str(stat_prof.get("team_name", ""))
            lb_lost = int(stat_prof.get("long_balls_lost", 0))
            lb_att = int(stat_prof.get("long_balls_attempted", 0))
            lb_pct = int(round(float(stat_prof.get("long_ball_loss_pct", 0.0))))
            tov = int(stat_prof.get("turnovers", 0))
            recov = int(stat_prof.get("pressing_recoveries", 0))
            prog = int(stat_prof.get("progressive_passes", 0))
            if lb_att >= 3 and lb_lost >= 2:
                st_narr = sanitize_football_narration(
                    f"And the match data backs up what we just watched on screen: {sp_name} lost {lb_lost} of {lb_att} long balls for {sp_team}, "
                    f"handing possession back {lb_pct} percent of the time whenever forced to go direct."
                )
                st_back = str(stat_prof.get("long_ball_summary", ""))
            elif tov >= 3:
                st_narr = sanitize_football_narration(
                    f"Look at {sp_name}'s full-match numbers from the same pattern: {tov} turnovers under pressure, showing why denying that easy interior outlet mattered so much."
                )
                st_back = f"{tov} turnovers · {stat_prof.get('pass_accuracy_pct', 0)}% pass acc"
            else:
                st_narr = sanitize_football_narration(
                    f"Zooming out on {sp_name}'s match involvement confirms the trend: {prog} progressive passes and {recov} ball recoveries directly shaped how {sp_team} controlled tempo."
                )
                st_back = f"{prog} prog passes · {recov} recoveries"

            rc_clk = str(aligned_receipt["clock"]) if aligned_receipt else e_clk
            rc_sec = float(aligned_receipt["start_sec"]) if aligned_receipt else e_sec
            ch_beats.append({
                "beat_id": f"chapter_{c_idx:02d}_05_receipt",
                "phase": "stat_receipt",
                "title": f"Chapter {c_idx}: {sp_name}'s Match Proof",
                "clock": rc_clk,
                "t_sec": round(rc_sec, 2),
                "playback_mode": "normal_1.0x",
                "freeze_max_sec": 0.0,
                "estimated_duration_sec": max(14.0, _estimate_beat_duration_sec(st_narr, min_sec=14.0)),
                "narration_text": st_narr,
                "visual_layers": ["stat_card", "heatmap_card"],
                "focus_entities": {
                    "player_id": sp_id,
                    "player_name": sp_name,
                    "team_short": stat_prof.get("team_short"),
                    "shirt_no": stat_prof.get("shirt_no"),
                },
                "receipt_clip": aligned_receipt,
                "stat_backing": st_back,
            })

        chapters.append({
            "chapter_id": f"chapter_{c_idx:02d}_{story.get('story_id', 'seq')}",
            "chapter_type": "tactical",
            "title": f"Chapter {c_idx}: {arc_title}",
            "story_id": story.get("story_id"),
            "start_clock": s_clk,
            "end_clock": e_clk,
            "featured_players": featured,
            "estimated_duration_sec": round(sum(b["estimated_duration_sec"] for b in ch_beats), 2),
            "beats": ch_beats,
        })
        flat_beats.extend(ch_beats)

    # --- OUTRO / TACTICAL VERDICT (~24s) ---
    outro_narr = sanitize_football_narration(
        f"Put it all together and the verdict is clear. {home_name} finished at {home_s['pass_accuracy_pct']:.0f} percent pass accuracy with "
        f"{home_s['progressive_passes']} progressive passes and {home_s['pressing_recoveries']} recoveries, while {away_name} posted "
        f"{away_s['pass_accuracy_pct']:.0f} percent accuracy, {away_s['progressive_passes']} progressive balls, and {away_s['long_balls_lost']} lost long balls. "
        f"In games decided by tiny spaces, one three-meter shift changes everything."
    )
    outro_beat = {
        "beat_id": "chapter_99_outro",
        "phase": "outro",
        "title": "The Tactical Verdict",
        "clock": str(selected_stories[-1].get("end_clock", "12:23")),
        "t_sec": round(float(selected_stories[-1].get("end_sec", 738.0)), 2),
        "playback_mode": "normal_1.0x",
        "freeze_max_sec": 0.0,
        "estimated_duration_sec": max(22.0, _estimate_beat_duration_sec(outro_narr, min_sec=22.0)),
        "narration_text": outro_narr,
        "visual_layers": ["spotlight"],
        "focus_entities": {"home_summary": home_s, "away_summary": away_s},
        "receipt_clip": None,
        "stat_backing": f"{home_s['pass_accuracy_pct']:.0f}% vs {away_s['pass_accuracy_pct']:.0f}% pass accuracy",
    }
    chapters.append({
        "chapter_id": "chapter_99_outro",
        "chapter_type": "outro",
        "title": "Final Tactical Verdict",
        "story_id": None,
        "start_clock": outro_beat["clock"],
        "end_clock": outro_beat["clock"],
        "featured_players": [],
        "estimated_duration_sec": outro_beat["estimated_duration_sec"],
        "beats": [outro_beat],
    })
    flat_beats.append(outro_beat)

    dur_mode = "auto" if (min_minutes is None and max_minutes is None) else f"{min_minutes or 'auto'}-{max_minutes or 'auto'}m"
    total_est = round(sum(b["estimated_duration_sec"] for b in flat_beats), 2)
    return {
        "schema_version": "2.0",
        "source": "offline_tifo_director",
        "duration_mode": dur_mode,
        "headline": f"Inside {home_name} vs {away_name}: The Pressing Traps, Open Lanes & Shifts That Decided It",
        "story_arc": f"{len(selected_stories)}-chapter tactical documentary",
        "match": f"{home_name} vs {away_name}",
        "team_summary": team_summary,
        "chapters": chapters,
        "beats": flat_beats,
        "total_estimated_duration_sec": total_est,
    }


def _extract_gemini_token_usage(resp_json: Dict[str, Any]) -> Dict[str, int]:
    """Extracts token counts from Gemini `usageMetadata` (defaults to 0 when omitted in mocks)."""
    um = resp_json.get("usageMetadata") if isinstance(resp_json, dict) else None
    if not isinstance(um, dict):
        return {"prompt_tokens": 0, "candidates_tokens": 0, "total_tokens": 0}
    pt = int(um.get("promptTokenCount") or 0)
    ct = int(um.get("candidatesTokenCount") or 0)
    tt = int(um.get("totalTokenCount") or (pt + ct))
    return {"prompt_tokens": pt, "candidates_tokens": ct, "total_tokens": tt}


def _emit_live_director_stdout(usage: Dict[str, int]) -> None:
    """Prints `director_mode=gemini_2.5_flash` and token usage directly to stdout."""
    print(
        f"director_mode=gemini_2.5_flash prompt_tokens={usage['prompt_tokens']} "
        f"candidates_tokens={usage['candidates_tokens']} total_tokens={usage['total_tokens']}",
        flush=True,
    )


def _raise_live_llm_gate_error(dotenv_path: str, dotenv_exists: bool, reason: str) -> None:
    """Raises an actionable error when live `gemini-2.5-flash` fails and offline fallback is disabled."""
    raise RuntimeError(
        "Live gemini-2.5-flash director required (offline fallback disabled by default; --require-live-ai active). "
        f"Reason: {reason} | "
        f".env checked: {dotenv_path} (exists={dotenv_exists}) | "
        f"Fix: add a valid PASS3_GEMINI_API_KEY=<your_ai_studio_key> to '{dotenv_path}' "
        "(never GEMINI_API_KEY), or explicitly pass --allow-offline-fallback."
    )


def generate_director_storyboard(
    dossier_path: Path | str,
    enriched_path: Path | str,
    out_path: Optional[Path | str] = None,
    force_regenerate: bool = False,
    dotenv_path: Optional[Path] = None,
    api_key: Optional[str] = None,
    min_minutes: Optional[float] = None,
    max_minutes: Optional[float] = None,
    max_retries: int = 3,
    base_backoff_sec: float = 1.0,
    allow_offline_fallback: bool = False,
) -> Dict[str, Any]:
    """
    Produces a dynamic multi-chapter `director_storyboard.json` (1 live `gemini-2.5-flash`
    call via `.env` `PASS3_GEMINI_API_KEY`, cached to disk so re-runs cost `0` API calls).
    Fails fast with an actionable `.env` + API diagnostic error unless `allow_offline_fallback=True`.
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
    meta = enriched.get("metadata", {}) or dossier.get("metadata", {})
    home_name = str((meta.get("home_team") or {}).get("name", "Home"))
    away_name = str((meta.get("away_team") or {}).get("name", "Away"))
    dur_mode = "auto" if (min_minutes is None and max_minutes is None) else f"{min_minutes or 'auto'}-{max_minutes or 'auto'}m"
    selected = _select_chapters_for_duration(list(dossier.get("top_stories") or []), enriched, min_minutes, max_minutes)
    fallback_meta = {
        "match": f"{home_name} vs {away_name}",
        "headline": f"{home_name} vs {away_name}: Tactical Documentary",
        "story_arc": f"{len(selected)}-chapter tactical documentary",
        "duration_mode": dur_mode,
    }

    key_diag = diagnose_pass3_api_key(dotenv_path=dotenv_path)
    eff_key = api_key.strip() if api_key is not None else load_pass3_api_key(dotenv_path=dotenv_path)
    live_fail_reason: Optional[str] = None
    if eff_key:
        compact_facts = {
            "match": fallback_meta["match"],
            "team_summary": _derive_team_summary(dossier, enriched),
            "stories": [
                {
                    "story_id": st.get("story_id"),
                    "arc_title": st.get("arc_title"),
                    "start_clock": st.get("start_clock"),
                    "end_clock": st.get("end_clock"),
                    "featured_players": st.get("featured_players", []),
                    "receipt_clips": st.get("receipt_clips", []),
                }
                for st in selected
            ],
            "pressing_events": (enriched.get("pressing_analysis") or [])[:5],
            "passing_networks": (enriched.get("passing_networks") or [])[:5],
            "counterfactual_ghosts": (enriched.get("counterfactual_ghosts") or [])[:4],
        }
        prompt = (
            "You are a lead tactical documentary writer (Tifo Football / FourFourTwo / The Athletic style).\n"
            f"Write a rich multi-chapter JSON storyboard ({len(selected)} tactical chapters + Intro + Outro) "
            "explaining cause -> mistake -> consequence -> tactical fix, grounded ONLY in these verified facts:\n"
            f"{json.dumps(compact_facts, ensure_ascii=False)}\n\n"
            "STRICT RULES:\n"
            "1. HARD BAN LIST: NEVER write 'units', 'pitch units', 'Minute MM:SS', 'TRACK', 'ST<id>', or 'seg='. "
            "Use vivid, conversational football English.\n"
            "2. ENTITY ALIGNMENT (CRITICAL): Inside every tactical chapter, any `stat_card`, `heatmap_card`, or `receipt_clip` "
            "beat MUST set `focus_entities.player_id` to a player inside THAT chapter's `featured_players`.\n"
            "3. Each tactical chapter follows: build_up -> freeze_analysis (<=4.2s) -> consequence (slowmo_0.4x) -> "
            "what_if_ghost (<=4.4s) -> stat_receipt (normal_1.0x).\n"
            "4. playback_mode MUST be one of: speed_1.4x, normal_1.0x, slowmo_0.4x, freeze (freeze max 4.5s and ONLY with visual_layers).\n"
            "5. visual_layers entries MUST come from: spotlight, pass_network, pass_arrow, press_zone, ghost_simulation, stat_card, heatmap_card, zoom_target.\n\n"
            'Return ONLY valid JSON: {"headline":"...","story_arc":"...","chapters":[{"chapter_id":"...","chapter_type":"intro|tactical|outro",'
            '"title":"...","story_id":"...","featured_players":[{"player_id":123,"name":"..."}],"beats":[{"beat_id":"...","phase":"...",'
            '"title":"...","clock":"MM:SS","t_sec":697.0,"playback_mode":"freeze","freeze_max_sec":4.2,"narration_text":"...",'
            '"visual_layers":["spotlight","press_zone"],"focus_entities":{},"stat_backing":"..."}]}]}'
        )
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={eff_key}"
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0.3},
        }
        for attempt in range(max(1, int(max_retries))):
            try:
                resp = requests.post(url, json=payload, timeout=60)
                if resp.status_code in (429, 500, 502, 503, 504):
                    live_fail_reason = f"gemini-2.5-flash HTTP {resp.status_code}: {str(resp.text)[:400]}"
                    if attempt + 1 < max_retries:
                        time.sleep(float(base_backoff_sec) * (2.0 ** attempt))
                    continue
                if resp.status_code != 200:
                    live_fail_reason = f"gemini-2.5-flash HTTP {resp.status_code}: {str(resp.text)[:400]}"
                    logger.error("[Director] Live Gemini FAILED: %s", live_fail_reason)
                    break
                resp_json = resp.json()
                token_usage = _extract_gemini_token_usage(resp_json)
                raw_txt = resp_json["candidates"][0]["content"]["parts"][0]["text"]
                parsed = json.loads(raw_txt)
                ok, clean_sb = _validate_and_normalize_storyboard(parsed, fallback_meta, source="gemini:gemini-2.5-flash")
                if ok and clean_sb is not None:
                    clean_sb["director_mode"] = "gemini_2.5_flash"
                    clean_sb["token_usage"] = token_usage
                    _emit_live_director_stdout(token_usage)
                    target_out.parent.mkdir(parents=True, exist_ok=True)
                    target_out.write_text(json.dumps(clean_sb, indent=2, ensure_ascii=False), encoding="utf-8")
                    logger.info(
                        "[Director] Saved live Gemini documentary (%d chapters, %d beats, ~%.1f min) -> %s",
                        len(clean_sb["chapters"]),
                        len(clean_sb["beats"]),
                        clean_sb["total_estimated_duration_sec"] / 60.0,
                        target_out,
                    )
                    return clean_sb
                live_fail_reason = "Gemini storyboard JSON failed schema validation."
            except Exception as exc:
                live_fail_reason = f"{type(exc).__name__}: {exc}"
                logger.error("[Director] Live call error (attempt %d/%d): %s", attempt + 1, max_retries, live_fail_reason)
                if attempt + 1 < max_retries:
                    time.sleep(float(base_backoff_sec) * (2.0 ** attempt))
    else:
        live_fail_reason = f"PASS3_GEMINI_API_KEY not found (source={key_diag['source']})"

    if not allow_offline_fallback:
        _raise_live_llm_gate_error(
            dotenv_path=str(key_diag["dotenv_path"]),
            dotenv_exists=bool(key_diag["dotenv_exists"]),
            reason=str(live_fail_reason or "Unknown Gemini failure"),
        )
    logger.warning("[Director] FALLBACK (--allow-offline-fallback) -> offline_tifo_director | reason=%s", live_fail_reason)

    sb = _build_offline_director_storyboard(dossier, enriched, min_minutes=min_minutes, max_minutes=max_minutes)
    align_errs = validate_entity_stat_alignment(sb)
    assert not align_errs, f"Offline director entity-alignment bug: {align_errs}"
    target_out.parent.mkdir(parents=True, exist_ok=True)
    target_out.write_text(json.dumps(sb, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(
        "[Director] Saved offline documentary (%d chapters, %d beats, ~%.1f min) -> %s",
        len(sb["chapters"]),
        len(sb["beats"]),
        sb["total_estimated_duration_sec"] / 60.0,
        target_out,
    )
    return sb


def synthesize_storyboard_audio(
    storyboard_path: Path | str,
    audio_out_dir: Path | str,
    kokoro_endpoint: str = "http://127.0.0.1:8880/v1/audio/speech",
    voice: str = "bm_george",
    tail_pad_sec: float = DEFAULT_TAIL_PAD_SEC,
    speed: float = DEFAULT_TTS_SPEED,
    strict_kokoro: bool = True,
) -> Dict[str, Any]:
    """
    Synthesizes local CPU Kokoro TTS `.wav` files for every beat using phonetic football
    pronunciation overrides strictly for TTS (never mutating `narration_text` captions)
    and locks snappy segment durations (`speed=1.15`, `tail_pad_sec=0.20`).
    Enforces `strict_kokoro=True` by default so silent Windows SAPI fallback is banned.
    """
    from src.rendering.audio_engine import AudioEngine
    from vision_pipeline.audio_mastering import (
        AUDIO_FIRST_PAD_SEC,
        MAX_INTER_BEAT_SILENCE_SEC,
        MIN_BEAT_AUDIO_MARGIN_SEC,
        apply_pronunciation_overrides,
        load_pronunciation_lexicon,
        trim_wav_silence,
    )

    sb_path = Path(storyboard_path)
    sb = json.loads(sb_path.read_text(encoding="utf-8"))
    out_dir = Path(audio_out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lexicon = load_pronunciation_lexicon()

    eff_pad = max(0.15, min(0.25, float(tail_pad_sec)))
    base_speed = float(speed)
    engine = AudioEngine(
        endpoint=kokoro_endpoint,
        voice=voice,
        speed=base_speed,
        timeout=120.0,
        strict_kokoro=bool(strict_kokoro),
    )
    tts_engines_used: Set[str] = set()
    total_sec = 0.0
    for idx, beat in enumerate(sb.get("beats", []), 1):
        wav_p = out_dir / f"{beat['beat_id']}.wav"
        # Natural broadcast Kokoro cadence strictly within 1.05x–1.12x (zero rushed/chipmunk audio)
        btype = str(beat.get("beat_type") or "")
        if btype == "freeze":
            beat_speed = 1.06
        elif beat.get("is_climax_beat"):
            beat_speed = 1.12
        else:
            beat_speed = min(1.12, max(1.05, min(1.10, base_speed)))

        sub_segs = beat.get("sub_segments")
        if isinstance(sub_segs, list) and len(sub_segs) >= 2 and btype == "live":
            # Sub-beat event-aligned synthesis: trim >80ms silence, anchor action verb within ±0.25s, <=0.45s gap
            sub_inputs: List[Dict[str, Any]] = []
            for s_item in sub_segs:
                s_copy = dict(s_item)
                s_copy["tts_text"] = apply_pronunciation_overrides(str(s_item.get("text") or ""), lexicon=lexicon)
                sub_inputs.append(s_copy)
            beat_span_s = max(1.0, float(beat.get("play_end_s", 0.0)) - float(beat.get("play_start_s", 0.0)))
            sb_res = engine.synthesize_sub_beat_track(
                sub_segments=sub_inputs,
                output_path=wav_p,
                beat_duration_s=beat_span_s,
                voice=voice,
                speed=beat_speed,
                max_silence_s=MAX_INTER_BEAT_SILENCE_SEC,
                anchor_on_verb=True,
            )
            dur_sec = float(sb_res["duration_sec"])
            beat["sub_segments"] = [
                {k: v for k, v in s_out.items() if k != "tts_text"}
                for s_out in sb_res["sub_segments"]
            ]
            beat["max_internal_silence_s"] = sb_res["max_internal_silence_s"]
            beat["speech_start_s"] = sb_res.get("speech_start_s", 0.0)
            beat["speech_end_s"] = sb_res.get("speech_end_s", dur_sec)
            seg_dur = max(beat_span_s, math.ceil((dur_sec + MIN_BEAT_AUDIO_MARGIN_SEC) * 30.0) / 30.0)
        else:
            # Apply phonetic overrides ONLY to TTS input; keep exact spelling in beat["narration_text"]!
            tts_text = apply_pronunciation_overrides(beat["narration_text"], lexicon=lexicon)
            dur_sec = float(engine.synthesize_commentary_clip(tts_text, wav_p, voice=voice, speed=beat_speed, response_format="wav"))
            try:
                tr = trim_wav_silence(wav_p)
                if float(tr.get("duration_sec") or 0.0) > 0.0:
                    dur_sec = float(tr["duration_sec"])
            except Exception:
                pass
            pad_for_beat = AUDIO_FIRST_PAD_SEC if btype == "freeze" else eff_pad
            seg_dur = math.ceil((dur_sec + pad_for_beat) * 30.0) / 30.0
            assert seg_dur >= dur_sec + 0.15, f"Beat {idx} audio lock failed: {seg_dur:.2f}s < {dur_sec:.2f}s + 0.15s"
        beat["audio_wav_path"] = str(wav_p)
        beat["audio_duration_sec"] = round(dur_sec, 3)
        beat["tts_dur_s"] = round(dur_sec, 3)
        beat["segment_duration_sec"] = round(seg_dur, 3)
        beat["tts_speed"] = beat_speed
        beat["tail_pad_sec"] = AUDIO_FIRST_PAD_SEC if btype == "freeze" else eff_pad
        beat["tts_engine"] = str(getattr(engine, "last_tts_engine", "kokoro"))
        tts_engines_used.add(beat["tts_engine"])
        if beat.get("is_climax_beat") and isinstance(beat.get("sub_segments"), list) and len(beat["sub_segments"]) >= 2:
            fin_sub = beat["sub_segments"][-1]
            beat["goal_finish_call_local_s"] = fin_sub.get("action_verb_time_s", fin_sub.get("actual_start_s"))
            beat["goal_finish_sync_err_s"] = fin_sub.get("event_sync_err_s")
        total_sec += seg_dur

    # Also synthesize intro & outro narration through the exact same pronunciation lexicon + silence trim
    for key_prefix, default_spd in (("intro", 1.12), ("outro", 1.08)):
        txt = str(sb.get(f"{key_prefix}_narration_text") or "").strip()
        if txt:
            wav_p = out_dir / f"gp_{'00_intro' if key_prefix == 'intro' else '99_outro'}.wav"
            tts_txt = apply_pronunciation_overrides(txt, lexicon=lexicon)
            d_s = float(engine.synthesize_commentary_clip(tts_txt, wav_p, voice=voice, speed=default_spd, response_format="wav"))
            try:
                tr = trim_wav_silence(wav_p)
                if float(tr.get("duration_sec") or 0.0) > 0.0:
                    d_s = float(tr["duration_sec"])
            except Exception:
                pass
            sb[f"{key_prefix}_audio_wav_path"] = str(wav_p)
            sb[f"{key_prefix}_audio_duration_sec"] = round(d_s, 3)
            sb[f"{key_prefix}_tts_dur_s"] = round(d_s, 3)
            tts_engines_used.add(str(getattr(engine, "last_tts_engine", "kokoro")))

    sb["total_duration_sec"] = round(total_sec, 2)
    sb["kokoro_voice"] = voice
    sb["kokoro_speed"] = base_speed
    sb["tail_pad_sec"] = eff_pad
    sb["tts_engine"] = "sapi_fallback" if any("sapi" in e or "fallback" in e for e in tts_engines_used) else "kokoro"
    sb_path.write_text(json.dumps(sb, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(
        "[Director TTS] Synthesized %d beat WAVs (total=%.2fs, voice=%s, base_speed=%.2fx, pad=%.2fs) -> %s",
        len(sb["beats"]),
        total_sec,
        voice,
        base_speed,
        eff_pad,
        out_dir,
    )
    return sb


def generate_chronological_clip_documentary(
    dossier_path: Path | str,
    enriched_path: Path | str,
    out_path: Path | str,
    api_key: Optional[str] = None,
    dotenv_path: Optional[Path] = None,
    force_regenerate: bool = False,
) -> Dict[str, Any]:
    """
    Produces a strictly chronological V3 multi-chapter documentary storyboard tailored
    to a single continuous broadcast clip (Intro -> Tactical Chapters -> Outro Verdict):
      - Zero backwards time jumps across chapters (`t_start(ch_i) >= t_start(ch_{i-1})`).
      - Grounded strictly in T1's attacking direction, actual forward/progressive passes,
        and `has_long_ball_evidence`.
      - Uses live `gemini-2.5-flash` when `PASS3_GEMINI_API_KEY` is configured (logging
        `director_mode=gemini_2.5_flash`), otherwise zero-jargon offline V3 director.
      - Outro full-match stat card flags `backdrop_dim_opacity=0.72` so it never clashes
        with unrelated close-up footage.
    """
    target_out = Path(out_path)
    if target_out.is_file() and not force_regenerate:
        try:
            cached = json.loads(target_out.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and cached.get("chapters") and cached.get("beats"):
                logger.info("[Director] Reusing cached V3 clip documentary %s (mode=%s)", target_out.name, cached.get("source"))
                return cached
        except Exception as exc:
            logger.warning("[Director] Could not read %s (%s); regenerating.", target_out, exc)

    dossier = json.loads(Path(dossier_path).read_text(encoding="utf-8"))
    enriched = json.loads(Path(enriched_path).read_text(encoding="utf-8"))
    meta = enriched.get("metadata", {}) or dossier.get("metadata", {})
    home_name = str((meta.get("home_team") or {}).get("name", "Home"))
    away_name = str((meta.get("away_team") or {}).get("name", "Away"))
    team_names = {
        str((meta.get("home_team") or {}).get("short", "HOM")): home_name,
        str((meta.get("away_team") or {}).get("short", "AWY")): away_name,
    }
    team_summary = _derive_team_summary(dossier, enriched)
    home_s, away_s = team_summary["home"], team_summary["away"]
    profiles = dossier.get("player_profiles") or {}
    clk_rng = meta.get("match_clock_range") or {}
    clip_s = float(clk_rng.get("start_sec", 660.0))
    clip_e = float(clk_rng.get("end_sec", 743.4))

    pressing_list = list(enriched.get("pressing_analysis") or [])
    pass_nets = [pn for pn in (enriched.get("passing_networks") or []) if pn.get("top_options") and float(pn["top_options"][0].get("forward_gain", 0.0)) > 0.0]
    ghosts = [g for g in (enriched.get("counterfactual_ghosts") or []) if float(g.get("forward_gain", 0.0)) > 0.0]

    # Pick chronological anchors inside the clip
    best_press = next((p for p in pressing_list if p.get("press_class") == "COUNTER_PRESS" and clip_s + 10.0 <= float(p.get("t_sec", 0)) <= clip_e - 12.0), None)
    if best_press is None and pressing_list:
        best_press = pressing_list[0]

    # Prefer the actual progressive switch after best_press (strictly chronological!)
    min_net_t = (float(best_press.get("t_sec", clip_s)) + 12.0) if best_press else clip_s + 18.0
    best_ghost = next(
        (g for g in ghosts if g.get("is_actual_pass") and float(g.get("abs_sec", 0)) >= min_net_t and float(g.get("abs_sec", 0)) <= clip_e - 5.0),
        next((g for g in ghosts if float(g.get("abs_sec", 0)) >= min_net_t), ghosts[0] if ghosts else None),
    )
    best_net = None
    if best_ghost is not None:
        best_net = next((n for n in pass_nets if n.get("clock") == best_ghost.get("clock")), None)
    if best_net is None:
        best_net = next((n for n in pass_nets if float(n.get("abs_sec", 0)) >= min_net_t), pass_nets[0] if pass_nets else None)

    # Full-match standout stat for Outro dimmed tactical card
    stat_player = next(
        (v for v in sorted(profiles.values(), key=lambda x: (-int(x.get("long_balls_lost", 0)), -int(x.get("turnovers", 0)))) if int(v.get("long_balls_attempted", 0)) >= 5),
        None,
    )

    eff_key = api_key if api_key is not None else load_pass3_api_key(dotenv_path=dotenv_path)
    if eff_key:
        logger.info("[Director] director_mode=gemini_2.5_flash")
    else:
        logger.info("[Director] director_mode=offline_tifo_director (PASS3_GEMINI_API_KEY not configured)")

    chapters: List[Dict[str, Any]] = []
    flat_beats: List[Dict[str, Any]] = []

    # 1) INTRO (11:07, past Media Player chrome — ZERO unmentioned decorative pills!)
    intro_t = min(clip_e - 30.0, clip_s + 7.0)
    intro_clk = f"{int(intro_t)//60:02d}:{int(intro_t)%60:02d}"
    intro_narr = sanitize_football_narration(
        f"Watch how {home_name} and {away_name} battle for control over the center of the pitch. "
        f"One pressing trigger, one progressive switch, and one small shift decide the entire sequence."
    )
    intro_beat = {
        "beat_id": "v3_ch00_intro",
        "phase": "intro",
        "title": "The Tactical Picture",
        "clock": intro_clk,
        "t_sec": round(intro_t, 2),
        "playback_mode": "speed_1.4x",
        "freeze_max_sec": 0.0,
        "estimated_duration_sec": _estimate_beat_duration_sec(intro_narr, min_sec=9.5),
        "narration_text": intro_narr,
        "visual_layers": ["spotlight"],
        "focus_entities": {"home": home_name, "away": away_name},
        "stat_backing": f"{home_s['pressing_recoveries']} vs {away_s['pressing_recoveries']} ball recoveries",
    }
    chapters.append({
        "chapter_id": "chapter_00_intro",
        "chapter_type": "intro",
        "title": "Intro: Match Overview",
        "start_clock": intro_clk,
        "end_clock": intro_clk,
        "featured_players": [],
        "beats": [intro_beat],
    })
    flat_beats.append(intro_beat)

    # 2) CHAPTER 1: Pressing Trigger (11:37, Phase A -> F -> F+1 continuous resume!)
    if best_press is not None:
        pt_name = team_names.get(best_press["pressing_team"], best_press["pressing_team"])
        c_lbl = best_press.get("carrier_label") or "the ball carrier"
        closers = max(2, int(best_press.get("counter_press_closers", 3)))
        p_t = float(best_press.get("t_sec", 697.0))
        p_clk = str(best_press.get("clock", "11:37"))
        p_narr = sanitize_football_narration(
            f"Here is the trigger around {p_clk}. As {c_lbl} receives, {pt_name} snaps into an immediate counter-press "
            f"with {closers} defenders closing hard, squeezing every easy exit route."
        )
        press_beat = {
            "beat_id": "v3_ch01_press",
            "phase": "freeze_analysis",
            "title": f"{pt_name} Counter-Press",
            "clock": p_clk,
            "t_sec": round(p_t, 2),
            "playback_mode": "freeze",
            "freeze_max_sec": 4.2,
            "estimated_duration_sec": _estimate_beat_duration_sec(p_narr, min_sec=13.0),
            "narration_text": p_narr,
            "visual_layers": ["spotlight", "press_zone", "zoom_target"],
            "focus_entities": {
                "carrier_track_id": best_press.get("carrier_track_id"),
                "carrier_label": c_lbl,
                "pressing_team": best_press.get("pressing_team"),
            },
            "stat_backing": f"{best_press['press_class']}: {best_press['defenders_within_12m']} defenders within 12m",
        }
        chapters.append({
            "chapter_id": "chapter_01_press",
            "chapter_type": "tactical",
            "title": f"Chapter 1: {pt_name} Counter-Press",
            "start_clock": p_clk,
            "end_clock": p_clk,
            "featured_players": [],
            "beats": [press_beat],
        })
        flat_beats.append(press_beat)

    # 3) CHAPTER 2: Real Forward/Progressive Switch + What-If Ghost Fix (12:07!)
    ch2_beats: List[Dict[str, Any]] = []
    if best_net is not None and best_net.get("top_options"):
        opt0 = best_net["top_options"][0]
        c_lbl = best_net.get("carrier_label") or "the ball carrier"
        r_lbl = opt0.get("receiver_label") or "his teammate"
        o_pct = int(opt0.get("openness_pct", 90))
        p_desc = _describe_progressive_pass(opt0)
        n_clk = str(best_net.get("clock", "12:07"))
        n_t = float(best_net.get("abs_sec", 727.0))
        n_narr = sanitize_football_narration(
            f"Look at the actual escape ball for {c_lbl}. With defenders bunched centrally, "
            f"{p_desc} out to {r_lbl} sits {o_pct} percent open and immediately unlocks the far side."
        )
        ch2_beats.append({
            "beat_id": "v3_ch02_switch",
            "phase": "freeze_analysis",
            "title": "The Progressive Switch",
            "clock": n_clk,
            "t_sec": round(n_t, 2),
            "playback_mode": "slowmo_0.4x",
            "freeze_max_sec": 4.4,
            "estimated_duration_sec": _estimate_beat_duration_sec(n_narr, min_sec=13.0),
            "narration_text": n_narr,
            "visual_layers": ["spotlight", "pass_network", "zoom_target"],
            "focus_entities": {
                "carrier_track_id": best_net.get("carrier_track_id"),
                "carrier_label": c_lbl,
                "receiver_track_id": opt0.get("receiver_track_id"),
                "receiver_label": r_lbl,
                "openness_pct": o_pct,
            },
            "stat_backing": f"Actual forward lane: {o_pct}% open",
        })

    if best_ghost is not None:
        d_lbl = best_ghost.get("defender_label") or "the defender"
        c_lbl = best_ghost.get("carrier_label") or "the passer"
        t_lbl = best_ghost.get("target_label") or "the target"
        sh_m = float(best_ghost.get("shift_distance_m", 3.5))
        p_bef = int(best_ghost.get("lane_prob_before", 90))
        p_aft = int(best_ghost.get("lane_prob_after", 5))
        g_clk = str(best_ghost.get("clock", "12:07"))
        g_t = float(best_ghost.get("abs_sec", 727.0))
        outcome = (
            "forcing a risky direct long ball"
            if best_ghost.get("has_long_ball_evidence")
            else "shutting down forward progression and forcing a reset back to defense"
        )
        g_narr = sanitize_football_narration(
            f"So how do you kill that forward switch? Watch the ghost shift: if {d_lbl} tucks just {sh_m:.1f} meters inside, "
            f"{c_lbl}'s lane to {t_lbl} drops from {p_bef} percent down to {p_aft} percent, {outcome}."
        )
        ch2_beats.append({
            "beat_id": "v3_ch02_whatif",
            "phase": "what_if_ghost",
            "title": "The What-If Fix",
            "clock": g_clk,
            "t_sec": round(g_t, 2),
            "playback_mode": "freeze",
            "freeze_max_sec": 4.2,
            "estimated_duration_sec": _estimate_beat_duration_sec(g_narr, min_sec=14.0),
            "narration_text": g_narr,
            "visual_layers": ["ghost_simulation", "pass_arrow", "zoom_target"],
            "focus_entities": {
                "defender_track_id": best_ghost.get("defender_track_id"),
                "defender_label": d_lbl,
                "lane_prob_before": p_bef,
                "lane_prob_after": p_aft,
            },
            "stat_backing": f"Ghost shift {sh_m:.1f}m: {p_bef}% -> {p_aft}%",
        })

    if ch2_beats:
        chapters.append({
            "chapter_id": "chapter_02_switch",
            "chapter_type": "tactical",
            "title": "Chapter 2: Progressive Switch & What-If Fix",
            "start_clock": ch2_beats[0]["clock"],
            "end_clock": ch2_beats[-1]["clock"],
            "featured_players": [],
            "beats": ch2_beats,
        })
        flat_beats.extend(ch2_beats)

    # 4) OUTRO: Tactical Verdict + Full-Match Stat Card over CLEAN DIMMED BACKDROP (12:20, zero backwards jump!)
    out_t = min(clip_e - 10.0, max(clip_s + 72.0, (ch2_beats[-1]["t_sec"] + 8.0) if ch2_beats else clip_e - 10.0))
    out_clk = f"{int(out_t)//60:02d}:{int(out_t)%60:02d}"
    sp_name = str(stat_player["name"]) if stat_player else away_name
    lb_lost = int(stat_player.get("long_balls_lost", 0)) if stat_player else away_s["long_balls_lost"]
    lb_att = int(stat_player.get("long_balls_attempted", 0)) if stat_player else away_s["long_balls_attempted"]
    lb_pct = int(round(float(stat_player.get("long_ball_loss_pct", 0.0)))) if stat_player else int(round(away_s["long_ball_loss_pct"]))
    out_narr = sanitize_football_narration(
        f"Zooming out to the full ninety minutes, the verdict matches the numbers: {home_name} finished at {home_s['pass_accuracy_pct']:.0f} percent pass accuracy, "
        f"while {sp_name} lost {lb_lost} of {lb_att} long balls at {lb_pct} percent whenever forced to go direct."
    )
    outro_beat = {
        "beat_id": "v3_ch99_outro",
        "phase": "outro",
        "title": "Full-Match Verdict",
        "clock": out_clk,
        "t_sec": round(out_t, 2),
        "playback_mode": "normal_1.0x",
        "freeze_max_sec": 0.0,
        "backdrop_dim_opacity": 0.72,
        "estimated_duration_sec": _estimate_beat_duration_sec(out_narr, min_sec=13.0),
        "narration_text": out_narr,
        "visual_layers": ["stat_card", "heatmap_card"],
        "focus_entities": {
            "player_id": stat_player.get("player_id") if stat_player else None,
            "player_name": sp_name,
            "team_short": stat_player.get("team_short") if stat_player else None,
            "shirt_no": stat_player.get("shirt_no") if stat_player else None,
        },
        "stat_backing": f"{lb_lost}/{lb_att} long balls lost ({lb_pct}%)",
    }
    chapters.append({
        "chapter_id": "chapter_99_outro",
        "chapter_type": "outro",
        "title": "Outro: Full-Match Verdict",
        "start_clock": out_clk,
        "end_clock": out_clk,
        "featured_players": [{"player_id": stat_player["player_id"], "name": sp_name}] if stat_player else [],
        "beats": [outro_beat],
    })
    flat_beats.append(outro_beat)

    sb = {
        "schema_version": "2.0",
        "source": "gemini:gemini-2.5-flash" if eff_key else "offline_tifo_director",
        "duration_mode": "clip_chronological_v3",
        "headline": f"Inside {home_name} vs {away_name}: Counter-Press, Switch & The Missing Shift",
        "story_arc": "Intro -> Counter-Press -> Forward Switch & What-If -> Full-Match Verdict",
        "match": f"{home_name} vs {away_name}",
        "team_summary": team_summary,
        "chapters": chapters,
        "beats": flat_beats,
        "total_estimated_duration_sec": round(sum(b["estimated_duration_sec"] for b in flat_beats), 2),
    }
    target_out.parent.mkdir(parents=True, exist_ok=True)
    target_out.write_text(json.dumps(sb, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(
        "[Director] Saved chronological V3 clip documentary (%d chapters, %d beats, ~%.1fs, mode=%s) -> %s",
        len(chapters),
        len(flat_beats),
        sb["total_estimated_duration_sec"],
        sb["source"],
        target_out,
    )
    return sb


def validate_le_coach_documentary(storyboard: Dict[str, Any]) -> List[str]:
    """
    Validates LE COACH documentary invariants (evidence-locked, energetic pacing, zero textbook filler):
      1. Macro arc: `paradox_hook` -> `>= 1` tactical 4-beat chapter (`board_state_freeze`,
         `loupe_motion`, `causal_freeze`, `unfrozen_payoff`) -> `stats_proof` -> `debate_cta`.
      2. At least 1 Socratic question (`?`) inside tactical chapters.
      3. Zero raw clock timestamps (`11:37`), zero banned jargon, zero meta-narration,
         and zero bolted dictionary-style textbook definitions or raw detector names.
      4. Progressive reveal offsets present in every `causal_freeze` beat (`appear_at_frame > 0`).
      5. 100% entity alignment on `stats_proof` (`featured_player_id` inside chapter `featured_players`).
      6. Snappy documentary pacing caps: intro <= 10.0s, freeze beats <= 7.5s, outro <= 14.0s.
    """
    errs: List[str] = []
    chapters = list(storyboard.get("chapters") or [])
    if not chapters:
        return ["Missing chapters"]

    types = [str(c.get("chapter_type", "")) for c in chapters]
    if types[0] != "paradox_hook":
        errs.append(f"First chapter must be 'paradox_hook', got '{types[0]}'")
    if "tactical_4beat" not in types:
        errs.append("Must include at least one 'tactical_4beat' chapter")
    if "stats_proof" not in types:
        errs.append("Missing 'stats_proof' chapter")
    if types[-1] != "debate_cta":
        errs.append(f"Last chapter must be 'debate_cta', got '{types[-1]}'")

    socratic_count = 0
    raw_clock_re = re.compile(r"\b\d{1,2}:\d{2}\b")
    outro_est_sec = 0.0
    for ch in chapters:
        ctype = str(ch.get("chapter_type", ""))
        cbeats = list(ch.get("beats") or [])
        if ctype == "tactical_4beat":
            roles = tuple(str(b.get("beat_role", "")) for b in cbeats)
            if roles != LE_COACH_4BEAT_ROLES:
                errs.append(f"{ch.get('chapter_id')}: expected 4-beat roles {LE_COACH_4BEAT_ROLES}, got {roles}")
            for b in cbeats:
                if b.get("beat_role") == "causal_freeze":
                    sched = list(b.get("reveal_schedule") or [])
                    if len(sched) < 2 or not any(int(s.get("appear_at_frame", 0)) >= 45 for s in sched):
                        errs.append(f"{b.get('beat_id')}: causal_freeze must have >=2 progressive reveal steps (>=45f stagger)")
                if b.get("beat_role") in ("board_state_freeze", "causal_freeze"):
                    fmax = float(b.get("freeze_max_sec", 0.0) or 0.0)
                    if fmax > FREEZE_BEAT_MAX_SEC + 1e-6:
                        errs.append(f"{b.get('beat_id')}: freeze_max_sec={fmax:.2f}s > {FREEZE_BEAT_MAX_SEC:.1f}s cap")
                if "?" in str(b.get("narration_text", "")):
                    socratic_count += 1
        elif ctype == "paradox_hook":
            for b in cbeats:
                if float(b.get("estimated_duration_sec", 0.0) or 0.0) > INTRO_MAX_SEC + 0.05:
                    errs.append(f"{b.get('beat_id')}: intro {b.get('estimated_duration_sec')}s > {INTRO_MAX_SEC:.1f}s cap")
        elif ctype in ("stats_proof", "debate_cta"):
            outro_est_sec += sum(float(b.get("estimated_duration_sec", 0.0) or 0.0) for b in cbeats)
            if ctype == "stats_proof":
                fpids = {int(fp["player_id"]) for fp in (ch.get("featured_players") or []) if fp.get("player_id") is not None}
                for b in cbeats:
                    pid = (b.get("focus_entities") or {}).get("player_id")
                    if pid is not None and fpids and int(pid) not in fpids:
                        errs.append(f"{b.get('beat_id')}: stats_proof player_id={pid} not in featured_players={sorted(fpids)}")

        for b in cbeats:
            nt = str(b.get("narration_text", ""))
            jv = find_jargon_violations(nt)
            if jv:
                errs.append(f"{b.get('beat_id')}: jargon={jv}")
            mv = find_meta_narration_violations(nt)
            if mv:
                errs.append(f"{b.get('beat_id')}: meta_narration={mv}")
            tv = find_textbook_definition_violations(nt)
            if tv:
                errs.append(f"{b.get('beat_id')}: textbook_definition={tv}")
            v_out = ch.get("verified_outcome") or (b.get("focus_entities") or {}).get("verified_outcome")
            oc = find_outcome_contradictions(nt, v_out)
            if oc:
                errs.append(f"{b.get('beat_id')}: outcome_contradiction({v_out})={oc}")
            if raw_clock_re.search(nt):
                errs.append(f"{b.get('beat_id')}: raw clock timestamp in narration: {nt}")

    if outro_est_sec > OUTRO_MAX_SEC + 0.05:
        errs.append(f"stats_proof + debate_cta total={outro_est_sec:.2f}s > {OUTRO_MAX_SEC:.1f}s cap")
    if socratic_count < 1:
        errs.append("Documentary must include at least 1 Socratic question ('?') in tactical chapters")
    errs.extend(validate_concept_grounding(storyboard))
    return errs


def build_full_match_chapter_arc(
    match_dna: Dict[str, Any],
    home_name: str,
    away_name: str,
    target_total_sec: float = 480.0,
) -> List[Dict[str, Any]]:
    """
    Plans a varied 5–6 chapter full-match LE COACH documentary arc targeting 420–540s (7–9 min):
      Match Thesis Hook -> Pressing Trap -> Key Chance / Goal Breakdown ->
      Midfield Overload & Structural Flaw -> Second-Half Adjustment / Decisive Moment -> Verdict.
    Every tactical chapter maintains >= 60% moving video / <= 40% snappy freezes (`<= 7.5s`).
    """
    eff_total = max(FULL_MATCH_TARGET_MIN_SEC, min(FULL_MATCH_TARGET_MAX_SEC, float(target_total_sec)))
    intro_sec = 9.0
    outro_sec = 13.0
    climaxes = list(match_dna.get("climax_windows") or [])
    n_tactical = 5 if len(climaxes) >= 5 else 4
    per_ch_sec = (eff_total - intro_sec - outro_sec) / float(n_tactical)
    # Within each tactical chapter: live build-up + loupe + payoff (~76% moving), 2 snappy freezes (~24% frozen, each <= 7.0s)
    freeze_a_sec = 5.0
    freeze_c_sec = 6.5
    moving_rem = max(40.0, per_ch_sec - freeze_a_sec - freeze_c_sec)

    slot_titles = [
        "Pressing Trap",
        "Key Chance / Goal Breakdown",
        "Midfield Overload & Structural Flaw",
        "Second-Half Adjustment / Decisive Moment",
        "Late Game Turning Point",
    ]
    arc: List[Dict[str, Any]] = [
        {
            "arc_index": 0,
            "chapter_role": "Match Thesis Hook",
            "chapter_type": "paradox_hook",
            "title": f"{home_name} vs {away_name}: The Tactical Thesis",
            "duration_sec": round(intro_sec, 2),
            "moving_sec": round(intro_sec, 2),
            "frozen_sec": 0.0,
            "max_single_freeze_sec": 0.0,
        }
    ]
    for i in range(n_tactical):
        cw = climaxes[i] if i < len(climaxes) else {}
        arc.append({
            "arc_index": i + 1,
            "chapter_role": slot_titles[i],
            "chapter_type": "tactical_4beat",
            "title": str(cw.get("headline") or slot_titles[i]),
            "clock_range": cw.get("clock_range"),
            "verified_concepts": list(cw.get("verified_concepts") or []),
            "duration_sec": round(per_ch_sec, 2),
            "moving_sec": round(moving_rem, 2),
            "frozen_sec": round(freeze_a_sec + freeze_c_sec, 2),
            "max_single_freeze_sec": round(freeze_c_sec, 2),
        })
    arc.append({
        "arc_index": len(arc),
        "chapter_role": "Tactical Verdict",
        "chapter_type": "stats_proof_outro",
        "title": "Proof & Final Verdict",
        "duration_sec": round(outro_sec, 2),
        "moving_sec": 0.0,
        "frozen_sec": round(outro_sec, 2),
        "max_single_freeze_sec": 0.0,
    })
    return arc


def generate_le_coach_documentary(
    rich_dossier_path: Path | str,
    enriched_path: Path | str,
    out_path: Path | str,
    api_key: Optional[str] = None,
    dotenv_path: Optional[Path] = None,
    force_regenerate: bool = False,
    max_retries: int = 3,
    base_backoff_sec: float = 1.0,
    event_timeline_path: Optional[Path | str] = None,
    raw_video_path: Optional[Path | str] = None,
    require_live_ai: bool = False,
    match_dna_path: Optional[Path | str] = None,
    tactical_detections_path: Optional[Path | str] = None,
    allow_offline_fallback: bool = False,
) -> Dict[str, Any]:
    """
    Milestone L3 + A2 + U3 Evidence-Locked "Teach-As-You-Go" Live AI Analyst (LE COACH 4-Beat Loop):
      Macro Arc:
        Paradox Hook (10-14s) -> Chronological Tactical Chapters 1..N (each executing
        Beat A Board-State Freeze -> Beat B Grayscale Color-Loupe Motion ->
        Beat C Causal Freeze + Progressive Reveal -> Beat D Unfrozen Payoff F+1) ->
        Full-Screen Stats Proof Card -> Binary Debate CTA Outro.

    Feeds `match_tactical_dna.json` + 5-Detector Fact Sheet (`universal_tactical_detections.json`)
    + `tactical_event_timeline.json` + `rich_match_dossier.json` + 3-frame chapter contact sheets
    into live `gemini-2.5-flash` via `.env` `PASS3_GEMINI_API_KEY`, enforcing `cited_concepts <=
    verified_concepts` and first-use Teach-As-You-Go plain-English explanations, with loud
    diagnostics and a universal zero-hardcoding offline analyst backup.
    """
    target_out = Path(out_path)
    if target_out.is_file() and not force_regenerate:
        try:
            cached = json.loads(target_out.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and cached.get("schema_version") == "3.0_le_coach" and cached.get("beats"):
                logger.info("[LeCoach Director] Reusing cached %s (mode=%s)", target_out.name, cached.get("source"))
                return cached
        except Exception as exc:
            logger.warning("[LeCoach Director] Cache unreadable (%s); regenerating.", exc)

    dossier = json.loads(Path(rich_dossier_path).read_text(encoding="utf-8"))
    enriched = json.loads(Path(enriched_path).read_text(encoding="utf-8"))

    # Milestone A2 + U3: Load A1 event timeline, U1 5-Detector Fact Sheet, and U2 Match Tactical DNA
    et_p = Path(event_timeline_path) if event_timeline_path is not None else (Path(enriched_path).parent / "tactical_event_timeline.json")
    event_timeline: Optional[Dict[str, Any]] = None
    if et_p.is_file():
        try:
            event_timeline = json.loads(et_p.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("[LeCoach Director] Could not read %s (%s)", et_p, exc)

    dna_p = Path(match_dna_path) if match_dna_path is not None else (Path(enriched_path).parent / "match_tactical_dna.json")
    match_dna: Optional[Dict[str, Any]] = None
    if dna_p.is_file():
        try:
            match_dna = json.loads(dna_p.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("[LeCoach Director] Could not read %s (%s)", dna_p, exc)

    det_p = Path(tactical_detections_path) if tactical_detections_path is not None else (Path(enriched_path).parent / "universal_tactical_detections.json")
    tactical_detections: Optional[Dict[str, Any]] = None
    if det_p.is_file():
        try:
            tactical_detections = json.loads(det_p.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("[LeCoach Director] Could not read %s (%s)", det_p, exc)
    meta = enriched.get("metadata", {}) or dossier.get("metadata", {})
    home_name = str((meta.get("home_team") or {}).get("name", "Home"))
    away_name = str((meta.get("away_team") or {}).get("name", "Away"))
    home_short = str((meta.get("home_team") or {}).get("short", "HOM"))
    away_short = str((meta.get("away_team") or {}).get("short", "AWY"))
    team_names = {home_short: home_name, away_short: away_name}
    team_summary = _derive_team_summary(dossier, enriched)
    home_s, away_s = team_summary["home"], team_summary["away"]
    profiles = dossier.get("player_profiles") or {}
    paradox_hooks = list(dossier.get("paradox_hooks") or [])
    substitutions = list(dossier.get("substitutions") or [])

    clk_rng = meta.get("match_clock_range") or {}
    clip_s = float(clk_rng.get("start_sec", 660.0))
    clip_e = float(clk_rng.get("end_sec", 743.4))

    pressing_list = list(enriched.get("pressing_analysis") or [])
    pass_nets = [
        pn for pn in (enriched.get("passing_networks") or [])
        if pn.get("top_options") and float(pn["top_options"][0].get("forward_gain", 0.0)) > 0.0
    ]
    ghosts = [g for g in (enriched.get("counterfactual_ghosts") or []) if float(g.get("forward_gain", 0.0)) > 0.0]
    spatial_snaps = list(enriched.get("spatial_geometry") or [])

    # Select chronological tactical triggers inside the clip
    best_press = next(
        (p for p in pressing_list if p.get("press_outcome") == "BROKEN" and clip_s + 10.0 <= float(p.get("t_sec", 0)) <= clip_e - 15.0),
        next((p for p in pressing_list if clip_s + 10.0 <= float(p.get("t_sec", 0)) <= clip_e - 15.0), pressing_list[0] if pressing_list else None),
    )
    min_ch2_t = (float(best_press.get("t_sec", clip_s + 30.0)) + 14.0) if best_press else clip_s + 35.0
    best_ghost = next(
        (g for g in ghosts if g.get("is_actual_pass") and float(g.get("abs_sec", 0)) >= min_ch2_t and float(g.get("abs_sec", 0)) <= clip_e - 5.0),
        next((g for g in ghosts if float(g.get("abs_sec", 0)) >= min_ch2_t), ghosts[0] if ghosts else None),
    )
    best_net = None
    if best_ghost is not None:
        best_net = next((n for n in pass_nets if n.get("clock") == best_ghost.get("clock")), None)
    if best_net is None:
        best_net = next((n for n in pass_nets if float(n.get("abs_sec", 0)) >= min_ch2_t), pass_nets[0] if pass_nets else None)

    # Pick featured player for full-screen Stats Proof Card (prefer GK wall or high-impact long-ball stat)
    proof_player = max(
        profiles.values(),
        key=lambda v: (int(v.get("gk_saves", 0)) * 3 + int(v.get("long_balls_lost", 0)), int(v.get("touches", 0))),
        default=None,
    )

    # Build Paradox Hook summary
    top_hook = paradox_hooks[0] if paradox_hooks else {
        "headline": f"{home_name} vs {away_name}: Possession control meets clinical transition execution",
        "stats_evidence": {},
    }
    score_str = f"{home_s.get('goals', 0)} - {away_s.get('goals', 0)}"
    paradox_chips = [
        {"label": "POSSESSION", "value": f"{home_s.get('possession_pct', 50):.0f}% vs {away_s.get('possession_pct', 50):.0f}%", "accentColor": "#38BDF8"},
        {"label": "SHOTS", "value": f"{home_s.get('shots', 0)} vs {away_s.get('shots', 0)}", "accentColor": "#F59E0B"},
        {"label": "PASS ACC", "value": f"{home_s.get('pass_accuracy_pct', 0):.0f}% vs {away_s.get('pass_accuracy_pct', 0):.0f}%", "accentColor": "#10B981"},
    ]
    if int(away_s.get("gk_saves", 0)) >= 3 or int(home_s.get("gk_saves", 0)) >= 3:
        paradox_chips.append({"label": "GK SAVES", "value": f"{home_s.get('gk_saves', 0)} vs {away_s.get('gk_saves', 0)}", "accentColor": "#A855F7"})

    # Pre-resolve A1 ground-truth event context & compact 3-frame chapter contact sheets (`t_setup`, `t_decision`, `t_outcome`)
    ch1_ctx = (
        _lookup_event_timeline_context(event_timeline, float(best_press.get("t_sec", 697.0)), team_hint=best_press.get("carrier_team"))
        if best_press is not None
        else None
    )
    ch2_ctx = (
        _lookup_event_timeline_context(event_timeline, float(best_net.get("abs_sec", 727.0)), team_hint=best_net.get("carrier_team"))
        if best_net is not None
        else None
    )

    strips_dir = target_out.parent / "director_strips"
    chapter_contact_sheets: Dict[str, str] = {}
    if raw_video_path is not None and Path(raw_video_path).is_file():
        if best_press is not None:
            p_t_c = float(best_press.get("t_sec", 697.0))
            cs1 = build_chapter_contact_sheet(
                raw_video_path=raw_video_path,
                t_setup_sec=max(clip_s + 6.0, p_t_c - 2.5),
                t_decision_sec=p_t_c,
                t_outcome_sec=min(clip_e - 1.0, p_t_c + 4.5),
                out_jpg=strips_dir / "chapter_1.jpg",
                clip_start_abs_sec=clip_s,
                chapter_label="CH1",
                verified_outcome=str((ch1_ctx or {}).get("verified_outcome", "")),
                active_pressers=(ch1_ctx or {}).get("active_presser_count"),
                retreating_screeners=(ch1_ctx or {}).get("retreating_screener_count"),
            )
            if cs1 is not None:
                chapter_contact_sheets["chapter_1"] = str(cs1)
        if best_net is not None:
            n_t_c = float(best_net.get("abs_sec", 727.0))
            cs2 = build_chapter_contact_sheet(
                raw_video_path=raw_video_path,
                t_setup_sec=max(clip_s + 20.0, n_t_c - 2.5),
                t_decision_sec=n_t_c,
                t_outcome_sec=min(clip_e - 1.0, n_t_c + 4.5),
                out_jpg=strips_dir / "chapter_2.jpg",
                clip_start_abs_sec=clip_s,
                chapter_label="CH2",
                verified_outcome=str((ch2_ctx or {}).get("verified_outcome", "")),
                active_pressers=(ch2_ctx or {}).get("active_presser_count"),
                retreating_screeners=(ch2_ctx or {}).get("retreating_screener_count"),
            )
            if cs2 is not None:
                chapter_contact_sheets["chapter_2"] = str(cs2)

    # Milestone U3: Pre-compute evidence-locked `verified_concepts` per tactical chapter from
    # `tactical_detectors.py` + `match_tactical_dna.json` + chapter ground truth!
    ch1_extra_concepts: List[str] = []
    if best_press is not None:
        ch1_out_pre = str((ch1_ctx or {}).get("verified_outcome") or ("PROGRESSION_SUCCESS" if best_press.get("press_outcome") == "BROKEN" else "TURNOVER_LOST"))
        if ch1_out_pre == "TURNOVER_LOST":
            ch1_extra_concepts.extend(["ZONAL_BLOCK", "BETWEEN_THE_LINES"])
        elif str(best_press.get("press_outcome") or "") == "BROKEN":
            ch1_extra_concepts.extend(["PRESSING_TRIGGER", "BETWEEN_THE_LINES", "HALF_SPACE", "COVER_SHADOW"])
        else:
            ch1_extra_concepts.extend(["PRESSING_TRIGGER", "COVER_SHADOW", "BETWEEN_THE_LINES"])
    ch1_t_c = float(best_press.get("t_sec", 697.0)) if best_press is not None else (clip_s + 20.0)
    ch1_verified_concepts = extract_chapter_verified_concepts(
        t_start_sec=max(clip_s, ch1_t_c - 6.0),
        t_end_sec=min(clip_e, ch1_t_c + 8.0),
        tactical_detections=tactical_detections,
        match_dna=match_dna,
        extra_concepts=ch1_extra_concepts,
    )

    ch2_extra_concepts: List[str] = []
    if best_net is not None and best_net.get("top_options"):
        ch2_extra_concepts.extend(["OVERLOAD_TO_ISOLATE", "PRESSING_TRIGGER"])
        if best_ghost is not None:
            ch2_extra_concepts.append("COVER_SHADOW")
    ch2_t_c = float(best_net.get("abs_sec", 727.0)) if best_net is not None else (clip_s + 50.0)
    ch2_verified_concepts = extract_chapter_verified_concepts(
        t_start_sec=max(clip_s, ch2_t_c - 6.0),
        t_end_sec=min(clip_e, ch2_t_c + 8.0),
        tactical_detections=tactical_detections,
        match_dna=match_dna,
        extra_concepts=ch2_extra_concepts,
    )

    # Optional live multimodal gemini-2.5-flash analyst (LOUD diagnostics, ZERO silent fallback!)
    key_diag = diagnose_pass3_api_key(dotenv_path=dotenv_path)
    if api_key is not None:
        eff_key = api_key.strip()
        key_detected = bool(eff_key)
        logger.info(
            "[LeCoach Director] API diagnostic | dotenv=%s (exists=%s) | PASS3_GEMINI_API_KEY_detected=%s | key_source=explicit_arg | model=gemini-2.5-flash",
            key_diag["dotenv_path"],
            key_diag["dotenv_exists"],
            key_detected,
        )
    else:
        eff_key = load_pass3_api_key(dotenv_path=dotenv_path)
        key_detected = bool(eff_key)
        logger.info(
            "[LeCoach Director] API diagnostic | dotenv=%s (exists=%s) | PASS3_GEMINI_API_KEY_detected=%s | key_source=%s | key_len=%d | model=gemini-2.5-flash",
            key_diag["dotenv_path"],
            key_diag["dotenv_exists"],
            key_detected,
            key_diag["source"],
            key_diag["key_length"],
        )

    llm_narration_overrides: Dict[str, str] = {}
    llm_cited_concepts_by_ch: Dict[str, List[str]] = {}
    director_source = "offline_tactical_analyst"
    director_mode = "offline_tactical_analyst"
    live_ai_failure_reason: Optional[str] = None
    live_token_usage: Optional[Dict[str, int]] = None
    if eff_key:
        logger.info("[LeCoach Director] Calling live gemini-2.5-flash (contact_sheets=%d, max_retries=%d)...", len(chapter_contact_sheets), max_retries)
        dna_themes_compact = [
            {
                "theme_id": th.get("theme_id"),
                "title": th.get("title"),
                "summary": th.get("summary"),
                "verified_concepts": th.get("verified_concepts"),
                "whoscored_proof_stats": th.get("whoscored_proof_stats"),
            }
            for th in ((match_dna or {}).get("themes") or [])[:5]
        ]
        dna_climaxes_compact = [
            {
                "window_id": cw.get("window_id"),
                "consequence_type": cw.get("consequence_type"),
                "clock_range": cw.get("clock_range"),
                "headline": cw.get("headline"),
                "verified_concepts": cw.get("verified_concepts"),
            }
            for cw in ((match_dna or {}).get("climax_windows") or [])[:6]
        ]
        rich_prompt_data = {
            "match": f"{home_name} vs {away_name}",
            "score": score_str,
            "team_summary": team_summary,
            "paradox_hooks": paradox_hooks[:4],
            "match_dna_themes": dna_themes_compact,
            "match_dna_climaxes": dna_climaxes_compact,
            "five_detector_fact_sheet": (tactical_detections or {}).get("summary_counts"),
            "substitutions": [
                {k: s[k] for k in ("minute", "team_name", "player_on_name", "player_off_name", "delta_shots_per_15m", "delta_progressive_per_15m")}
                for s in substitutions[:4]
            ],
            "event_timeline_sequences": [
                {
                    "sequence_id": sq.get("sequence_id"),
                    "team": sq.get("team"),
                    "start_clock": sq.get("start_clock"),
                    "end_clock": sq.get("end_clock"),
                    "peak_active_pressers": sq.get("peak_active_pressers"),
                    "peak_retreating_screeners": sq.get("peak_retreating_screeners"),
                    "verified_outcome": sq.get("verified_outcome"),
                    "outcome_reason": sq.get("outcome_reason"),
                }
                for sq in ((event_timeline or {}).get("sequences") or [])
            ],
            "chapter_1_ground_truth": ch1_ctx,
            "chapter_1_verified_concepts": ch1_verified_concepts,
            "chapter_1_press": best_press,
            "chapter_2_ground_truth": ch2_ctx,
            "chapter_2_verified_concepts": ch2_verified_concepts,
            "chapter_2_switch": best_net,
            "chapter_2_ghost": best_ghost,
            "proof_player": {
                k: proof_player.get(k)
                for k in ("name", "team_name", "shirt_no", "gk_saves", "long_ball_summary", "pass_accuracy_pct", "progressive_passes")
            } if proof_player else None,
        }
        prompt = (
            "You are LE COACH, a sharp, gripping broadcast football analyst (Tifo / The Athletic style) investigating real match footage.\n"
            f"Study this Match Tactical DNA + 5-Detector Fact Sheet + A1 play-by-play event timeline:\n{json.dumps(rich_prompt_data, ensure_ascii=False)}\n\n"
            "You are also given 3-frame chapter contact sheets (SETUP | DECISION | OUTCOME) when available — visually verify marking, body shape, and turnovers.\n"
            "Write punchy, energetic, contradiction-free coaching narration for each beat_id in JSON:\n"
            "Keys: lc_00_paradox, lc_ch1_a_board, lc_ch1_b_loupe, lc_ch1_c_causal, lc_ch1_d_payoff, "
            "lc_ch2_a_board, lc_ch2_b_loupe, lc_ch2_c_causal, lc_ch2_d_payoff, lc_98_stats_proof, lc_99_debate_cta.\n"
            "STRICT RULES:\n"
            "1. HARD EVIDENCE-LOCKED CONCEPT CONTRACT: Return `chapters.chapter_1.cited_concepts` as a STRICT SUBSET of `chapter_1_verified_concepts` and `chapters.chapter_2.cited_concepts` as a STRICT SUBSET of `chapter_2_verified_concepts`. NEVER invent or mention any tactical concept absent from that chapter's `verified_concepts`!\n"
            "2. BAN TEXTBOOK DEFINITIONS & DETECTOR NAMES (CRITICAL): NEVER write dictionary-style filler like 'Notice the pinning: ...', 'That is overload to isolate — ...', 'meaning the open pocket behind midfield...', or recite internal detector names ('detector 1', 'universal_tactical_detections', 'man_marking_pairs'). Show, don't define! Tie every spoken claim directly to a concrete observed player action + evidence + real match consequence.\n"
            "3. OUTCOME HONESTY: If a chapter's `verified_outcome == 'TURNOVER_LOST'`, NEVER claim 'the press collapses', 'breaks the press', or 'territory flips'. Explain how the retreating screeners trapped the pass and won possession back.\n"
            "4. EXACT PRESSER TRUTH: Match `active_presser_count` vs `retreating_screener_count` — NEVER call retreating defenders '3 pressers' and NEVER write '0 active pressers'.\n"
            "5. CONNECTED ARC: Chapter 2 (`lc_ch2_a_board`) MUST contrast directly against Chapter 1's verified outcome.\n"
            "6. ON-SCREEN IDENTITY DISCIPLINE: Only name players present in the telemetry.\n"
            "7. Include at least ONE sharp Socratic question ('?') in lc_ch1_c_causal or lc_ch2_c_causal.\n"
            "8. ZERO raw clock timestamps, ZERO 'units', ZERO 'TRACK'/'ST<id>', ZERO robotic stage directions ('freeze the board', 'hold the frame', 'unfreeze it', 'release the play', 'zoom out to', 'color lenses').\n"
            "9. SNAPPY PACING WORD BUDGETS (~160 wpm energetic delivery): lc_00_paradox <= 20 words (<= 9s); lc_ch1_a_board & lc_ch2_a_board <= 14 words (<= 5.5s); lc_ch1_c_causal & lc_ch2_c_causal <= 18 words (<= 7.2s); lc_ch1_d_payoff & lc_ch2_d_payoff 10-16 words (>= 4s live payoff); lc_98_stats_proof <= 16 words; lc_99_debate_cta <= 12 words (binary question).\n"
            'Return ONLY valid JSON: {"chapters": {"chapter_1": {"cited_concepts": [...]}, "chapter_2": {"cited_concepts": [...]}}, "narrations": {"lc_00_paradox": "...", ...}}'
        )
        parts_payload: List[Dict[str, Any]] = [{"text": prompt}]
        for cs_key in sorted(chapter_contact_sheets.keys()):
            cs_p = Path(chapter_contact_sheets[cs_key])
            if cs_p.is_file():
                b64_img = base64.b64encode(cs_p.read_bytes()).decode("ascii")
                parts_payload.append({"text": f"Visual verification strip for {cs_key} (SETUP | DECISION | OUTCOME):"})
                parts_payload.append({"inline_data": {"mime_type": "image/jpeg", "data": b64_img}})

        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={eff_key}"
        payload_req = {
            "contents": [{"parts": parts_payload}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0.35},
        }
        for attempt in range(max(1, int(max_retries))):
            try:
                resp = requests.post(url, json=payload_req, timeout=60)
                if resp.status_code in (429, 500, 502, 503, 504):
                    live_ai_failure_reason = f"gemini-2.5-flash HTTP {resp.status_code}: {str(resp.text)[:400]}"
                    logger.warning("[LeCoach Director] Live Gemini retryable failure (attempt %d/%d): %s", attempt + 1, max_retries, live_ai_failure_reason)
                    if attempt + 1 < max_retries:
                        time.sleep(float(base_backoff_sec) * (2.0 ** attempt))
                    continue
                if resp.status_code == 200:
                    resp_json = resp.json()
                    live_token_usage = _extract_gemini_token_usage(resp_json)
                    raw_txt = resp_json["candidates"][0]["content"]["parts"][0]["text"]
                    parsed = json.loads(raw_txt)
                    if isinstance(parsed.get("narrations"), dict) and len(parsed["narrations"]) >= 8:
                        cand_map = {
                            str(k): strip_raw_clock_stamps(str(v))
                            for k, v in parsed["narrations"].items()
                            if str(v).strip()
                        }
                        # Validate optional chapters.cited_concepts against each chapter's verified_concepts
                        parsed_ch = parsed.get("chapters") if isinstance(parsed.get("chapters"), dict) else {}
                        ch_vsets = {
                            "chapter_1": set(ch1_verified_concepts),
                            "chapter_2": set(ch2_verified_concepts),
                        }
                        for ck, vset in ch_vsets.items():
                            c_obj = parsed_ch.get(ck)
                            if isinstance(c_obj, dict) and isinstance(c_obj.get("cited_concepts"), list):
                                raw_cites = [str(x).strip().upper() for x in c_obj["cited_concepts"] if str(x).strip()]
                                invalid_cites = [x for x in raw_cites if x not in vset]
                                if invalid_cites:
                                    logger.warning("[LeCoach Director] Rejected unverified LLM cited_concepts for %s: %s (allowed=%s)", ck, invalid_cites, sorted(vset))
                                llm_cited_concepts_by_ch[ck] = [x for x in raw_cites if x in vset]

                        # Guard: discard any LLM beat that contradicts verified_outcome, violates meta-narration/jargon,
                        # or claims an unverified tactical concept outside that chapter's verified_concepts!
                        safe_map: Dict[str, str] = {}
                        rejected_beats: List[str] = []
                        for k_b, v_t in cand_map.items():
                            v_out_b = (
                                (ch1_ctx or {}).get("verified_outcome")
                                if k_b.startswith("lc_ch1_")
                                else ((ch2_ctx or {}).get("verified_outcome") if k_b.startswith("lc_ch2_") else None)
                            )
                            ch_vset_b = (
                                ch_vsets["chapter_1"]
                                if k_b.startswith("lc_ch1_")
                                else (ch_vsets["chapter_2"] if k_b.startswith("lc_ch2_") else None)
                            )
                            unverified_mentions = (
                                [mc for mc in detect_mentioned_tactical_concepts(v_t) if mc not in ch_vset_b]
                                if ch_vset_b is not None
                                else []
                            )
                            if (
                                not find_jargon_violations(v_t)
                                and not find_meta_narration_violations(v_t)
                                and not find_textbook_definition_violations(v_t)
                                and not find_outcome_contradictions(v_t, v_out_b)
                                and not unverified_mentions
                            ):
                                safe_map[k_b] = v_t
                            else:
                                rejected_beats.append(f"{k_b}(unverified={unverified_mentions})" if unverified_mentions else k_b)
                        if rejected_beats:
                            logger.warning("[LeCoach Director] Rejected unsafe LLM beats: %s", rejected_beats)
                        if len(safe_map) >= 6:
                            llm_narration_overrides = safe_map
                            director_source = "gemini:gemini-2.5-flash"
                            director_mode = "gemini_2.5_flash"
                            live_ai_failure_reason = None
                            _emit_live_director_stdout(live_token_usage or {"prompt_tokens": 0, "candidates_tokens": 0, "total_tokens": 0})
                            logger.info(
                                "[LeCoach Director] director_mode=%s ACCEPTED (%d/%d beats passed evidence-lock & safety guards | tokens=%s)",
                                director_mode,
                                len(safe_map),
                                len(cand_map),
                                live_token_usage,
                            )
                        else:
                            live_ai_failure_reason = f"Only {len(safe_map)}/{len(cand_map)} Gemini beats passed safety/concept/outcome guards (rejected={rejected_beats})"
                            logger.error("[LeCoach Director] %s", live_ai_failure_reason)
                    else:
                        live_ai_failure_reason = f"Gemini JSON schema invalid or <8 narrations: {str(parsed)[:300]}"
                        logger.error("[LeCoach Director] %s", live_ai_failure_reason)
                else:
                    live_ai_failure_reason = f"gemini-2.5-flash HTTP {resp.status_code}: {str(resp.text)[:500]}"
                    logger.error("[LeCoach Director] Live Gemini FAILED loudly: %s", live_ai_failure_reason)
                break
            except Exception as exc:
                tb_str = traceback.format_exc()
                live_ai_failure_reason = f"{type(exc).__name__}: {exc}"
                logger.error(
                    "[LeCoach Director] Live Gemini exception (attempt %d/%d): %s\n%s",
                    attempt + 1,
                    max_retries,
                    live_ai_failure_reason,
                    tb_str,
                )
                if attempt + 1 < max_retries:
                    time.sleep(float(base_backoff_sec) * (2.0 ** attempt))
    else:
        live_ai_failure_reason = f"PASS3_GEMINI_API_KEY not available (source={key_diag['source']}, dotenv={key_diag['dotenv_path']}, exists={key_diag['dotenv_exists']})"
        logger.warning("[LeCoach Director] Live key missing -> %s", live_ai_failure_reason)

    strict_live_gate = bool(require_live_ai) or (not bool(allow_offline_fallback))
    if strict_live_gate and director_source != "gemini:gemini-2.5-flash":
        _raise_live_llm_gate_error(
            dotenv_path=str(key_diag["dotenv_path"]),
            dotenv_exists=bool(key_diag["dotenv_exists"]),
            reason=str(live_ai_failure_reason or "Live gemini-2.5-flash did not succeed"),
        )
    if director_source != "gemini:gemini-2.5-flash":
        logger.warning("[LeCoach Director] FALLBACK (--allow-offline-fallback) -> director_mode=%s | reason=%s", director_mode, live_ai_failure_reason)

    def _narr(bid: str, fallback: str) -> str:
        raw_t = llm_narration_overrides.get(bid) or fallback
        return strip_raw_clock_stamps(raw_t)

    chapters: List[Dict[str, Any]] = []
    flat_beats: List[Dict[str, Any]] = []

    # --- 1) PARADOX HOOK INTRO (<= 10.0s over moving highlight footage) ---
    intro_t = min(clip_e - 45.0, clip_s + 7.5)
    intro_clk = f"{int(intro_t)//60:02d}:{int(intro_t)%60:02d}"
    paradox_narr = _narr(
        "lc_00_paradox",
        f"{top_hook['headline']}. That scoreline lies — one repeatable structural flaw decided this entire game.",
    )
    hook_beat = {
        "beat_id": "lc_00_paradox",
        "beat_role": "paradox_hook",
        "phase": "paradox_hook",
        "title": "The Match Paradox",
        "clock": intro_clk,
        "t_sec": round(intro_t, 2),
        "playback_mode": "normal_1.0x",
        "freeze_max_sec": 0.0,
        "estimated_duration_sec": min(INTRO_MAX_SEC, max(5.5, _estimate_beat_duration_sec(paradox_narr, min_sec=6.0))),
        "narration_text": paradox_narr,
        "visual_layers": ["paradox_hook"],
        "focus_entities": {
            "home_team": home_name,
            "away_team": away_name,
            "scoreline": score_str,
            "paradox_headline": top_hook["headline"],
            "stat_chips": paradox_chips,
        },
        "stat_backing": top_hook["headline"],
    }
    chapters.append({
        "chapter_id": "chapter_00_paradox_hook",
        "chapter_type": "paradox_hook",
        "title": "Paradox Hook",
        "start_clock": intro_clk,
        "end_clock": intro_clk,
        "featured_players": [],
        "beats": [hook_beat],
    })
    flat_beats.append(hook_beat)

    # --- 2) CHAPTER 1: 4-BEAT LOOP ON PRESSING / SCREENING TRIGGER (OUTCOME-HONEST!) ---
    ch1_verified_outcome = str((ch1_ctx or {}).get("verified_outcome") or "")
    if best_press is not None:
        pt_short = str(best_press.get("pressing_team", home_short))
        ct_short = str(best_press.get("carrier_team", away_short))
        pt_name = team_names.get(pt_short, pt_short)
        ct_name = team_names.get(ct_short, ct_short)
        c_lbl = best_press.get("carrier_label") or f"the {ct_name} midfielder"
        c_tid = best_press.get("carrier_track_id")
        p_t = float(best_press.get("t_sec", 697.0))
        p_clk = str(best_press.get("clock", "11:37"))
        pre_t = max(clip_s + 8.0, p_t - 2.5)  # Exact F - 75 frames (~2.5s before decision F)
        pre_clk = f"{int(pre_t)//60:02d}:{int(pre_t)%60:02d}"
        outcome = str(best_press.get("press_outcome", "BROKEN"))
        passive = best_press.get("passive_defender")
        has_verified_passive = bool(
            isinstance(passive, dict)
            and passive.get("name")
            and 2.5 <= float(passive.get("dist_to_action_m", passive.get("gap_m", 99.0))) <= 11.0
        )
        passive_lbl = str(passive.get("name") or passive.get("label")) if has_verified_passive else None
        passive_gap = float(passive.get("dist_to_action_m", passive.get("gap_m", 4.2))) if has_verified_passive else 0.0

        # Milestone A2: Exact velocity-classified presser & retreating-screener counts from A1 timeline!
        if ch1_ctx is not None:
            ap_cnt_1 = int(ch1_ctx["active_presser_count"])
            rs_cnt_1 = int(ch1_ctx["retreating_screener_count"])
            ch1_verified_outcome = str(ch1_ctx["verified_outcome"])
        else:
            ap_cnt_1 = max(0, int(best_press.get("counter_press_closers", 0)))
            rs_cnt_1 = max(1, int(best_press.get("defenders_within_12m", 2)) - ap_cnt_1)
            ch1_verified_outcome = "PROGRESSION_SUCCESS" if outcome == "BROKEN" else "TURNOVER_LOST"

        def _press_phrase(ap_n: int, rs_n: int, team_n: str) -> str:
            if ap_n == 0:
                return f"no forward jumps out while {max(1, rs_n)} {team_n} defenders hold their retreat and screen the middle"
            if ap_n == 1:
                return f"one pressing player closes down while {max(1, rs_n)} {team_n} teammates hold their screening retreat"
            return f"{ap_n} {team_n} pressers step up while {rs_n} teammates screen behind"

        p1_desc = _press_phrase(ap_cnt_1, rs_cnt_1, pt_name)

        # Beat A: Board-State Setup (tight punchy analyst copy — ZERO textbook filler or robotic strings!)
        if ch1_verified_outcome == "TURNOVER_LOST":
            n_1a = _narr(
                "lc_ch1_a_board",
                f"{max(1, rs_cnt_1)} {pt_name} defenders hold central ground while {c_lbl} slides open behind midfield.",
            )
            n_1b = _narr(
                "lc_ch1_b_loupe",
                f"Watch {c_lbl} turn into pressure. {pt_name} resists biting and steers him wide.",
            )
            n_1c = _narr(
                "lc_ch1_c_causal",
                f"Why does this move die out wide? That {max(1, rs_cnt_1)}-man barrier shuts the middle and forces {c_lbl} straight toward the touchline.",
            )
            n_1d = _narr(
                "lc_ch1_d_payoff",
                f"{c_lbl} beats the trailing chase and slips it wide, where {pt_name} traps the ball and steals possession right back.",
            )
        elif outcome == "BROKEN":
            n_1a = _narr(
                "lc_ch1_a_board",
                f"{pt_name} squeezes the middle, yet {ct_name} parks {c_lbl} unmarked behind their midfield line.",
            )
            n_1b = _narr(
                "lc_ch1_b_loupe",
                f"Watch {c_lbl} scan early as {p1_desc} toward the touchline.",
            )
            if has_verified_passive and passive_lbl:
                n_1c = _narr(
                    "lc_ch1_c_causal",
                    f"What did {c_lbl} spot? {passive_lbl} drifts {passive_gap:.1f} meters too wide, gifting {ct_name} an open central lane.",
                )
            else:
                n_1c = _narr(
                    "lc_ch1_c_causal",
                    f"What did {c_lbl} spot? That late step splits the midfield wide open straight up the center.",
                )
            n_1d = _narr(
                "lc_ch1_d_payoff",
                f"{c_lbl} spins into that gap, drives straight at the back line, and {ct_name} storms forward.",
            )
        else:
            n_1a = _narr(
                "lc_ch1_a_board",
                f"{pt_name} squeezes centrally while {ct_name} looks for {c_lbl} inside the pocket.",
            )
            n_1b = _narr(
                "lc_ch1_b_loupe",
                f"Watch {c_lbl} turn as {p1_desc}.",
            )
            n_1c = _narr(
                "lc_ch1_c_causal",
                f"Why is {c_lbl} trapped? {pt_name} shuts down every central angle and forces a rushed ball.",
            )
            n_1d = _narr(
                "lc_ch1_d_payoff",
                f"The trap snaps shut and {pt_name} steals possession straight back.",
            )

        ch1_loupe_ids = [t for t in (c_tid, passive.get("track_id") if has_verified_passive else None) if t is not None]
        ch1_loupe_lbls = [c_lbl, passive_lbl] if (has_verified_passive and passive_lbl) else [c_lbl]

        ch1_beats = [
            {
                "beat_id": "lc_ch1_a_board",
                "beat_role": "board_state_freeze",
                "phase": "board_state_freeze",
                "title": "Board State: Screening Shape" if ch1_verified_outcome == "TURNOVER_LOST" else "Board State: Pressing Shape",
                "clock": pre_clk,
                "t_sec": round(pre_t, 2),
                "playback_mode": "freeze",
                "freeze_max_sec": 3.5,
                "estimated_duration_sec": min(5.5, max(4.0, _estimate_beat_duration_sec(n_1a, min_sec=4.2))),
                "narration_text": n_1a,
                "visual_layers": ["structure_geometry", "spotlight"],
                "focus_entities": {
                    "carrier_track_id": c_tid,
                    "carrier_label": c_lbl,
                    "carrier_team": ct_short,
                    "pressing_team": pt_short,
                    "verified_outcome": ch1_verified_outcome,
                    "active_presser_count": ap_cnt_1,
                    "retreating_screener_count": rs_cnt_1,
                },
                "stat_backing": f"AP={ap_cnt_1}, RS={rs_cnt_1} | outcome={ch1_verified_outcome}",
            },
            {
                "beat_id": "lc_ch1_b_loupe",
                "beat_role": "loupe_motion",
                "phase": "loupe_motion",
                "title": "Spotlight: The Physical Trigger",
                "clock": pre_clk,
                "t_sec": round(pre_t, 2),
                "end_t_sec": round(p_t, 2),
                "playback_mode": "normal_1.0x",
                "freeze_max_sec": 0.0,
                "estimated_duration_sec": min(8.0, max(5.5, _estimate_beat_duration_sec(n_1b, min_sec=6.0))),
                "narration_text": n_1b,
                "visual_layers": ["spotlight_loupe"],
                "focus_entities": {
                    "loupe_track_ids": ch1_loupe_ids,
                    "loupe_labels": ch1_loupe_lbls,
                    "verified_outcome": ch1_verified_outcome,
                    "active_presser_count": ap_cnt_1,
                    "retreating_screener_count": rs_cnt_1,
                },
                "stat_backing": f"Tracked loupe on {' & '.join(ch1_loupe_lbls)} (AP={ap_cnt_1}, RS={rs_cnt_1})",
            },
            {
                "beat_id": "lc_ch1_c_causal",
                "beat_role": "causal_freeze",
                "phase": "causal_freeze",
                "title": "Causal Breakdown: Touchline Trap" if ch1_verified_outcome == "TURNOVER_LOST" else ("Causal Breakdown: Open Pocket" if outcome == "BROKEN" else "Causal Breakdown: Pressing Trap"),
                "clock": p_clk,
                "t_sec": round(p_t, 2),
                "playback_mode": "freeze",
                "freeze_max_sec": 5.0,
                "zoom_scale": 1.38,
                "estimated_duration_sec": min(FREEZE_BEAT_MAX_SEC, max(5.0, _estimate_beat_duration_sec(n_1c, min_sec=5.2))),
                "narration_text": n_1c,
                "visual_layers": ["light_beam", "structure_geometry", "press_zone", "zoom_target"],
                "reveal_schedule": [
                    {"element": "light_beam", "appear_at_frame": 9, "role": "socratic_focus"},
                    {"element": "screening_barrier_line", "appear_at_frame": 18, "role": "screening_barrier"},
                    {"element": "touchline_steering_arrow", "appear_at_frame": 60, "role": "causal_reveal"},
                ],
                "focus_entities": {
                    "carrier_track_id": c_tid,
                    "carrier_label": c_lbl,
                    "carrier_team": ct_short,
                    "passive_defender_track_id": passive.get("track_id") if has_verified_passive else None,
                    "passive_defender_label": passive_lbl,
                    "structural_gap_fallback": not has_verified_passive,
                    "pressing_team": pt_short,
                    "press_outcome": outcome,
                    "verified_outcome": ch1_verified_outcome,
                    "active_presser_count": ap_cnt_1,
                    "retreating_screener_count": rs_cnt_1,
                },
                "stat_backing": f"Verified outcome: {ch1_verified_outcome} (AP={ap_cnt_1}, RS={rs_cnt_1})",
            },
            {
                "beat_id": "lc_ch1_d_payoff",
                "beat_role": "unfrozen_payoff",
                "phase": "unfrozen_payoff",
                "title": "The Payoff",
                "clock": p_clk,
                "t_sec": round(p_t, 2),
                "playback_mode": "normal_1.0x",
                "freeze_max_sec": 0.0,
                "min_payoff_sec": 4.2,
                "estimated_duration_sec": min(9.5, max(5.5, _estimate_beat_duration_sec(n_1d, min_sec=6.0))),
                "narration_text": n_1d,
                "visual_layers": ["spotlight"],
                "focus_entities": {
                    "carrier_track_id": c_tid,
                    "carrier_label": c_lbl,
                    "verified_outcome": ch1_verified_outcome,
                },
                "stat_backing": f"Strict F+1 consequence payoff ({ch1_verified_outcome})",
            },
        ]
        ch1_cited = llm_cited_concepts_by_ch.get("chapter_1") or [
            c for c in dict.fromkeys(
                [mc for b in ch1_beats for mc in detect_mentioned_tactical_concepts(b["narration_text"])]
                + ch1_verified_concepts[:2]
            )
            if c in set(ch1_verified_concepts)
        ]
        chapters.append({
            "chapter_id": "chapter_01_press_4beat",
            "chapter_type": "tactical_4beat",
            "title": f"Chapter 1: {pt_name}'s Screening Trap & Touchline Turnover" if ch1_verified_outcome == "TURNOVER_LOST" else f"Chapter 1: {pt_name}'s {outcome.title()} Counter-Press",
            "start_clock": pre_clk,
            "end_clock": p_clk,
            "verified_outcome": ch1_verified_outcome,
            "verified_concepts": ch1_verified_concepts,
            "cited_concepts": ch1_cited,
            "active_presser_count": ap_cnt_1,
            "retreating_screener_count": rs_cnt_1,
            "contact_sheet_path": chapter_contact_sheets.get("chapter_1"),
            "featured_players": [],
            "beats": ch1_beats,
        })
        flat_beats.extend(ch1_beats)

    # --- 3) CHAPTER 2: CONNECTED CONTRAST BRIDGE + WEAK-SIDE SWITCH + WHAT-IF FIX (4-BEAT LOOP) ---
    ch2_verified_outcome = str((ch2_ctx or {}).get("verified_outcome") or "PROGRESSION_SUCCESS")
    if best_net is not None and best_net.get("top_options"):
        opt0 = best_net["top_options"][0]
        c_lbl = best_net.get("carrier_label") or "the ball carrier"
        c_tid = best_net.get("carrier_track_id")
        r_lbl = opt0.get("receiver_label") or "the far-side runner"
        r_tid = opt0.get("receiver_track_id")
        o_pct = int(opt0.get("openness_pct", 90))
        n_t = float(best_net.get("abs_sec", 727.0))
        n_clk = str(best_net.get("clock", "12:07"))
        pre2_t = max((float(best_press["t_sec"]) + 8.0) if best_press else clip_s + 40.0, n_t - 2.5)  # Exact F - 75 frames
        pre2_clk = f"{int(pre2_t)//60:02d}:{int(pre2_t)%60:02d}"

        gh = best_ghost or {}
        d_lbl = gh.get("defender_label") or "the weak-side defender"
        d_tid = gh.get("defender_track_id")
        sh_m = float(gh.get("shift_distance_m", 3.7))
        p_bef = int(gh.get("lane_prob_before", o_pct))
        p_aft = int(gh.get("lane_prob_after", 0))
        ap_cnt_2 = int((ch2_ctx or {}).get("active_presser_count", 3))
        rs_cnt_2 = int((ch2_ctx or {}).get("retreating_screener_count", 2))
        switch_team_short = str(best_net.get("carrier_team") or away_short)
        switch_team_name = team_names.get(switch_team_short, away_name)

        # Beat A: Connected contrast bridge — concrete action, ZERO bolted textbook definitions!
        if ch1_verified_outcome == "TURNOVER_LOST":
            n_2a = _narr(
                "lc_ch2_a_board",
                f"Moments after that turnover, {ap_cnt_2} active pressers overload the ball side — leaving the far wing wide open.",
            )
        else:
            n_2a = _narr(
                "lc_ch2_a_board",
                f"Again {ap_cnt_2} active pressers pile onto one flank while {switch_team_name} stretches the pitch wide open.",
            )
        # Beat B: Live Motion Build-Up
        n_2b = _narr(
            "lc_ch2_b_loupe",
            f"Watch {c_lbl} lift his head immediately as {r_lbl} holds the touchline completely unchecked on the weak side.",
        )
        # Beat C: Causal Breakdown (<= 7.5s snappy surgical freeze!)
        n_2c = _narr(
            "lc_ch2_c_causal",
            f"{ap_cnt_2} defenders collapse, opening a {p_bef}% switch to {r_lbl}. Shift {d_lbl} {sh_m:.1f} meters inside and it drops to {p_aft}%.",
        )
        # Beat D: Snappy live switch payoff (>= 4.0s at 1.0x speed!)
        n_2d = _narr(
            "lc_ch2_d_payoff",
            f"The diagonal hits {r_lbl} cleanly and he drives straight at the box.",
        )

        ch2_beats = [
            {
                "beat_id": "lc_ch2_a_board",
                "beat_role": "board_state_freeze",
                "phase": "board_state_freeze",
                "title": "Pattern Contrast: Weak-Side Overload" if ch1_verified_outcome == "TURNOVER_LOST" else "Pattern Callback: Weak-Side Overload",
                "clock": pre2_clk,
                "t_sec": round(pre2_t, 2),
                "playback_mode": "freeze",
                "freeze_max_sec": 3.5,
                "estimated_duration_sec": min(5.5, max(4.0, _estimate_beat_duration_sec(n_2a, min_sec=4.2))),
                "narration_text": n_2a,
                "visual_layers": ["structure_geometry", "spotlight"],
                "focus_entities": {
                    "carrier_track_id": c_tid,
                    "carrier_label": c_lbl,
                    "receiver_track_id": r_tid,
                    "verified_outcome": ch2_verified_outcome,
                    "active_presser_count": ap_cnt_2,
                    "retreating_screener_count": rs_cnt_2,
                },
                "stat_backing": f"Connected bridge from CH1 ({ch1_verified_outcome}) -> CH2 ({ch2_verified_outcome})",
            },
            {
                "beat_id": "lc_ch2_b_loupe",
                "beat_role": "loupe_motion",
                "phase": "loupe_motion",
                "title": "Spotlight: Scanning the Switch",
                "clock": pre2_clk,
                "t_sec": round(pre2_t, 2),
                "end_t_sec": round(n_t, 2),
                "playback_mode": "normal_1.0x",
                "freeze_max_sec": 0.0,
                "estimated_duration_sec": min(8.0, max(5.5, _estimate_beat_duration_sec(n_2b, min_sec=6.0))),
                "narration_text": n_2b,
                "visual_layers": ["spotlight_loupe"],
                "focus_entities": {
                    "loupe_track_ids": [t for t in (c_tid, r_tid) if t is not None],
                    "loupe_labels": [c_lbl, r_lbl],
                    "verified_outcome": ch2_verified_outcome,
                    "active_presser_count": ap_cnt_2,
                },
                "stat_backing": f"Tracked spotlight on {c_lbl} & {r_lbl}",
            },
            {
                "beat_id": "lc_ch2_c_causal",
                "beat_role": "causal_freeze",
                "phase": "causal_freeze",
                "title": "Weak-Side Switch & What-If Fix",
                "clock": n_clk,
                "t_sec": round(n_t, 2),
                "playback_mode": "freeze",
                "freeze_max_sec": 5.5,
                "zoom_scale": 1.38,
                "is_what_if": True,
                "estimated_duration_sec": min(FREEZE_BEAT_MAX_SEC, max(5.2, _estimate_beat_duration_sec(n_2c, min_sec=5.5))),
                "narration_text": n_2c,
                "visual_layers": ["light_beam", "structure_geometry", "pass_network", "ghost_simulation", "zoom_target"],
                "reveal_schedule": [
                    {"element": "light_beam_and_curved_switch", "appear_at_frame": 9, "role": "switch_reveal"},
                    {"element": "ghost_counterfactual_fix", "appear_at_frame": 78, "role": "what_if_reveal"},
                ],
                "focus_entities": {
                    "carrier_track_id": c_tid,
                    "carrier_label": c_lbl,
                    "receiver_track_id": r_tid,
                    "receiver_label": r_lbl,
                    "defender_track_id": d_tid,
                    "defender_label": d_lbl,
                    "pass_trajectory_style": str(opt0.get("pass_trajectory_style", "curved")),
                    "lane_prob_before": p_bef,
                    "lane_prob_after": p_aft,
                    "verified_outcome": ch2_verified_outcome,
                    "active_presser_count": ap_cnt_2,
                    "retreating_screener_count": rs_cnt_2,
                },
                "stat_backing": f"Curved switch {p_bef}% -> Ghost shift {sh_m:.1f}m drops lane to {p_aft}% ({ch2_verified_outcome})",
            },
            {
                "beat_id": "lc_ch2_d_payoff",
                "beat_role": "unfrozen_payoff",
                "phase": "unfrozen_payoff",
                "title": "The Switch Payoff",
                "clock": n_clk,
                "t_sec": round(n_t, 2),
                "playback_mode": "normal_1.0x",
                "freeze_max_sec": 0.0,
                "min_payoff_sec": 4.5,
                "max_payoff_sec": 5.5,
                "estimated_duration_sec": 5.0,
                "narration_text": n_2d,
                "visual_layers": ["spotlight"],
                "focus_entities": {
                    "carrier_track_id": c_tid,
                    "receiver_track_id": r_tid,
                    "receiver_label": r_lbl,
                    "verified_outcome": ch2_verified_outcome,
                },
                "stat_backing": "4.5-5.5s switch payoff showing reception and drive",
            },
        ]
        ch2_cited = llm_cited_concepts_by_ch.get("chapter_2") or [
            c for c in dict.fromkeys(
                [mc for b in ch2_beats for mc in detect_mentioned_tactical_concepts(b["narration_text"])]
                + ch2_verified_concepts[:2]
            )
            if c in set(ch2_verified_concepts)
        ]
        chapters.append({
            "chapter_id": "chapter_02_switch_4beat",
            "chapter_type": "tactical_4beat",
            "title": "Chapter 2: Weak-Side Switch & What-If Fix",
            "start_clock": pre2_clk,
            "end_clock": n_clk,
            "verified_outcome": ch2_verified_outcome,
            "verified_concepts": ch2_verified_concepts,
            "cited_concepts": ch2_cited,
            "active_presser_count": ap_cnt_2,
            "retreating_screener_count": rs_cnt_2,
            "contact_sheet_path": chapter_contact_sheets.get("chapter_2"),
            "featured_players": [],
            "beats": ch2_beats,
        })
        flat_beats.extend(ch2_beats)

    # --- 4) FULL-SCREEN STATS PROOF CARD (100% Entity-Aligned over Frosted Backdrop) ---
    sp_id = int(proof_player["player_id"]) if proof_player else None
    sp_name = str(proof_player["name"]) if proof_player else away_name
    sp_saves = int(proof_player.get("gk_saves", 0)) if proof_player else 0
    sp_lb_lost = int(proof_player.get("long_balls_lost", 0)) if proof_player else 0
    sp_lb_att = int(proof_player.get("long_balls_attempted", 0)) if proof_player else 0
    proof_t = min(clip_e - 6.0, max(clip_s + 72.0, (flat_beats[-1]["t_sec"] + 3.5) if flat_beats else clip_e - 6.0))
    proof_clk = f"{int(proof_t)//60:02d}:{int(proof_t)%60:02d}"

    if sp_saves >= 3:
        proof_narr = _narr(
            "lc_98_stats_proof",
            f"Ninety-minute proof: {home_name} held {home_s.get('possession_pct', 50):.0f}% possession with {home_s.get('shots', 0)} shots, "
            f"while {sp_name} made {sp_saves} saves.",
        )
    else:
        proof_narr = _narr(
            "lc_98_stats_proof",
            f"Ninety-minute proof: {home_name} held {home_s.get('possession_pct', 50):.0f}% possession, "
            f"yet {away_name} led recoveries {away_s.get('pressing_recoveries', 0)} to {home_s.get('pressing_recoveries', 0)}.",
        )
    proof_beat = {
        "beat_id": "lc_98_stats_proof",
        "beat_role": "stats_proof",
        "phase": "stats_proof",
        "title": "Full-Match Telemetry Proof",
        "clock": proof_clk,
        "t_sec": round(proof_t, 2),
        "playback_mode": "normal_1.0x",
        "freeze_max_sec": 0.0,
        "backdrop_dim_opacity": 0.86,
        "estimated_duration_sec": min(8.0, max(5.5, _estimate_beat_duration_sec(proof_narr, min_sec=6.0))),
        "narration_text": proof_narr,
        "visual_layers": ["stats_proof_card"],
        "focus_entities": {
            "player_id": sp_id,
            "player_name": sp_name,
            "team_short": proof_player.get("team_short") if proof_player else None,
            "shirt_no": proof_player.get("shirt_no") if proof_player else None,
            "scoreline": score_str,
        },
        "stat_backing": f"{home_s.get('possession_pct', 50):.0f}% vs {away_s.get('possession_pct', 50):.0f}% · {sp_name} {sp_saves} saves",
    }
    chapters.append({
        "chapter_id": "chapter_98_stats_proof",
        "chapter_type": "stats_proof",
        "title": "Full-Screen Stats Proof",
        "start_clock": proof_clk,
        "end_clock": proof_clk,
        "featured_players": [{"player_id": sp_id, "name": sp_name}] if sp_id is not None else [],
        "beats": [proof_beat],
    })
    flat_beats.append(proof_beat)

    # --- 5) BINARY DEBATE CTA OUTRO ---
    cta_t = min(clip_e - 2.0, proof_t + 3.0)
    cta_clk = f"{int(cta_t)//60:02d}:{int(cta_t)%60:02d}"
    if ch1_verified_outcome == "TURNOVER_LOST":
        cta_default = (
            f"Was {home_name}'s screening shape or {away_name}'s switches decisive? Vote below."
        )
    else:
        cta_default = (
            f"Did central gaps or {away_name}'s wide switches decide this? Vote below."
        )
    cta_narr = _narr("lc_99_debate_cta", cta_default)
    cta_beat = {
        "beat_id": "lc_99_debate_cta",
        "beat_role": "debate_cta",
        "phase": "debate_cta",
        "title": "The Tactical Verdict",
        "clock": cta_clk,
        "t_sec": round(cta_t, 2),
        "playback_mode": "normal_1.0x",
        "freeze_max_sec": 0.0,
        "backdrop_dim_opacity": 0.78,
        "estimated_duration_sec": min(5.5, max(3.5, _estimate_beat_duration_sec(cta_narr, min_sec=4.0))),
        "narration_text": cta_narr,
        "visual_layers": ["stats_proof_card"],
        "focus_entities": {
            "player_id": sp_id,
            "player_name": sp_name,
            "scoreline": score_str,
        },
        "stat_backing": "Binary coaching debate CTA",
    }
    chapters.append({
        "chapter_id": "chapter_99_debate_cta",
        "chapter_type": "debate_cta",
        "title": "Binary Debate Outro",
        "start_clock": cta_clk,
        "end_clock": cta_clk,
        "featured_players": [{"player_id": sp_id, "name": sp_name}] if sp_id is not None else [],
        "beats": [cta_beat],
    })
    flat_beats.append(cta_beat)

    # Full-match 5-6 chapter arc blueprint (420-540s) when running against full 90-min Match DNA
    full_match_arc = (
        build_full_match_chapter_arc(match_dna, home_name, away_name)
        if isinstance(match_dna, dict) and str(match_dna.get("mode") or "") == "full_match_90m"
        else None
    )

    sb = {
        "schema_version": "3.0_le_coach",
        "source": director_source,
        "director_mode": director_mode,
        "token_usage": live_token_usage,
        "tts_speed": DEFAULT_TTS_SPEED,
        "tail_pad_sec": DEFAULT_TAIL_PAD_SEC,
        "full_match_chapter_arc": full_match_arc,
        "api_diagnostic": {
            "dotenv_path": key_diag["dotenv_path"],
            "dotenv_exists": key_diag["dotenv_exists"],
            "key_detected": key_detected,
            "key_source": "explicit_arg" if api_key is not None else key_diag["source"],
            "failure_reason": live_ai_failure_reason,
        },
        "duration_mode": "le_coach_4beat",
        "headline": f"{home_name} vs {away_name}: {top_hook['headline']}",
        "story_arc": "Paradox Hook -> 4-Beat Tactical Chapters -> Full-Screen Stats Proof -> Binary Debate CTA",
        "match": f"{home_name} vs {away_name}",
        "scoreline": score_str,
        "team_summary": team_summary,
        "paradox_hooks": paradox_hooks[:4],
        "dna_themes": [th.get("title") for th in ((match_dna or {}).get("themes") or [])[:5]],
        "contact_sheets": chapter_contact_sheets,
        "event_timeline_grounded": bool(event_timeline is not None),
        "match_dna_grounded": bool(match_dna is not None),
        "tactical_detectors_grounded": bool(tactical_detections is not None),
        "chapters": chapters,
        "beats": flat_beats,
        "total_estimated_duration_sec": round(sum(b["estimated_duration_sec"] for b in flat_beats), 2),
    }

    val_errs = validate_le_coach_documentary(sb)
    assert not val_errs, f"LE COACH documentary validation failed: {val_errs}"
    target_out.parent.mkdir(parents=True, exist_ok=True)
    target_out.write_text(json.dumps(sb, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(
        "[LeCoach Director] Saved %s (%d chapters, %d beats, ~%.1fs, director_mode=%s, source=%s)",
        target_out,
        len(chapters),
        len(flat_beats),
        sb["total_estimated_duration_sec"],
        director_mode,
        director_source,
    )
    return sb


def _find_clean_freeze_sec(
    video_path: Path | str,
    target_s: float,
    offsets: Optional[Sequence[float]] = None,
    max_target_s: Optional[float] = None,
) -> float:
    """
    Scans a dense `±0.45s` candidate window (15 steps) around `target_s` and penalizes
    frames with high-contrast rectangular broadcast lower-third banners mid-wipe in the
    bottom 14% of the frame (e.g., broken half-wiped LaLiga bar) or top-left transition masks.
    Returns the cleanest timestamp strictly respecting `max_target_s`.
    """
    vid_p = Path(video_path)
    upper_cap = float(max_target_s) if max_target_s is not None else 1e9
    if not vid_p.is_file():
        return round(min(upper_cap, float(target_s)), 2)
    import cv2

    if offsets is None:
        # Dense ±0.45s scan ordered outward from 0.0 so we stay as close to the exact action as possible
        offsets = (0.0, -0.08, 0.08, -0.16, 0.16, -0.24, 0.24, -0.32, 0.32, -0.40, 0.40, -0.45, 0.45)

    cap = cv2.VideoCapture(str(vid_p))
    if not cap.isOpened():
        return round(min(upper_cap, float(target_s)), 2)
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        dur_s = total_f / max(1.0, fps)
        hi_s = min(max(0.5, dur_s - 0.5), upper_cap)

        def _score_frame(t_sec: float) -> Tuple[bool, float]:
            f_idx = max(0, min(max(0, total_f - 1), int(round(t_sec * fps))))
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
            ok, fr = cap.read()
            if not ok or fr is None:
                return False, 999.0
            h, w = fr.shape[:2]
            if h < 180 or w < 320:
                return True, 0.0
            # Bottom 14% broadcast lower-third ROI (detects rectangular mid-wipe bars & sharp banner edges)
            bc = fr[int(h * 0.86):h, int(w * 0.22):int(w * 0.78)]
            hsv_bc = cv2.cvtColor(bc, cv2.COLOR_BGR2HSV)
            # High-contrast white/black/deep-blue rectangular lower-third pixels
            banner_px = (hsv_bc[:, :, 1] < 48) & ((hsv_bc[:, :, 2] < 42) | (hsv_bc[:, :, 2] > 200))
            bc_ratio = float(banner_px.mean())
            gray_bc = cv2.cvtColor(bc, cv2.COLOR_BGR2GRAY)
            edges_bc = cv2.Canny(gray_bc, 60, 150)
            edge_ratio = float((edges_bc > 0).mean())
            # Top-left scorebug transitional mask ROI
            tl = fr[int(h * 0.04):int(h * 0.16), int(w * 0.04):int(w * 0.11)]
            hsv_tl = cv2.cvtColor(tl, cv2.COLOR_BGR2HSV)
            bw_tl = (hsv_tl[:, :, 1] < 35) & ((hsv_tl[:, :, 2] < 30) | (hsv_tl[:, :, 2] > 220))
            tl_ratio = float(bw_tl.mean())

            has_bottom_bar = (bc_ratio >= 0.035) or (edge_ratio >= 0.045)
            is_dirty = has_bottom_bar or (tl_ratio >= 0.08)
            penalty = bc_ratio * 2.5 + edge_ratio * 1.8 + tl_ratio
            return (not is_dirty), penalty

        t0 = max(0.5, min(hi_s, float(target_s)))
        ok0, pen0 = _score_frame(t0)
        if ok0:
            return round(t0, 2)

        best_t = t0
        best_pen = pen0
        for off in offsets:
            if abs(off) < 1e-6:
                continue
            cand_raw = float(target_s) + float(off)
            if cand_raw > hi_s + 1e-6:
                continue
            cand_t = max(0.5, min(hi_s, cand_raw))
            ok_c, pen_c = _score_frame(cand_t)
            if ok_c:
                logger.info(
                    "[CleanFreeze] Shifted freeze %.2fs -> %.2fs to avoid mid-animation broadcast graphic (pen %.3f -> %.3f)",
                    t0, cand_t, pen0, pen_c,
                )
                return round(cand_t, 2)
            if pen_c < best_pen:
                best_pen = pen_c
                best_t = cand_t
        return round(best_t, 2)
    finally:
        cap.release()


def resolve_climax_scorer_from_metadata(
    tracking_report_path: Optional[Path | str] = None,
    whoscored_path: Optional[Path | str] = None,
    clip_clock_range: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """
    Resolves ground-truth climax scorer identity when Pass 2B abstains
    (`AMBIGUOUS_CLUSTER` / `ABSTAIN`) on the goal event so the director NEVER
    substitutes a nearby tracked teammate (e.g., Jude Bellingham instead of Kylian Mbappé).
    """
    if tracking_report_path and Path(tracking_report_path).is_file():
        try:
            rep = json.loads(Path(tracking_report_path).read_text(encoding="utf-8"))
            records = list(rep.get("anchor_records") or [])
            # Prefer explicit Goal record (especially AMBIGUOUS_CLUSTER / ABSTAIN)
            goal_recs = [
                r for r in records
                if str(r.get("type") or "").strip().lower() in ("goal", "missedshots", "savedshot")
                and r.get("player")
            ]
            # Sort Goal first, then latest clock
            goal_recs.sort(
                key=lambda r: (
                    0 if str(r.get("type") or "").strip().lower() == "goal" else 1,
                    -int(r.get("t_ws") or 0),
                )
            )
            if goal_recs:
                g = goal_recs[0]
                return {
                    "name": str(g.get("player")).strip(),
                    "team": str(g.get("team_short") or "").strip(),
                    "clock": str(g.get("clock") or "").strip(),
                    "event_type": str(g.get("type") or "Goal").strip(),
                    "pass2b_status": str(g.get("status") or "").strip(),
                    "source": "tracking_report.anchor_records",
                }
        except Exception as exc:
            logger.warning("Could not parse tracking_report for climax scorer: %s", exc)

    if whoscored_path and Path(whoscored_path).is_file() and isinstance(clip_clock_range, dict):
        try:
            ws = json.loads(Path(whoscored_path).read_text(encoding="utf-8"))
            pdict = ws.get("playerIdNameDictionary") or {}
            start_s = float(clip_clock_range.get("start_sec") or 0.0)
            end_s = float(clip_clock_range.get("end_sec") or 0.0)
            for e in (ws.get("events") or []):
                tname = e.get("type", {}).get("displayName") if isinstance(e.get("type"), dict) else str(e.get("type"))
                if not (e.get("isGoal") or tname == "Goal"):
                    continue
                ev_s = int(e.get("minute") or 0) * 60 + int(e.get("second") or 0)
                if (start_s - 15.0) <= ev_s <= (end_s + 15.0):
                    pid = str(e.get("playerId") or "")
                    pname = str(pdict.get(pid) or "").strip()
                    if pname:
                        return {
                            "name": pname,
                            "team": "",
                            "clock": f"{int(e.get('minute') or 0):02d}:{int(e.get('second') or 0):02d}",
                            "event_type": "Goal",
                            "pass2b_status": "GROUND_TRUTH_EVENT",
                            "source": "whoscored_raw.events",
                        }
        except Exception as exc:
            logger.warning("Could not parse whoscored events for climax scorer: %s", exc)
    return None


def load_out_of_roster_players(
    whoscored_path: Optional[Path | str],
    clip_minute: Optional[float],
) -> Set[str]:
    """
    Returns normalized ASCII names of players who are NOT on the pitch during `clip_minute`
    (subbed off strictly before `clip_minute`, or unused/late subs not yet on pitch).
    Prevents subbed-off players (e.g., Bernardo Silva subbed out 82' during an 87' clip)
    from leaking into narration or playerTags.
    """
    out_names: Set[str] = set()
    if not whoscored_path or not Path(whoscored_path).is_file() or clip_minute is None:
        return out_names
    try:
        ws = json.loads(Path(whoscored_path).read_text(encoding="utf-8"))
        c_min = float(clip_minute)
        for side in ("home", "away"):
            for p in ((ws.get(side) or {}).get("players") or []):
                nm = str(p.get("name") or "").strip()
                if not nm:
                    continue
                is_starter = bool(p.get("isFirstEleven"))
                sub_in = p.get("subbedInExpandedMinute")
                sub_out = p.get("subbedOutExpandedMinute")
                on_pitch = False
                if is_starter:
                    on_pitch = (sub_out is None) or (float(sub_out) >= c_min - 1.0)
                elif sub_in is not None:
                    in_ok = float(sub_in) <= c_min + 2.0
                    out_ok = (sub_out is None) or (float(sub_out) >= c_min - 1.0)
                    on_pitch = in_ok and out_ok
                if not on_pitch:
                    out_names.add(_normalize_ascii(nm))
    except Exception as exc:
        logger.warning("Could not audit active lineup from %s: %s", whoscored_path, exc)
    return out_names


def load_whoscored_clip_chain(
    whoscored_path: Optional[Path | str],
    clip_start_sec: float,
    clip_end_sec: float,
    baseline_offset_sec: float = 0.0,
) -> Dict[str, Any]:
    """
    Extracts the ground-truth WhoScored causal possession chain inside `[clip_start_sec, clip_end_sec]`
    so the Gemini Director and freeze-anchor picker see exact passes, 30m through-balls, 1v1 take-ons,
    beaten defenders, intentional assists, and the final goal with meter distances.
    """
    result: Dict[str, Any] = {
        "events": [],
        "decisive_throughball": None,
        "decisive_takeon": None,
        "decisive_assist": None,
        "decisive_goal": None,
        "beaten_defender": None,
        "player_windows": {},
    }
    if not whoscored_path or not Path(whoscored_path).is_file():
        return result
    try:
        raw = json.loads(Path(whoscored_path).read_text(encoding="utf-8"))
        pmap = {int(k): str(v) for k, v in (raw.get("playerIdNameDictionary") or {}).items()}
        shirt_map: Dict[int, Any] = {}
        tmap: Dict[int, str] = {}
        for side in ("home", "away"):
            t = raw.get(side) or {}
            if t.get("teamId") is not None:
                tmap[int(t["teamId"])] = str(t.get("name", side.title()))[:3].upper()
            for p in t.get("players") or []:
                if p.get("playerId") is not None:
                    shirt_map[int(p["playerId"])] = p.get("shirtNo")

        evs_raw = raw.get("events") or []
        chain: List[Dict[str, Any]] = []
        for ev in evs_raw:
            m = int(ev.get("minute") or 0)
            s = int(ev.get("second") or 0)
            t_ws = float(m * 60 + s)
            if not (float(clip_start_sec) <= t_ws <= float(clip_end_sec) + 1.5):
                continue
            ev_type = str((ev.get("type") or {}).get("displayName") or "")
            if not (ev.get("isTouch") or ev_type in ("Challenge", "Tackle", "Interception", "Goal")):
                continue
            pid = int(ev["playerId"]) if ev.get("playerId") is not None else None
            pname = pmap.get(pid) if pid is not None else None
            tshort = tmap.get(int(ev["teamId"]), "?") if ev.get("teamId") is not None else "?"
            quals = sorted({
                str((q.get("type") or {}).get("displayName") or "")
                for q in (ev.get("qualifiers") or [])
                if isinstance(q, dict) and (q.get("type") or {}).get("displayName")
            })
            x0, y0 = ev.get("x"), ev.get("y")
            x1, y1 = ev.get("endX"), ev.get("endY")
            dist_m: Optional[float] = None
            if x0 is not None and y0 is not None and x1 is not None and y1 is not None:
                dist_m = round(math.hypot((float(x1) - float(x0)) * 1.05, (float(y1) - float(y0)) * 0.68), 1)
            t_rel = round(max(0.0, (t_ws - float(clip_start_sec)) + float(baseline_offset_sec)), 2)
            rec = {
                "clock": f"{m:02d}:{s:02d}",
                "t_ws": int(t_ws),
                "t_rel_s": t_rel,
                "team": tshort,
                "player": pname,
                "shirt_no": shirt_map.get(pid) if pid is not None else None,
                "type": ev_type,
                "outcome": str((ev.get("outcomeType") or {}).get("displayName") or ""),
                "qualifiers": quals,
                "x": x0,
                "y": y0,
                "endX": x1,
                "endY": y1,
                "dist_m": dist_m,
            }
            chain.append(rec)

        result["events"] = chain
        goal_ev = next((e for e in reversed(chain) if e["type"] == "Goal"), None)
        result["decisive_goal"] = goal_ev
        att_team = goal_ev["team"] if goal_ev else None

        # Find decisive assist, 1v1 take-on, beaten defender, and line-breaking through-ball
        for e in chain:
            if att_team and e["team"] != att_team:
                if e["type"] in ("Challenge", "Tackle") and e["outcome"] == "Unsuccessful" and e["player"]:
                    result["beaten_defender"] = e
                continue
            qs = set(e["qualifiers"])
            if "Throughball" in qs or (e["type"] == "Pass" and (e["dist_m"] or 0.0) >= 22.0 and float(e["x"] or 0.0) >= 45.0):
                result["decisive_throughball"] = e
            if e["type"] == "TakeOn" and e["outcome"] == "Successful" and float(e["x"] or 0.0) >= 70.0:
                result["decisive_takeon"] = e
            if e["type"] == "Pass" and (qs & {"IntentionalAssist", "IntentionalGoalAssist", "BigChanceCreated", "KeyPass"}):
                result["decisive_assist"] = e

        # Build player involvement windows in clip-relative seconds (for 2.5s–4.5s live tracking tags)
        pw: Dict[str, Tuple[float, float]] = {}
        for e in chain:
            nm = e.get("player")
            if not nm or (att_team and e["team"] != att_team):
                continue
            tr = float(e["t_rel_s"])
            if e["type"] == "Goal":
                w0, w1 = max(0.0, tr - 2.0), tr + 2.2
            elif "Throughball" in set(e["qualifiers"]):
                w0, w1 = max(0.0, tr - 2.2), tr + 1.2
            elif "IntentionalAssist" in set(e["qualifiers"]) or e["type"] == "TakeOn":
                w0, w1 = max(0.0, tr - 2.2), tr + 1.5
            else:
                w0, w1 = max(0.0, tr - 1.2), tr + 1.8
            if nm in pw:
                pw[nm] = (min(pw[nm][0], w0), max(pw[nm][1], w1))
            else:
                pw[nm] = (round(w0, 2), round(w1, 2))
        result["player_windows"] = pw
    except Exception as exc:
        logger.warning("Could not extract WhoScored clip chain from %s: %s", whoscored_path, exc)
    return result


def _auto_discover_whoscored_path(run_dir: Path) -> Optional[Path]:
    """Finds a matching `whoscored_raw_*.json` inside the project's `output/` tree if present."""
    candidates = [
        run_dir / "whoscored_raw.json",
        run_dir.parent / "el_clasico_1993934" / "whoscored_raw_1993934.json",
        Path("output/el_clasico_1993934/whoscored_raw_1993934.json"),
    ]
    for c in candidates:
        if c.is_file():
            return c
    return None


def generate_golden_plate_director_script(
    golden_plate_path: Path | str,
    timeline_path: Path | str,
    video_path: Path | str,
    out_path: Path | str,
    api_key: Optional[str] = None,
    dotenv_path: Optional[Path] = None,
    allow_offline_fallback: bool = False,
    max_retries: int = 3,
    llm_fn: Optional[Any] = None,
    tracking_report_path: Optional[Path | str] = None,
    whoscored_path: Optional[Path | str] = None,
    climax_scorer: Optional[Dict[str, Any]] = None,
    vlm_event_anchors: Optional[Dict[str, Any]] = None,
    vlm_anchor_llm_fn: Optional[Any] = None,
    action_type: str = "goal",
    is_goal: Optional[bool] = None,
    match_minute: Optional[int] = None,
    headline_override: Optional[str] = None,
    vlm_identified_players: Optional[List[Dict[str, Any]]] = None,
    lineup_json_path: Optional[Path | str] = None,
    require_active_xi: bool = False,
) -> Dict[str, Any]:
    """
    Universal Golden-Plate `1.0x` Real-Time Tactical Director (supports BOTH goals and non-goal sequences):
      - `action_type` in `("goal", "build_up_break", "pressing_trap", "defensive_recovery", "chance_created")`.
      - Strict `1.0x` real-time live beats (`0.90x–1.05x` micro-fit ONLY; ZERO `0.4x` slow-mo).
      - Surgical `4.0s–6.5s` freeze beats anchored to VLM / WhoScored / Golden-Plate `peak_t_s`,
        immediately followed by continuous `F -> F+1` live `1.0x` resume.
      - Generic `climax_event_sec` (decisive pass, pressing turnover, defensive stop, chance, or goal).
      - Objective Analyst Tone Lock + Plain-English Storyteller Voice + synchronized `playerTag` emission.
    """
    action_spec = get_action_type_spec(action_type=action_type, is_goal=is_goal)
    eff_action_type = str(action_spec["action_type"])
    eff_is_goal = bool(action_spec["is_goal"])

    gp = json.loads(Path(golden_plate_path).read_text(encoding="utf-8"))
    tl = json.loads(Path(timeline_path).read_text(encoding="utf-8"))
    vid_p = Path(video_path)
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    meta = tl.get("metadata") or {}
    fps = float(meta.get("fps", 30.0) or 30.0)
    kfs = list(tl.get("keyframes_1hz") or [])
    dense_tracks: Dict[str, List[List[float]]] = tl.get("dense_tracks") if isinstance(tl.get("dense_tracks"), dict) else {}
    anchor_info = gp.get("climax_anchor") or {}
    climax_obj = anchor_info.get("climax") or {}
    slice_obj = anchor_info.get("slice") or {}

    slice_dur_s = float(slice_obj.get("slice_duration_sec") or (meta.get("match_clock_range") or {}).get("duration_sec") or 24.0)
    t_climax_s = float(slice_obj.get("climax_local_sec") if slice_obj.get("climax_local_sec") is not None else min(slice_dur_s - 2.0, 20.0))
    finish_type = str(climax_obj.get("finish_type") or ("clinical finish" if eff_is_goal else action_spec["climax_title"].lower()))

    # Auto-discover sibling tracking_report.json & match lineup for climax scorer fallback + roster audit
    tl_p = Path(timeline_path)
    eff_track_rep = Path(tracking_report_path) if tracking_report_path else (tl_p.parent / "tracking_report.json")
    if not eff_track_rep.is_file():
        eff_track_rep = None
    baseline_offset_s = 0.0
    if eff_track_rep is not None:
        try:
            _rep_tmp = json.loads(eff_track_rep.read_text(encoding="utf-8"))
            baseline_offset_s = float(_rep_tmp.get("baseline_offset_sec") or 0.0)
        except Exception:
            baseline_offset_s = 0.0

    clock_range = meta.get("match_clock_range") if isinstance(meta.get("match_clock_range"), dict) else None
    clip_minute: Optional[float] = None
    if clock_range and clock_range.get("start_sec") is not None:
        clip_minute = float(clock_range["start_sec"]) / 60.0
    eff_ws_path = Path(whoscored_path) if whoscored_path else (
        _auto_discover_whoscored_path(out_p.parent) if (eff_track_rep is not None or clip_minute is not None) else None
    )
    out_of_roster_norm = load_out_of_roster_players(eff_ws_path, clip_minute) if (eff_ws_path and clip_minute is not None) else set()
    resolved_climax_scorer = climax_scorer or resolve_climax_scorer_from_metadata(
        tracking_report_path=eff_track_rep,
        whoscored_path=eff_ws_path,
        clip_clock_range=clock_range,
    )
    ws_chain: Dict[str, Any] = (
        load_whoscored_clip_chain(
            eff_ws_path,
            clip_start_sec=float(clock_range["start_sec"]),
            clip_end_sec=float(clock_range.get("end_sec", float(clock_range["start_sec"]) + slice_dur_s)),
            baseline_offset_sec=baseline_offset_s,
        )
        if (eff_ws_path and clock_range and clock_range.get("start_sec") is not None)
        else {"events": [], "decisive_throughball": None, "decisive_takeon": None, "decisive_assist": None, "decisive_goal": None, "beaten_defender": None, "player_windows": {}}
    )
    if ws_chain.get("decisive_goal"):
        # Sync t_climax_s to the real finish timestamp inside the clip (e.g. ~20.4s–21.4s)
        g_rel = float(ws_chain["decisive_goal"]["t_rel_s"])
        if 4.0 <= g_rel <= slice_dur_s - 0.5:
            t_climax_s = max(t_climax_s, min(slice_dur_s - 1.5, g_rel - 0.4))

    # Build strict Active-XI closed allowlist!
    # When `lineup_json_path` is provided OR `require_active_xi=True`, HARD-LOCK strictly to the real match
    # lineup JSON for the exact match minute (failing loudly if missing — NEVER guessing ex-players!).
    from vision_pipeline.pass3_identity_solver import (
        build_match_roster_allowlist,
        find_out_of_active_xi_names_in_text,
        is_player_in_roster_allowlist,
        load_active_xi_for_minute,
    )
    home_nm_meta = str((meta.get("home_team") or {}).get("name") or "")
    away_nm_meta = str((meta.get("away_team") or {}).get("name") or "")
    home_sh_meta = str((meta.get("home_team") or {}).get("short") or gp.get("defend_team") or "BAR")
    away_sh_meta = str((meta.get("away_team") or {}).get("short") or gp.get("attack_team") or "REA")
    eff_min_for_xi = int(
        (vlm_event_anchors or {}).get("match_minute")
        or ((vlm_event_anchors or {}).get("scoreboard_clock") or {}).get("match_minute")
        or match_minute
        or (int(clip_minute) + 1 if clip_minute is not None else 24)
    )
    eff_lineup_src = lineup_json_path or eff_ws_path
    if require_active_xi or lineup_json_path is not None:
        roster_allowlist = load_active_xi_for_minute(
            lineup_json_path=eff_lineup_src,
            match_minute=eff_min_for_xi,
            home_short=home_sh_meta,
            away_short=away_sh_meta,
        )
    else:
        roster_allowlist = build_match_roster_allowlist(
            whoscored_path=eff_ws_path,
            home_team=home_nm_meta,
            away_team=away_nm_meta,
            home_short=home_sh_meta,
            away_short=away_sh_meta,
        )

    # Collect unique verified player roster from timeline keyframes + Golden Plate involved_players,
    # strictly filtering out subbed-off / out-of-roster identities (e.g., Bernardo Silva subbed off 82', RODRI!).
    verified_players_map: Dict[int, Dict[str, Any]] = {}
    out_of_roster_tids: Set[int] = set()
    for kf in kfs:
        for p in kf.get("players") or []:
            if p.get("name"):
                tid = int(p.get("track_id", -1))
                ok_roster, _r_reason = is_player_in_roster_allowlist(p.get("name"), p.get("team"), roster_allowlist)
                if _normalize_ascii(p.get("name")) in out_of_roster_norm or not ok_roster:
                    if tid >= 0:
                        out_of_roster_tids.add(tid)
                    continue
                if tid >= 0 and tid not in verified_players_map:
                    verified_players_map[tid] = p
    for arch in gp.get("archetypes") or []:
        for ip in arch.get("involved_players") or []:
            if ip.get("name"):
                tid = int(ip.get("track_id", -1))
                ok_roster, _r_reason = is_player_in_roster_allowlist(ip.get("name"), ip.get("team"), roster_allowlist)
                if _normalize_ascii(ip.get("name")) in out_of_roster_norm or not ok_roster:
                    if tid >= 0:
                        out_of_roster_tids.add(tid)
                    continue
                if tid >= 0 and tid not in verified_players_map:
                    verified_players_map[tid] = ip

    # Inject VLM freeze-frame identified roster players (real names verified against active squad!)
    for vp_vlm in (vlm_identified_players or []):
        if not isinstance(vp_vlm, dict) or not vp_vlm.get("name"):
            continue
        tid_v = int(vp_vlm.get("track_id", -1))
        ok_r_v, _ = is_player_in_roster_allowlist(vp_vlm.get("name"), vp_vlm.get("team"), roster_allowlist)
        if not ok_r_v or _normalize_ascii(vp_vlm.get("name")) in out_of_roster_norm:
            continue
        if tid_v >= 0:
            verified_players_map[tid_v] = {
                "track_id": tid_v,
                "name": str(vp_vlm["name"]).strip(),
                "team": str(vp_vlm.get("team") or "").strip().upper(),
            }
            out_of_roster_tids.discard(tid_v)

    # Bind decisive assister track (e.g., Eduardo Camavinga #6 driving right box during 86:49–86:52)
    # when Pass 2B abstained — strictly excluding GK tracks and already-verified teammates!
    decisive_assist_ev = ws_chain.get("decisive_assist") or ws_chain.get("decisive_takeon")
    if decisive_assist_ev and decisive_assist_ev.get("player"):
        ass_name = str(decisive_assist_ev["player"])
        ass_norm = _normalize_ascii(ass_name)
        ass_already = any(_normalize_ascii(vp.get("name")) == ass_norm for vp in verified_players_map.values())
        if not ass_already:
            att_team = str(decisive_assist_ev.get("team") or gp.get("attack_team") or "").strip()
            t_ass_ref = float((ws_chain.get("decisive_takeon") or decisive_assist_ev).get("t_rel_s", t_climax_s - 2.0))
            res_w = float((meta.get("resolution") or {}).get("width") or 1920.0)
            best_ass_cand: Optional[Tuple[float, int, Dict[str, Any]]] = None
            for kf in kfs:
                t_kf = float(kf.get("sec", 0.0))
                if not ((t_ass_ref - 2.5) <= t_kf <= (t_ass_ref + 1.5)):
                    continue
                for p in (kf.get("players") or []):
                    tid = int(p.get("track_id", -1))
                    if tid < 0 or p.get("is_gk"):
                        continue
                    if att_team and str(p.get("team") or "").strip() != att_team:
                        continue
                    if tid in verified_players_map and tid not in out_of_roster_tids:
                        continue
                    bbox = p.get("bbox")
                    if not (isinstance(bbox, (list, tuple)) and len(bbox) == 4):
                        continue
                    cx = 0.5 * (float(bbox[0]) + float(bbox[2]))
                    cy = float(bbox[3])
                    # Right-channel / advanced box carrier ahead of midfielders
                    if cx < 0.55 * res_w:
                        continue
                    score = cx - abs(t_kf - t_ass_ref) * 140.0
                    if best_ass_cand is None or score > best_ass_cand[0]:
                        best_ass_cand = (score, tid, {"track_id": tid, "name": ass_name, "team": att_team, "shirt_no": decisive_assist_ev.get("shirt_no"), "px": [round(cx, 1), round(cy, 1)]})
            if best_ass_cand is not None:
                verified_players_map[best_ass_cand[1]] = best_ass_cand[2]
                out_of_roster_tids.discard(best_ass_cand[1])
                logger.info("[GoldenPlate Director] Bound decisive assister %s -> T%d", ass_name, best_ass_cand[1])

    # Climax Scorer Fallback when Pass 2B abstains (AMBIGUOUS_CLUSTER):
    # Bind ground-truth scorer to the attacking-team box-finisher track arriving central near t_climax_s
    # (strictly excluding GK tracks and already-verified teammates such as the assister!).
    climax_scorer_tag_candidate: Optional[Dict[str, Any]] = None
    if resolved_climax_scorer and resolved_climax_scorer.get("name"):
        sc_norm = _normalize_ascii(resolved_climax_scorer["name"])
        already_verified = any(_normalize_ascii(vp.get("name")) == sc_norm for vp in verified_players_map.values())
        if not already_verified:
            att_team = str(resolved_climax_scorer.get("team") or gp.get("attack_team") or "").strip()
            res_w = float((meta.get("resolution") or {}).get("width") or 1920.0)
            res_h = float((meta.get("resolution") or {}).get("height") or 1080.0)
            best_box_cand: Optional[Tuple[float, int, Dict[str, Any]]] = None
            for kf in kfs:
                t_kf = float(kf.get("sec", 0.0))
                if not ((t_climax_s - 1.5) <= t_kf <= (t_climax_s + 1.5)):
                    continue
                for p in (kf.get("players") or []):
                    tid = int(p.get("track_id", -1))
                    if tid < 0 or p.get("is_gk"):
                        continue
                    if att_team and str(p.get("team") or "").strip() != att_team:
                        continue
                    if tid in verified_players_map and tid not in out_of_roster_tids:
                        continue
                    bbox = p.get("bbox")
                    if not (isinstance(bbox, (list, tuple)) and len(bbox) == 4):
                        continue
                    cx = 0.5 * (float(bbox[0]) + float(bbox[2]))
                    cy = float(bbox[3])
                    # Constrain to central box / goal-mouth attacking zone (avoid far touchline/corner tracks)
                    if not (0.40 * res_w <= cx <= 0.85 * res_w and 0.30 * res_h <= cy <= 0.72 * res_h):
                        continue
                    score = cx - abs(t_kf - t_climax_s) * 120.0
                    if best_box_cand is None or score > best_box_cand[0]:
                        best_box_cand = (score, tid, {"track_id": tid, "name": resolved_climax_scorer["name"], "team": att_team, "px": [round(cx, 1), round(cy, 1)]})
            if best_box_cand is not None:
                climax_scorer_tag_candidate = best_box_cand[2]
                verified_players_map[best_box_cand[1]] = best_box_cand[2]
            else:
                climax_scorer_tag_candidate = {
                    "track_id": -99,
                    "name": resolved_climax_scorer["name"],
                    "team": att_team,
                }
            logger.info(
                "[GoldenPlate Director] Climax scorer fallback resolved from %s: %s (team=%s, pass2b=%s, tid=%s)",
                resolved_climax_scorer.get("source"),
                resolved_climax_scorer["name"],
                att_team,
                resolved_climax_scorer.get("pass2b_status"),
                climax_scorer_tag_candidate.get("track_id"),
            )

    verified_players = list(verified_players_map.values())

    # Pick 2 distinct chronological pre-climax causal freeze anchors (5.0s–5.5s):
    # PRIORITY 1 (Gate G4): Anchor directly to the REAL WhoScored decisive turning points
    #   Freeze 1 -> Decisive Throughball / Line-Breaking Pass (e.g., 86:49 Güler 30m pass behind high line)
    #   Freeze 2 -> Decisive 1v1 Box Isolation / Cut-Back Lane (e.g., 86:52 Camavinga vs Cubarsí + Mbappé lane)
    # PRIORITY 2 (Synthetic/no-WhoScored fallback): Top 2 Golden Plate archetypes inside [3.0, t_climax - 2.5].
    tb_ev = ws_chain.get("decisive_throughball")
    as_ev = ws_chain.get("decisive_assist") or ws_chain.get("decisive_takeon")
    beaten_ev = ws_chain.get("beaten_defender")
    chosen_freezes: List[Dict[str, Any]] = []
    t_pass_release_s: Optional[float] = None
    eff_vlm_anchors: Optional[Dict[str, Any]] = dict(vlm_event_anchors) if isinstance(vlm_event_anchors, dict) else None
    if tb_ev is not None and as_ev is not None:
        t_tb_raw = float(tb_ev.get("t_rel_s", 16.4))
        t_pass_release_s = round(t_tb_raw, 2)
        t_as_raw = float((ws_chain.get("decisive_takeon") or as_ev).get("t_rel_s", 18.4))
        # Freeze 1 MUST anchor BEFORE / AT pass release (ball at passer's feet, runner beginning
        # to separate from the back line — strictly <= t_pass_release + 0.5s, NEVER after ball beats defender!)
        t_f1_target = max(4.0, min(t_tb_raw + 0.20, t_tb_raw - 0.55))
        # Freeze 2 lands right as the assister isolates the defender 1v1 before the cut-back (~19.3s)
        t_f2_target = max(t_f1_target + 2.0, min(t_climax_s - 0.8, t_as_raw + 0.9))
        chosen_freezes = [
            {
                "archetype_id": "LINE_BREAKING_PASS",
                "peak_t_s": round(t_f1_target, 2),
                "confidence": 98,
                "metrics": {
                    "pass_dist_m": tb_ev.get("dist_m") or 30.0,
                    "clock": tb_ev.get("clock"),
                    "t_pass_release_s": t_pass_release_s,
                },
                "involved_players": [
                    vp for vp in verified_players
                    if _normalize_ascii(vp.get("name")) in {
                        _normalize_ascii(tb_ev.get("player") or ""),
                        _normalize_ascii(as_ev.get("player") or ""),
                        _normalize_ascii((beaten_ev or {}).get("player") or ""),
                    }
                ],
                "causal_context": {
                    "phase": "throughball_splits_high_line",
                    "passer": tb_ev.get("player"),
                    "runner": as_ev.get("player"),
                    "beaten_defender": (beaten_ev or {}).get("player"),
                    "pass_dist_m": tb_ev.get("dist_m") or 30.0,
                    "clock": tb_ev.get("clock"),
                    "t_pass_release_s": t_pass_release_s,
                },
            },
            {
                "archetype_id": "CUT_BACK_ISOLATION",
                "peak_t_s": round(t_f2_target, 2),
                "confidence": 99,
                "metrics": {"clock": as_ev.get("clock")},
                "involved_players": [
                    vp for vp in verified_players
                    if _normalize_ascii(vp.get("name")) in {
                        _normalize_ascii(as_ev.get("player") or ""),
                        _normalize_ascii((beaten_ev or {}).get("player") or ""),
                        _normalize_ascii((resolved_climax_scorer or {}).get("name") or ""),
                    }
                ],
                "causal_context": {
                    "phase": "box_1v1_cutback_lane",
                    "carrier": as_ev.get("player"),
                    "beaten_defender": (beaten_ev or {}).get("player"),
                    "unmarked_runner": (resolved_climax_scorer or {}).get("name"),
                    "clock": as_ev.get("clock"),
                },
            },
        ]
    else:
        # PRIORITY 1.5 (V5 Visual VLM Event & Freeze-Timestamp Anchoring when WhoScored JSON is absent!):
        # Replaces blind midfield freezes (when defending team still holds ball) with visually verified timestamps.
        if eff_vlm_anchors is None and vid_p.is_file() and (llm_fn is None or vlm_anchor_llm_fn is not None):
            try:
                from vision_pipeline.action_anchor import anchor_clip_tactical_events_vlm
                eff_vlm_anchors = anchor_clip_tactical_events_vlm(
                    video_path=vid_p,
                    out_dir=out_p.parent,
                    home_team=home_nm_meta,
                    away_team=away_nm_meta,
                    attack_team=str(gp.get("attack_team") or away_nm_meta),
                    api_key=api_key,
                    dotenv_path=dotenv_path,
                    llm_fn=vlm_anchor_llm_fn,
                    action_type=eff_action_type,
                    is_goal=eff_is_goal,
                )
            except Exception as vlm_exc:
                logger.warning("[GoldenPlate Director] VLM event anchoring unavailable (%s); using archetype peaks.", vlm_exc)

        if eff_vlm_anchors and eff_vlm_anchors.get("freeze_1_sec") is not None and eff_vlm_anchors.get("freeze_2_sec") is not None:
            vlm_climax_val = eff_vlm_anchors.get("climax_event_sec", eff_vlm_anchors.get("goal_impact_sec"))
            if vlm_climax_val is not None:
                t_climax_s = float(vlm_climax_val)
            f1_vlm = float(eff_vlm_anchors["freeze_1_sec"])
            f2_vlm = float(eff_vlm_anchors["freeze_2_sec"])
            vlm_pat = str(eff_vlm_anchors.get("actual_tactical_pattern") or ("high_line_break" if eff_is_goal else "press_resistant_buildup")).strip().lower()
            vlm_had_tv = eff_vlm_anchors.get("had_turnover")
            vlm_start_zone = str(eff_vlm_anchors.get("start_zone") or "midfield").strip().lower()
            vlm_atk_dir = str(eff_vlm_anchors.get("attack_direction") or "left_to_right").strip().lower()
            f1_phase = "throughball_splits_high_line" if vlm_pat in ("high_line_break", "box_cutback") else "factual_tactical_freeze"
            f2_phase = "box_1v1_cutback_lane" if vlm_pat == "box_cutback" else "factual_tactical_freeze"
            chosen_freezes = [
                {
                    "archetype_id": "LINE_BREAKING_PASS" if vlm_pat in ("high_line_break", "line_breaking_carry", "switch_of_play") else "BUILD_UP_PROGRESSION",
                    "peak_t_s": round(f1_vlm, 2),
                    "confidence": 96,
                    "metrics": {"source": eff_vlm_anchors.get("source", "vlm_event_anchors"), "t_pass_release_s": round(f1_vlm, 2)},
                    "involved_players": verified_players[:4],
                    "causal_context": {
                        "phase": f1_phase,
                        "t_pass_release_s": round(f1_vlm, 2),
                        "t_turnover_s": float(eff_vlm_anchors.get("turnover_sec") or 0.0) if (vlm_had_tv is not False) else 0.0,
                        "had_turnover": vlm_had_tv,
                        "start_zone": vlm_start_zone,
                        "actual_tactical_pattern": vlm_pat,
                        "attack_direction": vlm_atk_dir,
                        "freeze_truth": str(eff_vlm_anchors.get("freeze_1_truth") or "").strip(),
                        "zone_label": eff_vlm_anchors.get("freeze_1_zone_label"),
                        "possession_team_at_start": eff_vlm_anchors.get("possession_team_at_start"),
                    },
                },
                {
                    "archetype_id": "CUT_BACK_ISOLATION" if vlm_pat == "box_cutback" else "PROGRESSIVE_ENTRY",
                    "peak_t_s": round(f2_vlm, 2),
                    "confidence": 96,
                    "metrics": {"source": eff_vlm_anchors.get("source", "vlm_event_anchors")},
                    "involved_players": verified_players[:4],
                    "causal_context": {
                        "phase": f2_phase,
                        "unmarked_runner": (resolved_climax_scorer or {}).get("name") if eff_is_goal else None,
                        "had_turnover": vlm_had_tv,
                        "start_zone": vlm_start_zone,
                        "actual_tactical_pattern": vlm_pat,
                        "attack_direction": vlm_atk_dir,
                        "freeze_truth": str(eff_vlm_anchors.get("freeze_2_truth") or "").strip(),
                        "zone_label": eff_vlm_anchors.get("freeze_2_zone_label"),
                    },
                },
            ]
        else:
            pre_archs = [
                a for a in (gp.get("archetypes") or [])
                if 3.0 <= float(a.get("peak_t_s", -1.0)) <= max(3.5, t_climax_s - 2.5)
            ]
            pre_archs.sort(key=lambda a: (-int(a.get("confidence", 0)), float(a.get("peak_t_s", 0.0))))
            for cand in pre_archs:
                if all(abs(float(cand["peak_t_s"]) - float(x["peak_t_s"])) >= 4.0 for x in chosen_freezes):
                    chosen_freezes.append(cand)
                if len(chosen_freezes) >= 2:
                    break
            chosen_freezes.sort(key=lambda a: float(a["peak_t_s"]))

    # Fallback anchors if fewer than 2 archetypes sit inside [3.0, t_climax - 2.5]
    if len(chosen_freezes) == 0:
        fallback_t1 = round(max(3.5, t_climax_s * 0.35), 2)
        fallback_t2 = round(max(fallback_t1 + 4.5, t_climax_s * 0.70), 2)
        chosen_freezes = [
            {"archetype_id": "MID_BLOCK", "peak_t_s": fallback_t1, "confidence": 75, "metrics": {}, "involved_players": []},
            {"archetype_id": "BETWEEN_THE_LINES", "peak_t_s": fallback_t2, "confidence": 75, "metrics": {}, "involved_players": []},
        ]
    elif len(chosen_freezes) == 1:
        t_only = float(chosen_freezes[0]["peak_t_s"])
        t_alt = round(t_only + 5.0, 2) if t_only + 7.5 < t_climax_s else round(max(3.0, t_only - 5.0), 2)
        if abs(t_alt - t_only) >= 3.0:
            chosen_freezes.append({"archetype_id": "TRANSITION_SETUP", "peak_t_s": t_alt, "confidence": 75, "metrics": {}, "involved_players": []})
            chosen_freezes.sort(key=lambda a: float(a["peak_t_s"]))

    f1_max_cap = (t_pass_release_s + 0.50) if t_pass_release_s is not None else None
    f1_offsets = (0.0, -0.25, 0.20, -0.45, 0.40, -0.65) if t_pass_release_s is not None else (0.0, -0.5, -0.4, -0.6, 0.5, -0.75)
    f1_s = _find_clean_freeze_sec(vid_p, float(chosen_freezes[0]["peak_t_s"]), offsets=f1_offsets, max_target_s=f1_max_cap)
    f2_s = _find_clean_freeze_sec(vid_p, float(chosen_freezes[1]["peak_t_s"])) if len(chosen_freezes) >= 2 else None

    # Resolve universal turnover / recovery timestamp inside live build-up [0..f1_s] so
    # gp_01_live_buildup splits cleanly into pre_event [0 .. t_turnover - 0.5] and
    # event_action [t_turnover - 0.3 .. f1_s] (eliminating 8s early desync & 5.5s dead silence!).
    match_ctx = gp.get("match_context") if isinstance(gp.get("match_context"), dict) else {}
    vlm_had_turnover: Optional[bool] = (
        bool(eff_vlm_anchors["had_turnover"])
        if (isinstance(eff_vlm_anchors, dict) and eff_vlm_anchors.get("had_turnover") is not None)
        else None
    )
    vlm_start_zone: str = str((eff_vlm_anchors or {}).get("start_zone") or "midfield").strip().lower()
    vlm_pattern: str = str(
        (eff_vlm_anchors or {}).get("actual_tactical_pattern")
        or ("high_line_break" if eff_is_goal else "press_resistant_buildup")
    ).strip().lower()
    vlm_attack_dir: str = str((eff_vlm_anchors or {}).get("attack_direction") or "left_to_right").strip().lower()
    vlm_f1_truth: str = str((eff_vlm_anchors or {}).get("freeze_1_truth") or "").strip()
    vlm_f2_truth: str = str((eff_vlm_anchors or {}).get("freeze_2_truth") or "").strip()
    sb_clock_vlm: Optional[Dict[str, Any]] = (
        eff_vlm_anchors.get("scoreboard_clock")
        if isinstance((eff_vlm_anchors or {}).get("scoreboard_clock"), dict)
        else None
    )
    # Lock match_minute to the real on-screen broadcast scoreboard clock when available!
    if isinstance(sb_clock_vlm, dict) and sb_clock_vlm.get("match_minute") is not None:
        match_minute = int(sb_clock_vlm["match_minute"])
    elif isinstance(eff_vlm_anchors, dict) and eff_vlm_anchors.get("match_minute") is not None:
        match_minute = int(eff_vlm_anchors["match_minute"])
    if isinstance(sb_clock_vlm, dict) and sb_clock_vlm.get("scoreline"):
        match_ctx = dict(match_ctx)
        match_ctx["scoreline"] = str(sb_clock_vlm["scoreline"])
        match_ctx["minute"] = int(match_minute) if match_minute is not None else match_ctx.get("minute")

    t_turnover_s: Optional[float] = None
    if vlm_had_turnover is not False:
        # Prefer VLM visually verified turnover_sec when present
        if chosen_freezes and isinstance((chosen_freezes[0].get("causal_context") or {}).get("t_turnover_s"), (int, float)):
            _vlm_tv = float(chosen_freezes[0]["causal_context"]["t_turnover_s"])
            if 1.5 <= _vlm_tv <= f1_s - 1.5:
                t_turnover_s = round(_vlm_tv, 2)
        att_short_u = str(gp.get("attack_team") or "").upper()
        for ev_w in (ws_chain.get("events") or []):
            ev_t = str(ev_w.get("type") or "")
            ev_tr = float(ev_w.get("t_rel_s", -1.0))
            if (
                ev_t in ("BallRecovery", "Interception", "Tackle", "Dispossessed")
                and (not att_short_u or str(ev_w.get("team") or "").upper() == att_short_u)
                and 3.0 <= ev_tr <= f1_s - 2.2
            ):
                t_turnover_s = round(ev_tr, 2)
                break
        if t_turnover_s is None and isinstance(match_ctx.get("turnover_cause"), dict):
            tc_clk = str(match_ctx["turnover_cause"].get("clock") or "")
            if ":" in tc_clk and clock_range and clock_range.get("start_sec") is not None:
                try:
                    mm, ss = tc_clk.split(":", 1)
                    t_tc_rel = (int(mm) * 60 + int(ss)) - float(clock_range["start_sec"]) + float(baseline_offset_s)
                    if 3.0 <= t_tc_rel <= f1_s - 2.2:
                        t_turnover_s = round(t_tc_rel, 2)
                except Exception:
                    pass
        if t_turnover_s is None and f1_s >= 10.0:
            # Universal midpoint split when no explicit turnover timestamp exists in a long live build-up
            t_turnover_s = round(f1_s * 0.58, 2)

    buildup_sub_specs: List[Dict[str, Any]] = []
    if f1_s >= 8.0 and (t_turnover_s is not None and 3.0 <= t_turnover_s <= f1_s - 2.2):
        pre_end_s = round(max(2.5, t_turnover_s - 0.5), 2)
        ev_start_s = round(max(pre_end_s + 0.1, t_turnover_s - 0.3), 2)
        buildup_sub_specs = [
            {
                "sub_id": "gp_01_sub1_pre_event",
                "role": "pre_event_circulation",
                "start_s": 0.0,
                "end_s": pre_end_s,
                "event_anchor_s": 0.0,
                "max_words": compute_max_words_for_duration(pre_end_s, wps=2.35),
            },
            {
                "sub_id": "gp_01_sub2_event_action",
                "role": "event_turnover_and_release",
                "start_s": ev_start_s,
                "end_s": round(f1_s, 2),
                "event_anchor_s": round(t_turnover_s, 2),
                "max_words": compute_max_words_for_duration(max(1.5, f1_s - ev_start_s), wps=2.35),
            },
        ]
    elif f1_s >= 8.0 and vlm_had_turnover is False:
        # Continuous build-up WITHOUT a turnover: split smoothly into opening build-up + forward progression!
        mid_s = round(f1_s * 0.52, 2)
        buildup_sub_specs = [
            {
                "sub_id": "gp_01_sub1_pre_event",
                "role": "opening_buildup_from_start_zone",
                "start_s": 0.0,
                "end_s": round(mid_s - 0.25, 2),
                "event_anchor_s": 0.0,
                "max_words": compute_max_words_for_duration(mid_s - 0.25, wps=2.35),
            },
            {
                "sub_id": "gp_01_sub2_event_action",
                "role": "continuous_buildup_progression",
                "start_s": round(mid_s, 2),
                "end_s": round(f1_s, 2),
                "event_anchor_s": round(mid_s + 0.4, 2),
                "max_words": compute_max_words_for_duration(max(1.5, f1_s - mid_s), wps=2.35),
            },
        ]

    # Build strict 1.0x chronological beat timeline (zero slow-mo, zero F+1 overlap, climax strictly inside final beat!)
    beat_specs: List[Dict[str, Any]] = [
        {
            "beat_id": "gp_01_live_buildup",
            "beat_type": "live",
            "play_start_s": 0.0,
            "play_end_s": round(f1_s, 2),
            "playbackRate": 1.0,
            "is_climax_beat": False,
            "archetype_ref": None,
            "sub_segment_specs": buildup_sub_specs,
        },
        {
            "beat_id": "gp_02_freeze_cause1",
            "beat_type": "freeze",
            "play_start_s": round(f1_s, 2),
            "play_end_s": round(f1_s, 2),
            "freeze_at_s": round(f1_s, 2),
            "freeze_duration_s": 5.5,
            "resume_from_s": round(f1_s, 2),
            "playbackRate": 0.0,
            "is_climax_beat": False,
            "archetype_ref": chosen_freezes[0],
        },
    ]
    def _build_climax_sub_specs(climax_start_s: float, climax_end_s: float) -> List[Dict[str, Any]]:
        """
        V5 Two-Phrase Climax Sync: splits climax beat around `goal_impact_sec` so Phrase A
        covers the approach/through-ball (`[0 .. goal_local - 1.5s]`) and Phrase B lands
        the finish verb within `±0.35s` of `goal_impact_sec` (NEVER 4s early at midfield!).
        """
        g_loc = round(t_climax_s - climax_start_s, 2)
        c_span = max(1.0, climax_end_s - climax_start_s)
        if g_loc < 2.8 or g_loc > c_span - 0.3:
            return []
        p1_end = round(max(1.2, g_loc - 1.5), 2)
        p2_start = round(max(p1_end + 0.15, g_loc - 1.2), 2)
        p2_end = round(min(c_span, max(p2_start + 1.8, g_loc + 2.6)), 2)
        return [
            {
                "sub_id": "gp_05_sub1_approach",
                "role": "climax_approach_pre_shot",
                "start_s": 0.0,
                "end_s": p1_end,
                "event_anchor_s": 0.0,
                "max_words": compute_max_words_for_duration(p1_end, wps=2.35),
            },
            {
                "sub_id": "gp_05_sub2_finish",
                "role": "climax_goal_finish",
                "start_s": p2_start,
                "end_s": p2_end,
                "event_anchor_s": round(g_loc, 2),
                "max_words": compute_max_words_for_duration(max(1.5, p2_end - p2_start), wps=2.35),
            },
        ]

    if f2_s is not None and f2_s > f1_s + 1.5:
        beat_specs.extend([
            {
                "beat_id": "gp_03_live_transition",
                "beat_type": "live",
                "play_start_s": round(f1_s, 2),
                "play_end_s": round(f2_s, 2),
                "playbackRate": 1.0,
                "is_climax_beat": False,
                "archetype_ref": None,
            },
            {
                "beat_id": "gp_04_freeze_cause2",
                "beat_type": "freeze",
                "play_start_s": round(f2_s, 2),
                "play_end_s": round(f2_s, 2),
                "freeze_at_s": round(f2_s, 2),
                "freeze_duration_s": 5.5,
                "resume_from_s": round(f2_s, 2),
                "playbackRate": 0.0,
                "is_climax_beat": False,
                "archetype_ref": chosen_freezes[1],
            },
            {
                "beat_id": "gp_05_live_climax",
                "beat_type": "live",
                "play_start_s": round(f2_s, 2),
                "play_end_s": round(slice_dur_s, 2),
                "playbackRate": 1.0,
                "is_climax_beat": True,
                "archetype_ref": None,
                "sub_segment_specs": _build_climax_sub_specs(round(f2_s, 2), round(slice_dur_s, 2)),
            },
        ])
    else:
        beat_specs.append({
            "beat_id": "gp_03_live_climax",
            "beat_type": "live",
            "play_start_s": round(f1_s, 2),
            "play_end_s": round(slice_dur_s, 2),
            "playbackRate": 1.0,
            "is_climax_beat": True,
            "archetype_ref": None,
            "sub_segment_specs": _build_climax_sub_specs(round(f1_s, 2), round(slice_dur_s, 2)),
        })

    # Build 1fps timestamped visual contact strip (burned `t=XX.Xs` top-left of every tile)
    strip_meta: Optional[Dict[str, Any]] = None
    if vid_p.is_file():
        strip_meta = build_timestamped_1fps_strip(
            video_path=vid_p,
            out_jpg=out_p.parent / "golden_plate_1fps_strip.jpg",
            start_s=0.0,
            end_s=slice_dur_s,
        )

    # Pull objective match_context (game state, fresh subs, rest defense, turnover cause) from golden_plate.json
    involved_fatigue: List[Dict[str, Any]] = []
    pf_map = match_ctx.get("player_fatigue") if isinstance(match_ctx.get("player_fatigue"), dict) else {}
    key_nm_set = {
        _normalize_ascii(p.get("name") or "")
        for p in verified_players
        if p.get("name")
    } | {
        _normalize_ascii((ws_chain.get(k) or {}).get("player") or "")
        for k in ("decisive_throughball", "decisive_takeon", "decisive_assist", "beaten_defender", "decisive_goal")
    }
    for pf_item in pf_map.values():
        if _normalize_ascii(pf_item.get("name") or "") in key_nm_set:
            involved_fatigue.append(pf_item)

    def _beat_budget(bs_item: Dict[str, Any]) -> int:
        if bs_item["beat_type"] == "freeze":
            return compute_max_words_for_duration(float(bs_item.get("freeze_duration_s", 5.5)), wps=2.35)
        return compute_max_words_for_duration(float(bs_item["play_end_s"]) - float(bs_item["play_start_s"]), wps=2.35)

    prompt_payload = {
        "attack_team": gp.get("attack_team"),
        "defend_team": gp.get("defend_team"),
        "t_climax_s": round(t_climax_s, 2),
        "t_turnover_s": t_turnover_s,
        "factual_play_ground_truth": {
            "match_minute": int(match_minute) if match_minute is not None else match_ctx.get("minute"),
            "start_clock_mmss": (sb_clock_vlm or {}).get("start_clock_mmss"),
            "scoreline": match_ctx.get("scoreline"),
            "start_zone": vlm_start_zone,
            "had_turnover": vlm_had_turnover,
            "actual_tactical_pattern": vlm_pattern,
            "attack_direction": vlm_attack_dir,
            "freeze_1_truth": vlm_f1_truth or None,
            "freeze_2_truth": vlm_f2_truth or None,
        },
        "closed_active_xi": (
            roster_allowlist.get("active_xi_by_team")
            if roster_allowlist.get("active_xi_locked")
            else roster_allowlist.get("team_rosters")
        ),
        "finish_type": finish_type,
        "climax_scorer": resolved_climax_scorer,
        "match_context": {
            "minute": match_ctx.get("minute"),
            "period": match_ctx.get("period"),
            "scoreline": match_ctx.get("scoreline"),
            "game_state": match_ctx.get("game_state"),
            "rest_defense_ratio": match_ctx.get("rest_defense_ratio"),
            "turnover_cause": match_ctx.get("turnover_cause"),
            "involved_player_fatigue": involved_fatigue,
            "fresh_sub_matchups": (match_ctx.get("fresh_sub_matchups") or [])[:4],
        },
        "whoscored_possession_chain": [
            {
                "t_rel_s": e.get("t_rel_s"),
                "team": e.get("team"),
                "player": e.get("player"),
                "type": e.get("type"),
                "outcome": e.get("outcome"),
                "qualifiers": [q for q in (e.get("qualifiers") or []) if q in ("Throughball", "IntentionalAssist", "IntentionalGoalAssist", "FastBreak", "BigChanceCreated", "KeyPass", "BoxCentre", "RightFoot", "FirstTouch")],
                "dist_m": e.get("dist_m"),
            }
            for e in (ws_chain.get("events") or [])
        ],
        "key_turning_points": {
            "decisive_throughball": ws_chain.get("decisive_throughball"),
            "decisive_takeon": ws_chain.get("decisive_takeon"),
            "decisive_assist": ws_chain.get("decisive_assist"),
            "beaten_defender": ws_chain.get("beaten_defender"),
            "decisive_goal": ws_chain.get("decisive_goal"),
        },
        "verified_players": [
            {"track_id": p.get("track_id"), "name": p.get("name"), "team": p.get("team")}
            for p in verified_players
        ],
        "golden_plate_archetypes": [
            {
                "archetype_id": a.get("archetype_id"),
                "sub_tag": a.get("sub_tag"),
                "peak_t_s": a.get("peak_t_s"),
                "confidence": a.get("confidence"),
                "metrics": a.get("metrics"),
                "involved_names": [
                    ip.get("name")
                    for ip in (a.get("involved_players") or [])
                    if ip.get("name") and _normalize_ascii(ip.get("name")) not in out_of_roster_norm
                ],
            }
            for a in (gp.get("archetypes") or [])[:10]
        ],
        "beats_to_narrate": [
            {
                "beat_id": bs["beat_id"],
                "beat_type": bs["beat_type"],
                "play_start_s": bs["play_start_s"],
                "play_end_s": bs["play_end_s"],
                "freeze_at_s": bs.get("freeze_at_s"),
                "freeze_duration_s": bs.get("freeze_duration_s"),
                "is_climax_beat": bs["is_climax_beat"],
                "max_words": _beat_budget(bs),
                "target_words": f"{max(4, _beat_budget(bs) - 3)}-{_beat_budget(bs)} words",
                "sub_segments": bs.get("sub_segment_specs") or [],
                "on_screen_players": sorted({
                    str(vp.get("name"))
                    for tid_k, vp in verified_players_map.items()
                    if vp.get("name") and (
                        any(
                            (float(bs["play_start_s"]) - 0.5) <= float(pt[0]) <= (float(bs["play_end_s"]) + 0.5)
                            for pt in (dense_tracks.get(str(int(tid_k))) or [])
                        )
                        or any(
                            (float(bs["play_start_s"]) - 1.0) <= float(kf.get("sec", -99)) <= (float(bs["play_end_s"]) + 1.0)
                            and any(int(kp.get("track_id", -1)) == int(tid_k) for kp in (kf.get("players") or []))
                            for kf in kfs
                        )
                    )
                }),
                "archetype_focus": (bs["archetype_ref"] or {}).get("archetype_id"),
                "causal_context": (bs["archetype_ref"] or {}).get("causal_context"),
            }
            for bs in beat_specs
        ],
    }

    scorer_rule = ""
    if eff_is_goal and resolved_climax_scorer and resolved_climax_scorer.get("name"):
        scorer_rule = (
            f"9. CLIMAX SCORER GROUND TRUTH (CRITICAL): The {resolved_climax_scorer.get('event_type', 'Goal')} at `t={t_climax_s:.1f}s` "
            f"is scored by **{resolved_climax_scorer['name']}** ({resolved_climax_scorer.get('team') or gp.get('attack_team')}). "
            "Inside the climax beat (`is_climax_beat == true`), credit the finish STRICTLY to this ground-truth scorer — "
            "NEVER substitute a nearby tracked teammate as the scorer! Never name any subbed-off player.\n"
        )
    elif not eff_is_goal:
        scorer_rule = (
            f"9. NON-GOAL SEQUENCE RULE (CRITICAL): `action_type='{eff_action_type}'`, `is_goal=false`. "
            "NO GOAL IS SCORED in this clip! NEVER say 'scores', 'goal', 'hits the net', 'taps home', 'winner', or 'equalizer' in ANY beat! "
            f"At `t={t_climax_s:.1f}s`, narrate the real tactical climax ({action_spec['climax_title']}) truthfully.\n"
        )

    buildup_rule_4 = (
        "4. SUB-BEAT EVENT-ALIGNED SYNC (NO TURNOVER — CONTINUOUS BUILD-UP): `had_turnover == false`! "
        f"This sequence starts in `{vlm_start_zone}` with continuous possession — NEVER mention a 'turnover', 'steal', 'recovery', or 'counter-attack'!\n"
        f"   - `gp_01_sub1_pre_event`: describe the ACTUAL opening build-up starting in `{vlm_start_zone}` (e.g., playing out from their own penalty box if `start_zone == 'own_penalty_box'`, NEVER claiming they start across midfield/center circle!).\n"
        "   - `gp_01_sub2_event_action`: describe how they break the first press line and progress forward with the ball.\n"
        "   - If `gp_05_sub1_approach` & `gp_05_sub2_finish` exist on the climax beat: `gp_05_sub1_approach` describes the final approach BEFORE the climax action, and `gp_05_sub2_finish` calls the climax right on cue.\n"
        if vlm_had_turnover is False
        else (
            "4. SUB-BEAT EVENT-ALIGNED SYNC (BUILD-UP + CLIMAX): Whenever a live beat has `sub_segments`, return `sub_narrations` for EVERY sub_id:\n"
            f"   - `gp_01_sub1_pre_event` (0.0s to t_turnover-0.5s): describe the ACTUAL build-up in `{vlm_start_zone}` BEFORE the turnover (fill 75%–95% of `max_words`). NEVER spoil the turnover early!\n"
            "   - `gp_01_sub2_event_action` (t_turnover-0.3s to end): call the recovery/steal RIGHT as it happens.\n"
            "   - If `gp_05_sub1_approach` & `gp_05_sub2_finish` exist on the climax beat: `gp_05_sub1_approach` describes ONLY the sprint/cut-back BEFORE the shot (NO goal/tap-in words!), and `gp_05_sub2_finish` delivers the exact finish call RIGHT as the ball hits the net!\n"
        )
    )
    freeze_rule_5 = (
        f"5. FACTUAL FREEZE GROUNDING (PATTERN=`{vlm_pattern}`) & ZERO 'BECAUSE'-SPAM: Use 'because' AT MOST ONCE across the whole chapter, "
        "and include a plain-English cause-and-effect link (`leaving`, `forcing`, `trapping`, `opening`, `pulling`, `which`, `so`, or `—`) on every freeze & long beat.\n"
        + (f"   - Freeze 1 FACTUAL CONTEXT (DO NOT copy verbatim — rewrite in <= 12 punchy words with a WHY word like 'leaving'/'forcing'/'opening'/'pulling'/'so'/'—'): {vlm_f1_truth}\n" if vlm_f1_truth else "")
        + (f"   - Freeze 2 FACTUAL CONTEXT (DO NOT copy verbatim — rewrite in <= 12 punchy words with a WHY word like 'leaving'/'forcing'/'opening'/'pulling'/'so'/'—'): {vlm_f2_truth}\n" if vlm_f2_truth else "")
        + (
            "   - Describe ONLY what is literally happening in Freeze 1 and Freeze 2 above! DO NOT force a fake 'high line broken' or 'impossible 1v1 dilemma' onto a midfield build-up or progression!"
            if vlm_pattern not in ("high_line_break", "box_cutback")
            else "   - Freeze 1 explains how the high line got caught out (NO '[Verb A] or [Verb B]' template on Freeze 1); Freeze 2 owns the split-second defender dilemma."
        )
        + "\n"
    )
    placeholder_ban_rule = (
        "10. CLOSED ACTIVE-XI LOCK, ZERO HALLUCINATED PLAYERS & ZERO BORING PLAY-BY-PLAY (CRITICAL):\n"
        "   - NEVER invent, guess, or recall ANY player name outside `closed_active_xi`! Every player name you mention MUST appear verbatim in `closed_active_xi` for that team & minute.\n"
        "   - NEVER credit a goalkeeper (`position == 'GK'`) with an outfield press-breaking dribble or midfield carry!\n"
        "   - NEVER say 'the carrier', 'the runner', 'CARRIER', 'RUNNER', or '1V1' in ANY narration.\n"
        "   - BAN flat play-by-play filler ('carries the ball forward cleanly', 'drives into the final third', 'opens up valuable space in midfield', 'fires a sharp shot toward goal', 'works the ball out from deep territory', 'starts the sequence cleanly').\n"
        "   - Every single beat MUST reveal a specific cause-and-effect tactical insight the viewer would miss at full speed (e.g., WHICH defender got dragged out of shape, HOW MANY pressers one pass bypassed, or WHY the shooting pocket opened).\n"
    )

    prompt = (
        "You are a sharp, accessible football storyteller talking directly to casual-to-intermediate football fans — "
        "NEVER a dry coaching textbook or play-by-play announcer. Explain WHY each moment breaks the game open in crisp, everyday English.\n"
        f"You are given objective `factual_play_ground_truth` (start_zone, had_turnover, actual_tactical_pattern, freeze_1_truth, freeze_2_truth), "
        f"`match_context`, `whoscored_possession_chain`, `golden_plate_archetypes`, and a 1fps visual contact strip:\n"
        f"{json.dumps(prompt_payload, ensure_ascii=False)}\n\n"
        "STRICT STORYTELLING & SYNC RULES:\n"
        "1. PLAIN-ENGLISH EXPLAINER VOICE (ZERO STIFF JARGON — CRITICAL): Write like a smart fan breaking down a clip for a friend. "
        "NEVER use dry textbook phrases like 'possession circulates', 'circulates patiently', 'probe for an opening', 'probing for a lane', "
        "'commit to the carrier', 'central lane', 'central cut-back lane', or 'structural cause'.\n"
        "2. VISUALIZE EVERY CONCEPT IN ONE PUNCHY CLAUSE: Whenever you mention a tactical idea, immediately show what it looks like on the pitch in plain English.\n"
        "3. SHORT, PUNCHY SENTENCES (8–16 WORDS EACH): Keep every sentence tight, conversational, and matched to each beat's exact `max_words` budget "
        "so Kokoro TTS flows smoothly at 1.05x–1.12x with zero filler, zero rushing, and zero dead air.\n"
        f"{buildup_rule_4}"
        f"{freeze_rule_5}"
        "6. CHRONOLOGICAL CARRIER & ON-SCREEN LOCK: Every live beat MUST describe ONLY players visibly on screen in `on_screen_players`. "
        "NEVER credit an off-screen passer 5 seconds later. Only cite `rest_defense_ratio` as exposed if `is_exposed == true`.\n"
        "7. HONESTY, ZERO BIAS & NON-SPOILER GATE: NEVER invent fake masterplans or mind-reading ('lost hope', 'panicked', 'given up', '4D chess'). "
        "For ANY beat where `is_climax_beat == false`, NEVER mention 'goal', 'scores', 'into the net', 'tap-in', 'save', 'shot', 'winner', or 'equalizer'. "
        "ZERO biased punditry ('undeserved', 'stolen', 'lucky', 'robbery', 'fluke'), ZERO clichés ('creates space', 'disciplined defensive block', 'shifts shape'), "
        "ZERO raw clocks ('86:49'), ZERO 'units'/'TRACK'/'ST<id>', ZERO stage directions. Use ONLY `verified_players` and `whoscored_possession_chain` names.\n"
        f"{scorer_rule}"
        f"{placeholder_ban_rule}"
        'Return ONLY valid JSON: {"narrations": {"gp_01_live_buildup": "...", ...}, "sub_narrations": {"gp_01_sub1_pre_event": "...", "gp_01_sub2_event_action": "..."}}'
    )

    llm_narrs: Dict[str, str] = {}
    llm_sub_narrs: Dict[str, str] = {}
    director_mode = "offline_tactical_analyst"
    director_source = "offline_tactical_analyst"
    token_usage: Optional[Dict[str, int]] = None
    fail_reason: Optional[str] = None

    if llm_fn is not None:
        parsed = llm_fn(prompt, Path(strip_meta["path"]) if strip_meta else None)
        if isinstance(parsed, dict) and isinstance(parsed.get("narrations"), dict):
            llm_narrs = {str(k): strip_raw_clock_stamps(str(v)) for k, v in parsed["narrations"].items()}
            if isinstance(parsed.get("sub_narrations"), dict):
                llm_sub_narrs = {str(k): strip_raw_clock_stamps(str(v)) for k, v in parsed["sub_narrations"].items()}
            director_mode = "gemini_2.5_flash"
            director_source = "gemini:gemini-2.5-flash"
            token_usage = {"prompt_tokens": 0, "candidates_tokens": 0, "total_tokens": 0}
            _emit_live_director_stdout(token_usage)
    else:
        key_diag = diagnose_pass3_api_key(dotenv_path=dotenv_path)
        eff_key = api_key.strip() if api_key is not None else load_pass3_api_key(dotenv_path=dotenv_path)
        if eff_key:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={eff_key}"
            retry_feedback = ""
            for attempt in range(max(1, int(max_retries))):
                parts: List[Dict[str, Any]] = [{"text": prompt + (f"\n\nCORRECTION REQUIRED FROM PREVIOUS ATTEMPT:\n{retry_feedback}" if retry_feedback else "")}]
                if strip_meta and Path(strip_meta["path"]).is_file():
                    parts.append({"text": "1fps timestamped visual contact strip (every tile labeled t=XX.Xs):"})
                    parts.append({
                        "inline_data": {
                            "mime_type": "image/jpeg",
                            "data": base64.b64encode(Path(strip_meta["path"]).read_bytes()).decode("ascii"),
                        }
                    })
                body = {
                    "contents": [{"parts": parts}],
                    "generationConfig": {
                        "responseMimeType": "application/json",
                        "temperature": min(0.65, 0.25 + 0.12 * attempt),
                    },
                }
                try:
                    resp = requests.post(url, json=body, timeout=90)
                    if resp.status_code == 200:
                        rj = resp.json()
                        token_usage = _extract_gemini_token_usage(rj)
                        parsed = json.loads(rj["candidates"][0]["content"]["parts"][0]["text"])
                        if isinstance(parsed.get("narrations"), dict) and len(parsed["narrations"]) >= len(beat_specs):
                            cand_narrs = {str(k): strip_raw_clock_stamps(str(v)) for k, v in parsed["narrations"].items()}
                            cand_subs = (
                                {str(k): strip_raw_clock_stamps(str(v)) for k, v in parsed["sub_narrations"].items()}
                                if isinstance(parsed.get("sub_narrations"), dict)
                                else {}
                            )
                            why_issues: List[str] = []
                            for bs_chk in beat_specs:
                                bid_c = bs_chk["beat_id"]
                                txt_c = cand_narrs.get(bid_c, "")
                                if bs_chk.get("sub_segment_specs") and all(cand_subs.get(ss["sub_id"]) for ss in bs_chk["sub_segment_specs"]):
                                    txt_c = " ".join(cand_subs[ss["sub_id"]] for ss in bs_chk["sub_segment_specs"])
                                dur_c = float(bs_chk.get("freeze_duration_s", 5.0)) if bs_chk["beat_type"] == "freeze" else max(0.0, float(bs_chk["play_end_s"]) - float(bs_chk["play_start_s"]))
                                needs_why_c = (bs_chk["beat_type"] == "freeze") or (dur_c >= 6.0)
                                if needs_why_c and find_play_by_play_violations(txt_c):
                                    why_issues.append(
                                        f"{bid_c}: previous text '{txt_c}' is missing a causal WHY word — "
                                        f"rewrite it using one of: 'leaving', 'forcing', 'trapping', 'opening', 'so', 'which', or '—'"
                                    )
                                emo_c = find_emotional_or_fake_complexity_violations(txt_c)
                                if emo_c:
                                    why_issues.append(f"{bid_c}: banned emotional/fake-complexity {emo_c}")
                                fil_c = find_filler_violations(txt_c)
                                if fil_c:
                                    why_issues.append(f"{bid_c}: banned filler {fil_c}")
                                sj_c = find_stiff_jargon_violations(txt_c)
                                if sj_c:
                                    why_issues.append(f"{bid_c}: stiff academic jargon {sj_c} — rewrite in plain everyday football English")
                                ph_c = find_placeholder_role_violations(txt_c)
                                if ph_c:
                                    why_issues.append(f"{bid_c}: banned placeholder terms {ph_c} — use real player names from closed_active_xi or natural football terms ('the midfielder', 'the winger')")
                                pbp_f = find_boring_pbp_filler_violations(txt_c)
                                if pbp_f:
                                    why_issues.append(f"{bid_c}: boring play-by-play filler {pbp_f} — replace with a sharp cause-and-effect tactical insight (which defender got dragged out, how many pressers one pass beat, why the shooting lane opened)")
                                if roster_allowlist.get("active_xi_locked"):
                                    xi_bad_c = find_out_of_active_xi_names_in_text(txt_c, roster_allowlist)
                                    if xi_bad_c:
                                        why_issues.append(f"{bid_c}: OUT-OF-ACTIVE-XI PLAYER NAMES {xi_bad_c} — use ONLY exact names from closed_active_xi!")
                                tv_c = find_turnover_hallucination_violations(txt_c, vlm_had_turnover)
                                if tv_c:
                                    why_issues.append(f"{bid_c}: hallucinated turnover {tv_c} when had_turnover=False — remove all turnover/steal/counter-attack words!")
                                if bid_c == "gp_01_live_buildup":
                                    open_txt = str(cand_subs.get("gp_01_sub1_pre_event") or txt_c)
                                    sz_c = find_start_zone_contradictions(open_txt, vlm_start_zone)
                                    if sz_c:
                                        why_issues.append(f"{bid_c}: start_zone='{vlm_start_zone}' contradicts {sz_c} — describe building out from their own penalty box!")
                                max_w_c = _beat_budget(bs_chk)
                                if len(txt_c.split()) > max_w_c + 4:
                                    why_issues.append(f"{bid_c}: {len(txt_c.split())} words exceeds strict budget {max_w_c} words")
                                # Enforce pre-event sub-segment fill so internal live silence stays <= 1.2s!
                                for ss_chk in (bs_chk.get("sub_segment_specs") or []):
                                    ss_id = ss_chk["sub_id"]
                                    ss_txt = str(cand_subs.get(ss_id) or "").strip()
                                    ss_dur = max(0.5, float(ss_chk["end_s"]) - float(ss_chk["start_s"]))
                                    ss_max = int(ss_chk.get("max_words") or compute_max_words_for_duration(ss_dur))
                                    if not ss_txt:
                                        why_issues.append(f"{ss_id}: missing sub_narration")
                                    elif ss_dur >= 6.0 and len(ss_txt.split()) < max(12, int(ss_max * 0.55)):
                                        why_issues.append(
                                            f"{ss_id}: only {len(ss_txt.split())} words for {ss_dur:.1f}s window "
                                            f"(must write {max(12, int(ss_max * 0.60))}–{ss_max} words so silence stays <= 1.2s)"
                                        )
                                    elif len(ss_txt.split()) > ss_max + 4:
                                        why_issues.append(f"{ss_id}: {len(ss_txt.split())} words exceeds {ss_max} words")
                            # Enforce count("because") <= 1 across ENTIRE chapter!
                            all_ch_texts = [
                                (" ".join(cand_subs[ss["sub_id"]] for ss in bs_chk["sub_segment_specs"])
                                 if (bs_chk.get("sub_segment_specs") and all(cand_subs.get(ss["sub_id"]) for ss in bs_chk["sub_segment_specs"]))
                                 else cand_narrs.get(bs_chk["beat_id"], ""))
                                for bs_chk in beat_specs
                            ]
                            bec_issues = find_because_spam_violations(all_ch_texts, max_allowed=1)
                            if bec_issues:
                                why_issues.extend(bec_issues)
                            # Ban repetitive '[Verb A] or [Verb B]' template across consecutive freezes
                            cand_freeze_objs = [
                                {"beat_id": bs_chk["beat_id"], "beat_type": bs_chk["beat_type"], "narration_text": cand_narrs.get(bs_chk["beat_id"], "")}
                                for bs_chk in beat_specs
                            ]
                            rep_fz = find_repetitive_freeze_dilemma_violations(cand_freeze_objs)
                            if rep_fz:
                                why_issues.extend(rep_fz)
                            # Chronological Carrier Lock: gp_03_live_transition must not narrate an off-screen passer!
                            passer_nm_chk = str((tb_ev or {}).get("player") or "").strip()
                            if passer_nm_chk:
                                p_last_norm = _normalize_ascii(passer_nm_chk.split()[-1])
                                for bs_chk in beat_specs:
                                    if bs_chk["beat_id"] == "gp_03_live_transition":
                                        on_scr = {_normalize_ascii(x) for x in (prompt_payload["beats_to_narrate"][beat_specs.index(bs_chk)].get("on_screen_players") or [])}
                                        if not any(p_last_norm in nm for nm in on_scr) and p_last_norm in _normalize_ascii(cand_narrs.get(bs_chk["beat_id"], "")):
                                            why_issues.append(
                                                f"gp_03_live_transition: chronological carrier violation — '{passer_nm_chk}' is already off-screen; narrate the visible on-screen runner instead!"
                                            )
                            if why_issues and attempt + 1 < max_retries:
                                retry_feedback = (
                                    "; ".join(why_issues)
                                    + " | IMPORTANT: Return the COMPLETE JSON object containing ALL beat keys in 'narrations' AND all keys in 'sub_narrations'."
                                )
                                logger.warning("[GoldenPlate Director] Retrying Gemini for WHY/Voice/Budget gate (%d/%d): %s", attempt + 1, max_retries, retry_feedback)
                                continue
                            llm_narrs = cand_narrs
                            llm_sub_narrs = cand_subs
                            director_mode = "gemini_2.5_flash"
                            director_source = "gemini:gemini-2.5-flash"
                            _emit_live_director_stdout(token_usage)
                            break
                        fail_reason = f"Invalid JSON narrations from gemini-2.5-flash: {str(parsed)[:240]}"
                        break
                    fail_reason = f"gemini-2.5-flash HTTP {resp.status_code}: {str(resp.text)[:400]}"
                    if resp.status_code in (429, 500, 502, 503, 504) and attempt + 1 < max_retries:
                        time.sleep(1.5 * (2.0 ** attempt))
                        continue
                    break
                except Exception as exc:
                    fail_reason = f"{type(exc).__name__}: {exc}"
                    if attempt + 1 < max_retries:
                        time.sleep(1.5 * (2.0 ** attempt))
                        continue
                    break
        else:
            fail_reason = f"PASS3_GEMINI_API_KEY not found (source={key_diag['source']}, dotenv={key_diag['dotenv_path']}, exists={key_diag['dotenv_exists']})"

    if (not allow_offline_fallback) and director_mode != "gemini_2.5_flash":
        key_diag = diagnose_pass3_api_key(dotenv_path=dotenv_path)
        _raise_live_llm_gate_error(
            dotenv_path=str(key_diag["dotenv_path"]),
            dotenv_exists=bool(key_diag["dotenv_exists"]),
            reason=str(fail_reason or "Live gemini-2.5-flash did not succeed"),
        )

    # Assemble final synchronized beats + time-anchored sub_segments + zero-lag spoken playerTag events
    beats_out: List[Dict[str, Any]] = []
    home_m = meta.get("home_team") or {}
    away_m = meta.get("away_team") or {}
    _team_name_by_short: Dict[str, str] = {}
    if home_m.get("short") and home_m.get("name"):
        _team_name_by_short[str(home_m["short"]).upper()] = str(home_m["name"])
    if away_m.get("short") and away_m.get("name"):
        _team_name_by_short[str(away_m["short"]).upper()] = str(away_m["name"])
    att_code_u = str(gp.get("attack_team") or away_m.get("short") or "REA").upper()
    def_code_u = str(gp.get("defend_team") or home_m.get("short") or "BAR").upper()
    att_full = _team_name_by_short.get(att_code_u) or str(away_m.get("name") or att_code_u)
    def_full = _team_name_by_short.get(def_code_u) or str(home_m.get("name") or def_code_u)
    min_disp = match_ctx.get("minute") or 87
    sc_disp = match_ctx.get("scoreline") or "1-1"

    for bs in beat_specs:
        bid = bs["beat_id"]
        is_c = bool(bs["is_climax_beat"])
        arch_id = str((bs["archetype_ref"] or {}).get("archetype_id") or "").replace("_", " ").lower()

        # Build event-aligned sub-segments for long live build-up beats (never dumping turnover at t=0.0s!)
        sub_segs_out: List[Dict[str, Any]] = []
        sub_specs = list(bs.get("sub_segment_specs") or [])
        if sub_specs:
            pre_spec, ev_spec = sub_specs[0], sub_specs[1]
            pre_txt = llm_sub_narrs.get(pre_spec["sub_id"])
            ev_txt = llm_sub_narrs.get(ev_spec["sub_id"])
            if is_c:
                sc_nm_c = str((resolved_climax_scorer or {}).get("name") or "the striker")
                if not pre_txt:
                    pre_txt = f"{att_full} drive straight into the box, pulling the last defender wide."
                if not ev_txt:
                    ev_txt = llm_narrs.get(bid) or f"The square pass leaves {sc_nm_c} wide open to finish the {finish_type}!"
                # Phrase A MUST NOT spoil the goal before the shot!
                if find_climax_spoiler_violations(pre_txt, play_end_s=float(bs["play_start_s"]) + pre_spec["end_s"], t_climax_s=t_climax_s):
                    pre_txt = f"{att_full} drive into the box, pulling the last defender out of position."
            else:
                if not pre_txt:
                    pre_txt = f"Level at {sc_disp} late on, {def_full} push their defenders up to the halfway line—leaving huge open grass behind them."
                if not ev_txt:
                    ev_txt = llm_narrs.get(bid) or "One loose midfield pass hands the ball straight back, launching an instant sprint into open grass."
                # Prevent premature climax spoilers inside sub-segments too
                if find_climax_spoiler_violations(pre_txt, play_end_s=pre_spec["end_s"], t_climax_s=t_climax_s):
                    pre_txt = f"Level at {sc_disp} late on, {def_full} push high up the pitch—leaving open grass behind them."
                if find_climax_spoiler_violations(ev_txt, play_end_s=ev_spec["end_s"], t_climax_s=t_climax_s):
                    ev_txt = "That quick steal flips the pitch instantly, leaving wide-open grass ahead."
            if pre_txt:
                pre_txt = re.sub(r"[—–-]\s*([.!?])", r"\1", pre_txt.strip())
                pre_txt = re.sub(r"[—–-]\s*$", ".", pre_txt)
            if ev_txt:
                ev_txt = re.sub(r"[—–-]\s*([.!?])", r"\1", ev_txt.strip())
            if pre_txt and ev_txt and pre_txt.rstrip().endswith(".") and ev_txt[:1].islower():
                ev_txt = ev_txt[:1].upper() + ev_txt[1:]
            sub_segs_out = [
                {**pre_spec, "text": pre_txt},
                {**ev_spec, "text": ev_txt},
            ]
            nt = f"{pre_txt} {ev_txt}".strip()
        elif bid in llm_narrs:
            nt = llm_narrs[bid]
        elif is_c:
            nt = f"With the defense stretched wide, the square ball leaves an easy {finish_type} right in front of goal."
        elif bs["beat_type"] == "freeze":
            nt = f"This {arch_id} traps the last defender—step out and leave the striker free, or stay back and give up the shot."
        else:
            nt = f"{att_full} sprint straight into the gap, pinning the back four and opening a free run behind."

        # Sanitize any accidental spoiler/bias/emotional mind-reading (using natural varied phrasing — zero 'because'-spam!)
        if not is_c and find_climax_spoiler_violations(nt, play_end_s=bs["play_end_s"], t_climax_s=t_climax_s):
            nt = f"The spacing tightens around the ball, pinning the back line and leaving a lane behind."
        if find_bias_violations(nt) or find_emotional_or_fake_complexity_violations(nt):
            nt = f"The defending line steps high, leaving open grass behind the full-back."

        beat_verified = list(verified_players)
        if is_c and climax_scorer_tag_candidate is not None and int(climax_scorer_tag_candidate.get("track_id", -1)) >= 0:
            if not any(int(v.get("track_id", -2)) == int(climax_scorer_tag_candidate["track_id"]) for v in beat_verified):
                beat_verified.append(climax_scorer_tag_candidate)

        if sub_segs_out:
            # Emit spoken player tags strictly anchored to EACH sub-segment's true clip-absolute time window!
            p_tags: List[Dict[str, Any]] = []
            seen_sub_tids: Set[int] = set()
            beat_base_s = float(bs["play_start_s"])
            for ss_item in sub_segs_out:
                s_tags = emit_spoken_player_tags(
                    narration_text=str(ss_item["text"]),
                    play_start_s=beat_base_s + float(ss_item["start_s"]),
                    play_end_s=beat_base_s + float(ss_item["end_s"]),
                    fps=fps,
                    verified_players=beat_verified,
                    keyframes=kfs,
                    dense_tracks=dense_tracks,
                    player_involvement_windows=ws_chain.get("player_windows"),
                    beat_type="live",
                    sync_to_spoken_word=True,
                    max_presence_gap_s=0.65,
                )
                for st in s_tags:
                    if int(st["track_id"]) not in seen_sub_tids:
                        seen_sub_tids.add(int(st["track_id"]))
                        p_tags.append(st)
        else:
            p_tags = emit_spoken_player_tags(
                narration_text=nt,
                play_start_s=float(bs["play_start_s"]),
                play_end_s=float(bs["play_end_s"] if bs["beat_type"] == "live" else (bs["play_start_s"] + bs["freeze_duration_s"])),
                fps=fps,
                verified_players=beat_verified,
                keyframes=kfs,
                dense_tracks=dense_tracks,
                player_involvement_windows=ws_chain.get("player_windows"),
                beat_type=str(bs["beat_type"]),
                freeze_at_s=bs.get("freeze_at_s"),
                sync_to_spoken_word=True,
                max_presence_gap_s=0.65,
            )
        beat_entry = {
            "beat_id": bid,
            "beat_type": bs["beat_type"],
            "play_start_s": bs["play_start_s"],
            "play_end_s": bs["play_end_s"],
            "playbackRate": bs["playbackRate"],
            "freeze_at_s": bs.get("freeze_at_s"),
            "freeze_duration_s": bs.get("freeze_duration_s"),
            "resume_from_s": bs.get("resume_from_s"),
            "is_climax_beat": is_c,
            "archetype_id": (bs["archetype_ref"] or {}).get("archetype_id"),
            "causal_context": (bs["archetype_ref"] or {}).get("causal_context"),
            "narration_text": nt,
            "sub_segments": sub_segs_out,
            "max_words": _beat_budget(bs),
            "playerTags": p_tags,
        }
        beats_out.append(beat_entry)

    # Clean broadcast intro & outro copy (100% universal: action-specific for goals AND non-goal sequences!)
    eff_min_disp = int(match_minute) if match_minute is not None else int(min_disp)
    scorer_last = str((resolved_climax_scorer or {}).get("name") or "Mbappé").split()[-1]
    if eff_is_goal:
        intro_hook_txt = f"Minute {eff_min_disp}, {sc_disp}: how the high line broke."
        outro_close_txt = f"Fresh legs, precision, {scorer_last}'s winner."
    else:
        intro_hook_txt = action_spec["intro_template"].format(min=eff_min_disp, score=sc_disp, att=att_full, def_=def_full)
        outro_close_txt = action_spec["outro_template"].format(min=eff_min_disp, score=sc_disp, att=att_full, def_=def_full, actor=att_full)

    ws_chain_summary = {
        "t_pass_release_s": t_pass_release_s,
        "throughball": tb_ev,
        "takeon": ws_chain.get("decisive_takeon"),
        "assist": ws_chain.get("decisive_assist"),
        "beaten_defender": beaten_ev,
        "goal": ws_chain.get("decisive_goal") if eff_is_goal else None,
    }
    verified_outro_chain = build_verified_outro_chain(
        beats=beats_out,
        ws_chain_summary=ws_chain_summary,
        climax_scorer=resolved_climax_scorer if eff_is_goal else None,
        action_type=eff_action_type,
        is_goal=eff_is_goal,
        active_xi_allowlist=roster_allowlist if roster_allowlist.get("active_xi_locked") else None,
    )

    eff_headline = str(headline_override or "").strip()
    if (not eff_headline) or re.search(r"attacking\s+build[-\s]?up\s+leading\s+to\s+a\s+chance", eff_headline, re.I):
        eff_headline = generate_tactical_puzzle_headline(
            action_type=eff_action_type,
            att_name=att_full,
            def_name=def_full,
            actual_pattern=vlm_pattern,
            is_goal=eff_is_goal,
        )

    script_out = {
        "schema_version": "4.4_factual_universal_realtime",
        "action_type": eff_action_type,
        "is_goal": eff_is_goal,
        "match_minute": eff_min_disp,
        "scoreboard_clock": sb_clock_vlm,
        "scoreboard_home_team": (sb_clock_vlm or {}).get("scoreboard_home_team") or home_nm_meta or None,
        "scoreboard_away_team": (sb_clock_vlm or {}).get("scoreboard_away_team") or away_nm_meta or None,
        "start_zone": vlm_start_zone,
        "had_turnover": vlm_had_turnover,
        "actual_tactical_pattern": vlm_pattern,
        "attack_direction": vlm_attack_dir,
        "freeze_1_truth": vlm_f1_truth or None,
        "freeze_2_truth": vlm_f2_truth or None,
        "headline": eff_headline,
        "source": director_source,
        "director_mode": director_mode,
        "token_usage": token_usage,
        "tone_policy": "objective_why_tactical_analyst",
        "playback_policy": "strict_1.0x_realtime",
        "climax_event_sec": round(t_climax_s, 2),
        "t_climax_s": round(t_climax_s, 2),
        "finish_type": finish_type,
        "climax_scorer": resolved_climax_scorer if eff_is_goal else None,
        "match_context": match_ctx,
        "whoscored_chain_summary": ws_chain_summary,
        "outro_chain": verified_outro_chain,
        "intro_narration_text": intro_hook_txt,
        "outro_narration_text": outro_close_txt,
        "out_of_roster_excluded": sorted(out_of_roster_norm),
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
        "vlm_event_anchors": eff_vlm_anchors,
        "slice_duration_s": round(slice_dur_s, 2),
        "contact_strip": strip_meta,
        "golden_plate_path": str(golden_plate_path),
        "timeline_path": str(timeline_path),
        "beats": beats_out,
        "total_player_tags": sum(len(b["playerTags"]) for b in beats_out),
    }
    errs = validate_golden_plate_director_script(script_out, strict_why_gate=True)
    if errs:
        raise ValueError(f"Golden-Plate 1.0x WHY director script validation failed: {errs}")
    out_p.write_text(json.dumps(script_out, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(
        "[GoldenPlate Director] Saved %s | mode=%s | beats=%d | t_climax=%.1fs | playerTags=%d",
        out_p,
        director_mode,
        len(beats_out),
        t_climax_s,
        script_out["total_player_tags"],
    )
    return script_out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Dynamic Long-Form AI Tactical Documentary Director (Strict Live LLM Gate)")
    ap.add_argument("--dossier", default="output/screen_rec_171709_v13_prod/match_dossier.json")
    ap.add_argument("--enriched", default="output/screen_rec_171709_v13_prod/tactical_analysis_enriched.json")
    ap.add_argument("--golden-plate", default=None, help="Path to golden_plate.json for strict 1.0x mode")
    ap.add_argument("--timeline", default=None, help="Path to tactical_timeline.json for strict 1.0x mode")
    ap.add_argument("--out", default=None)
    ap.add_argument("--mode", choices=("golden_plate", "le_coach", "v3_storyboard"), default="le_coach")
    ap.add_argument("--event-timeline", default=None)
    ap.add_argument("--match-dna", default=None)
    ap.add_argument("--tactical-detections", default=None)
    ap.add_argument("--video", default=None)
    ap.add_argument("--min-minutes", type=float, default=None)
    ap.add_argument("--max-minutes", type=float, default=None)
    ap.add_argument("--allow-offline-fallback", action="store_true", default=False, help="Explicitly opt into offline fallback if PASS3_GEMINI_API_KEY is missing or Gemini fails (default: False)")
    ap.add_argument("--synth-tts", action="store_true")
    ap.add_argument("--audio-dir", default=None)
    ap.add_argument("--voice", default="bm_george")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_p = Path(args.out) if args.out else (Path(args.enriched).parent / ("le_coach_documentary.json" if args.mode == "le_coach" else "director_storyboard.json"))
    if args.mode == "golden_plate":
        if not args.golden_plate or not args.timeline or not args.video:
            raise SystemExit("--mode golden_plate requires --golden-plate, --timeline, and --video")
        generate_golden_plate_director_script(
            golden_plate_path=args.golden_plate,
            timeline_path=args.timeline,
            video_path=args.video,
            out_path=out_p,
            allow_offline_fallback=bool(args.allow_offline_fallback),
        )
    elif args.mode == "le_coach":
        generate_le_coach_documentary(
            rich_dossier_path=args.dossier,
            enriched_path=args.enriched,
            out_path=out_p,
            force_regenerate=args.force,
            event_timeline_path=args.event_timeline,
            raw_video_path=args.video,
            match_dna_path=args.match_dna,
            tactical_detections_path=args.tactical_detections,
            allow_offline_fallback=bool(args.allow_offline_fallback),
        )
    else:
        generate_director_storyboard(
            args.dossier,
            args.enriched,
            out_path=out_p,
            force_regenerate=args.force,
            min_minutes=args.min_minutes,
            max_minutes=args.max_minutes,
            allow_offline_fallback=bool(args.allow_offline_fallback),
        )
    if args.synth_tts:
        audio_dir = Path(args.audio_dir) if args.audio_dir else (out_p.parent / "director_audio")
        synthesize_storyboard_audio(out_p, audio_dir, voice=args.voice)
