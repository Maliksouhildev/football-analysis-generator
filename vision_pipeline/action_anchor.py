#!/usr/bin/env python3
"""
Exact Climax Frame Anchoring (`vision_pipeline/action_anchor.py`).

Eliminates WhoScored clock drift and cut-off goals/saves on ANY full-match broadcast:
  1. Extracts a wide search buffer `[t_approx - 40s, t_approx + 15s]` from the raw `.mp4`.
  2. Pins the exact broadcast timestamp `t_climax` (ball crossing the goal line, hitting
     the goalkeeper, or leaving the shooter's boot) by fusing:
       a) Broadcast scoreboard score-change OCR (for goals), AND
       b) 1fps timestamp-stamped contact strip(s) inspected by live `gemini-2.5-flash`
          via `.env` `PASS3_GEMINI_API_KEY`, returning exact integer `t_climax` and
          `finish_type` (e.g., 1v1 low finish, cut-back tap-in, near-post save).
  3. Slices the final clean broadcast window strictly as `[t_climax - 20s, t_climax + 4s]`
     so the climax action is guaranteed to appear on screen at `t_local = 20.0s`.

100% universal — zero hardcoded teams, players, or match IDs.
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import requests

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.match_data_fetcher import (
    _extract_scorebug_crops,
    _ocr_scorebug_crop,
    parse_scoreboard_text,
)
from vision_pipeline.pass3_identity_solver import diagnose_pass3_api_key, load_pass3_api_key

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("vision_pipeline.action_anchor")


def detect_scoreboard_change_in_window(
    video_path: Path | str,
    buf_start_sec: float,
    buf_end_sec: float,
    coarse_step_sec: float = 3.0,
    ocr_backend: str = "auto",
    ocr_fn: Optional[Callable[[np.ndarray], str]] = None,
) -> Dict[str, Any]:
    """
    Scans top-left/top-right broadcast scorebug crops inside `[buf_start_sec, buf_end_sec]`
    at `coarse_step_sec` and refines to `1.0s` around any total-score increment.
    Returns `score_change_video_sec` (exact second the broadcast scoreboard flips).
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video for scoreboard OCR: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    dur_s = total_f / max(1.0, fps)

    s0 = max(0.0, float(buf_start_sec))
    s1 = min(dur_s - 0.1, float(buf_end_sec))

    def _read_score_at(t_s: float) -> Dict[str, Any]:
        fi = max(0, min(max(0, total_f - 1), int(round(t_s * fps))))
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, frame = cap.read()
        if not ok or frame is None:
            return {"video_sec": round(t_s, 2), "parsed": False}
        for crop in _extract_scorebug_crops(frame):
            raw_txt = ocr_fn(crop) if ocr_fn is not None else _ocr_scorebug_crop(crop, ocr_backend=ocr_backend)
            parsed = parse_scoreboard_text(raw_txt)
            if parsed.get("parsed") and parsed.get("home_score") is not None and parsed.get("away_score") is not None:
                return {
                    "video_sec": round(t_s, 2),
                    "parsed": True,
                    "home_abbr": parsed.get("home_abbr"),
                    "away_abbr": parsed.get("away_abbr"),
                    "home_score": int(parsed["home_score"]),
                    "away_score": int(parsed["away_score"]),
                    "clock": parsed.get("clock_str"),
                }
        return {"video_sec": round(t_s, 2), "parsed": False}

    coarse_samples: List[Dict[str, Any]] = []
    t_cur = s0
    while t_cur <= s1 + 1e-6:
        coarse_samples.append(_read_score_at(t_cur))
        t_cur += max(1.0, float(coarse_step_sec))

    valid = [x for x in coarse_samples if x.get("parsed")]
    change_sec: Optional[float] = None
    prev_score: Optional[Tuple[int, int]] = None
    new_score: Optional[Tuple[int, int]] = None

    for i in range(1, len(valid)):
        p_tot = valid[i - 1]["home_score"] + valid[i - 1]["away_score"]
        c_tot = valid[i]["home_score"] + valid[i]["away_score"]
        if c_tot == p_tot + 1:
            # Refine at 1.0s step between valid[i-1] and valid[i]
            t_lo = float(valid[i - 1]["video_sec"])
            t_hi = float(valid[i]["video_sec"])
            prev_score = (valid[i - 1]["home_score"], valid[i - 1]["away_score"])
            new_score = (valid[i]["home_score"], valid[i]["away_score"])
            change_sec = t_hi
            for t_fine in range(int(math.floor(t_lo)) + 1, int(math.ceil(t_hi)) + 1):
                r_fine = _read_score_at(float(t_fine))
                if r_fine.get("parsed") and (r_fine["home_score"], r_fine["away_score"]) == new_score:
                    change_sec = float(t_fine)
                    break
            break

    cap.release()
    return {
        "score_change_detected": change_sec is not None,
        "score_change_video_sec": change_sec,
        "prev_score": list(prev_score) if prev_score else None,
        "new_score": list(new_score) if new_score else None,
        "parsed_samples": len(valid),
        "total_samples": len(coarse_samples),
    }


def build_1fps_contact_strips(
    video_path: Path | str,
    buf_start_sec: float,
    buf_end_sec: float,
    out_dir: Path | str,
    tile_w: int = 320,
    tile_h: int = 180,
    cols: int = 5,
    rows_per_sheet: int = 6,
) -> List[Dict[str, Any]]:
    """
    Extracts 1fps frames across `[buf_start_sec, buf_end_sec]`, stamps each tile with
    its exact integer broadcast second (`t=<sec>s`), and writes 1–2 crisp JPEG contact
    grids for multimodal inspection.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video for contact strip: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    dur_s = total_f / max(1.0, fps)

    s0 = max(0, int(math.floor(buf_start_sec)))
    s1 = min(int(math.floor(dur_s - 0.1)), int(math.ceil(buf_end_sec)))
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    tiles: List[Tuple[int, np.ndarray]] = []
    for t_int in range(s0, s1 + 1):
        fi = max(0, min(max(0, total_f - 1), int(round(t_int * fps))))
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, frame = cap.read()
        if not ok or frame is None:
            tile = np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
        else:
            tile = cv2.resize(frame, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        # High-contrast timestamp badge in top-left (never obscures center pitch action)
        cv2.rectangle(tile, (0, 0), (126, 28), (10, 12, 18), -1)
        cv2.putText(
            tile,
            f"t={t_int}s",
            (6, 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        tiles.append((t_int, tile))
    cap.release()

    per_sheet = max(1, int(cols) * int(rows_per_sheet))
    sheets: List[Dict[str, Any]] = []
    for si in range(0, len(tiles), per_sheet):
        chunk = tiles[si : si + per_sheet]
        n_rows = int(math.ceil(len(chunk) / float(cols)))
        grid_rows: List[np.ndarray] = []
        for r in range(n_rows):
            row_tiles = [t_img for (_, t_img) in chunk[r * cols : (r + 1) * cols]]
            while len(row_tiles) < cols:
                row_tiles.append(np.zeros((tile_h, tile_w, 3), dtype=np.uint8))
            grid_rows.append(np.hstack(row_tiles))
        grid_img = np.vstack(grid_rows)
        sheet_idx = len(sheets) + 1
        jpg_p = out_p / f"climax_strip_{sheet_idx:02d}.jpg"
        cv2.imwrite(str(jpg_p), grid_img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        sheets.append({
            "sheet_index": sheet_idx,
            "path": str(jpg_p),
            "start_sec": chunk[0][0],
            "end_sec": chunk[-1][0],
            "frame_count": len(chunk),
        })
    return sheets


def pinpoint_climax_with_gemini(
    sheets: List[Dict[str, Any]],
    buf_start_sec: float,
    buf_end_sec: float,
    event_type: str = "GOAL",
    ocr_info: Optional[Dict[str, Any]] = None,
    api_key: Optional[str] = None,
    dotenv_path: Optional[Path] = None,
    max_retries: int = 3,
    llm_fn: Optional[Callable[[str, List[Path]], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Sends the 1fps timestamp-stamped contact strip(s) to live `gemini-2.5-flash`
    (`PASS3_GEMINI_API_KEY` from `.env`) and returns exact integer `t_climax_sec`,
    `finish_type`, `reasoning`, and `confidence`.
    """
    ocr_hint = ""
    if ocr_info and ocr_info.get("score_change_detected"):
        ocr_hint = (
            f"Broadcast scoreboard OCR detected the score changing from {ocr_info.get('prev_score')} "
            f"to {ocr_info.get('new_score')} at t={ocr_info.get('score_change_video_sec')}s. "
            f"The live-play goal moment MUST occur BEFORE or AT that scoreboard update (typically 3-14s earlier), "
            f"NEVER during a slow-motion replay AFTER celebration!\n"
        )

    prompt = (
        f"You are inspecting 1fps broadcast contact strips of a football {event_type} sequence "
        f"covering t={int(round(buf_start_sec))}s through t={int(round(buf_end_sec))}s. "
        "Every tile has its exact broadcast timestamp printed in yellow in the top-left corner (`t=XXXXs`).\n"
        f"{ocr_hint}"
        "TASK:\n"
        "1. Locate the EXACT LIVE-PLAY climax second `t_climax_sec` (integer):\n"
        "   - For a GOAL: the exact second the ball crosses the goal line / hits the back of the net in LIVE WIDE-ANGLE PLAY (not a replay, not celebration).\n"
        "   - For a SAVE / SHOT: the exact second the ball hits the goalkeeper's gloves or leaves the shooter's boot in live wide-angle play.\n"
        "2. Classify `finish_type` concisely (e.g., '1v1 low finish', 'cut-back tap-in', 'near-post save', 'far-post header', 'edge-of-box curler', 'penalty kick').\n"
        "3. Provide a 1-sentence visual proof in `reasoning` citing the exact tile timestamp you saw.\n"
        'Return ONLY valid JSON: {"t_climax_sec": 5852, "finish_type": "...", "reasoning": "...", "confidence": 95}'
    )

    sheet_paths = [Path(s["path"]) for s in sheets if Path(s["path"]).is_file()]
    if llm_fn is not None:
        parsed = llm_fn(prompt, sheet_paths)
        return _validate_climax_result(parsed, buf_start_sec, buf_end_sec, ocr_info, source="injected_llm")

    key_diag = diagnose_pass3_api_key(dotenv_path=dotenv_path)
    eff_key = api_key.strip() if api_key is not None else load_pass3_api_key(dotenv_path=dotenv_path)
    if not eff_key:
        raise RuntimeError(
            f"action_anchor requires PASS3_GEMINI_API_KEY in {key_diag['dotenv_path']} "
            f"(exists={key_diag['dotenv_exists']}, source={key_diag['source']})."
        )

    parts: List[Dict[str, Any]] = [{"text": prompt}]
    for s in sheets:
        sp = Path(s["path"])
        if sp.is_file():
            parts.append({"text": f"Contact strip {s['sheet_index']} (t={s['start_sec']}s..{s['end_sec']}s):"})
            parts.append({
                "inline_data": {
                    "mime_type": "image/jpeg",
                    "data": base64.b64encode(sp.read_bytes()).decode("ascii"),
                }
            })

    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={eff_key}"
    body = {
        "contents": [{"parts": parts}],
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.1},
    }
    last_err = "unknown"
    for attempt in range(max(1, int(max_retries))):
        try:
            resp = requests.post(url, json=body, timeout=90)
            if resp.status_code == 200:
                rj = resp.json()
                raw_txt = rj["candidates"][0]["content"]["parts"][0]["text"]
                parsed = json.loads(raw_txt)
                usage = rj.get("usageMetadata") or {}
                out = _validate_climax_result(parsed, buf_start_sec, buf_end_sec, ocr_info, source="gemini_2.5_flash")
                out["token_usage"] = {
                    "prompt_tokens": int(usage.get("promptTokenCount", 0) or 0),
                    "candidates_tokens": int(usage.get("candidatesTokenCount", 0) or 0),
                    "total_tokens": int(usage.get("totalTokenCount", 0) or 0),
                }
                return out
            last_err = f"HTTP {resp.status_code}: {str(resp.text)[:400]}"
            if resp.status_code in (429, 500, 502, 503, 504) and attempt + 1 < max_retries:
                time.sleep(1.5 * (2.0 ** attempt))
                continue
            break
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            if attempt + 1 < max_retries:
                time.sleep(1.5 * (2.0 ** attempt))
                continue
            break

    raise RuntimeError(f"gemini-2.5-flash climax anchoring failed: {last_err}")


def _validate_climax_result(
    parsed: Dict[str, Any],
    buf_start_sec: float,
    buf_end_sec: float,
    ocr_info: Optional[Dict[str, Any]],
    source: str,
) -> Dict[str, Any]:
    if not isinstance(parsed, dict) or parsed.get("t_climax_sec") is None:
        raise ValueError(f"Invalid climax anchor JSON (missing t_climax_sec): {parsed}")
    t_c = int(round(float(parsed["t_climax_sec"])))
    t_lo = int(math.floor(buf_start_sec))
    t_hi = int(math.ceil(buf_end_sec))
    t_clamped = max(t_lo, min(t_hi, t_c))
    ocr_adjusted = False
    if (
        ocr_info
        and ocr_info.get("score_change_detected")
        and ocr_info.get("score_change_video_sec") is not None
        and t_clamped > float(ocr_info["score_change_video_sec"]) + 2.0
    ):
        # Prevent post-goal celebration / replay lock when live scoreboard already changed earlier
        t_clamped = max(t_lo, int(round(float(ocr_info["score_change_video_sec"]) - 5.0)))
        ocr_adjusted = True
    return {
        "t_climax_sec": int(t_clamped),
        "raw_t_climax_sec": int(t_c),
        "finish_type": str(parsed.get("finish_type") or "unclassified finish").strip(),
        "reasoning": str(parsed.get("reasoning") or "").strip(),
        "confidence": int(max(0, min(100, round(float(parsed.get("confidence", 85) or 85))))),
        "ocr_adjusted": ocr_adjusted,
        "source": source,
    }


def slice_anchored_window(
    video_path: Path | str,
    t_climax_sec: float,
    out_mp4: Path | str,
    pre_sec: float = 20.0,
    post_sec: float = 4.0,
) -> Dict[str, Any]:
    """
    Slices `[t_climax - pre_sec, t_climax + post_sec]` (default 24.0s) via FFmpeg so
    the exact climax frame sits deterministically at `t_local = 20.0s` (or `t_climax - slice_start`).
    """
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg binary not found in PATH")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video for slicing: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    dur_s = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) / max(1.0, fps)
    cap.release()

    slice_start = max(0.0, float(t_climax_sec) - float(pre_sec))
    slice_end = min(dur_s, float(t_climax_sec) + float(post_sec))
    slice_dur = max(1.0, slice_end - slice_start)
    climax_local_sec = round(float(t_climax_sec) - slice_start, 3)

    out_p = Path(out_mp4)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg, "-y",
        "-ss", f"{slice_start:.3f}",
        "-i", str(video_path),
        "-t", f"{slice_dur:.3f}",
        "-c:v", "libx264", "-preset", "fast", "-crf", "18",
        "-pix_fmt", "yuv420p",
        "-an",
        str(out_p),
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0 or not out_p.is_file():
        raise RuntimeError(f"FFmpeg anchored slice failed: {res.stderr[-400:]}")
    return {
        "slice_path": str(out_p),
        "slice_start_video_sec": round(slice_start, 3),
        "slice_end_video_sec": round(slice_end, 3),
        "slice_duration_sec": round(slice_dur, 3),
        "climax_video_sec": round(float(t_climax_sec), 3),
        "climax_local_sec": climax_local_sec,
        "fps": round(fps, 2),
    }


def anchor_climax_action(
    video_path: Path | str,
    t_approx_sec: float,
    out_dir: Path | str,
    event_type: str = "GOAL",
    buffer_pre_sec: float = 40.0,
    buffer_post_sec: float = 15.0,
    final_pre_sec: float = 20.0,
    final_post_sec: float = 4.0,
    slice_name: str = "anchored_climax.mp4",
    use_ocr: bool = True,
    api_key: Optional[str] = None,
    dotenv_path: Optional[Path] = None,
    ocr_fn: Optional[Callable[[np.ndarray], str]] = None,
    llm_fn: Optional[Callable[[str, List[Path]], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Full end-to-end exact climax frame anchorer: buffer -> OCR -> 1fps strip -> Gemini -> `[t_climax-20s, t_climax+4s]`."""
    vid_p = Path(video_path)
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(vid_p))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {vid_p}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    dur_s = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) / max(1.0, fps)
    cap.release()

    buf_start = max(0.0, float(t_approx_sec) - float(buffer_pre_sec))
    buf_end = min(dur_s - 0.1, float(t_approx_sec) + float(buffer_post_sec))

    ocr_info: Dict[str, Any] = {"score_change_detected": False, "score_change_video_sec": None}
    if use_ocr and str(event_type).upper() in ("GOAL", "PENALTY_GOAL", "OWN_GOAL"):
        try:
            ocr_info = detect_scoreboard_change_in_window(
                video_path=vid_p,
                buf_start_sec=buf_start,
                buf_end_sec=buf_end,
                coarse_step_sec=3.0,
                ocr_fn=ocr_fn,
            )
            logger.info("[ActionAnchor OCR] %s", ocr_info)
        except Exception as exc:
            logger.warning("[ActionAnchor OCR] Non-fatal OCR skip: %s", exc)

    sheets = build_1fps_contact_strips(
        video_path=vid_p,
        buf_start_sec=buf_start,
        buf_end_sec=buf_end,
        out_dir=out_p / "anchor_strips",
    )
    logger.info("[ActionAnchor] Built %d 1fps contact strip(s) covering [%.1fs..%.1fs]", len(sheets), buf_start, buf_end)

    gemini_res = pinpoint_climax_with_gemini(
        sheets=sheets,
        buf_start_sec=buf_start,
        buf_end_sec=buf_end,
        event_type=event_type,
        ocr_info=ocr_info,
        api_key=api_key,
        dotenv_path=dotenv_path,
        llm_fn=llm_fn,
    )
    t_climax = int(gemini_res["t_climax_sec"])
    logger.info(
        "[ActionAnchor] Pinned t_climax=%ds (finish_type='%s', conf=%d, source=%s) | reason=%s",
        t_climax,
        gemini_res["finish_type"],
        gemini_res["confidence"],
        gemini_res["source"],
        gemini_res["reasoning"],
    )

    slice_meta = slice_anchored_window(
        video_path=vid_p,
        t_climax_sec=float(t_climax),
        out_mp4=out_p / slice_name,
        pre_sec=final_pre_sec,
        post_sec=final_post_sec,
    )
    report = {
        "schema_version": "1.0_action_anchor",
        "video_path": str(vid_p),
        "event_type": str(event_type),
        "t_approx_sec": round(float(t_approx_sec), 2),
        "buffer_window_sec": [round(buf_start, 2), round(buf_end, 2)],
        "ocr": ocr_info,
        "contact_strips": sheets,
        "climax": gemini_res,
        "slice": slice_meta,
    }
    (out_p / "action_anchor.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


_VALID_START_ZONES = ("own_penalty_box", "defensive_third", "midfield", "attacking_third")
_VALID_TACTICAL_PATTERNS = (
    "press_resistant_buildup",
    "switch_of_play",
    "line_breaking_carry",
    "edge_of_box_shot",
    "high_line_break",
    "box_cutback",
)

BANNED_GENERIC_ZONE_LABELS = {
    "DEFENSIVE THIRD",
    "DEFENSIVE THIRD BUILDUP",
    "ATTACKING MIDFIELD",
    "ATTACKING THIRD",
    "MIDFIELD",
    "MIDFIELD BUILDUP",
    "MIDFIELD TRANSITION",
    "ATTACKING WING SPACE",
    "CENTER CIRCLE",
    "CENTRE CIRCLE",
    "OWN HALF",
    "OPPONENT HALF",
    "PENALTY BOX",
    "TARGET ZONE",
}


def is_generic_zone_label(label: Optional[str]) -> bool:
    """Returns True if `label` is a vague geographic pitch region rather than a tactical vulnerability."""
    u = re.sub(r"\s+", " ", str(label or "").strip().upper())
    if not u:
        return True
    if u in BANNED_GENERIC_ZONE_LABELS:
        return True
    # Also catch bare phrases like 'LEFT MIDFIELD', 'RIGHT THIRD', 'DEFENSIVE HALF'
    if re.fullmatch(r"(?:LEFT|RIGHT|CENTRAL|MIDDLE|UPPER|LOWER|OWN|OPPONENT)?\s*(?:DEFENSIVE|ATTACKING|MIDDLE)?\s*(?:THIRD|MIDFIELD|HALF)(?:\s+(?:BUILDUP|TRANSITION|SPACE|ZONE))?", u):
        return True
    return False


def sanitize_tactical_zone_label(
    label: Optional[str],
    x_pct: Optional[float] = None,
    attack_dir_x: float = 1.0,
    is_final_third_freeze: bool = False,
) -> str:
    """Replaces banned generic pitch-region labels with sharp tactical vulnerability titles."""
    u = re.sub(r"\s+", " ", str(label or "").strip().upper())
    if u and not is_generic_zone_label(u):
        return u[:32]
    if is_final_third_freeze:
        return "CENTRAL SHOOTING LANE"
    if x_pct is not None:
        prog_x = float(x_pct) if float(attack_dir_x) >= 0.0 else (100.0 - float(x_pct))
        if prog_x >= 68.0:
            return "CENTRAL SHOOTING LANE"
        if prog_x >= 45.0:
            return "EXPOSED HALF-SPACE"
        return "PRESS BAIT POCKET"
    return "EXPOSED HALF-SPACE"


def parse_match_minute_from_clock(clock_mmss: Optional[str]) -> Optional[int]:
    """Converts a broadcast scoreboard clock string like '23:18' or '86:49' to football match minute `int(MM) + 1` (24, 87)."""
    if not clock_mmss:
        return None
    m = re.search(r"(\d{1,3})\s*:\s*(\d{2})", str(clock_mmss))
    if not m:
        return None
    mm = int(m.group(1))
    return mm + 1


def read_scoreboard_clock_and_teams_vlm(
    video_path: Path | str,
    out_dir: Path | str,
    home_team: str = "",
    away_team: str = "",
    api_key: Optional[str] = None,
    dotenv_path: Optional[Path] = None,
    llm_fn: Optional[Any] = None,
    force_refresh: bool = False,
    max_retries: int = 3,
) -> Dict[str, Any]:
    """
    Reads the actual match clock (`MM:SS`), scoreline, and exact left=home / right=away team order
    directly from upscaled top-left broadcast scoreboard crops on frame 0 and the final frame via
    live `gemini-2.5-flash` Vision (never dividing raw MP4 seconds by 60!).
    """
    vid_p = Path(video_path)
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    cache_p = out_p / "scoreboard_clock_vlm.json"
    if cache_p.is_file() and not force_refresh and llm_fn is None:
        try:
            cached = json.loads(cache_p.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and cached.get("match_minute") is not None and cached.get("start_clock_mmss"):
                return cached
        except Exception:
            pass

    cap = cv2.VideoCapture(str(vid_p))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open clip for scoreboard OCR: {vid_p}")
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    clip_dur = max(1.0, total_f / max(1.0, src_fps))

    def _grab_scoreboard_crop(t_s: float, label: str) -> Optional[np.ndarray]:
        f_idx = max(0, min(max(0, total_f - 1), int(round(t_s * src_fps))))
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
        ok, fr = cap.read()
        if not ok or fr is None:
            return None
        fh, fw = fr.shape[:2]
        # Top-left broadcast scorebug region (wide enough for LaLiga/UCL/PL scorebugs)
        crop = fr[0:max(80, int(fh * 0.16)), 0:max(320, int(fw * 0.44))]
        up = cv2.resize(crop, (crop.shape[1] * 2, crop.shape[0] * 2), interpolation=cv2.INTER_CUBIC)
        hdr = np.full((34, up.shape[1], 3), 24, dtype=np.uint8)
        cv2.putText(hdr, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 255), 2, cv2.LINE_AA)
        return np.vstack([hdr, up])

    c_start = _grab_scoreboard_crop(min(0.4, clip_dur * 0.05), "FRAME 0 (CLIP START SCOREBOARD)")
    c_end = _grab_scoreboard_crop(max(0.5, clip_dur - 0.5), "FINAL FRAME (CLIP END SCOREBOARD)")
    cap.release()

    if c_start is None and c_end is None:
        return {"parsed": False, "match_minute": None, "source": "no_frames"}
    if c_start is None:
        c_start = c_end
    if c_end is None:
        c_end = c_start
    w_comb = max(c_start.shape[1], c_end.shape[1])
    if c_start.shape[1] != w_comb:
        c_start = cv2.resize(c_start, (w_comb, c_start.shape[0]))
    if c_end.shape[1] != w_comb:
        c_end = cv2.resize(c_end, (w_comb, c_end.shape[0]))
    crop_img = np.vstack([c_start, c_end])
    crop_jpg = out_p / "scoreboard_clock_crops.jpg"
    cv2.imwrite(str(crop_jpg), crop_img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

    prompt = (
        "Read the exact football broadcast scoreboard bug in the top-left of these two upscaled frames "
        "(top = start of clip, bottom = end of clip).\n"
        f"Known match context if helpful: {home_team or 'Home'} vs {away_team or 'Away'}.\n"
        "Extract LITERALLY what is printed on screen:\n"
        "1. `start_clock_mmss`: exact MM:SS match clock in the top image (e.g. '23:18').\n"
        "2. `end_clock_mmss`: exact MM:SS match clock in the bottom image (e.g. '23:37').\n"
        "3. `scoreboard_home_abbr`: 3-letter abbreviation of the LEFT team on the scoreboard (e.g. 'HOM').\n"
        "4. `scoreboard_away_abbr`: 3-letter abbreviation of the RIGHT team on the scoreboard (e.g. 'AWY').\n"
        "5. `scoreboard_home_team`: full club name of the LEFT team on the scoreboard (e.g. 'Home FC').\n"
        "6. `scoreboard_away_team`: full club name of the RIGHT team on the scoreboard (e.g. 'Away FC').\n"
        "7. `home_score` and `away_score`: integer goals shown on the scoreboard (left=home, right=away).\n\n"
        'Return ONLY valid JSON: {"start_clock_mmss": "23:18", "end_clock_mmss": "23:37", '
        '"scoreboard_home_abbr": "HOM", "scoreboard_away_abbr": "AWY", '
        '"scoreboard_home_team": "Home FC", "scoreboard_away_team": "Away FC", '
        '"home_score": 0, "away_score": 0}'
    )

    def _norm_sb(parsed: Dict[str, Any], source: str) -> Dict[str, Any]:
        st_clk = str(parsed.get("start_clock_mmss") or "").strip()
        en_clk = str(parsed.get("end_clock_mmss") or "").strip()
        mm = parse_match_minute_from_clock(st_clk) or parse_match_minute_from_clock(en_clk)
        if mm is None and parsed.get("match_minute") is not None:
            mm = int(parsed["match_minute"])
        h_sc = int(parsed.get("home_score") or 0)
        a_sc = int(parsed.get("away_score") or 0)
        out = {
            "parsed": bool(mm is not None),
            "start_clock_mmss": st_clk or None,
            "end_clock_mmss": en_clk or None,
            "match_minute": mm,
            "scoreboard_home_abbr": str(parsed.get("scoreboard_home_abbr") or "").strip().upper()[:3] or None,
            "scoreboard_away_abbr": str(parsed.get("scoreboard_away_abbr") or "").strip().upper()[:3] or None,
            "scoreboard_home_team": str(parsed.get("scoreboard_home_team") or home_team or "").strip() or None,
            "scoreboard_away_team": str(parsed.get("scoreboard_away_team") or away_team or "").strip() or None,
            "home_score": h_sc,
            "away_score": a_sc,
            "scoreline": f"{h_sc}-{a_sc}",
            "crop_path": str(crop_jpg),
            "source": source,
        }
        return out

    if llm_fn is not None:
        raw_p = llm_fn(prompt, [crop_jpg])
        if isinstance(raw_p, str):
            raw_p = json.loads(raw_p)
        res = _norm_sb(raw_p, "injected_vlm")
        cache_p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        return res

    key = (api_key or "").strip() or load_pass3_api_key(dotenv_path=dotenv_path)
    if not key:
        return {"parsed": False, "match_minute": None, "source": "no_api_key"}

    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={key}"
    body = {
        "contents": [{
            "parts": [
                {"text": prompt},
                {"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(crop_jpg.read_bytes()).decode("ascii")}},
            ]
        }],
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.05},
    }
    for attempt in range(max(1, int(max_retries))):
        try:
            r = requests.post(url, json=body, timeout=60)
            if r.status_code == 200:
                rj = r.json()
                parsed = json.loads(rj["candidates"][0]["content"]["parts"][0]["text"])
                res = _norm_sb(parsed, "gemini_2.5_flash")
                cache_p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
                logger.info(
                    "[ScoreboardOCR] clock=%s..%s -> min %s' | %s (%s) vs %s (%s) [%s]",
                    res["start_clock_mmss"], res["end_clock_mmss"], res["match_minute"],
                    res["scoreboard_home_team"], res["scoreboard_home_abbr"],
                    res["scoreboard_away_team"], res["scoreboard_away_abbr"], res["scoreline"],
                )
                return res
            if r.status_code in (429, 500, 502, 503, 504) and attempt + 1 < max_retries:
                time.sleep(1.5 * (2.0 ** attempt))
                continue
            break
        except Exception:
            if attempt + 1 < max_retries:
                time.sleep(1.5 * (2.0 ** attempt))
                continue
            break
    return {"parsed": False, "match_minute": None, "source": "vlm_error"}


def ground_freeze_ball_carrier_and_players_vlm(
    frame_bgr: np.ndarray,
    freeze_snap: List[Dict[str, Any]],
    roster_allowlist: Optional[Dict[str, Any]],
    attack_team: str,
    defend_team: str,
    attack_direction: str = "left_to_right",
    freeze_truth: str = "",
    out_dir: Optional[Path | str] = None,
    cache_tag: str = "freeze",
    api_key: Optional[str] = None,
    dotenv_path: Optional[Path] = None,
    llm_fn: Optional[Any] = None,
    force_refresh: bool = False,
    max_retries: int = 3,
) -> Dict[str, Any]:
    """
    Freeze-Frame Ground-Truth Ball, Carrier, Forward Target & Player Identification via Gemini 2.5 Flash:
      - Renders numbered markers (`#1..#N`) above every tracked non-referee player on the freeze frame
        plus a zoomed 2.5x jersey-crop strip for the top active players so Gemini Vision can:
          1. Locate the EXACT ball position (`ball_xy_pct`) on the freeze frame.
          2. Pin the EXACT ball carrier marker (closest tracked attacking player within <= 6% of ball).
          3. Pick a genuine forward target teammate ahead of the ball in `attack_direction` (NEVER backwards!).
          4. Pick a genuine open-grass tactical space (`open_space_xy_pct`) NOT occupied by a defender.
          5. Identify key players' real roster names from jersey numbers / hairstyles / positions.
    """
    from vision_pipeline.pass3_identity_solver import (
        check_player_position_and_gk_sanity,
        is_player_in_roster_allowlist,
    )

    out_p = Path(out_dir) if out_dir else None
    cache_p = (out_p / f"{cache_tag}_vlm_grounding.json") if out_p else None
    if cache_p and cache_p.is_file() and not force_refresh and llm_fn is None:
        try:
            cached = json.loads(cache_p.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and cached.get("source"):
                return cached
        except Exception:
            pass

    if frame_bgr is None or frame_bgr.size == 0 or not freeze_snap:
        return {"source": "empty", "ball_xy_pct": None, "carrier_track_id": None, "identified_players": []}

    fh, fw = frame_bgr.shape[:2]
    candidates = [
        p for p in freeze_snap
        if not p.get("is_referee") and str(p.get("team") or "").upper() not in ("REF", "REFEREE", "OFFICIAL")
    ][:16]
    if not candidates:
        return {"source": "no_players", "ball_xy_pct": None, "carrier_track_id": None, "identified_players": []}

    # Annotate numbered markers (#1..#N) on a copy of the freeze frame
    vis = frame_bgr.copy()
    marker_map: Dict[int, Dict[str, Any]] = {}
    crops_list: List[np.ndarray] = []
    for idx_m, pl in enumerate(candidates, start=1):
        marker_map[idx_m] = pl
        px_pct, py_pct = float(pl["pct"][0]), float(pl["pct"][1])
        cx = int(round(px_pct * fw / 100.0))
        cy = int(round(py_pct * fh / 100.0))
        is_att = str(pl.get("team") or "").upper() == str(attack_team).upper()
        col = (65, 255, 238) if is_att else (80, 120, 255)
        cv2.circle(vis, (cx, cy), 8, col, 2, cv2.LINE_AA)
        tag_y = max(24, cy - 58)
        cv2.rectangle(vis, (cx - 18, tag_y - 18), (cx + 22, tag_y + 6), (15, 15, 15), -1)
        cv2.putText(vis, f"#{idx_m}", (cx - 14, tag_y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2, cv2.LINE_AA)

        # Build zoomed torso/head crop for up to 10 active players
        if len(crops_list) < 10:
            x1 = max(0, cx - 34)
            x2 = min(fw, cx + 34)
            y1 = max(0, cy - 92)
            y2 = min(fh, cy + 8)
            cr = frame_bgr[y1:y2, x1:x2]
            if cr.size > 0:
                cr_up = cv2.resize(cr, (128, 180), interpolation=cv2.INTER_CUBIC)
                cv2.rectangle(cr_up, (0, 0), (128, 26), (15, 15, 15), -1)
                tm_tag = str(pl.get("team") or "")
                cv2.putText(cr_up, f"#{idx_m} {tm_tag}", (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 2, cv2.LINE_AA)
                crops_list.append(cr_up)

    # Combine annotated pitch frame + bottom strip of zoomed player crops
    vis_r = cv2.resize(vis, (1280, 720), interpolation=cv2.INTER_AREA)
    if crops_list:
        strip = np.zeros((180, 1280, 3), dtype=np.uint8)
        for ci, cr_img in enumerate(crops_list[:10]):
            strip[:, ci * 128:(ci + 1) * 128] = cr_img
        board = np.vstack([vis_r, strip])
    else:
        board = vis_r

    board_jpg: Optional[Path] = None
    if out_p is not None:
        out_p.mkdir(parents=True, exist_ok=True)
        board_jpg = out_p / f"{cache_tag}_vlm_markers.jpg"
        cv2.imwrite(str(board_jpg), board, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

    active_xi_by_team = (roster_allowlist or {}).get("active_xi_by_team") if isinstance(roster_allowlist, dict) else None
    team_rosters = (roster_allowlist or {}).get("team_rosters") if isinstance(roster_allowlist, dict) else {}
    roster_prompt_obj = active_xi_by_team if active_xi_by_team else (team_rosters or {})
    marker_summary = [
        {"marker": m_i, "team": pl.get("team"), "x_pct": round(float(pl["pct"][0]), 1), "y_pct": round(float(pl["pct"][1]), 1)}
        for m_i, pl in marker_map.items()
    ]
    dir_desc = "LEFT-TO-RIGHT (+X)" if attack_direction != "right_to_left" else "RIGHT-TO-LEFT (-X)"
    flank_desc = (
        "top of screen (y < 35%) = team's LEFT wing, bottom of screen (y > 65%) = team's RIGHT wing"
        if attack_direction != "right_to_left"
        else "top of screen (y < 35%) = team's RIGHT wing, bottom of screen (y > 65%) = team's LEFT wing"
    )
    prompt = (
        f"You are grounding a single football tactical freeze frame.\n"
        f"Attacking team: {attack_team} (attacking {dir_desc}; {flank_desc}). Defending team: {defend_team}.\n"
        f"Context of this freeze frame: {freeze_truth or 'Tactical freeze frame.'}\n"
        f"Tracked numbered players (#1..#{len(marker_map)}): {json.dumps(marker_summary)}\n"
        f"CLOSED ACTIVE-XI ALLOWLIST (name, shirt_number, position, side — NEVER invent or guess ANY player outside this exact list!): "
        f"{json.dumps(roster_prompt_obj, ensure_ascii=False)}\n\n"
        "Look closely at the annotated frame (top) and zoomed torso/jersey crops (bottom) to return STRICT visual ground truth:\n"
        "1. `ball_xy_pct`: `[x_pct, y_pct]` (0..100) of the EXACT white football on the pitch right now.\n"
        "2. `carrier_marker`: integer `#` of the attacking-team player ACTUALLY TOUCHING or closest to `ball_xy_pct` "
        "(MUST be an attacking-team marker right next to the ball — NEVER a player 15 feet away or a defender!).\n"
        "3. `target_marker`: integer `#` of the BEST forward attacking-team teammate AHEAD of the ball in the attacking direction "
        f"({dir_desc}) who is an open passing option — or `null` if no forward teammate is clearly visible ahead.\n"
        "4. `closest_defender_marker`: integer `#` of the defending-team player closest to the ball/carrier (or `null`).\n"
        "5. `open_space_xy_pct`: `[x_pct, y_pct]` (0..100) of the TRUE empty grass pocket AHEAD of the ball in the attacking direction "
        "(MUST be open grass with NO defender standing on top of it!).\n"
        "6. `zone_label`: short 2-3 word TACTICAL VULNERABILITY title — BANNED generic regions ('DEFENSIVE THIRD', 'ATTACKING MIDFIELD', 'MIDFIELD', 'ATTACKING THIRD')! "
        "Use specific vulnerability titles like 'PRESS BAIT POCKET', 'CENTRAL SHOOTING LANE', 'EXPOSED HALF-SPACE', 'WEAK-SIDE OVERLOAD', or 'LINE-BREAKING CORRIDOR'.\n"
        "7. `identified_players`: list of players you can identify from visible shirt number, position, side of pitch, and appearance using ONLY names from the CLOSED ACTIVE-XI ALLOWLIST above "
        "(each item: `{\"marker\": 3, \"name\": \"Player Name\", \"team\": \"HOM\", \"confidence\": 0.85}`). "
        "CRITICAL: NEVER assign a GK to an outfield track, NEVER assign a left-sided player (LB/LW) to a right-wing track, and NEVER output any player not in the Active-XI list! Only include confidence >= 0.72.\n\n"
        'Return ONLY valid JSON: {"ball_xy_pct": [50.0, 50.0], "carrier_marker": 1, "target_marker": 2, '
        '"closest_defender_marker": 3, "open_space_xy_pct": [62.0, 48.0], "zone_label": "EXPOSED HALF-SPACE", '
        '"identified_players": [{"marker": 1, "name": "...", "team": "...", "confidence": 0.85}]}'
    )

    def _norm_ground(parsed: Dict[str, Any], source: str) -> Dict[str, Any]:
        raw_ball = parsed.get("ball_xy_pct")
        ball_pct = (
            [round(max(2.0, min(98.0, float(raw_ball[0]))), 2), round(max(10.0, min(92.0, float(raw_ball[1]))), 2)]
            if isinstance(raw_ball, (list, tuple)) and len(raw_ball) >= 2
            else None
        )
        raw_open = parsed.get("open_space_xy_pct")
        open_pct = (
            [round(max(6.0, min(94.0, float(raw_open[0]))), 2), round(max(18.0, min(78.0, float(raw_open[1]))), 2)]
            if isinstance(raw_open, (list, tuple)) and len(raw_open) >= 2
            else None
        )

        def _resolve_m(m_val: Any, req_team: Optional[str] = None) -> Optional[Dict[str, Any]]:
            if m_val is None:
                return None
            try:
                mi = int(str(m_val).lstrip("#"))
            except Exception:
                return None
            pl = marker_map.get(mi)
            if pl is None:
                return None
            if req_team and str(pl.get("team") or "").upper() != str(req_team).upper():
                return None
            return pl

        car_pl = _resolve_m(parsed.get("carrier_marker"), req_team=attack_team)
        # Hard ball-proximity check: snap carrier strictly to the player actually touching/closest to the ball!
        if ball_pct is not None:
            att_cands = [p for p in marker_map.values() if str(p.get("team") or "").upper() == str(attack_team).upper()]
            if att_cands:
                nearest_att = min(att_cands, key=lambda p: ((p["pct"][0] - ball_pct[0]) ** 2 + (p["pct"][1] - ball_pct[1]) ** 2) ** 0.5)
                d_near = ((nearest_att["pct"][0] - ball_pct[0]) ** 2 + (nearest_att["pct"][1] - ball_pct[1]) ** 2) ** 0.5
                if car_pl is None:
                    if d_near <= 6.5:
                        car_pl = nearest_att
                else:
                    d_car = ((car_pl["pct"][0] - ball_pct[0]) ** 2 + (car_pl["pct"][1] - ball_pct[1]) ** 2) ** 0.5
                    if d_car > 4.5 and d_near < d_car - 1.5 and d_near <= 6.5:
                        car_pl = nearest_att

        tgt_pl = _resolve_m(parsed.get("target_marker"), req_team=attack_team)
        # Enforce forward direction for target_marker relative to carrier/ball!
        atk_sign = -1.0 if attack_direction == "right_to_left" else 1.0
        ref_x = float(car_pl["pct"][0]) if car_pl is not None else (float(ball_pct[0]) if ball_pct else None)
        if tgt_pl is not None and ref_x is not None:
            if (car_pl is not None and tgt_pl["track_id"] == car_pl["track_id"]) or ((float(tgt_pl["pct"][0]) - ref_x) * atk_sign < -1.0):
                tgt_pl = None

        def_pl = _resolve_m(parsed.get("closest_defender_marker"), req_team=defend_team)

        ident_out: List[Dict[str, Any]] = []
        used_names: set[str] = set()
        by_norm_al = (roster_allowlist or {}).get("by_norm_name") if isinstance(roster_allowlist, dict) else {}
        for item in (parsed.get("identified_players") or []):
            if not isinstance(item, dict):
                continue
            conf = float(item.get("confidence") or 0.0)
            if conf < 0.72:
                continue
            pl = _resolve_m(item.get("marker"))
            if pl is None:
                continue
            nm = str(item.get("name") or "").strip()
            pl_tm = str(pl.get("team") or "").upper()
            if not nm or nm.lower() in used_names:
                continue
            if roster_allowlist and roster_allowlist.get("enforced"):
                ok_r, _ = is_player_in_roster_allowlist(nm, pl_tm, roster_allowlist)
                if not ok_r:
                    continue
            # Positional & GK sanity check: reject GK on outfield tracks and LB/LW on right wing!
            p_meta_al = None
            if isinstance(by_norm_al, dict):
                import unicodedata as _ud
                nk_nm = _ud.normalize("NFKD", nm).encode("ascii", "ignore").decode("ascii").lower().strip()
                p_meta_al = by_norm_al.get(nk_nm)
            if p_meta_al is not None:
                p_atk_sign = atk_sign if pl_tm == str(attack_team).upper() else -atk_sign
                ok_pos, pos_rsn = check_player_position_and_gk_sanity(
                    p_meta_al,
                    x_pct=float(pl["pct"][0]),
                    y_pct=float(pl["pct"][1]),
                    attack_dir_x=p_atk_sign,
                    is_outfield_action=True,
                )
                if not ok_pos:
                    logger.info("[FreezeVLM PositionGuard] Rejected %s on T%s: %s", nm, pl["track_id"], pos_rsn)
                    continue
            used_names.add(nm.lower())
            ident_out.append({
                "track_id": int(pl["track_id"]),
                "name": nm,
                "team": pl_tm,
                "position": (p_meta_al or {}).get("position"),
                "is_gk": bool((p_meta_al or {}).get("is_gk")),
                "confidence": round(conf, 2),
                "x_pct": round(float(pl["pct"][0]), 2),
                "y_pct": round(float(pl["pct"][1]), 2),
            })

        clean_z_lbl = sanitize_tactical_zone_label(
            parsed.get("zone_label"),
            x_pct=(open_pct[0] if open_pct else None),
            attack_dir_x=atk_sign,
            is_final_third_freeze=("freeze_cause2" in str(cache_tag)),
        )
        return {
            "source": source,
            "ball_xy_pct": ball_pct,
            "carrier_track_id": int(car_pl["track_id"]) if car_pl is not None else None,
            "carrier_xy_pct": list(car_pl["pct"]) if car_pl is not None else None,
            "target_track_id": int(tgt_pl["track_id"]) if tgt_pl is not None else None,
            "target_xy_pct": list(tgt_pl["pct"]) if tgt_pl is not None else None,
            "closest_defender_track_id": int(def_pl["track_id"]) if def_pl is not None else None,
            "open_space_xy_pct": open_pct,
            "zone_label": clean_z_lbl,
            "identified_players": ident_out,
        }

    if llm_fn is not None:
        raw_p = llm_fn(prompt, [board_jpg] if board_jpg else [])
        if isinstance(raw_p, str):
            raw_p = json.loads(raw_p)
        res = _norm_ground(raw_p, "injected_vlm")
        if cache_p:
            cache_p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        return res

    key = (api_key or "").strip() or load_pass3_api_key(dotenv_path=dotenv_path)
    if not key:
        return {"source": "no_api_key", "ball_xy_pct": None, "carrier_track_id": None, "identified_players": []}

    ok_enc, enc_buf = cv2.imencode(".jpg", board, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok_enc:
        return {"source": "encode_error", "ball_xy_pct": None, "carrier_track_id": None, "identified_players": []}

    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={key}"
    body = {
        "contents": [{
            "parts": [
                {"text": prompt},
                {"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(enc_buf.tobytes()).decode("ascii")}},
            ]
        }],
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.1},
    }
    for attempt in range(max(1, int(max_retries))):
        try:
            r = requests.post(url, json=body, timeout=75)
            if r.status_code == 200:
                rj = r.json()
                parsed = json.loads(rj["candidates"][0]["content"]["parts"][0]["text"])
                res = _norm_ground(parsed, "gemini_2.5_flash")
                if cache_p:
                    cache_p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
                logger.info(
                    "[FreezeVLM %s] ball=%s carrier_tid=%s target_tid=%s open=%s label=%s ids=%s",
                    cache_tag, res["ball_xy_pct"], res["carrier_track_id"], res["target_track_id"],
                    res["open_space_xy_pct"], res["zone_label"],
                    [(x["name"], x["team"]) for x in res["identified_players"]],
                )
                return res
            if r.status_code in (429, 500, 502, 503, 504) and attempt + 1 < max_retries:
                time.sleep(1.5 * (2.0 ** attempt))
                continue
            break
        except Exception:
            if attempt + 1 < max_retries:
                time.sleep(1.5 * (2.0 ** attempt))
                continue
            break
    return {"source": "vlm_error", "ball_xy_pct": None, "carrier_track_id": None, "identified_players": []}


def anchor_clip_tactical_events_vlm(
    video_path: Path | str,
    out_dir: Path | str,
    home_team: str = "",
    away_team: str = "",
    attack_team: str = "",
    api_key: Optional[str] = None,
    dotenv_path: Optional[Path] = None,
    llm_fn: Optional[Any] = None,
    scoreboard_fn: Optional[Any] = None,
    read_scoreboard: bool = True,
    force_refresh: bool = False,
    max_retries: int = 3,
    action_type: str = "goal",
    is_goal: Optional[bool] = None,
) -> Dict[str, Any]:
    """
    Universal Visual VLM Event & Freeze-Timestamp Anchoring (supports BOTH goals and non-goal sequences):
      Feeds a numbered 1fps contact sheet of the clipped play (e.g. 20–25s) into live
      `gemini-2.5-flash` (or injected `llm_fn`) to return visually verified JSON timestamps + factual play truth:
        - `scoreboard_clock`: actual broadcast clock (`MM:SS` -> `match_minute = int(MM)+1`) + left=home / right=away teams
        - `possession_team_at_start`: team holding the ball at t=0s
        - `start_zone`: `"own_penalty_box"` | `"defensive_third"` | `"midfield"` | `"attacking_third"`
        - `had_turnover`: `true` / `false` (strict factual guard against hallucinated turnovers!)
        - `actual_tactical_pattern`: `"press_resistant_buildup"` | `"switch_of_play"` | `"line_breaking_carry"` | `"edge_of_box_shot"` | `"high_line_break"` | `"box_cutback"`
        - `attack_direction`: `"left_to_right"` | `"right_to_left"`
        - `turnover_sec`: exact second the attacking/acting team wins possession (0.0 if `had_turnover == False`)
        - `freeze_1_sec`, `freeze_1_truth`, `freeze_1_zone_label`
        - `freeze_2_sec`, `freeze_2_truth`, `freeze_2_zone_label`
        - `climax_event_sec` (aliased as `goal_impact_sec` for compatibility)
    Caches result to `<out_dir>/vlm_event_anchors.json`.
    """
    eff_action_type = str(action_type or "goal").strip().lower()
    eff_is_goal = bool(eff_action_type == "goal") if is_goal is None else bool(is_goal)
    vid_p = Path(video_path)
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    cache_p = out_p / "vlm_event_anchors.json"
    if cache_p.is_file() and not force_refresh and llm_fn is None:
        try:
            cached = json.loads(cache_p.read_text(encoding="utf-8"))
            if (
                isinstance(cached, dict)
                and (cached.get("climax_event_sec") is not None or cached.get("goal_impact_sec") is not None)
                and cached.get("freeze_1_sec") is not None
                and str(cached.get("action_type") or "goal") == eff_action_type
                and cached.get("start_zone") is not None
                and cached.get("had_turnover") is not None
                and cached.get("freeze_1_truth")
            ):
                if cached.get("climax_event_sec") is None:
                    cached["climax_event_sec"] = cached["goal_impact_sec"]
                return cached
        except Exception:
            pass

    cap = cv2.VideoCapture(str(vid_p))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open clip for VLM event anchoring: {vid_p}")
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    clip_dur = max(1.0, total_f / max(1.0, src_fps))
    cap.release()

    # Step A: Read true broadcast scoreboard clock & left/right home/away team order from frame 0 + final frame
    sb_clock: Dict[str, Any] = {"parsed": False, "match_minute": None}
    if read_scoreboard and (llm_fn is None or scoreboard_fn is not None):
        try:
            sb_clock = read_scoreboard_clock_and_teams_vlm(
                video_path=vid_p,
                out_dir=out_p,
                home_team=home_team,
                away_team=away_team,
                api_key=api_key,
                dotenv_path=dotenv_path,
                llm_fn=scoreboard_fn,
                force_refresh=force_refresh,
                max_retries=max_retries,
            )
        except Exception as exc:
            logger.warning("[ScoreboardOCR] Non-fatal skip: %s", exc)

    sheets = build_1fps_contact_strips(
        video_path=vid_p,
        buf_start_sec=0.0,
        buf_end_sec=max(1.0, clip_dur - 0.5),
        out_dir=out_p / "vlm_anchor_strips",
        cols=6,
        rows_per_sheet=5,
        tile_w=320,
        tile_h=180,
    )
    if not sheets:
        raise RuntimeError(f"No 1fps frames extracted for VLM event anchoring from {vid_p}")

    factual_fields_spec = (
        "ALSO extract these STRICT visual ground-truth fields (NEVER invent a turnover or midfield start if the frames show otherwise!):\n"
        "- `start_zone`: where on the pitch the ball ACTUALLY starts at t=0s..2s — MUST be one of: "
        "'own_penalty_box', 'defensive_third', 'midfield', 'attacking_third'.\n"
        "- `had_turnover`: boolean (`true` ONLY if the featured/attacking team visibly wins possession from the opponent inside this clip; "
        "`false` if they keep possession continuously from t=0s!).\n"
        "- `actual_tactical_pattern`: MUST be one of: 'press_resistant_buildup', 'switch_of_play', "
        "'line_breaking_carry', 'edge_of_box_shot', 'high_line_break', 'box_cutback'.\n"
        "- `attack_direction`: direction the featured/attacking team moves on screen — 'left_to_right' or 'right_to_left'.\n"
        "- `freeze_1_truth`: 1 factual sentence describing literally what is happening on the pitch at `freeze_1_sec`.\n"
        "- `freeze_1_zone_label`: short 2-3 word TACTICAL VULNERABILITY title — NEVER use generic regions ('DEFENSIVE THIRD', 'ATTACKING MIDFIELD', 'MIDFIELD', 'ATTACKING THIRD')! "
        "Use specific vulnerability titles like 'PRESS BAIT POCKET', 'LINE-BREAKING CORRIDOR', 'EXPOSED HALF-SPACE', or 'WEAK-SIDE OVERLOAD'.\n"
        "- `freeze_2_truth`: 1 factual sentence describing literally what is happening on the pitch at `freeze_2_sec`.\n"
        "- `freeze_2_zone_label`: short 2-3 word TACTICAL VULNERABILITY title (e.g. 'CENTRAL SHOOTING LANE', 'EXPOSED HALF-SPACE', 'EDGE-OF-BOX POCKET', 'WEAK-SIDE OVERLOAD').\n"
    )

    if eff_is_goal:
        prompt = (
            f"You are analyzing a {clip_dur:.1f}-second football broadcast clip "
            f"(Home: {home_team or 'Home'}, Away: {away_team or 'Away'}, Attacking/Scoring team: {attack_team or away_team or 'Attacking team'}).\n"
            "Every tile in the attached 1fps contact sheet is stamped with its exact timestamp `t=Xs` in the top-left corner.\n"
            "Look CAREFULLY at the TWO teams' jersey colors and the ball position in every tile (and ignore the cyan/bright-colored referee!):\n"
            "1. `possession_team_at_start`: which team (by kit color) actually controls the ball in tiles t=0s..3s.\n"
            "2. `turnover_sec`: exact second the attacking/scoring team wins or recovers possession from the opponent (0.0 if `had_turnover=false`).\n"
            "3. `freeze_1_sec`: exact moment AFTER `turnover_sec` when the decisive forward pass/trigger breaks the defending block "
            "(typically 3-6 seconds BEFORE `climax_event_sec`, NO bottom broadcast score banner!).\n"
            "4. `freeze_2_sec`: exact moment of the decisive box entry / 1v1 / final pass 1.0-2.5 seconds BEFORE the shot "
            "(strictly `freeze_1_sec + 1.5 <= freeze_2_sec <= climax_event_sec - 1.0`).\n"
            "5. `climax_event_sec` (also set `goal_impact_sec` to the same value): exact second the ball crosses the goal line / hits the net.\n"
            f"{factual_fields_spec}\n"
            'Return ONLY valid JSON: {"possession_team_at_start": "...", "start_zone": "...", "had_turnover": true, '
            '"actual_tactical_pattern": "...", "attack_direction": "left_to_right", "turnover_sec": 0.0, '
            '"freeze_1_sec": 0.0, "freeze_1_truth": "...", "freeze_1_zone_label": "...", '
            '"freeze_2_sec": 0.0, "freeze_2_truth": "...", "freeze_2_zone_label": "...", '
            '"climax_event_sec": 0.0, "goal_impact_sec": 0.0, "reasoning": "..."}'
        )
    else:
        prompt = (
            f"You are analyzing a {clip_dur:.1f}-second NON-GOAL football tactical clip (`action_type={eff_action_type}`, "
            f"Home: {home_team or 'Home'}, Away: {away_team or 'Away'}, Featured team: {attack_team or home_team or 'Featured team'}).\n"
            "Every tile in the attached 1fps contact sheet is stamped with its exact timestamp `t=Xs` in the top-left corner.\n"
            "Look CAREFULLY at the TWO teams' jersey colors, wide broadcast camera framing (avoid any zoom/replay cuts!), and ball movement:\n"
            "1. `possession_team_at_start`: which team (by kit color) controls the ball at t=0s..2s.\n"
            "2. `turnover_sec`: exact second possession changes (STRICTLY 0.0 if `had_turnover=false`!).\n"
            "3. `freeze_1_sec`: exact wide-camera LINE-BREAKING PROGRESSION PASS that beats the opponent's press "
            "(NEVER waste Freeze 1 on a trivial goalkeeper touch inside the 6-yard box; pick the moment one pass bypasses the first/second pressing line, >= 5.0s into the clip and 4.5–9.0s BEFORE `climax_event_sec`!).\n"
            "4. `freeze_2_sec`: exact FINAL-THIRD SHOT-CREATION / DECISIVE CHANCE-CREATION moment STRICTLY 1.5–3.5 seconds BEFORE `climax_event_sec` "
            "(showing the decoy run, dragged defender, or open central shooting pocket right before the shot/final action — NEVER in the defensive third or center circle!).\n"
            "5. `climax_event_sec`: exact second of the FINAL decisive NON-GOAL climax near the end of the clip (e.g., the shot/save/block, "
            "decisive interception, or final line-breaking entry — typically in the final 2–5 seconds of the clip, NOT an early midfield pass!).\n"
            f"{factual_fields_spec}\n"
            'Return ONLY valid JSON: {"possession_team_at_start": "...", "start_zone": "...", "had_turnover": false, '
            '"actual_tactical_pattern": "...", "attack_direction": "left_to_right", "turnover_sec": 0.0, '
            '"freeze_1_sec": 0.0, "freeze_1_truth": "...", "freeze_1_zone_label": "...", '
            '"freeze_2_sec": 0.0, "freeze_2_truth": "...", "freeze_2_zone_label": "...", '
            '"climax_event_sec": 0.0, "reasoning": "..."}'
        )

    def _validate_and_normalize(parsed: Dict[str, Any], source: str, tokens: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
        if not isinstance(parsed, dict):
            raise ValueError(f"Invalid VLM event anchor JSON: {parsed}")
        raw_climax = parsed.get("climax_event_sec")
        if raw_climax is None:
            raw_climax = parsed.get("goal_impact_sec", min(clip_dur - 1.5, 20.0))
        g_s = float(raw_climax)
        g_s = max(5.0, min(clip_dur - 0.5, g_s))
        raw_tv = parsed.get("turnover_sec", 0.0)
        had_tv = parsed.get("had_turnover")
        if had_tv is None:
            had_tv = bool(float(raw_tv or 0.0) >= 1.5)
        else:
            had_tv = bool(had_tv)
        tv_s = float(raw_tv or 0.0) if had_tv else 0.0
        tv_s = max(0.0, min(g_s - 3.0, tv_s))
        f1_min = max(4.0, tv_s) if clip_dur >= 14.0 else max(2.0, tv_s)
        f1_s = float(parsed.get("freeze_1_sec", max(tv_s + 1.5, g_s - 6.0)))
        if eff_action_type in ("chance_created", "build_up_break") and clip_dur >= 14.0:
            # Never waste both freezes in the defensive third / center circle:
            # Freeze 1 = line-breaking progression pass; Freeze 2 = final-third shot-creation (1.5s–3.5s before climax)!
            f1_s = max(f1_min, min(g_s - 4.0, f1_s))
            f2_raw = float(parsed.get("freeze_2_sec", g_s - 2.2))
            f2_lo = max(f1_s + 2.0, g_s - 3.5)
            f2_hi = max(f2_lo, g_s - 1.5)
            f2_s = max(f2_lo, min(f2_hi, f2_raw))
        else:
            f1_s = max(f1_min, min(g_s - 2.5, f1_s))
            f2_s = float(parsed.get("freeze_2_sec", max(f1_s + 2.0, g_s - 1.8)))
            f2_s = max(f1_s + 1.5, min(g_s - 0.6, f2_s))

        sz = str(parsed.get("start_zone") or "midfield").strip().lower()
        if sz not in _VALID_START_ZONES:
            sz = "midfield"
        pat = str(parsed.get("actual_tactical_pattern") or ("high_line_break" if eff_is_goal else "press_resistant_buildup")).strip().lower()
        if pat not in _VALID_TACTICAL_PATTERNS:
            pat = "high_line_break" if eff_is_goal else "press_resistant_buildup"
        atk_dir = str(parsed.get("attack_direction") or "left_to_right").strip().lower()
        if atk_dir not in ("left_to_right", "right_to_left"):
            atk_dir = "left_to_right"

        out = {
            "schema_version": "1.2_vlm_event_anchors",
            "action_type": eff_action_type,
            "is_goal": eff_is_goal,
            "video_path": str(vid_p),
            "clip_duration_sec": round(clip_dur, 2),
            "possession_team_at_start": str(parsed.get("possession_team_at_start") or "").strip(),
            "start_zone": sz,
            "had_turnover": had_tv,
            "actual_tactical_pattern": pat,
            "attack_direction": atk_dir,
            "turnover_sec": round(tv_s, 2),
            "freeze_1_sec": round(f1_s, 2),
            "freeze_1_truth": str(parsed.get("freeze_1_truth") or "").strip(),
            "freeze_1_zone_label": sanitize_tactical_zone_label(parsed.get("freeze_1_zone_label"), is_final_third_freeze=False),
            "freeze_2_sec": round(f2_s, 2),
            "freeze_2_truth": str(parsed.get("freeze_2_truth") or "").strip(),
            "freeze_2_zone_label": sanitize_tactical_zone_label(parsed.get("freeze_2_zone_label"), is_final_third_freeze=True),
            "climax_event_sec": round(g_s, 2),
            "goal_impact_sec": round(g_s, 2),
            "reasoning": str(parsed.get("reasoning") or "").strip(),
            "source": source,
            "contact_sheet": sheets[0]["path"],
        }
        if isinstance(sb_clock, dict) and sb_clock.get("parsed"):
            out["scoreboard_clock"] = sb_clock
            out["match_minute"] = sb_clock.get("match_minute")
            out["start_clock_mmss"] = sb_clock.get("start_clock_mmss")
            out["end_clock_mmss"] = sb_clock.get("end_clock_mmss")
            out["scoreline"] = sb_clock.get("scoreline")
            out["scoreboard_home_team"] = sb_clock.get("scoreboard_home_team")
            out["scoreboard_away_team"] = sb_clock.get("scoreboard_away_team")
            out["scoreboard_home_abbr"] = sb_clock.get("scoreboard_home_abbr")
            out["scoreboard_away_abbr"] = sb_clock.get("scoreboard_away_abbr")
        if tokens is not None:
            out["token_usage"] = tokens
        return out

    if llm_fn is not None:
        raw_p = llm_fn(prompt, [Path(s["path"]) for s in sheets])
        if isinstance(raw_p, str):
            raw_p = json.loads(raw_p)
        res = _validate_and_normalize(raw_p, source="injected_vlm")
        cache_p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        return res

    key = (api_key or "").strip() or load_pass3_api_key(dotenv_path=dotenv_path)
    if not key:
        diag = diagnose_pass3_api_key(dotenv_path=dotenv_path)
        raise RuntimeError(
            f"PASS3_GEMINI_API_KEY required for VLM event anchoring (dotenv={diag['dotenv_path']}, exists={diag['dotenv_exists']})"
        )

    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={key}"
    parts: List[Dict[str, Any]] = [{"text": prompt}]
    for s in sheets:
        parts.append({
            "inline_data": {
                "mime_type": "image/jpeg",
                "data": base64.b64encode(Path(s["path"]).read_bytes()).decode("ascii"),
            }
        })

    body = {"contents": [{"parts": parts}], "generationConfig": {"responseMimeType": "application/json", "temperature": 0.1}}
    last_err = ""
    for attempt in range(max(1, int(max_retries))):
        try:
            resp = requests.post(url, json=body, timeout=90)
            if resp.status_code == 200:
                rj = resp.json()
                um = rj.get("usageMetadata") or {}
                tokens = {
                    "prompt_tokens": int(um.get("promptTokenCount") or 0),
                    "candidates_tokens": int(um.get("candidatesTokenCount") or 0),
                    "total_tokens": int(um.get("totalTokenCount") or 0),
                }
                parsed = json.loads(rj["candidates"][0]["content"]["parts"][0]["text"])
                res = _validate_and_normalize(parsed, source="gemini_2.5_flash", tokens=tokens)
                cache_p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
                logger.info(
                    "[VLM Anchor] action_type=%s is_goal=%s | turnover=%.1fs | freeze1=%.1fs | freeze2=%.1fs | climax=%.1fs | tokens=%d",
                    eff_action_type, eff_is_goal, res["turnover_sec"], res["freeze_1_sec"], res["freeze_2_sec"], res["climax_event_sec"], tokens["total_tokens"],
                )
                return res
            last_err = f"HTTP {resp.status_code}: {str(resp.text)[:300]}"
            if resp.status_code in (429, 500, 502, 503, 504) and attempt + 1 < max_retries:
                time.sleep(1.5 * (2.0 ** attempt))
                continue
            break
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            if attempt + 1 < max_retries:
                time.sleep(1.5 * (2.0 ** attempt))
                continue
            break

    raise RuntimeError(f"gemini-2.5-flash VLM event anchoring failed: {last_err}")


def mine_nongoal_tactical_sequence_vlm(
    video_path: Path | str,
    scan_start_sec: float,
    scan_end_sec: float,
    out_dir: Path | str,
    home_team: str = "Home",
    away_team: str = "Away",
    api_key: Optional[str] = None,
    dotenv_path: Optional[Path] = None,
    llm_fn: Optional[Any] = None,
    max_retries: int = 3,
) -> Dict[str, Any]:
    """
    Universal Non-Goal Sequence Miner:
      Extracts a 1fps contact sheet across `[scan_start_sec, scan_end_sec]` of a raw broadcast match
      video and asks `gemini-2.5-flash` (or injected `llm_fn`) to select one clean, uncut 20–25s
      wide-camera NON-GOAL tactical sequence (`build_up_break`, `pressing_trap`, `defensive_recovery`,
      or `chance_created`) with zero replays or crowd close-ups.
    """
    vid_p = Path(video_path)
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    sheets = build_1fps_contact_strips(
        video_path=vid_p,
        buf_start_sec=float(scan_start_sec),
        buf_end_sec=float(scan_end_sec),
        out_dir=out_p / "nongoal_scan_strips",
        cols=6,
        rows_per_sheet=5,
        tile_w=320,
        tile_h=180,
    )
    if not sheets:
        raise RuntimeError(f"No scan frames extracted from {vid_p} in [{scan_start_sec}, {scan_end_sec}]")

    prompt = (
        f"You are scanning live broadcast footage from {home_team} vs {away_team} "
        f"(raw video timestamps {int(scan_start_sec)}s to {int(scan_end_sec)}s, 1fps tiles stamped `t=Xs`).\n"
        "Find ONE continuous, uninterrupted 21–24 second WIDE-CAMERA tactical sequence that does NOT end in a goal!\n"
        "Strict selection criteria:\n"
        "  - MUST be continuous wide tactical broadcast camera from start_sec to end_sec (NO replays, NO close-ups, NO dead-ball stoppages!).\n"
        "  - MUST NOT end in a goal.\n"
        "  - Choose the most interesting tactical moment among: `build_up_break` (press-resistant midfield progression), "
        "`pressing_trap` (coordinated press winning the ball), `defensive_recovery` (high-line offside trap or recovery tackle/interception), "
        "or `chance_created` (line-breaking move leading to a shot/save/cross).\n"
        "  - Read the exact match clock minute visible in the top-left broadcast scoreboard (integer `match_minute`).\n\n"
        'Return ONLY valid JSON: {"start_sec": 0.0, "end_sec": 0.0, "match_minute": 30, '
        '"action_type": "build_up_break|pressing_trap|defensive_recovery|chance_created", '
        '"attack_team": "HOM|AWY", "defend_team": "AWY|HOM", "headline": "...", "summary": "..."}'
    )

    def _norm(parsed: Dict[str, Any], source: str) -> Dict[str, Any]:
        st = max(float(scan_start_sec), min(float(scan_end_sec) - 20.0, float(parsed.get("start_sec", scan_start_sec))))
        en = float(parsed.get("end_sec", st + 23.0))
        if en - st < 19.0:
            en = min(float(scan_end_sec), st + 22.0)
        if en - st > 25.0:
            en = st + 23.0
        at = str(parsed.get("action_type") or "build_up_break").strip().lower()
        if at not in ("build_up_break", "pressing_trap", "defensive_recovery", "chance_created"):
            at = "build_up_break"
        h_sh = (home_team[:3] or "HOM").upper()
        a_sh = (away_team[:3] or "AWY").upper()
        return {
            "start_sec": round(st, 2),
            "end_sec": round(en, 2),
            "duration_sec": round(en - st, 2),
            "match_minute": int(parsed.get("match_minute") or 30),
            "action_type": at,
            "is_goal": False,
            "attack_team": str(parsed.get("attack_team") or h_sh).strip().upper()[:3],
            "defend_team": str(parsed.get("defend_team") or a_sh).strip().upper()[:3],
            "headline": str(parsed.get("headline") or "").strip(),
            "summary": str(parsed.get("summary") or "").strip(),
            "source": source,
            "scan_sheets": [s["path"] for s in sheets],
        }

    if llm_fn is not None:
        raw_p = llm_fn(prompt, [Path(s["path"]) for s in sheets])
        if isinstance(raw_p, str):
            raw_p = json.loads(raw_p)
        return _norm(raw_p, "injected_vlm")

    key = (api_key or "").strip() or load_pass3_api_key(dotenv_path=dotenv_path)
    if not key:
        diag = diagnose_pass3_api_key(dotenv_path=dotenv_path)
        raise RuntimeError(f"PASS3_GEMINI_API_KEY required for non-goal sequence mining (dotenv={diag['dotenv_path']})")

    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={key}"
    parts_m: List[Dict[str, Any]] = [{"text": prompt}]
    for s in sheets[:2]:
        parts_m.append({
            "inline_data": {
                "mime_type": "image/jpeg",
                "data": base64.b64encode(Path(s["path"]).read_bytes()).decode("ascii"),
            }
        })
    body_m = {
        "contents": [{"parts": parts_m}],
        "generationConfig": {"temperature": 0.15, "responseMimeType": "application/json"},
    }
    last_err_m = ""
    for attempt in range(max(1, int(max_retries))):
        try:
            r = requests.post(url, json=body_m, timeout=90)
            if r.status_code == 200:
                rj = r.json()
                parsed = json.loads(rj["candidates"][0]["content"]["parts"][0]["text"])
                res = _norm(parsed, "gemini_2.5_flash")
                (out_p / "mined_nongoal_sequence.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
                return res
            last_err_m = f"HTTP {r.status_code}: {str(r.text)[:300]}"
            if r.status_code in (429, 500, 502, 503, 504) and attempt + 1 < max_retries:
                time.sleep(2.0 * (2 ** attempt))
                continue
            break
        except Exception as exc:
            last_err_m = f"{type(exc).__name__}: {exc}"
            if attempt + 1 < max_retries:
                time.sleep(2.0 * (2 ** attempt))
                continue
            break
    raise RuntimeError(f"Non-goal sequence mining failed: {last_err_m}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Exact Climax Frame Anchorer (OCR + 1fps Strip + gemini-2.5-flash)")
    ap.add_argument("--video", required=True, help="Full match raw broadcast .mp4")
    ap.add_argument("--t-approx", type=float, required=True, help="Approximate video second of event")
    ap.add_argument("--out", required=True, help="Output directory for strips, action_anchor.json, and 24s slice")
    ap.add_argument("--event-type", default="GOAL", help="Event type (GOAL, SAVE, SHOT, BIG_CHANCE)")
    ap.add_argument("--slice-name", default="anchored_climax.mp4")
    ap.add_argument("--no-ocr", action="store_true")
    args = ap.parse_args()

    res = anchor_climax_action(
        video_path=Path(args.video),
        t_approx_sec=args.t_approx,
        out_dir=Path(args.out),
        event_type=args.event_type,
        slice_name=args.slice_name,
        use_ocr=not args.no_ocr,
    )
    print(json.dumps({
        "t_climax_sec": res["climax"]["t_climax_sec"],
        "finish_type": res["climax"]["finish_type"],
        "climax_local_sec": res["slice"]["climax_local_sec"],
        "slice_path": res["slice"]["slice_path"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
