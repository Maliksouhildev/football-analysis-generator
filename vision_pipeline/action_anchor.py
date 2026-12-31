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


def anchor_clip_tactical_events_vlm(
    video_path: Path | str,
    out_dir: Path | str,
    home_team: str = "",
    away_team: str = "",
    attack_team: str = "",
    api_key: Optional[str] = None,
    dotenv_path: Optional[Path] = None,
    llm_fn: Optional[Any] = None,
    force_refresh: bool = False,
    max_retries: int = 3,
    action_type: str = "goal",
    is_goal: Optional[bool] = None,
) -> Dict[str, Any]:
    """
    Universal Visual VLM Event & Freeze-Timestamp Anchoring (supports BOTH goals and non-goal sequences):
      Feeds a numbered 1fps contact sheet of the clipped play (e.g. 20–25s) into live
      `gemini-2.5-flash` (or injected `llm_fn`) to return visually verified JSON timestamps:
        - `possession_team_at_start`: team holding the ball at t=0s
        - `turnover_sec`: exact second the attacking/acting team wins possession (or 0.0 if already holding)
        - `freeze_1_sec`: exact setup/trigger freeze moment
        - `freeze_2_sec`: exact decisive dilemma/progression/recovery freeze moment
        - `climax_event_sec` (aliased as `goal_impact_sec` for compatibility): exact second of the
          decisive action climax (goal impact when `is_goal=True`, OR decisive pass / recovery /
          turnover / save / chance when `is_goal=False`).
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

    if eff_is_goal:
        prompt = (
            f"You are analyzing a {clip_dur:.1f}-second football broadcast clip "
            f"(Home: {home_team or 'Home'}, Away: {away_team or 'Away'}, Attacking/Scoring team: {attack_team or away_team or 'Attacking team'}).\n"
            "Every tile in the attached 1fps contact sheet is stamped with its exact timestamp `t=Xs` in the top-left corner.\n"
            "Look CAREFULLY at the TWO teams' jersey colors and the ball position in every tile (and ignore the cyan/bright-colored referee!):\n"
            "1. `possession_team_at_start`: which team (by kit color) actually controls the ball in tiles t=0s..3s.\n"
            "2. `turnover_sec`: exact second the attacking/scoring team wins or recovers possession from the opponent "
            "(look for when the ball switches from the defending team's kit color to the attacking team's kit color!).\n"
            "3. `freeze_1_sec`: exact moment AFTER `turnover_sec` when the attacking team plays the decisive forward "
            "through-ball behind the defending high line into open space (typically 3-6 seconds BEFORE `climax_event_sec`). "
            "NEVER pick an early sideways midfield tile while the defending team still has the ball, and NEVER pick a tile "
            "that has a broadcast score banner graphic across the bottom center of the screen!\n"
            "4. `freeze_2_sec`: exact moment of the decisive penalty-box entry / 1v1 isolation / cut-back 1.0-2.5 seconds "
            "BEFORE the shot (strictly `freeze_1_sec + 1.5 <= freeze_2_sec <= climax_event_sec - 1.0`).\n"
            "5. `climax_event_sec` (also set `goal_impact_sec` to the same value): exact second the ball crosses the goal line / hits the net (NOT the celebration tiles afterwards!).\n\n"
            'Return ONLY valid JSON: {"possession_team_at_start": "...", "turnover_sec": 0.0, '
            '"freeze_1_sec": 0.0, "freeze_2_sec": 0.0, "climax_event_sec": 0.0, "goal_impact_sec": 0.0, "reasoning": "..."}'
        )
    else:
        prompt = (
            f"You are analyzing a {clip_dur:.1f}-second NON-GOAL football tactical clip (`action_type={eff_action_type}`, "
            f"Home: {home_team or 'Home'}, Away: {away_team or 'Away'}, Featured team: {attack_team or home_team or 'Featured team'}).\n"
            "Every tile in the attached 1fps contact sheet is stamped with its exact timestamp `t=Xs` in the top-left corner.\n"
            "Look CAREFULLY at the TWO teams' jersey colors, wide broadcast camera framing (avoid any zoom/replay cuts!), and ball movement:\n"
            "1. `possession_team_at_start`: which team (by kit color) controls the ball at t=0s..2s.\n"
            "2. `turnover_sec`: exact second possession changes (or 0.0 if the featured team already controls the ball).\n"
            "3. `freeze_1_sec`: exact wide-camera tactical setup moment where the structural cause is clearest "
            "(e.g., pressing shape triggered, midfield line stretched, or build-up bait drawn — strictly wide camera, NO bottom score banner!).\n"
            "4. `freeze_2_sec`: exact second tactical turning point 2.0-5.0 seconds after `freeze_1_sec` and >= 1.5s before `climax_event_sec` "
            "(the decisive pass lane, 1v1 dilemma, trap closure, or recovery sprint).\n"
            "5. `climax_event_sec`: exact second of the decisive NON-GOAL climax (the line-breaking pass received, pressing turnover won, "
            "defensive interception/stop, or big chance/save — strictly inside wide live play, NOT a goal!).\n\n"
            'Return ONLY valid JSON: {"possession_team_at_start": "...", "turnover_sec": 0.0, '
            '"freeze_1_sec": 0.0, "freeze_2_sec": 0.0, "climax_event_sec": 0.0, "reasoning": "..."}'
        )

    def _validate_and_normalize(parsed: Dict[str, Any], source: str, tokens: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
        if not isinstance(parsed, dict):
            raise ValueError(f"Invalid VLM event anchor JSON: {parsed}")
        raw_climax = parsed.get("climax_event_sec")
        if raw_climax is None:
            raw_climax = parsed.get("goal_impact_sec", min(clip_dur - 1.5, 20.0))
        g_s = float(raw_climax)
        g_s = max(5.0, min(clip_dur - 0.5, g_s))
        tv_s = float(parsed.get("turnover_sec", 0.0))
        tv_s = max(0.0, min(g_s - 3.0, tv_s))
        f1_s = float(parsed.get("freeze_1_sec", max(tv_s + 1.5, g_s - 6.0)))
        f1_s = max(max(2.0, tv_s), min(g_s - 2.5, f1_s))
        f2_s = float(parsed.get("freeze_2_sec", max(f1_s + 2.0, g_s - 1.8)))
        f2_s = max(f1_s + 1.5, min(g_s - 0.6, f2_s))
        out = {
            "schema_version": "1.1_vlm_event_anchors",
            "action_type": eff_action_type,
            "is_goal": eff_is_goal,
            "video_path": str(vid_p),
            "clip_duration_sec": round(clip_dur, 2),
            "possession_team_at_start": str(parsed.get("possession_team_at_start") or "").strip(),
            "turnover_sec": round(tv_s, 2),
            "freeze_1_sec": round(f1_s, 2),
            "freeze_2_sec": round(f2_s, 2),
            "climax_event_sec": round(g_s, 2),
            "goal_impact_sec": round(g_s, 2),
            "reasoning": str(parsed.get("reasoning") or "").strip(),
            "source": source,
            "contact_sheet": sheets[0]["path"],
        }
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
