"""
Milestone B5 Builder: Converts `director_storyboard.json` + `tactical_analysis_enriched.json` +
`match_dossier.json` + `tactical_timeline.json` into a Remotion `TacticalMasterclass`
`director_mode` render payload with:
  - Clean raw broadcast video sub-clips pre-warped to exact beat speed (`1.4x`, `1.0x`, `0.4x`).
  - Sharpest Laplacian freeze-frame extraction for `freeze` beats (`<= 4.5s`, zero dead freezes).
  - Exact `objectFit: 'cover'` (`1920x1040 -> 1920x1080`) foot-anchored coordinates.
  - Hard invariants: `seg_dur >= wav_dur + 0.30s`, `0` `"0"` shirt badges, `0` `REF` pressers,
    `0` jargon violations, `defender.team != carrier.team`.
  - Synced bottom-center landscape captions aligned to exact Kokoro TTS durations.
"""

from __future__ import annotations

import json
import logging
import math
import pickle
from pathlib import Path
import re
import shutil
import subprocess
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from vision_pipeline.full_clip_tracker_sync import validate_raw_video_input
from vision_pipeline.tactical_director import (
    find_jargon_violations,
    is_player_mentioned_in_narration,
)
from vision_pipeline.tactical_detectors import filter_referees_strict
from vision_pipeline.tactical_math_engine import (
    classify_hsv_kit_outlier_referees,
    compute_formation_and_subunit_geometry,
    detect_exploitable_zones,
)
from vision_pipeline.timeline_to_remotion_adapter import (
    DEFAULT_ASSET_BASE_URL,
    DEFAULT_DOCKER_RENDERS_DIR,
    REMOTION_H,
    REMOTION_W,
    map_point_to_remotion_cover,
    select_sharpest_freeze_frame,
)
from vision_pipeline.trajectory_physics import (
    is_referee_role,
    load_dense_frame_index,
    sample_composition_trajectory,
    snap_freeze_frame_players,
    verify_freeze_foot_alignment,
)

logger = logging.getLogger("vision_pipeline.director_remotion_builder")


MAX_ZONE_LABEL_Y_PCT = 68.0
SUPPRESS_ZONE_CENTER_Y_PCT = 72.0
SPOKEN_TAG_LEAD_FRAMES = 9
SPOKEN_TAG_TAIL_FRAMES = 36


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(v)))


def _zoomed_viewport_y_pct(
    y_pct: float,
    zoom_target: Optional[Dict[str, Any]],
    canvas_h: int = REMOTION_H,
) -> float:
    """Projects an unzoomed cover Y% into final viewport Y% when a tactical freeze zoom is active."""
    if not zoom_target:
        return float(y_pct)
    scale = min(1.42, max(1.05, float(zoom_target.get("maxScale", 1.40))))
    fy = max(18.0, min(82.0, float(zoom_target.get("yPct", 50.0))))
    ty_max = float(canvas_h) * (scale - 1.0) * 0.5
    dy = ((fy - 50.0) / 100.0) * float(canvas_h)
    ty = max(-ty_max, min(ty_max, -dy))
    raw_y = (float(y_pct) / 100.0) * float(canvas_h)
    view_y = (raw_y - float(canvas_h) * 0.5) * scale + float(canvas_h) * 0.5 + ty
    return (view_y / float(canvas_h)) * 100.0


def clamp_zoom_centroid(x_pct: float, y_pct: float, lo: float = 18.0, hi: float = 82.0) -> Tuple[float, float]:
    """Clamps tactical freeze zoom focus centroid strictly inside [18%, 82%] so edges never show black bars."""
    return round(_clamp(x_pct, lo, hi), 2), round(_clamp(y_pct, lo, hi), 2)


def clamp_pill_y_above_subtitles(y_pct: float, max_y_pct: float = 74.0, min_y_pct: float = 8.0) -> float:
    """Clamps bottom player/zone pill Y-percentages strictly to `<= 74%` so pills never collide with subtitles or TV banners."""
    return round(_clamp(y_pct, min_y_pct, max_y_pct), 2)


def _normalize_ascii_token(text: Any) -> str:
    s = unicodedata.normalize("NFKD", str(text or ""))
    s = s.encode("ascii", "ignore").decode("ascii").lower()
    # Strip trailing possessive 's / punctuation
    s = re.sub(r"['’]s\b", "", s)
    s = re.sub(r"[^a-z0-9]+", "", s)
    return s


def compute_word_timings_for_beat(
    narration_text: str,
    audio_duration_sec: float,
    fps: float = 30.0,
    offset_sec: float = 0.0,
) -> List[Dict[str, Any]]:
    """Computes shared word-level timestamps & composition frames matching Kokoro captions 1:1."""
    words = _tokenize_caption_text(str(narration_text or ""))
    if not words:
        return []
    dur_sec = max(0.2, float(audio_duration_sec))
    weights = [max(2.0, len(w.strip(".,!?:;—-"))) for w in words]
    total_w = sum(weights)
    acc = 0.0
    out: List[Dict[str, Any]] = []
    for w, wt in zip(words, weights):
        rel0 = (acc / total_w) * dur_sec
        acc += wt
        rel1 = (acc / total_w) * dur_sec
        t0 = float(offset_sec) + rel0
        t1 = float(offset_sec) + rel1
        out.append({
            "word": w,
            "norm": _normalize_ascii_token(w),
            "startSec": round(t0, 4),
            "endSec": round(t1, 4),
            "startMs": int(round(t0 * 1000.0)),
            "endMs": int(round(t1 * 1000.0)),
            "startFrame": int(round(rel0 * float(fps))),
            "endFrame": int(round(rel1 * float(fps))),
        })
    return out


def extract_spoken_name_windows(
    word_timings: List[Dict[str, Any]],
    candidate_names: List[str],
    seg_frames: int,
    lead_frames: int = SPOKEN_TAG_LEAD_FRAMES,
    tail_frames: int = SPOKEN_TAG_TAIL_FRAMES,
) -> List[Dict[str, Any]]:
    """
    Matches every player name spoken in `word_timings` (full name or unique surname `>= 4` chars,
    accent-insensitive, handling possessives like `Valverde's`) and computes live tag windows
    `[max(0, word_start_frame - 9), min(seg_frames - 1, word_end_frame + 36)]`.
    Merges overlapping windows per player.
    """
    if not word_timings or not candidate_names or seg_frames <= 0:
        return []

    # Build lookup entries (longest full-name matches first)
    entries: List[Tuple[str, Tuple[str, ...]]] = []
    seen_full = set()
    for nm in candidate_names:
        raw_nm = str(nm or "").strip()
        if not raw_nm or is_generic_role_label(raw_nm) or raw_nm.lower() in seen_full:
            continue
        seen_full.add(raw_nm.lower())
        toks = tuple(_normalize_ascii_token(t) for t in raw_nm.split() if _normalize_ascii_token(t))
        if not toks:
            continue
        entries.append((raw_nm, toks))
        if len(toks) >= 2 and len(toks[-1]) >= 4:
            entries.append((raw_nm, (toks[-1],)))
    entries.sort(key=lambda pair: -len(pair[1]))

    n_words = len(word_timings)
    raw_hits: Dict[str, List[Tuple[int, int, int, int]]] = {}
    matched_indices = set()
    for nm, pat in entries:
        k = len(pat)
        for i in range(0, n_words - k + 1):
            if any((i + off) in matched_indices for off in range(k)):
                continue
            if all(word_timings[i + off]["norm"] == pat[off] for off in range(k)):
                ws = int(word_timings[i]["startFrame"])
                we = int(word_timings[i + k - 1]["endFrame"])
                win_s = max(0, ws - int(lead_frames))
                win_e = min(max(0, int(seg_frames) - 1), we + int(tail_frames))
                raw_hits.setdefault(nm, []).append((win_s, win_e, ws, we))
                for off in range(k):
                    matched_indices.add(i + off)

    # Merge overlapping windows for the same player
    out: List[Dict[str, Any]] = []
    for nm, wins in sorted(raw_hits.items()):
        wins.sort(key=lambda x: (x[0], x[1]))
        merged: List[List[int]] = []
        for ws0, we0, w_raw_s, w_raw_e in wins:
            if merged and ws0 <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], we0)
                merged[-1][2] = min(merged[-1][2], w_raw_s)
                merged[-1][3] = max(merged[-1][3], w_raw_e)
            else:
                merged.append([ws0, we0, w_raw_s, w_raw_e])
        for m in merged:
            out.append({
                "playerName": nm,
                "startFrame": int(m[0]),
                "endFrame": int(m[1]),
                "wordStartFrame": int(m[2]),
                "wordEndFrame": int(m[3]),
            })
    out.sort(key=lambda x: (x["startFrame"], x["playerName"]))
    return out


def bind_spoken_player_tags(
    narration_text: str,
    audio_duration_sec: float,
    seg_frames: int,
    fps: float,
    dense_idx: Any,
    home_team_short: str,
    playback_speed: float,
    source_start_frame: int,
    resume_start_frame: int,
    freeze_frames: int = 0,
    freeze_frame_idx: Optional[int] = None,
    pre_roll_frames: int = 0,
    pre_roll_speed: float = 1.0,
    resume_slowmo_sec: float = 0.0,
    resume_slowmo_speed: float = 0.55,
    resume_normal_speed: float = 1.0,
) -> List[Dict[str, Any]]:
    """
    Milestone A3 ("Named = Tagged On Screen"):
    Parses every player name spoken in the beat's word-timed Kokoro transcript and binds a
    kinematic-smoothed grounded highlight ring + compact last-name pill from
    `max(0, word_start_frame - 9)` to `min(seg_frames - 1, word_end_frame + 36)` whenever
    that player is tracked & visible in `pass12_cache.pkl` (`dense_idx`).
    """
    if dense_idx is None or seg_frames <= 0 or not narration_text:
        return []
    eff_audio_sec = float(audio_duration_sec) if float(audio_duration_sec or 0.0) > 0.05 else max(0.5, float(seg_frames) / max(1.0, float(fps)) - 0.20)
    word_timings = compute_word_timings_for_beat(narration_text, eff_audio_sec, fps=float(fps))
    if not word_timings:
        return []

    tids_by_name: Dict[str, List[int]] = {}
    for tid, meta in dense_idx.track_meta.items():
        if meta.get("is_ref") or is_referee_role(meta.get("team"), meta.get("role")):
            continue
        nm = str(meta.get("name") or "").strip()
        if not nm or is_generic_role_label(nm):
            continue
        tids_by_name.setdefault(nm, []).append(int(tid))
    if not tids_by_name:
        return []

    windows = extract_spoken_name_windows(word_timings, sorted(tids_by_name.keys()), seg_frames=int(seg_frames))
    if not windows:
        return []

    tags_out: List[Dict[str, Any]] = []
    home_u = str(home_team_short or "").strip().upper()

    for win in windows:
        nm = win["playerName"]
        ws_win, we_win = int(win["startFrame"]), int(win["endFrame"])
        ws_word, we_word = int(win["wordStartFrame"]), int(win["wordEndFrame"])
        best_choice: Optional[Tuple[float, float, int, List[List[float]], List[float]]] = None

        for tid in tids_by_name[nm]:
            traj, vis_list = sample_composition_trajectory(
                dense_idx=dense_idx,
                tid=int(tid),
                fallback_xy_pct=(50.0, 50.0),
                seg_frames=int(seg_frames),
                fps=float(fps),
                playback_speed=float(playback_speed),
                source_start_frame=int(source_start_frame),
                resume_start_frame=int(resume_start_frame),
                freeze_frames=int(freeze_frames),
                freeze_frame_idx=freeze_frame_idx,
                pre_roll_frames=int(pre_roll_frames),
                pre_roll_speed=float(pre_roll_speed),
                resume_slowmo_sec=float(resume_slowmo_sec),
                resume_slowmo_speed=float(resume_slowmo_speed),
                resume_normal_speed=float(resume_normal_speed),
            )
            if not vis_list:
                continue
            word_slice = vis_list[max(0, ws_word): min(len(vis_list), we_word + 1)]
            win_slice = vis_list[max(0, ws_win): min(len(vis_list), we_win + 1)]
            peak_win = max(win_slice) if win_slice else 0.0
            if peak_win <= 0.05:
                continue
            word_score = float(sum(word_slice))
            win_score = float(sum(win_slice))
            cand = (word_score, win_score, int(tid), traj, vis_list)
            if best_choice is None or cand[:2] > best_choice[:2]:
                best_choice = cand

        if best_choice is None:
            continue
        _w_sc, _win_sc, best_tid, best_traj, best_vis = best_choice
        tm_meta = dense_idx.track_meta.get(int(best_tid), {})
        team_s = str(tm_meta.get("team") or "").upper()
        first_vis = next(
            (fi for fi in range(ws_win, min(len(best_vis), we_win + 1)) if best_vis[fi] > 0.05),
            max(0, min(len(best_traj) - 1, ws_word)),
        )
        col = "#38BDF8" if (home_u and team_s == home_u) else "#FACC15"
        tags_out.append({
            "trackId": int(best_tid),
            "playerName": nm,
            "label": _compact_last_name_str(nm),
            "shirtNo": _safe_shirt_no(tm_meta.get("shirt_no")),
            "team": team_s,
            "color": col,
            "startFrame": ws_win,
            "endFrame": we_win,
            "wordStartFrame": ws_word,
            "wordEndFrame": we_word,
            "xPct": float(best_traj[first_vis][0]),
            "yPct": float(best_traj[first_vis][1]),
            "trajectory": best_traj,
            "visibility": best_vis,
        })
    return tags_out


def count_progressive_visual_reveals(director_data: Dict[str, Any]) -> int:
    """Counts distinct progressive visual graphics animating on a freeze beat (F1 `<= 8.0s` cap when `< 2`)."""
    n = 0
    if director_data.get("lightBeams") and (director_data["lightBeams"].get("beams") or []):
        n += 1
    sg = director_data.get("structureGeometry") or {}
    if sg.get("screeningBarriers"):
        n += 1
    if sg.get("connectors"):
        n += len(sg["connectors"])
    if sg.get("hatchedPockets"):
        n += 1
    if sg.get("weakSideIsolations"):
        n += 1
    if sg.get("arrows"):
        n += len(sg["arrows"])
    if director_data.get("passNetwork"):
        n += 1
    if director_data.get("ghostSimulation"):
        n += 1
    return n


def build_screening_trap_geometry(
    snapped_players: List[Dict[str, Any]],
    carrier_player: Optional[Dict[str, Any]],
    pressing_team: str,
    src_w: int,
    src_h: int,
    barrier_appear_frame: int = 16,
    arrow_appear_frame: int = 48,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Milestone F1: On screening/retreating `TURNOVER_LOST` causal freezes, builds:
      1. Red `screeningBarriers` polyline connecting 2-4 retreating defenders sealing the center.
      2. Orange dashed steering arrow pointing from the carrier toward the touchline trap zone.
    """
    pt_u = str(pressing_team or "").strip().upper()
    def_pool = [
        p for p in snapped_players
        if not is_referee_role(p.get("team"), p.get("role"))
        and not p.get("is_hsv_ref_outlier")
        and not p.get("is_gk")
        and (not pt_u or str(p.get("team", "")).upper() == pt_u)
    ]
    barriers: List[Dict[str, Any]] = []
    arrows: List[Dict[str, Any]] = []
    if len(def_pool) >= 2:
        if carrier_player is not None:
            cx_f, cy_f = _foot_xy_from_player(carrier_player, src_w, src_h)
            def_pool.sort(key=lambda p: math.hypot(_foot_xy_from_player(p, src_w, src_h)[0] - cx_f, _foot_xy_from_player(p, src_w, src_h)[1] - cy_f))
        else:
            def_pool.sort(key=lambda p: abs(float(p["norm_xy"][1]) - 0.5))
        # Pick 2-4 defenders and order them top-to-bottom along Y to draw a clean barrier wall
        chosen = sorted(def_pool[: min(4, len(def_pool))], key=lambda p: float(p["norm_xy"][1]))
        pts_pct = [list(_cover_pct(*_foot_xy_from_player(p, src_w, src_h), src_w, src_h)) for p in chosen]
        avg_y = sum(pt[1] for pt in pts_pct) / float(len(pts_pct))
        barriers.append({
            "pointsPct": pts_pct,
            "color": "#EF4444",
            "label": "SCREENING LINE",
            "labelYPct": clamp_pill_y_above_subtitles(avg_y - 6.0, max_y_pct=MAX_ZONE_LABEL_Y_PCT),
            "appearAtFrame": int(barrier_appear_frame),
            "actorTeams": [str(p.get("team", pt_u)).upper() for p in chosen],
        })

    if carrier_player is not None:
        cx_f, cy_f = _foot_xy_from_player(carrier_player, src_w, src_h)
        cxp, cyp = _cover_pct(cx_f, cy_f, src_w, src_h)
        # Steer toward nearest touchline trap zone (top touchline ~y=22% if carrier in upper half, else y=66%)
        trap_y = 22.0 if cyp <= 52.0 else 66.0
        trap_x = _clamp(cxp + (8.0 if cxp < 75.0 else -8.0), 12.0, 88.0)
        arrows.append({
            "fromXPct": cxp,
            "fromYPct": cyp,
            "toXPct": round(trap_x, 2),
            "toYPct": round(trap_y, 2),
            "kind": "run_dashed",
            "color": "#F97316",
            "appearAtFrame": int(arrow_appear_frame),
            "label": "TOUCHLINE TRAP",
        })
    return barriers, arrows


def _load_bgr_frame_at_idx(raw_video_path: Path, frame_idx: int) -> Optional[np.ndarray]:
    if not raw_video_path.is_file():
        return None
    try:
        import cv2
        cap = cv2.VideoCapture(str(raw_video_path))
        if not cap.isOpened():
            return None
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(frame_idx)))
        ok, img = cap.read()
        cap.release()
        return img if ok else None
    except Exception:
        return None


def _read_active_pill_count_by_player(director_data: Dict[str, Any], frame_idx: int) -> Dict[str, int]:
    """Counts rendered text pills per normalized last-name key at `frame_idx` matching `DirectorBeatView.tsx` dedup logic."""
    counts: Dict[str, int] = {}
    layers = set(director_data.get("visualLayers") or [])
    fz_f = int(director_data.get("freezeFrames", 0) or 0)
    pre_f = int(director_data.get("preRollFrames", 0) or 0)
    rew_f = int(director_data.get("rewindFlashFrames", 0) or 0)
    in_freeze = fz_f > 0 and (pre_f + rew_f) <= frame_idx < (pre_f + rew_f + fz_f)

    def _inc(raw_lbl: Any) -> None:
        k = _compact_last_name_str(raw_lbl)
        if k:
            counts[k] = counts.get(k, 0) + 1

    active_names: set[str] = set()
    if in_freeze and director_data.get("lightBeams"):
        for b in director_data["lightBeams"].get("beams") or []:
            k = _compact_last_name_str(b.get("label"))
            if k:
                active_names.add(k)
                _inc(k)
    if director_data.get("spotlightLoupe"):
        for lt in director_data["spotlightLoupe"].get("targets") or []:
            if frame_idx >= int(lt.get("appearAtFrame", 0) or 0):
                k = _compact_last_name_str(lt.get("label"))
                if k:
                    active_names.add(k)
                    _inc(k)
    if "spotlight" in layers and not ("pass_network" in layers or "ghost_simulation" in layers):
        for a in (director_data.get("spotlightActors") or []):
            if a.get("showPill") and a.get("label"):
                k = _compact_last_name_str(a.get("label"))
                if k:
                    active_names.add(k)
                    _inc(k)
    has_dual = bool(
        in_freeze
        and "pass_network" in layers
        and director_data.get("passNetwork")
        and "ghost_simulation" in layers
        and director_data.get("ghostSimulation")
    )
    rev_sched = list(director_data.get("revealSchedule") or [])
    ghost_off = (
        max(45, min(max(46, fz_f - 60), int(rev_sched[1]["appear_at_frame"]) if len(rev_sched) >= 2 else 78))
        if has_dual
        else 0
    )
    rel_fz = frame_idx - (pre_f + rew_f)
    pn_active = bool(in_freeze and "pass_network" in layers and director_data.get("passNetwork") and (not has_dual or rel_fz < ghost_off))
    gh_active = bool(in_freeze and "ghost_simulation" in layers and director_data.get("ghostSimulation") and (not has_dual or rel_fz >= ghost_off))

    if pn_active:
        pn = director_data["passNetwork"]
        for lbl in [pn.get("carrier", {}).get("label")] + [o.get("label") for o in pn.get("options") or []]:
            k = _compact_last_name_str(lbl)
            if k:
                active_names.add(k)
                _inc(k)
    if gh_active:
        gh = director_data["ghostSimulation"]
        for lbl in (
            gh.get("defender", {}).get("label"),
            gh.get("lane", {}).get("carrierLabel"),
            gh.get("lane", {}).get("targetLabel"),
        ):
            k = _compact_last_name_str(lbl)
            if k:
                active_names.add(k)
                _inc(k)
    # Spoken tags only emit a pill when NOT already rendered by any active layer above
    for st in (director_data.get("spokenTags") or []):
        if int(st.get("startFrame", 0)) <= frame_idx <= int(st.get("endFrame", -1)):
            k = _compact_last_name_str(st.get("label"))
            if k and k not in active_names:
                _inc(k)
    return counts


def active_overlay_layer_keys(director_data: Dict[str, Any]) -> List[str]:
    """Returns active visual overlay layer keys mounted on a beat (enforces R3 `<= 2` complexity budget)."""
    keys: List[str] = []
    if director_data.get("spotlightLoupe"):
        keys.append("spotlightLoupe")
    if director_data.get("structureGeometry"):
        keys.append("structureGeometry")
    if director_data.get("lightBeams"):
        keys.append("lightBeams")
    if director_data.get("pressZone"):
        keys.append("pressZone")
    if director_data.get("passNetwork"):
        keys.append("passNetwork")
    if director_data.get("ghostSimulation"):
        keys.append("ghostSimulation")
    if director_data.get("spotlightActors"):
        keys.append("spotlightActors")
    return keys


def _cap_connectors_to_actor_budget(connectors: List[Dict[str, Any]], max_actors: int = 6) -> List[Dict[str, Any]]:
    """Trims connector lines so Beat A setup freezes highlight at most `max_actors` (`<= 6`) grounded players."""
    out: List[Dict[str, Any]] = []
    used = 0
    for cn in connectors:
        pts = list(cn.get("pointsPct") or [])
        if len(pts) < 2:
            continue
        remaining = int(max_actors) - used
        if remaining < 2:
            break
        trimmed = pts[:remaining]
        if len(trimmed) >= 2:
            c_copy = dict(cn)
            c_copy["pointsPct"] = trimmed
            out.append(c_copy)
            used += len(trimmed)
    return out


def validate_livetag_pro_props(
    director_data: Dict[str, Any],
    max_pill_y_pct: float = 74.0,
) -> List[str]:
    """
    Validates Milestone L2/R3 LiveTag Pro overlay props for schema correctness, progressive
    reveal frame bounds (`0 <= appearAtFrame < durationFrames`), and subtitle-safe bottom
    pill clamping (`yPct <= 74%`). Returns a list of error strings (empty = valid).
    """
    errors: List[str] = []
    dur_f = int(director_data.get("durationInFrames", 135) or 135)
    fz_f = int(director_data.get("freezeFrames", 0) or 0)
    active_window = fz_f if fz_f > 0 else dur_f

    loupe = director_data.get("spotlightLoupe")
    if loupe is not None:
        targets = loupe.get("targets") or []
        if not (1 <= len(targets) <= 2):
            errors.append(f"spotlightLoupe.targets must contain 1-2 items, got {len(targets)}")
        for i, t in enumerate(targets):
            af = int(t.get("appearAtFrame", 0) or 0)
            if af < 0 or af >= dur_f:
                errors.append(f"spotlightLoupe.targets[{i}].appearAtFrame={af} out of [0, {dur_f})")
            pill_y = clamp_pill_y_above_subtitles(float(t.get("yPct", 50.0)) - 11.0, max_y_pct=max_pill_y_pct)
            if pill_y > max_pill_y_pct:
                errors.append(f"spotlightLoupe.targets[{i}] pill yPct={pill_y} > {max_pill_y_pct}")

    geom = director_data.get("structureGeometry")
    if geom is not None:
        for i, ar in enumerate(geom.get("arrows") or []):
            kind = str(ar.get("kind", ""))
            if kind not in ("ball_straight", "ball_curved", "run_dashed"):
                errors.append(f"structureGeometry.arrows[{i}].kind='{kind}' invalid")
            af = int(ar.get("appearAtFrame", 0) or 0)
            if af < 0 or af >= active_window:
                errors.append(f"structureGeometry.arrows[{i}].appearAtFrame={af} out of [0, {active_window})")
        for i, cg in enumerate(geom.get("pressingCages") or []):
            if len(cg.get("polygonPct") or []) < 3:
                errors.append(f"structureGeometry.pressingCages[{i}] requires >= 3 vertices")
        for i, pk in enumerate(geom.get("hatchedPockets") or []):
            if len(pk.get("polygonPct") or []) < 3:
                errors.append(f"structureGeometry.hatchedPockets[{i}] requires >= 3 vertices")
            if pk.get("labelYPct") is not None and float(pk["labelYPct"]) > MAX_ZONE_LABEL_Y_PCT + 1e-6:
                errors.append(f"structureGeometry.hatchedPockets[{i}].labelYPct={pk['labelYPct']} > {MAX_ZONE_LABEL_Y_PCT}")
        for i, iso in enumerate(geom.get("weakSideIsolations") or []):
            if float(iso.get("centerYPct", 0.0)) > SUPPRESS_ZONE_CENTER_Y_PCT + 1e-6:
                errors.append(f"structureGeometry.weakSideIsolations[{i}].centerYPct={iso['centerYPct']} > {SUPPRESS_ZONE_CENTER_Y_PCT}")
            if iso.get("labelYPct") is not None and float(iso["labelYPct"]) > MAX_ZONE_LABEL_Y_PCT + 1e-6:
                errors.append(f"structureGeometry.weakSideIsolations[{i}].labelYPct={iso['labelYPct']} > {MAX_ZONE_LABEL_Y_PCT}")
        for i, cn in enumerate(geom.get("connectors") or []):
            for tm in (cn.get("actorTeams") or []):
                if is_referee_role(tm):
                    errors.append(f"structureGeometry.connectors[{i}] contains REF team '{tm}'")

    beams_obj = director_data.get("lightBeams")
    if beams_obj is not None:
        for i, b in enumerate(beams_obj.get("beams") or []):
            af = int(b.get("appearAtFrame", 0) or 0)
            if af < 0 or af >= active_window:
                errors.append(f"lightBeams.beams[{i}].appearAtFrame={af} out of [0, {active_window})")

    intro = director_data.get("paradoxHookIntro")
    if intro is not None:
        for req in ("homeTeam", "awayTeam", "paradoxHeadline"):
            if not str(intro.get(req) or "").strip():
                errors.append(f"paradoxHookIntro.{req} missing")

    proof = director_data.get("statsProofCard")
    if proof is not None:
        for req in ("homeTeam", "awayTeam"):
            if not str(proof.get(req) or "").strip():
                errors.append(f"statsProofCard.{req} missing")
        if not (proof.get("comparisonRows") or []):
            errors.append("statsProofCard.comparisonRows cannot be empty")

    return errors


def detect_lower_third_collision(
    raw_video_path: Path,
    start_sec: float,
    duration_sec: float,
    sample_step_sec: float = 1.0,
    lift_px: int = 132,
) -> Tuple[bool, int]:
    """
    Scans the center bottom 18% strip (`y: 82%..99%, x: 28%..72%`) across a beat clip
    for high-contrast broadcast scoreboard / lower-third banners (e.g., DAZN graphic
    on `11:55-12:04`). Returns `(has_collision, caption_bottom_offset_px)`.
    """
    if not raw_video_path.is_file() or duration_sec <= 0.1:
        return False, 0
    try:
        import cv2
    except Exception:
        return False, 0

    cap = cv2.VideoCapture(str(raw_video_path))
    if not cap.isOpened():
        return False, 0
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    max_t = max(0.0, (total_f / max(1.0, fps)) - 0.2)

    hit_count = 0
    t = max(0.0, float(start_sec))
    end_t = min(max_t, float(start_sec) + float(duration_sec))
    while t <= end_t + 1e-6:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        h, w = frame.shape[:2]
        roi = frame[int(h * 0.82):int(h * 0.99), int(w * 0.28):int(w * 0.72)]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        green = float(np.mean((hsv[:, :, 0] >= 30) & (hsv[:, :, 0] <= 88) & (hsv[:, :, 1] >= 40)))
        bright = float(np.mean(gray >= 200))
        std_v = float(np.std(gray))
        edges = float(np.mean(cv2.Canny(gray, 90, 200) > 0))
        if green < 0.88 and std_v >= 32.0 and (bright >= 0.055 or edges >= 0.020):
            hit_count += 1
        t += max(0.25, float(sample_step_sec))
    cap.release()
    if hit_count >= 1:
        return True, int(lift_px)
    return False, 0


def _cover_pct(x: float, y: float, src_w: int, src_h: int) -> Tuple[float, float]:
    cx, cy = map_point_to_remotion_cover(x, y, src_w, src_h, REMOTION_W, REMOTION_H)
    return (
        round(_clamp(100.0 * cx / float(REMOTION_W), 1.0, 99.0), 2),
        round(_clamp(100.0 * cy / float(REMOTION_H), 1.0, 99.0), 2),
    )


def _foot_xy_from_player(player: Dict[str, Any], src_w: int, src_h: int) -> Tuple[float, float]:
    bbox = player.get("bbox")
    if isinstance(bbox, list) and len(bbox) == 4:
        return 0.5 * (float(bbox[0]) + float(bbox[2])), float(bbox[3])
    nxy = player.get("norm_xy") or [0.5, 0.5]
    return float(nxy[0]) * float(src_w), float(nxy[1]) * float(src_h)


def _safe_shirt_no(val: Any) -> Optional[int]:
    if val is None or isinstance(val, bool):
        return None
    try:
        iv = int(val)
        return iv if iv > 0 else None
    except Exception:
        return None


GENERIC_ROLE_RE = re.compile(
    r"^\s*(?:a|an|the)?\s*.*?\b(midfielder|forward|defender|goalkeeper|keeper|winger|striker|fullback|wingback|player|teammate|carrier|unknown)\b\s*$",
    re.IGNORECASE,
)


def is_generic_role_label(label: Any) -> bool:
    """Returns True for generic fallback strings like 'a Barcelona midfielder' or 'Player'."""
    s = str(label or "").strip()
    if not s:
        return True
    if s.lower() in ("player", "teammate", "carrier", "defender", "unknown", "none", "null"):
        return True
    if re.match(r"^(?:a|an|the)\s+", s, re.IGNORECASE):
        return True
    if re.match(r"^track\s*[:#]?\s*\w+$", s, re.IGNORECASE):
        return True
    return bool(GENERIC_ROLE_RE.match(s))


def _compact_last_name_label(player: Dict[str, Any]) -> str:
    """
    Returns compact UPPERCASE LAST NAME ONLY for identified players (e.g. 'VALVERDE',
    'CANCELO', 'TCHOUAMÉNI'). Returns '' for UNKNOWN/generic roles so only a clean
    ground ring is rendered with ZERO cluttered text pill.
    """
    raw_name = str(player.get("name") or "").strip()
    if not raw_name or is_generic_role_label(raw_name):
        return ""
    # Strip trailing shirt numbers or parenthetical hints if present
    cleaned = re.sub(r"#\d+|\([^)]*\)", "", raw_name).strip()
    parts = [p for p in cleaned.split() if p]
    if not parts:
        return ""
    # Preserve common compound surnames if last token is tiny (e.g., Jr./II)
    last = parts[-1]
    if last.upper().rstrip(".") in ("JR", "SR", "II", "III") and len(parts) >= 2:
        last = f"{parts[-2]} {last}"
    return last.upper()


def _compact_last_name_str(raw_name: Any) -> str:
    return _compact_last_name_label({"name": raw_name})


def _player_display_label(player: Dict[str, Any]) -> str:
    return _compact_last_name_label(player)


def apply_pill_cap_and_repulsion(
    actors: List[Dict[str, Any]],
    max_pills: int = 3,
    min_dy_px: float = 34.0,
    min_dx_px: float = 190.0,
    canvas_w: int = REMOTION_W,
    canvas_h: int = REMOTION_H,
) -> List[Dict[str, Any]]:
    """
    Enforces:
      - `0` generic role strings (`showPill=False` when label is empty/generic).
      - Hard cap of `<= max_pills` simultaneous text pills (carrier > receiver > presser).
      - Automatic vertical anti-overlap repulsion (`min_dy >= min_dy_px`) among visible pills.
    """
    role_priority = {"carrier": 0, "receiver": 1, "defender": 2, "presser": 3}
    indexed = list(enumerate(actors))
    indexed.sort(key=lambda pair: (role_priority.get(str(pair[1].get("role", "")), 4), pair[0]))

    pills_used = 0
    pill_boxes: List[Tuple[int, float, float]] = []  # (actor_idx, x_px, y_px)
    out = [dict(a) for a in actors]

    for orig_idx, a in indexed:
        lbl = _compact_last_name_str(a.get("label", ""))
        out[orig_idx]["label"] = lbl
        if lbl and pills_used < int(max_pills):
            out[orig_idx]["showPill"] = True
            pills_used += 1
            x_px = float(a.get("xPct", 50.0)) * 0.01 * canvas_w
            y_px = float(a.get("yPct", 50.0)) * 0.01 * canvas_h
            # Default badge anchor sits below feet for carrier, above feet for others
            anchor_y = y_px + (24.0 if str(a.get("role", "")) == "carrier" else -42.0)
            pill_boxes.append((orig_idx, x_px, anchor_y))
        else:
            out[orig_idx]["showPill"] = False
            out[orig_idx]["label"] = ""

    # Sort visible pills top-to-bottom and push overlapping pills apart vertically
    # Clamp strictly above subtitle & lower-third safe zone (yPct <= 74% -> canvas_h * 0.74)
    max_pill_y = canvas_h * 0.74
    pill_boxes.sort(key=lambda t: t[2])
    placed: List[Tuple[float, float]] = []
    for orig_idx, x_px, ay in pill_boxes:
        cur_y = max(86.0, min(max_pill_y, ay))
        for px, py in placed:
            if abs(x_px - px) < min_dx_px and abs(cur_y - py) < min_dy_px:
                cur_y = min(max_pill_y, py + min_dy_px)
        # Re-check upward push if clamped at bottom
        if any(abs(x_px - px) < min_dx_px and abs(cur_y - py) < min_dy_px for px, py in placed):
            for px, py in reversed(placed):
                if abs(x_px - px) < min_dx_px and abs(cur_y - py) < min_dy_px:
                    cur_y = max(86.0, py - min_dy_px)
        placed.append((x_px, cur_y))
        base_y = float(out[orig_idx].get("yPct", 50.0)) * 0.01 * canvas_h
        out[orig_idx]["pillOffsetY"] = round(cur_y - base_y, 1)

    return out


def detect_bottom_chrome_skip_sec(
    raw_video_path: Path,
    min_skip_sec: float = 2.2,
    max_scan_sec: float = 8.0,
    step_sec: float = 0.5,
) -> float:
    """
    Auto-detects Windows Media Player / browser bottom control-bar UI chrome at the
    start of a screen-recorded clip and returns the first clean timestamp >= `min_skip_sec`.
    """
    if not raw_video_path.is_file():
        return max(min_skip_sec, 4.2)
    try:
        import cv2
    except Exception:
        return max(min_skip_sec, 4.2)

    cap = cv2.VideoCapture(str(raw_video_path))
    if not cap.isOpened():
        return max(min_skip_sec, 4.2)

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    max_t = min(max_scan_sec, max(min_skip_sec, (total_f / max(1.0, fps)) - 1.0))

    chosen = max(min_skip_sec, 4.2)
    t = min_skip_sec
    found_clean = False
    while t <= max_t + 1e-6:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        h, w = frame.shape[:2]
        # Sample bottom 10% strip (excluding bottom-right watermark)
        strip = frame[int(h * 0.90):h, int(w * 0.05):int(w * 0.95)]
        gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
        mean_v = float(np.mean(gray))
        green_ratio = float(np.mean((hsv[:, :, 0] >= 30) & (hsv[:, :, 0] <= 88) & (hsv[:, :, 1] >= 40)))
        edges = cv2.Canny(gray, 80, 180)
        edge_density = float(np.mean(edges > 0))
        # Semi-transparent Media Player / Snipping Tool darkens the bottom strip (V~50-57, edges>0.03)
        # Clean uncovered pitch grass is bright green (V>=72, green>=0.80, edges<=0.025) and top strip isn't a dark titlebar
        top_strip = frame[0:max(1, int(h * 0.035)), :]
        top_v = float(np.mean(cv2.cvtColor(top_strip, cv2.COLOR_BGR2GRAY)))
        if green_ratio >= 0.80 and mean_v >= 72.0 and edge_density <= 0.025 and top_v >= 48.0:
            chosen = t
            found_clean = True
            break
        t += step_sec
    cap.release()
    return round(chosen if found_clean else max(min_skip_sec, 6.5), 2)


def _load_dense_track_samples(
    run_dir: Path,
    keyframes: List[Dict[str, Any]],
    clip_start_abs_sec: float,
    fps: float,
    src_w: int,
    src_h: int,
) -> Dict[int, List[Tuple[float, float, float]]]:
    """
    Loads per-track `(abs_sec, foot_x_pct, foot_y_pct)` samples in 1920x1080 cover space.
    Prefers high-rate `pass12_cache.pkl` stitched tracklets when available (15fps -> smooth 30fps
    linear interpolation), falling back to `tactical_timeline.json` `keyframes_1hz`.
    """
    samples: Dict[int, List[Tuple[float, float, float]]] = {}
    cache_path = run_dir / "pass12_cache.pkl"
    report_path = run_dir / "tracking_report.json"

    if cache_path.is_file() and report_path.is_file():
        try:
            from vision_pipeline.pass3_identity_solver import _reconstruct_v12_tracks
            report = json.loads(report_path.read_text(encoding="utf-8"))
            home_short = str(report.get("teams", {}).get("home", {}).get("short") or report.get("home_short") or "BAR")
            away_short = str(report.get("teams", {}).get("away", {}).get("short") or report.get("away_short") or "REA")
            st_h, _, _ = _reconstruct_v12_tracks(cache_path, report, home_short, away_short)
            for stid, hist in st_h.items():
                rows = []
                for f_idx, bbox, _kb in hist:
                    t_abs = clip_start_abs_sec + (float(f_idx) / max(1.0, fps))
                    fx = 0.5 * (float(bbox[0]) + float(bbox[2]))
                    fy = float(bbox[3])
                    xp, yp = _cover_pct(fx, fy, src_w, src_h)
                    rows.append((t_abs, xp, yp))
                if rows:
                    rows.sort(key=lambda r: r[0])
                    samples[int(stid)] = rows
            if samples:
                logger.info("[V1] Loaded dense trajectories for %d tracks from pass12_cache.pkl", len(samples))
                return samples
        except Exception as exc:
            logger.warning("[V1] Dense track cache fallback to keyframes_1hz: %s", exc)

    # Fallback: interpolate from 1Hz keyframes
    for k in keyframes:
        t_abs = float(k.get("abs_sec", clip_start_abs_sec))
        for p in k.get("players", []):
            tid = int(p["track_id"])
            fx, fy = _foot_xy_from_player(p, src_w, src_h)
            xp, yp = _cover_pct(fx, fy, src_w, src_h)
            samples.setdefault(tid, []).append((t_abs, xp, yp))
    for tid in samples:
        samples[tid].sort(key=lambda r: r[0])
    return samples


def _interpolate_track_pct(
    track_rows: Optional[List[Tuple[float, float, float]]],
    t_abs_sec: float,
    fallback_xy: Tuple[float, float],
    max_gap_sec: float = 2.0,
) -> Tuple[float, float]:
    """Linearly interpolates `(xPct, yPct)` at `t_abs_sec` (clamped at track ends within `max_gap_sec`)."""
    if not track_rows:
        return fallback_xy
    if t_abs_sec <= track_rows[0][0]:
        return (track_rows[0][1], track_rows[0][2])
    if t_abs_sec >= track_rows[-1][0]:
        return (track_rows[-1][1], track_rows[-1][2])
    lo, hi = 0, len(track_rows) - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if track_rows[mid][0] <= t_abs_sec:
            lo = mid
        else:
            hi = mid
    t0, x0, y0 = track_rows[lo]
    t1, x1, y1 = track_rows[hi]
    if (t1 - t0) > max_gap_sec or (t1 - t0) <= 1e-6:
        return (x0, y0) if abs(t_abs_sec - t0) <= abs(t1 - t_abs_sec) else (x1, y1)
    alpha = (t_abs_sec - t0) / (t1 - t0)
    return (
        round(x0 + (x1 - x0) * alpha, 2),
        round(y0 + (y1 - y0) * alpha, 2),
    )


def _build_per_frame_trajectory(
    track_rows: Optional[List[Tuple[float, float, float]]],
    fallback_xy: Tuple[float, float],
    clip_start_abs_sec: float,
    seg_frames: int,
    fps: float,
    playback_speed: float,
    freeze_frames: int = 0,
    freeze_abs_sec: Optional[float] = None,
    pre_roll_frames: int = 0,
    pre_roll_speed: float = 1.0,
    pre_start_abs_sec: Optional[float] = None,
    resume_start_abs_sec: Optional[float] = None,
    resume_slowmo_sec: float = 0.0,
    resume_slowmo_speed: float = 0.55,
    resume_normal_speed: float = 1.0,
) -> List[List[float]]:
    """
    Produces a per-composition-frame `[[xPct, yPct], ...]` trajectory array aligned 1:1
    with 3-phase continuous chapter playback:
      - Phase A (`0 .. pre_roll_frames`): `[pre_start_abs_sec -> freeze_abs_sec]` at `pre_roll_speed`
      - Phase B (`pre_roll_frames .. pre_roll_frames + freeze_frames`): locked at `freeze_abs_sec`
      - Phase C (`>= pre_roll_frames + freeze_frames`): resumes from `resume_start_abs_sec` (`F+1`)
        at `resume_slowmo_speed` for `resume_slowmo_sec`, then transitions smoothly to `resume_normal_speed`.
    """
    traj: List[List[float]] = []
    anchor_t = float(freeze_abs_sec if freeze_abs_sec is not None else clip_start_abs_sec)
    anchor_xy = _interpolate_track_pct(track_rows, anchor_t, fallback_xy)
    pre_t0 = float(pre_start_abs_sec if pre_start_abs_sec is not None else clip_start_abs_sec)
    res_t0 = float(resume_start_abs_sec if resume_start_abs_sec is not None else clip_start_abs_sec)
    slow_out_f = int(round(max(0.0, float(resume_slowmo_sec)) * float(fps)))

    for f_i in range(int(seg_frames)):
        if f_i < int(pre_roll_frames):
            t_abs = pre_t0 + (float(f_i) / max(1.0, float(fps))) * float(pre_roll_speed)
            xp, yp = _interpolate_track_pct(track_rows, t_abs, anchor_xy)
            traj.append([xp, yp])
        elif f_i < int(pre_roll_frames) + int(freeze_frames):
            traj.append([anchor_xy[0], anchor_xy[1]])
        else:
            rf = f_i - (int(pre_roll_frames) + int(freeze_frames))
            if slow_out_f > 0:
                if rf < slow_out_f:
                    t_abs = res_t0 + (float(rf) / max(1.0, float(fps))) * float(resume_slowmo_speed)
                else:
                    slow_src = (float(slow_out_f) / max(1.0, float(fps))) * float(resume_slowmo_speed)
                    norm_src = (float(rf - slow_out_f) / max(1.0, float(fps))) * float(resume_normal_speed)
                    t_abs = res_t0 + slow_src + norm_src
            else:
                t_abs = res_t0 + (float(rf) / max(1.0, float(fps))) * float(playback_speed)
            xp, yp = _interpolate_track_pct(track_rows, t_abs, anchor_xy)
            traj.append([xp, yp])
    return traj


def _extract_continuous_resume_subclip(
    raw_video_path: Path,
    resume_start_frame: int,
    resume_out_sec: float,
    slowmo_out_sec: float,
    slowmo_speed: float,
    normal_speed: float,
    out_mp4: Path,
    fps: int = 30,
) -> float:
    """
    Extracts Phase C seamless consequence resume starting at EXACTLY `resume_start_frame`
    (`F + 1`): plays `slowmo_out_sec` at `slowmo_speed` (0.55x) then transitions cleanly
    into `normal_speed` (1.0x) with zero jump and zero duplicate frames.
    """
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required to extract continuous resume sub-clips.")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    start_sec = float(resume_start_frame) / max(1.0, float(fps))
    slow_out = max(0.0, min(float(slowmo_out_sec), float(resume_out_sec)))
    norm_out = max(0.0, float(resume_out_sec) - slow_out)
    slow_src = slow_out * float(slowmo_speed)
    norm_src = norm_out * float(normal_speed)
    total_src = max(0.5, slow_src + norm_src + 0.5)

    if slow_out <= 0.05 or norm_out <= 0.05:
        spd = float(slowmo_speed) if slow_out > 0.05 else float(normal_speed)
        return _extract_speed_ramped_subclip(
            raw_video_path=raw_video_path,
            clip_start_sec=start_sec,
            raw_dur_sec=total_src,
            target_out_sec=float(resume_out_sec) + 0.25,
            playback_speed=spd,
            out_mp4=out_mp4,
            fps=fps,
        )

    fc = (
        f"[0:v]trim=start=0:duration={slow_src:.4f},setpts=(PTS-STARTPTS)/{slowmo_speed:.4f},fps={int(fps)}[v1];"
        f"[0:v]trim=start={slow_src:.4f}:duration={norm_src + 0.4:.4f},setpts=(PTS-STARTPTS)/{normal_speed:.4f},fps={int(fps)}[v2];"
        f"[v1][v2]concat=n=2:v=1:a=0,tpad=stop_mode=clone:stop_duration=0.6,format=yuv420p[vout]"
    )
    cmd = [
        ffmpeg, "-y",
        "-ss", f"{max(0.0, start_sec):.4f}",
        "-i", str(raw_video_path),
        "-t", f"{total_src + 0.5:.4f}",
        "-filter_complex", fc,
        "-map", "[vout]",
        "-t", f"{float(resume_out_sec) + 0.25:.3f}",
        "-an",
        "-c:v", "libx264", "-preset", "fast", "-crf", "19",
        "-movflags", "+faststart",
        str(out_mp4),
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0 or not out_mp4.is_file():
        raise RuntimeError(f"FFmpeg continuous resume failed for {out_mp4.name}: {res.stderr[-400:]}")
    return float(resume_out_sec)


def _find_non_overlapping_window(
    preferred_start_f: int,
    span_frames: int,
    used_intervals: List[Tuple[int, int]],
    min_frame: int,
    max_frame: int,
    candidate_frames: Optional[List[int]] = None,
) -> Tuple[int, int]:
    """
    Finds a clean `[s, e]` source window of length `span_frames` inside `[min_frame, max_frame]`
    with minimal (ideally 0) overlap against previously allocated `used_intervals`.
    """
    def _overlap(a0: int, a1: int) -> int:
        tot = 0
        for u0, u1 in used_intervals:
            ov = min(a1, u1) - max(a0, u0)
            if ov > 0:
                tot += ov
        return tot

    span = max(30, min(int(span_frames), max(30, max_frame - min_frame)))
    probes: List[int] = []
    for c in [preferred_start_f] + (candidate_frames or []):
        s = max(min_frame, min(max_frame - span, int(c)))
        probes.append(s)
    # Also scan every 15 frames across the clip to guarantee a zero-overlap slot if one exists
    for s in range(min_frame, max(min_frame + 1, max_frame - span + 1), 15):
        probes.append(s)

    best_s = probes[0]
    best_score = (10**9, 10**9)
    for s in probes:
        ov = _overlap(s, s + span)
        dist = abs(s - preferred_start_f)
        sc = (ov, dist)
        if sc < best_score:
            best_score = sc
            best_s = s
            if ov == 0 and dist <= 60:
                break
    return best_s, min(max_frame, best_s + span)


def compute_max_post_freeze_overlap_sec(segments: List[Dict[str, Any]], fps: float = 30.0) -> float:
    """
    Computes the maximum pairwise temporal overlap (in seconds) across all rendered
    moving/post-freeze source spans `[resumeStartFrame, sourceEndFrame]`.
    """
    spans: List[Tuple[int, int]] = []
    for seg in segments:
        ct = (seg.get("director_data") or {}).get("chapterTimeline") or {}
        rs = ct.get("resumeStartFrame")
        re_f = ct.get("sourceEndFrame")
        if rs is not None and re_f is not None and int(re_f) > int(rs):
            spans.append((int(rs), int(re_f)))
    max_ov_f = 0
    for i in range(len(spans)):
        for j in range(i + 1, len(spans)):
            ov = min(spans[i][1], spans[j][1]) - max(spans[i][0], spans[j][0])
            if ov > max_ov_f:
                max_ov_f = ov
    return round(max_ov_f / max(1.0, float(fps)), 3)


def _find_nearest_keyframe(keyframes: List[Dict[str, Any]], target_abs_sec: float) -> Optional[Dict[str, Any]]:
    if not keyframes:
        return None
    return min(keyframes, key=lambda k: abs(float(k.get("abs_sec", 0.0)) - float(target_abs_sec)))


def _find_best_in_clip_player_sec(
    keyframes: List[Dict[str, Any]],
    player_name: str,
    fallback_abs_sec: float,
) -> float:
    low = player_name.strip().lower()
    hits = []
    for k in keyframes:
        for p in k.get("players", []):
            if low and low in str(p.get("name", "")).lower():
                nxy = p.get("norm_xy") or [0.5, 0.5]
                # Prefer mid-frame unobstructed view
                center_pen = abs(float(nxy[0]) - 0.55)
                hits.append((center_pen, float(k.get("abs_sec", fallback_abs_sec))))
    if not hits:
        return float(fallback_abs_sec)
    hits.sort(key=lambda r: r[0])
    return hits[0][1]


def _extract_speed_ramped_subclip(
    raw_video_path: Path,
    clip_start_sec: float,
    raw_dur_sec: float,
    target_out_sec: float,
    playback_speed: float,
    out_mp4: Path,
    fps: int = 30,
) -> float:
    """
    Extracts clean raw match video starting at `clip_start_sec` and warps playback speed
    via FFmpeg `setpts` (`1.4x`, `1.0x`, `0.4x`), holding last frame softly if needed so
    the output sub-clip always covers `target_out_sec` with zero black frames.
    """
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required to extract speed-ramped sub-clips.")

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    speed = max(0.25, min(2.5, float(playback_speed)))
    warped_dur = raw_dur_sec / speed
    tpad_sec = max(0.0, target_out_sec - warped_dur + 0.5)
    vf_parts = [f"setpts=PTS/{speed:.4f}", f"fps={int(fps)}"]
    if tpad_sec > 0.05:
        vf_parts.append(f"tpad=stop_mode=clone:stop_duration={tpad_sec:.3f}")
    vf_parts.append("format=yuv420p")

    cmd = [
        ffmpeg, "-y",
        "-ss", f"{max(0.0, clip_start_sec):.3f}",
        "-i", str(raw_video_path),
        "-t", f"{max(1.0, raw_dur_sec):.3f}",
        "-vf", ",".join(vf_parts),
        "-t", f"{target_out_sec:.3f}",
        "-an",
        "-c:v", "libx264", "-preset", "fast", "-crf", "19",
        "-movflags", "+faststart",
        str(out_mp4),
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0 or not out_mp4.is_file():
        raise RuntimeError(f"FFmpeg subclip failed for {out_mp4.name}: {res.stderr[-400:]}")
    return float(target_out_sec)


def _extract_sharp_freeze_jpg(
    raw_video_path: Path,
    target_frame: int,
    out_jpg: Path,
    window: int = 6,
) -> Tuple[int, float]:
    import cv2

    best_f, lap_var, best_img = select_sharpest_freeze_frame(raw_video_path, target_frame, window=window)
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    if best_img is not None:
        cv2.imwrite(str(out_jpg), best_img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    return best_f, lap_var


def _tokenize_caption_text(text: str) -> List[str]:
    """
    Cleanly tokenizes narration into spaced caption words: splits em/en dashes (`—`, `–`)
    and double spaces so adjacent words NEVER concatenate (`"hard—behind"` -> `["hard", "behind"]`),
    while keeping legitimate hyphenated football terms intact (`"COUNTER-PRESS"`).
    """
    cleaned = re.sub(r"\[[^\]]+\]", " ", str(text or ""))
    cleaned = re.sub(r"[—–]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return [tok for tok in cleaned.split(" ") if tok]


def _build_subtitles_from_beats(segments_meta: List[Dict[str, Any]], highlight_vocab: set[str]) -> List[Dict[str, Any]]:
    words_out: List[Dict[str, Any]] = []
    for item in segments_meta:
        timings = compute_word_timings_for_beat(
            narration_text=str(item["narration_text"]),
            audio_duration_sec=float(item["audio_duration_sec"]),
            offset_sec=float(item["timeline_start_sec"]),
        )
        for wt in timings:
            w = str(wt["word"])
            cw = w.strip(".,!?:;\"'()[]—-").upper()
            words_out.append({
                "word": w.upper(),
                "startMs": int(wt["startMs"]),
                "endMs": int(wt["endMs"]),
                "highlight": cw in highlight_vocab,
            })
    return words_out


def compute_pacing_audit(payload: Dict[str, Any], fps: float = 30.0) -> Dict[str, Any]:
    """
    Computes exact screen-time pacing metrics from a built Remotion payload:
      - `moving_pct` vs `frozen_pct` (strictest accounting: `stats_proof_outro` cards count as non-moving).
      - `max_single_freeze_sec`, `intro_duration_sec`, `outro_duration_sec`.
      - `passed_pacing_gate`: `frozen_pct <= 45.0`, `max_single_freeze_sec <= 8.0`,
        `intro_duration_sec <= 10.5`, `outro_duration_sec <= 14.5`.
    """
    total_sec = 0.0
    moving_sec = 0.0
    frozen_sec = 0.0
    max_single_freeze_sec = 0.0
    intro_sec = 0.0
    outro_sec = 0.0
    eff_fps = max(1.0, float(fps))
    for seg in (payload.get("segments") or []):
        dd = seg.get("director_data") or {}
        role = str(dd.get("beatRole") or "")
        dur_f = float(dd.get("durationInFrames", seg.get("duration_frames", 0)) or 0)
        dur_s = dur_f / eff_fps
        fz_s = float(dd.get("freezeFrames", seg.get("freeze_frames", 0)) or 0) / eff_fps
        pre_s = float(dd.get("preRollFrames", 0) or 0) / eff_fps
        res_s = float(dd.get("resumeFrames", 0) or 0) / eff_fps
        total_sec += dur_s
        if role in ("stats_proof", "debate_cta", "stats_proof_outro"):
            outro_sec += dur_s
            frozen_sec += dur_s
        elif role == "paradox_hook":
            intro_sec += dur_s
            if fz_s > 0.0:
                frozen_sec += fz_s
                moving_sec += max(0.0, dur_s - fz_s)
                max_single_freeze_sec = max(max_single_freeze_sec, fz_s)
            else:
                moving_sec += dur_s
        else:
            max_single_freeze_sec = max(max_single_freeze_sec, fz_s)
            frozen_sec += fz_s
            mov_part = (pre_s + res_s) if (pre_s + res_s) > 0.0 else max(0.0, dur_s - fz_s)
            moving_sec += min(max(0.0, dur_s - fz_s), mov_part)

    denom = max(0.01, total_sec)
    moving_pct = round((moving_sec / denom) * 100.0, 1)
    frozen_pct = round((frozen_sec / denom) * 100.0, 1)
    passed = (
        frozen_pct <= 45.0
        and max_single_freeze_sec <= 8.0
        and intro_sec <= 10.5
        and outro_sec <= 14.5
    )
    meta = payload.get("metadata") or {}
    return {
        "total_duration_sec": round(total_sec, 2),
        "moving_duration_sec": round(moving_sec, 2),
        "frozen_duration_sec": round(frozen_sec, 2),
        "moving_pct": moving_pct,
        "frozen_pct": frozen_pct,
        "max_single_freeze_sec": round(max_single_freeze_sec, 2),
        "intro_duration_sec": round(intro_sec, 2),
        "outro_duration_sec": round(outro_sec, 2),
        "director_mode": str(meta.get("director_mode", "unknown")),
        "passed_pacing_gate": bool(passed),
    }


def build_director_v2_remotion_payload(
    run_dir: Path,
    raw_video_path: Path,
    docker_renders_dir: Path = DEFAULT_DOCKER_RENDERS_DIR,
    asset_base_url: str = DEFAULT_ASSET_BASE_URL,
    extract_media: bool = True,
    storyboard_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Generates the complete B5/V3 `director_mode` Remotion payload + clean speed-ramped
    sub-clips, sharpest freeze images, and copied Kokoro WAV assets in `docker_renders_dir`.
    """
    validate_raw_video_input(str(raw_video_path))
    run_dir = Path(run_dir)
    raw_video_path = Path(raw_video_path)
    docker_renders_dir = Path(docker_renders_dir)

    sb_path = Path(storyboard_path) if storyboard_path is not None else (run_dir / "director_storyboard.json")
    storyboard = json.loads(sb_path.read_text(encoding="utf-8"))
    enriched = json.loads((run_dir / "tactical_analysis_enriched.json").read_text(encoding="utf-8"))
    rich_dossier_p = run_dir / "rich_match_dossier.json"
    dossier = json.loads((rich_dossier_p if rich_dossier_p.is_file() else (run_dir / "match_dossier.json")).read_text(encoding="utf-8"))
    timeline = json.loads((run_dir / "tactical_timeline.json").read_text(encoding="utf-8"))

    meta = timeline["metadata"]
    fps = int(round(float(meta.get("fps", 30.0))))
    src_w = int(meta["resolution"]["width"])
    src_h = int(meta["resolution"]["height"])
    clip_start_abs_sec = float(meta["match_clock_range"]["start_sec"])
    clip_end_abs_sec = float(meta["match_clock_range"]["end_sec"])
    clip_total_sec = max(1.0, clip_end_abs_sec - clip_start_abs_sec)

    keyframes = timeline.get("keyframes_1hz", []) or []
    pressing_list = enriched.get("pressing_analysis", []) or []
    pass_nets = enriched.get("passing_networks", []) or []
    ghosts = enriched.get("counterfactual_ghosts", []) or []
    spatial_snaps = enriched.get("spatial_geometry", []) or []
    profiles = dossier.get("player_profiles", {}) or {}
    team_summary = dossier.get("team_summary") or storyboard.get("team_summary") or {}

    # Load dense per-frame player trajectories (R1 Kalman+SG kinematic index + legacy fallback)
    dense_idx = load_dense_frame_index(run_dir, timeline, fps=float(fps), src_w=src_w, src_h=src_h)
    dense_samples = _load_dense_track_samples(run_dir, keyframes, clip_start_abs_sec, float(fps), src_w, src_h)
    attack_dirs = enriched.get("attacking_directions") or {
        str(meta["home_team"]["short"]): 1,
        str(meta["away_team"]["short"]): -1,
    }
    clean_start_local_sec = (
        detect_bottom_chrome_skip_sec(raw_video_path, min_skip_sec=2.2)
        if extract_media
        else 4.2
    )
    logger.info("[V1] Bottom chrome skip timestamp: %.2fs", clean_start_local_sec)

    assets_clips = docker_renders_dir / "assets" / "clips"
    assets_frames = docker_renders_dir / "assets" / "frames"
    assets_audio = docker_renders_dir / "assets" / "audio" / "director_v2"
    if extract_media:
        for d in (assets_clips, assets_frames, assets_audio):
            d.mkdir(parents=True, exist_ok=True)

    beats = storyboard.get("beats", [])
    total_beats = len(beats)
    segments: List[Dict[str, Any]] = []
    sub_meta: List[Dict[str, Any]] = []
    timeline_cursor_sec = 0.0

    # Vocabulary for highlighted caption keywords
    highlight_vocab = {
        "PRESS", "COUNTER-PRESS", "TRIGGER", "SPACE", "LANE", "OPEN", "GHOST", "SHIFT",
        "99", "99%", "0%", "86", "86%", "PERCENT", "LONG", "BALL", "METERS", "COLLAPSES",
        "BARCELONA", "MADRID", "VALVERDE", "TCHOUAMÉNI", "DIOMANDE", "CANCELO", "HUIJSEN",
    }

    preflight_issues: List[str] = []
    cut_frame = int(meta.get("cut_frame", int(round(clip_total_sec * fps))))
    min_clean_frame = int(round(clean_start_local_sec * fps))
    max_src_frame = max(min_clean_frame + 60, cut_frame - 2)
    used_source_intervals: List[Tuple[int, int]] = []
    prev_chapter_freeze_frame: Optional[int] = None
    prev_chapter_freeze_abs_sec: Optional[float] = None
    prev_chapter_end_frame: Optional[int] = None
    prev_chapter_freeze_url: Optional[str] = None
    prev_non_whatif_start_frame: int = -1
    prev_board_freeze_frame: Optional[int] = None
    prev_causal_freeze_frame: Optional[int] = None
    prev_was_what_if: bool = False
    max_post_whatif_sec: float = 0.0
    chronological_violations: int = 0
    backward_pass_lanes: int = 0
    freeze_alignment_violations: int = 0
    ref_overlay_violations: int = 0
    max_freeze_alignment_err_px: float = 0.0
    spoiling_4beat_violations: int = 0
    pocket_caption_collisions: int = 0
    zone_badge_y_violations: int = 0
    ref_connector_violations: int = 0
    complexity_budget_violations: int = 0
    outro_flash_violations: int = 0
    spoken_expected_total: int = 0
    spoken_bound_total: int = 0
    has_trailing_dimmed_outro = any(float(b.get("backdrop_dim_opacity", 0.0) or 0.0) > 0.0 for b in beats[-1:])

    # Milestone R2: Pre-resolve strict non-spoiling 4-beat chapter anchor pairs (t_setup = F - 75, F)
    # so Beat A freezes at t_setup, Beat B plays strictly [t_setup -> F] (zero spoiler!),
    # Beat C freezes on exact F, and Beat D resumes strictly at F + 1!
    preplanned_4beat: Dict[int, Dict[str, Any]] = {}
    cursor_floor = min_clean_frame + 46  # Reserve [min_clean_frame .. min_clean_frame+45] for paradox_hook
    bi = 0
    while bi + 3 < len(beats):
        roles_4 = tuple(str(beats[bi + k].get("beat_role") or "") for k in range(4))
        if roles_4 == ("board_state_freeze", "loupe_motion", "causal_freeze", "unfrozen_payoff"):
            b_causal = beats[bi + 2]
            c_abs = float(b_causal.get("t_sec", clip_start_abs_sec + 30.0))
            c_loc = max(clean_start_local_sec, min(clip_total_sec - 3.0, c_abs - clip_start_abs_sec))
            raw_f = max(cursor_floor + 75, min(max_src_frame - 60, int(round(c_loc * fps))))
            if extract_media:
                best_f, _ = _extract_sharp_freeze_jpg(
                    raw_video_path, raw_f, assets_frames / f"b5_{b_causal['beat_id']}_freeze.jpg", window=4
                )
                f_dec = int(best_f)
            else:
                f_dec = int(raw_f)
            t_setup_f = max(min_clean_frame, cursor_floor, f_dec - 75)
            if t_setup_f >= f_dec - 15:
                t_setup_f = max(min_clean_frame, f_dec - 75)
            if extract_media:
                _extract_sharp_freeze_jpg(
                    raw_video_path, t_setup_f, assets_frames / f"b5_{beats[bi]['beat_id']}_freeze.jpg", window=0
                )
            plan = {"t_setup": int(t_setup_f), "f_dec": int(f_dec)}
            for k in range(4):
                preplanned_4beat[bi + k] = plan
            # Estimate conservative Beat D end floor so the next chapter's t_setup never overlaps Beat D
            b_pay = beats[bi + 3]
            pay_est_s = min(3.0, float(b_pay.get("max_payoff_sec", 5.0))) if b_causal.get("is_what_if") else float(b_pay.get("segment_duration_sec") or b_pay.get("estimated_duration_sec") or 5.0)
            cursor_floor = min(max_src_frame - 120, f_dec + 1 + int(round(pay_est_s * fps)) + 15)
            bi += 4
        else:
            bi += 1

    for idx, beat in enumerate(beats, 1):
        bid = str(beat["beat_id"])
        beat_role = str(beat.get("beat_role") or "")
        mode = str(beat.get("playback_mode", "normal_1.0x"))
        layers = list(beat.get("visual_layers", []) or [])
        narr = str(beat.get("narration_text", ""))
        focus = beat.get("focus_entities") or {}
        clock = str(beat.get("clock", "11:00"))
        t_abs_sec = float(beat.get("t_sec", clip_start_abs_sec))
        backdrop_dim_opacity = _clamp(float(beat.get("backdrop_dim_opacity", 0.0) or 0.0), 0.0, 0.92)

        # Check jargon invariant upfront
        j_hits = find_jargon_violations(narr)
        if j_hits:
            preflight_issues.append(f"{bid}: jargon={j_hits}")

        # Strict snappy audio-locked duration (never truncate Kokoro TTS; 0.20s tight silence pad!)
        wav_src = Path(str(beat.get("audio_wav_path", "")))
        aud_sec = float(beat.get("audio_duration_sec", 0.0))
        est_sec = float(beat.get("estimated_duration_sec", 5.0))
        default_sec = float(beat.get("segment_duration_sec", est_sec))
        min_locked_frames = int(math.ceil((aud_sec + 0.20) * fps)) if aud_sec > 0 else int(math.ceil(default_sec * fps))
        seg_frames = max(min_locked_frames, int(math.ceil(float(beat.get("segment_duration_sec", 0.0)) * fps)))
        # Hard pacing caps aligned with energetic LE COACH documentary rhythm
        if beat_role == "paradox_hook":
            cap_intro_f = int(math.ceil(max(10.0, aud_sec + 0.20) * fps)) if aud_sec > 0 else int(round(10.0 * fps))
            seg_frames = min(seg_frames, cap_intro_f)
        elif beat_role == "unfrozen_payoff":
            min_s = max(4.0, float(beat.get("min_payoff_sec", 4.0) or 4.0))
            seg_frames = max(seg_frames, int(math.ceil(min_s * fps)))
            if prev_was_what_if or beat.get("max_payoff_sec") is not None:
                cap_s = min(6.0, float(beat.get("max_payoff_sec", 5.5)))
                if aud_sec > 0:
                    cap_s = min(6.5, max(cap_s, aud_sec + 0.20))
                seg_frames = min(seg_frames, int(math.ceil(cap_s * fps)))
        seg_sec_exact = seg_frames / float(fps)

        if aud_sec > 0 and seg_sec_exact < aud_sec + 0.15:
            preflight_issues.append(f"{bid}: seg_dur {seg_sec_exact:.3f} < wav {aud_sec:.3f} + 0.15")

        is_le_coach_role = beat_role in (
            "paradox_hook", "board_state_freeze", "loupe_motion", "causal_freeze",
            "unfrozen_payoff", "stats_proof", "debate_cta",
        )
        # Detect if this beat is a WHAT-IF SIMULATION following the previous chapter's freeze frame
        is_what_if_rewind = (
            not is_le_coach_role
            and "ghost_simulation" in layers
            and prev_chapter_freeze_frame is not None
            and prev_chapter_freeze_abs_sec is not None
            and abs(t_abs_sec - prev_chapter_freeze_abs_sec) <= 2.5
        )
        is_continuous_chapter = (
            not is_le_coach_role
            and not is_what_if_rewind
            and (mode == "freeze" or "pass_network" in layers or "press_zone" in layers)
        )

        # Resolve target timestamp safely inside [clip_start_abs_sec, clip_end_abs_sec]
        player_cand_frames: List[int] = []
        if t_abs_sec < clip_start_abs_sec or t_abs_sec > clip_end_abs_sec - 2.0:
            p_name = str(focus.get("player_name", ""))
            if p_name:
                low_pn = p_name.strip().lower()
                for k_item in keyframes:
                    if any(low_pn in str(p.get("name", "")).lower() for p in k_item.get("players", [])):
                        kf_loc = int(round((float(k_item.get("abs_sec", clip_start_abs_sec)) - clip_start_abs_sec) * fps))
                        player_cand_frames.append(max(min_clean_frame, kf_loc - int(round(6.0 * fps))))
                t_abs_sec = _find_best_in_clip_player_sec(keyframes, p_name, clip_start_abs_sec + 52.0)
            else:
                t_abs_sec = clip_start_abs_sec + clean_start_local_sec + 1.0

        local_target_sec = max(clean_start_local_sec, min(clip_total_sec - 3.0, t_abs_sec - clip_start_abs_sec))
        target_frame = max(min_clean_frame, min(max_src_frame - 30, int(round(local_target_sec * fps))))

        # Determine exact 3-phase continuous chapter timing (`Phase A -> F -> F+1 -> Phase C`)
        clip_name = f"b5_{bid}.mp4"
        pre_clip_name = f"b5_{bid}_pre.mp4"
        freeze_name = f"b5_{bid}_freeze.jpg"
        audio_name = f"b5_{bid}.wav"

        pre_roll_frames = 0
        pre_roll_speed = 1.0
        rewind_flash_frames = 0
        freeze_frames = 0
        resume_frames = seg_frames
        resume_slowmo_sec = 0.0
        resume_slowmo_speed = 0.55
        resume_normal_speed = 1.0
        video_speed = 1.0

        source_start_frame = target_frame
        freeze_frame_idx: Optional[int] = None
        resume_start_frame = target_frame
        source_end_frame = min(max_src_frame, target_frame + seg_frames)
        freeze_url: Optional[str] = None
        pre_roll_url: Optional[str] = None
        post_whatif_sec_this_beat: Optional[float] = None
        last_used_end = max([min_clean_frame - 1] + [u1 for (_u0, u1) in used_source_intervals])

        if beat_role == "paradox_hook":
            rs_f = max(min_clean_frame, last_used_end + 1)
            intro_span_f = max(45, min(max_src_frame - rs_f, int(round(seg_sec_exact * fps))))
            if extract_media:
                best_f, _ = _extract_sharp_freeze_jpg(raw_video_path, rs_f + 12, assets_frames / freeze_name, window=4)
                freeze_frame_idx = int(best_f)
            else:
                freeze_frame_idx = int(rs_f + 12)
            freeze_url = f"{asset_base_url}/frames/{freeze_name}"
            source_start_frame = rs_f
            resume_start_frame = rs_f
            source_end_frame = min(max_src_frame, rs_f + intro_span_f)
            video_speed = _clamp(((source_end_frame - rs_f) / float(fps)) / max(1.0, seg_sec_exact), 0.75, 1.0)
            freeze_frames = 0
            resume_frames = seg_frames
            local_target_sec = freeze_frame_idx / float(fps)
            used_source_intervals.append((source_start_frame, source_end_frame))

        elif beat_role == "board_state_freeze":
            # Beat A: Snappy Board-State Freeze (<= 5.0s) at exact t_setup = F - 75;
            # any excess narration plays as moving pre-roll leading cleanly into t_setup!
            plan_4 = preplanned_4beat.get(idx - 1)
            if plan_4 is not None:
                freeze_frame_idx = int(plan_4["t_setup"])
                if extract_media and not (assets_frames / freeze_name).is_file():
                    _extract_sharp_freeze_jpg(raw_video_path, freeze_frame_idx, assets_frames / freeze_name, window=0)
            else:
                cand_f = max(min_clean_frame, last_used_end + 1, target_frame)
                cand_f = min(max_src_frame - 90, cand_f)
                if extract_media:
                    best_f, _ = _extract_sharp_freeze_jpg(raw_video_path, cand_f, assets_frames / freeze_name, window=4)
                    freeze_frame_idx = int(best_f)
                else:
                    freeze_frame_idx = int(cand_f)
            freeze_url = f"{asset_base_url}/frames/{freeze_name}"
            cap_board_f = int(round(min(3.8, float(beat.get("freeze_max_sec", 3.8) or 3.8)) * fps))
            if seg_frames > cap_board_f:
                pre_roll_frames = seg_frames - cap_board_f
                freeze_frames = cap_board_f
                source_start_frame = max(min_clean_frame, freeze_frame_idx - pre_roll_frames)
                pre_roll_speed = 1.0
                pre_roll_url = f"{asset_base_url}/clips/{pre_clip_name}"
            else:
                pre_roll_frames = 0
                freeze_frames = seg_frames
                source_start_frame = freeze_frame_idx
            resume_frames = 0
            resume_start_frame = freeze_frame_idx
            source_end_frame = freeze_frame_idx
            local_target_sec = freeze_frame_idx / float(fps)
            prev_board_freeze_frame = freeze_frame_idx
            prev_was_what_if = False

        elif beat_role == "loupe_motion":
            # Beat B: Grayscale Color-Loupe Motion — plays STRICTLY [t_setup -> F] and stops at EXACT frame F (ZERO spoiler!)
            plan_4 = preplanned_4beat.get(idx - 1)
            if plan_4 is not None:
                rs_f = int(plan_4["t_setup"])
                re_f = int(plan_4["f_dec"])
            else:
                rs_f = max(min_clean_frame, last_used_end + 1, prev_board_freeze_frame if prev_board_freeze_frame is not None else target_frame)
                end_abs = float(beat.get("end_t_sec", t_abs_sec + 2.5))
                desired_end = int(round((end_abs - clip_start_abs_sec) * fps))
                re_f = max(rs_f + 30, min(max_src_frame - 30, desired_end))
            # Match speed exactly so [rs_f .. re_f] fills seg_sec_exact and NEVER decodes frame F+1!
            video_speed = _clamp(((re_f - rs_f) / float(fps)) / max(0.5, seg_sec_exact), 0.25, 1.25)
            source_start_frame = rs_f
            resume_start_frame = rs_f
            source_end_frame = re_f
            freeze_frames = 0
            resume_frames = seg_frames
            local_target_sec = (0.5 * (rs_f + re_f)) / float(fps)
            used_source_intervals.append((source_start_frame, source_end_frame))

        elif beat_role == "causal_freeze":
            # Beat C: Surgical Causal Freeze (hard cap <= 7.5s) on EXACT decision frame F (matching Beat B end!)
            plan_4 = preplanned_4beat.get(idx - 1)
            if plan_4 is not None:
                freeze_frame_idx = int(plan_4["f_dec"])
                if extract_media and not (assets_frames / freeze_name).is_file():
                    _extract_sharp_freeze_jpg(raw_video_path, freeze_frame_idx, assets_frames / freeze_name, window=0)
            else:
                cand_f = max(min_clean_frame, last_used_end, target_frame)
                cand_f = min(max_src_frame - 45, cand_f)
                if extract_media:
                    best_f, _ = _extract_sharp_freeze_jpg(raw_video_path, cand_f, assets_frames / freeze_name, window=4)
                    freeze_frame_idx = int(best_f)
                else:
                    freeze_frame_idx = int(cand_f)
            freeze_url = f"{asset_base_url}/frames/{freeze_name}"
            cap_causal_f = int(round(min(5.5, float(beat.get("freeze_max_sec", 5.5) or 5.5)) * fps))
            if seg_frames > cap_causal_f:
                # Route any narration tail into moving PRE-ROLL ending at F (ZERO post-F spoiler or Beat D overlap!)
                pre_roll_frames = seg_frames - cap_causal_f
                freeze_frames = cap_causal_f
                source_start_frame = max(min_clean_frame, int(freeze_frame_idx) - pre_roll_frames)
                pre_roll_speed = 1.0
                if pre_roll_frames >= 12:
                    pre_roll_url = f"{asset_base_url}/clips/{pre_clip_name}"
            else:
                pre_roll_frames = 0
                freeze_frames = seg_frames
                source_start_frame = freeze_frame_idx
            resume_frames = 0
            resume_start_frame = freeze_frame_idx
            source_end_frame = freeze_frame_idx
            local_target_sec = freeze_frame_idx / float(fps)
            prev_causal_freeze_frame = freeze_frame_idx
            prev_was_what_if = bool(beat.get("is_what_if") or "ghost_simulation" in layers)

        elif beat_role == "unfrozen_payoff":
            # Beat D: Unfrozen Payoff — strict F+1 resume at crisp 1.0x live speed (>= 4.0s)!
            plan_4 = preplanned_4beat.get(idx - 1)
            f_anchor = int(plan_4["f_dec"]) if plan_4 is not None else (prev_causal_freeze_frame if prev_causal_freeze_frame is not None else max(min_clean_frame, last_used_end))
            freeze_frame_idx = int(f_anchor)
            rs_f = int(f_anchor) + 1
            # Never encroach on the next 4-beat chapter's t_setup!
            next_plan_4 = preplanned_4beat.get(idx)
            tail_reserve = 65 if idx < total_beats - 1 else 0
            eff_hi = max(rs_f + 20, max_src_frame - tail_reserve)
            if next_plan_4 is not None:
                eff_hi = min(eff_hi, max(rs_f + 20, int(next_plan_4["t_setup"]) - 1))
            if prev_was_what_if:
                post_whatif_sec_this_beat = round(seg_sec_exact, 3)
                max_post_whatif_sec = max(max_post_whatif_sec, post_whatif_sec_this_beat)
            resume_slowmo_sec = 0.0
            video_speed = 1.0
            span_f = max(20, min(eff_hi - rs_f, int(round(seg_sec_exact * fps))))
            re_f = min(eff_hi, rs_f + span_f)
            source_start_frame = rs_f
            resume_start_frame = rs_f
            source_end_frame = re_f
            freeze_frames = 0
            resume_frames = seg_frames
            local_target_sec = rs_f / float(fps)
            used_source_intervals.append((source_start_frame, source_end_frame))
            prev_was_what_if = False

        elif beat_role in ("stats_proof", "debate_cta"):
            # Full-screen frosted Stats Proof / Binary Debate Outro (strictly chronological, zero overlap)
            rem_after = max(0, total_beats - idx)
            slot_span = 28
            rs_f = max(min_clean_frame, last_used_end + 1)
            re_f = min(max_src_frame - rem_after * (slot_span + 1), rs_f + slot_span)
            if re_f <= rs_f:
                re_f = min(max_src_frame, rs_f + 15)
            video_speed = _clamp(((re_f - rs_f) / float(fps)) / max(1.0, seg_sec_exact), 0.35, 1.0)
            source_start_frame = rs_f
            resume_start_frame = rs_f
            source_end_frame = re_f
            freeze_frames = 0
            resume_frames = seg_frames
            local_target_sec = rs_f / float(fps)
            used_source_intervals.append((source_start_frame, source_end_frame))

        elif is_continuous_chapter:
            # Phase B: Sharpest Laplacian freeze within +-4 frames of decision point (<= 4.5s ONLY with graphic)
            if extract_media:
                best_f, lap_v = _extract_sharp_freeze_jpg(raw_video_path, target_frame, assets_frames / freeze_name, window=4)
                logger.info("[V2] %s sharpest freeze F=%d (+-4f, Laplacian=%.1f)", bid, best_f, lap_v)
                freeze_frame_idx = int(best_f)
            else:
                freeze_frame_idx = int(target_frame)
            freeze_url = f"{asset_base_url}/frames/{freeze_name}"

            # Phase A: Context build-up [t_start -> F] at 1.0x (or 1.2x if routine), zero overlap with prior chapters
            pre_roll_speed = 1.0 if "press_zone" in layers else 1.2
            desired_pre_f = int(round(2.2 * fps))
            # Respect available frames before F and avoid overlapping earlier used intervals
            earliest_after_prev = max(
                [min_clean_frame] + [u1 + 2 for (_u0, u1) in used_source_intervals if u1 < freeze_frame_idx]
            )
            avail_pre_src = max(0, freeze_frame_idx - earliest_after_prev)
            pre_src_f = min(avail_pre_src, int(round(desired_pre_f * pre_roll_speed)))
            pre_roll_frames = max(0, int(round(pre_src_f / max(0.5, pre_roll_speed))))
            source_start_frame = max(min_clean_frame, freeze_frame_idx - pre_src_f)
            if pre_roll_frames >= 12:
                pre_roll_url = f"{asset_base_url}/clips/{pre_clip_name}"
            else:
                pre_roll_frames = 0
                source_start_frame = freeze_frame_idx

            f_cap = min(4.5, float(beat.get("freeze_max_sec", 4.2))) if mode == "freeze" else 4.4
            freeze_frames = min(int(round(4.5 * fps)), int(round(f_cap * fps))) if layers else 0
            if freeze_frames > int(round(4.5 * fps)):
                preflight_issues.append(f"{bid}: freeze exceeds 4.5s")

            # Phase C: Seamless consequence resume starting at EXACTLY F + 1 (0.55x for 2s -> 1.0x)
            resume_start_frame = int(freeze_frame_idx) + 1
            resume_frames = max(0, seg_frames - pre_roll_frames - freeze_frames)
            resume_out_sec = resume_frames / float(fps)
            resume_slowmo_sec = min(2.0, resume_out_sec)
            slow_src_f = int(round(resume_slowmo_sec * resume_slowmo_speed * fps))
            norm_src_f = int(round(max(0.0, resume_out_sec - resume_slowmo_sec) * resume_normal_speed * fps))
            source_end_frame = min(max_src_frame, resume_start_frame + max(1, slow_src_f + norm_src_f))
            video_speed = resume_normal_speed
            local_target_sec = freeze_frame_idx / float(fps)

            prev_chapter_freeze_frame = freeze_frame_idx
            prev_chapter_freeze_abs_sec = clip_start_abs_sec + (freeze_frame_idx / float(fps))
            prev_chapter_end_frame = source_end_frame
            prev_chapter_freeze_url = freeze_url
            used_source_intervals.append((source_start_frame, source_end_frame))

        elif is_what_if_rewind:
            # Labeled WHAT-IF SIMULATION: 0.3s quick rewind flash -> 4.2s Ghost freeze on F -> forward (ZERO replay!)
            rewind_flash_frames = int(round(0.3 * fps))
            freeze_frame_idx = int(prev_chapter_freeze_frame)
            freeze_frames = min(int(round(4.5 * fps)), int(round(min(4.2, float(beat.get("freeze_max_sec", 4.2))) * fps)))
            freeze_url = prev_chapter_freeze_url or f"{asset_base_url}/frames/{freeze_name}"
            if extract_media and not (assets_frames / freeze_name).is_file():
                _extract_sharp_freeze_jpg(raw_video_path, freeze_frame_idx, assets_frames / freeze_name, window=0)
                freeze_url = f"{asset_base_url}/frames/{freeze_name}"

            # Step strictly FORWARD past previous chapter end frame so post-freeze overlap == 0.0s!
            resume_frames = max(0, seg_frames - rewind_flash_frames - freeze_frames)
            resume_out_sec = resume_frames / float(fps)
            preferred_fwd = min(max_src_frame - 60, int(prev_chapter_end_frame or freeze_frame_idx) + 1)
            reserve_tail = int(round(3.5 * fps)) if (has_trailing_dimmed_outro and idx < total_beats) else 0
            eff_max_f = max(preferred_fwd + 45, max_src_frame - reserve_tail)
            avail_fwd = max(30, eff_max_f - preferred_fwd)
            # Match speed gently so forward footage covers remaining narration without looping or duplicating Beat 3
            video_speed = _clamp((avail_fwd / float(fps)) / max(1.0, resume_out_sec), 0.55, 1.0)
            req_src_f = max(30, int(round(resume_out_sec * video_speed * fps)))
            rs_f, re_f = _find_non_overlapping_window(
                preferred_start_f=preferred_fwd,
                span_frames=min(avail_fwd, req_src_f),
                used_intervals=used_source_intervals,
                min_frame=min_clean_frame,
                max_frame=eff_max_f,
            )
            source_start_frame = rs_f
            resume_start_frame = rs_f
            source_end_frame = re_f
            local_target_sec = freeze_frame_idx / float(fps)
            used_source_intervals.append((source_start_frame, source_end_frame))

        elif backdrop_dim_opacity > 0.0:
            # Dimmed tactical outro / full-match verdict: stay strictly chronological at the tail
            # of the clip (never jump backwards!) and let FFmpeg softly hold if shorter than WAV.
            last_end = max([prev_non_whatif_start_frame] + [u1 for (_u0, u1) in used_source_intervals])
            rs_f = max(min_clean_frame, min(max_src_frame - 30, last_end + 1))
            avail_tail = max(30, max_src_frame - rs_f)
            video_speed = _clamp((avail_tail / float(fps)) / max(1.0, seg_sec_exact), 0.35, 1.0)
            re_f = min(max_src_frame, rs_f + avail_tail)
            source_start_frame = rs_f
            resume_start_frame = rs_f
            source_end_frame = re_f
            local_target_sec = rs_f / float(fps)
            used_source_intervals.append((source_start_frame, source_end_frame))

        else:
            # Continuous play chapter (setup 1.2x or receipt 1.0x), placed in a clean non-overlapping slot
            video_speed = 1.2 if mode == "speed_1.4x" else 1.0
            req_src_f = int(round(seg_sec_exact * video_speed * fps))
            if player_cand_frames:
                # For receipt chapters, prefer placing the featured player squarely inside [s, e]
                pref_start = max(min_clean_frame, player_cand_frames[0])
            else:
                pref_start = min_clean_frame if mode == "speed_1.4x" else max(min_clean_frame, target_frame - int(round(2.0 * fps)))
            rs_f, re_f = _find_non_overlapping_window(
                preferred_start_f=pref_start,
                span_frames=req_src_f,
                used_intervals=used_source_intervals,
                min_frame=min_clean_frame,
                max_frame=max_src_frame,
                candidate_frames=player_cand_frames,
            )
            source_start_frame = rs_f
            resume_start_frame = rs_f
            source_end_frame = re_f
            local_target_sec = (rs_f + min(int(round(3.0 * fps)), max(0, (re_f - rs_f) // 2))) / float(fps)
            used_source_intervals.append((source_start_frame, source_end_frame))

        if not is_what_if_rewind:
            if prev_non_whatif_start_frame >= 0 and source_start_frame < prev_non_whatif_start_frame:
                chronological_violations += 1
            prev_non_whatif_start_frame = max(prev_non_whatif_start_frame, int(source_start_frame))

        clip_start_local = resume_start_frame / float(fps)
        kf = _find_nearest_keyframe(keyframes, clip_start_abs_sec + local_target_sec) or {"players": []}

        # Milestone R1: On static freezes, anchor strictly to exact frame-F (±1f max) non-REF detections!
        is_freeze_snap = bool(dense_idx is not None and freeze_frame_idx is not None and freeze_frames > 0)
        snapped_players: List[Dict[str, Any]] = (
            snap_freeze_frame_players(dense_idx, int(freeze_frame_idx), max_frame_delta=1)
            if is_freeze_snap and dense_idx is not None
            else []
        )
        if snapped_players:
            p_by_tid = {int(p["track_id"]): p for p in snapped_players}
        else:
            p_by_tid = {
                int(p["track_id"]): p
                for p in kf.get("players", [])
                if not is_referee_role(p.get("team"), p.get("role"))
            }

        def _resolve_snapped_player(
            tid: Optional[int],
            fallback_name: Any = None,
            fallback_team: Any = None,
            fallback_xy_px: Optional[Tuple[float, float]] = None,
            max_px_radius: float = 240.0,
        ) -> Optional[Dict[str, Any]]:
            if tid is not None and int(tid) in p_by_tid:
                return p_by_tid[int(tid)]
            pool = snapped_players if snapped_players else list(p_by_tid.values())
            if not pool:
                return None
            # 2) Match by player last name if track ID changed across a nearby occlusion
            lbl_key = _compact_last_name_str(fallback_name).lower()
            if lbl_key:
                for cand in pool:
                    if lbl_key == _compact_last_name_str(cand.get("name")).lower():
                        return cand
            # 3) Spatial snap to closest visible non-REF player (matching team if provided)
            if fallback_xy_px is not None:
                fx0, fy0 = float(fallback_xy_px[0]), float(fallback_xy_px[1])
                team_u = str(fallback_team or "").strip().upper()
                sub = [c for c in pool if not team_u or str(c.get("team", "")).upper() == team_u] or pool
                best_c = min(
                    sub,
                    key=lambda c: math.hypot(
                        _foot_xy_from_player(c, src_w, src_h)[0] - fx0,
                        _foot_xy_from_player(c, src_w, src_h)[1] - fy0,
                    ),
                )
                bx0, by0 = _foot_xy_from_player(best_c, src_w, src_h)
                if math.hypot(bx0 - fx0, by0 - fy0) <= float(max_px_radius):
                    return best_c
            return None

        pre_abs_start = clip_start_abs_sec + (source_start_frame / float(fps))
        res_abs_start = clip_start_abs_sec + (resume_start_frame / float(fps))
        anchor_abs_sec = clip_start_abs_sec + local_target_sec

        def _attach_actor(
            tid: int,
            xp: float,
            yp: float,
            raw_label: Any,
            shirt_no: Optional[int],
            color: str,
            role: str,
        ) -> Dict[str, Any]:
            lbl = _compact_last_name_str(raw_label)
            vis_list: Optional[List[float]] = None
            if dense_idx is not None:
                traj, vis_list = sample_composition_trajectory(
                    dense_idx=dense_idx,
                    tid=int(tid),
                    fallback_xy_pct=(xp, yp),
                    seg_frames=seg_frames,
                    fps=float(fps),
                    playback_speed=video_speed,
                    source_start_frame=source_start_frame,
                    resume_start_frame=resume_start_frame,
                    freeze_frames=freeze_frames + rewind_flash_frames,
                    freeze_frame_idx=freeze_frame_idx,
                    pre_roll_frames=pre_roll_frames,
                    pre_roll_speed=pre_roll_speed,
                    resume_slowmo_sec=resume_slowmo_sec,
                    resume_slowmo_speed=resume_slowmo_speed,
                    resume_normal_speed=resume_normal_speed,
                )
            else:
                t_rows = dense_samples.get(int(tid))
                traj = _build_per_frame_trajectory(
                    track_rows=t_rows,
                    fallback_xy=(xp, yp),
                    clip_start_abs_sec=res_abs_start,
                    seg_frames=seg_frames,
                    fps=float(fps),
                    playback_speed=video_speed,
                    freeze_frames=freeze_frames + rewind_flash_frames,
                    freeze_abs_sec=anchor_abs_sec,
                    pre_roll_frames=pre_roll_frames,
                    pre_roll_speed=pre_roll_speed,
                    pre_start_abs_sec=pre_abs_start,
                    resume_start_abs_sec=res_abs_start,
                    resume_slowmo_sec=resume_slowmo_sec,
                    resume_slowmo_speed=resume_slowmo_speed,
                    resume_normal_speed=resume_normal_speed,
                )
            actor_obj: Dict[str, Any] = {
                "trackId": int(tid),
                "xPct": xp,
                "yPct": yp,
                "label": lbl,
                "showPill": bool(lbl),
                "shirtNo": shirt_no,
                "color": color,
                "role": role,
                "trajectory": traj,
            }
            if vis_list is not None:
                actor_obj["visibility"] = vis_list
            return actor_obj

        # Build typed overlay specs strictly from enriched math + dossier
        spotlight_actors: List[Dict[str, Any]] = []
        press_zone: Optional[Dict[str, Any]] = None
        pass_network: Optional[Dict[str, Any]] = None
        ghost_sim: Optional[Dict[str, Any]] = None
        stat_card: Optional[Dict[str, Any]] = None
        zoom_target: Optional[Dict[str, Any]] = None
        spotlight_loupe: Optional[Dict[str, Any]] = None
        structure_geometry: Optional[Dict[str, Any]] = None
        light_beams: Optional[Dict[str, Any]] = None
        paradox_hook_intro: Optional[Dict[str, Any]] = None
        stats_proof_card: Optional[Dict[str, Any]] = None
        zoom_max_scale = float(beat.get("zoom_scale", 1.38 if beat_role == "causal_freeze" else 1.40))

        if "spotlight" in layers and "pass_network" not in layers and "ghost_simulation" not in layers:
            # Beat 1 (setup) or Beat 2 (press)
            if "press_zone" in layers:
                press_ev = next((p for p in pressing_list if p.get("clock") == clock), pressing_list[0] if pressing_list else None)
                if press_ev:
                    c_tid = int(press_ev["carrier_track_id"])
                    c_team = str(press_ev["carrier_team"])
                    c_p = p_by_tid.get(c_tid)
                    if c_p:
                        cx, cy = _foot_xy_from_player(c_p, src_w, src_h)
                        cxp, cyp = _cover_pct(cx, cy, src_w, src_h)
                        c_lbl = _player_display_label(c_p)
                        c_sno = _safe_shirt_no(c_p.get("shirt_no"))
                        spotlight_actors.append(_attach_actor(c_tid, cxp, cyp, c_lbl, c_sno, "#38BDF8", "carrier"))
                        zx, zy = clamp_zoom_centroid(cxp, cyp)
                        zoom_target = {"xPct": zx, "yPct": zy, "maxScale": 1.40}

                        # Strictly enforce pressing_team != carrier_team & ZERO REF
                        press_defs = []
                        for d_dyn in press_ev.get("defender_dynamics", [])[:4]:
                            dtid = int(d_dyn["track_id"])
                            dp = p_by_tid.get(dtid)
                            if not dp:
                                continue
                            dteam = str(dp.get("team", "")).upper()
                            if dteam == c_team.upper() or is_referee_role(dteam, dp.get("role")):
                                preflight_issues.append(f"{bid}: invalid presser team {dteam} vs {c_team}")
                                continue
                            dx, dy = _foot_xy_from_player(dp, src_w, src_h)
                            dxp, dyp = _cover_pct(dx, dy, src_w, src_h)
                            d_item = _attach_actor(
                                dtid,
                                dxp,
                                dyp,
                                _player_display_label(dp),
                                _safe_shirt_no(dp.get("shirt_no")),
                                "#EF4444",
                                "presser",
                            )
                            press_defs.append(d_item)
                            spotlight_actors.append(d_item)

                        spotlight_actors = apply_pill_cap_and_repulsion(spotlight_actors, max_pills=3, min_dy_px=34.0)
                        if press_defs:
                            poly = [[d["xPct"], d["yPct"]] for d in press_defs]
                            press_zone = {
                                "carrierXPct": cxp,
                                "carrierYPct": cyp,
                                "carrierLabel": c_lbl,
                                "carrierShirtNo": c_sno,
                                "defenders": apply_pill_cap_and_repulsion(press_defs, max_pills=2, min_dy_px=34.0),
                                "polygonPct": poly if len(poly) >= 3 else None,
                                "pressLabel": str(press_ev.get("press_label", "COUNTER-PRESS")),
                            }
            else:
                # Setup / transition beat: narration-bound highlights ONLY (zero silent decorative pills!)
                cand_ball = kf.get("ball_xy")
                cands = [
                    p for p in (snapped_players if snapped_players else kf.get("players", []))
                    if not is_referee_role(p.get("team"), p.get("role"))
                    and p.get("name")
                    and is_player_mentioned_in_narration(p.get("name"), narr)
                ]
                if cand_ball and cands:
                    cands.sort(key=lambda p: (
                        (float(p["norm_xy"][0]) * src_w - cand_ball[0]) ** 2 + (float(p["norm_xy"][1]) * src_h - cand_ball[1]) ** 2,
                    ))
                for p in cands[:2]:
                    px, py = _foot_xy_from_player(p, src_w, src_h)
                    pxp, pyp = _cover_pct(px, py, src_w, src_h)
                    role_str = "carrier" if len(spotlight_actors) == 0 else "receiver"
                    col_str = "#38BDF8" if role_str == "carrier" else "#F59E0B"
                    spotlight_actors.append(_attach_actor(
                        int(p["track_id"]), pxp, pyp, _player_display_label(p),
                        _safe_shirt_no(p.get("shirt_no")), col_str, role_str,
                    ))
                spotlight_actors = apply_pill_cap_and_repulsion(spotlight_actors, max_pills=3, min_dy_px=34.0)

        if "pass_network" in layers:
            pn = next((x for x in pass_nets if x.get("clock") == clock and x.get("moment_type") != "periodic_snapshot"), None)
            if not pn:
                pn = next((x for x in pass_nets if x.get("clock") == clock), pass_nets[0] if pass_nets else None)
            if pn:
                if pn.get("top_options") and float(pn["top_options"][0].get("forward_gain", 0.0)) <= 0.0:
                    backward_pass_lanes += 1
                ctid = int(pn["carrier_track_id"])
                opt0 = (pn.get("top_options") or [{}])[0]
                c_sc_fb = opt0.get("from_screen_xy")
                cp = _resolve_snapped_player(
                    ctid,
                    fallback_name=pn.get("carrier_label"),
                    fallback_team=pn.get("carrier_team"),
                    fallback_xy_px=(float(c_sc_fb[0]), float(c_sc_fb[1])) if c_sc_fb else None,
                    max_px_radius=320.0,
                )
                if cp is None and snapped_players:
                    # Guarantee exact frame-F boot anchor (never empty grass!)
                    c_team_u = str(pn.get("carrier_team") or "").upper()
                    c_pool = [p for p in snapped_players if not c_team_u or str(p.get("team", "")).upper() == c_team_u] or snapped_players
                    fx_ref = float(c_sc_fb[0]) if c_sc_fb else src_w * 0.5
                    fy_ref = float(c_sc_fb[1]) if c_sc_fb else src_h * 0.5
                    cp = min(c_pool, key=lambda p: math.hypot(_foot_xy_from_player(p, src_w, src_h)[0] - fx_ref, _foot_xy_from_player(p, src_w, src_h)[1] - fy_ref))
                if cp:
                    cx, cy = _foot_xy_from_player(cp, src_w, src_h)
                else:
                    sc = c_sc_fb or [src_w * 0.5, src_h * 0.5]
                    cx, cy = float(sc[0]), float(sc[1])
                cxp, cyp = _cover_pct(cx, cy, src_w, src_h)
                opts_out = []
                for opt in pn.get("top_options", [])[:3]:
                    rtid = int(opt["receiver_track_id"])
                    sc_to = opt.get("to_screen_xy")
                    rp = _resolve_snapped_player(
                        rtid,
                        fallback_name=opt.get("receiver_label"),
                        fallback_team=pn.get("carrier_team"),
                        fallback_xy_px=(float(sc_to[0]), float(sc_to[1])) if sc_to else None,
                        max_px_radius=260.0,
                    )
                    if snapped_players and rp is None:
                        continue  # Never draw an empty-grass receiver ring when player left frame F!
                    if rp:
                        rx, ry = _foot_xy_from_player(rp, src_w, src_h)
                    else:
                        sc_to_fb = sc_to or [src_w * 0.6, src_h * 0.5]
                        rx, ry = float(sc_to_fb[0]), float(sc_to_fb[1])
                    rxp, ryp = _cover_pct(rx, ry, src_w, src_h)
                    opts_out.append({
                        "xPct": rxp,
                        "yPct": ryp,
                        "label": _compact_last_name_str((rp or {}).get("name") or opt.get("receiver_label")),
                        "opennessPct": int(opt.get("openness_pct", 50)),
                        "distanceM": float(opt.get("pass_distance_m", 0.0)),
                        "shirtNo": _safe_shirt_no((rp or {}).get("shirt_no") if rp else opt.get("receiver_shirt_no")),
                        "tier": str(opt.get("receiver_tier", "")),
                    })
                pass_network = {
                    "carrier": {
                        "xPct": cxp,
                        "yPct": cyp,
                        "label": _compact_last_name_str((cp or {}).get("name") or pn.get("carrier_label")),
                        "shirtNo": _safe_shirt_no(cp.get("shirt_no") if cp else None),
                    },
                    "options": opts_out,
                    "title": f"PASSING-LANE OPENNESS · {clock}",
                }
                if opts_out:
                    avg_x = (cxp + sum(o["xPct"] for o in opts_out)) / float(1 + len(opts_out))
                    avg_y = (cyp + sum(o["yPct"] for o in opts_out)) / float(1 + len(opts_out))
                    zx, zy = clamp_zoom_centroid(avg_x, avg_y)
                    zoom_target = {"xPct": zx, "yPct": zy, "maxScale": 1.40}

        if "ghost_simulation" in layers:
            gh = next((g for g in ghosts if g.get("clock") == clock), ghosts[0] if ghosts else None)
            if gh:
                if float(gh.get("forward_gain", 0.0)) <= 0.0:
                    backward_pass_lanes += 1
                s_raw = gh.get("start_screen_xy") or [src_w * 0.47, src_h * 0.48]
                g_raw = gh.get("ghost_screen_xy") or [src_w * 0.52, src_h * 0.51]
                dx_shift = float(g_raw[0]) - float(s_raw[0])
                dy_shift = float(g_raw[1]) - float(s_raw[1])

                dp = _resolve_snapped_player(
                    int(gh["defender_track_id"]),
                    fallback_name=gh.get("defender_label"),
                    fallback_team=gh.get("defending_team"),
                    fallback_xy_px=(float(s_raw[0]), float(s_raw[1])),
                    max_px_radius=320.0,
                )
                if dp is None and snapped_players:
                    d_team_u = str(gh.get("defending_team") or "").upper()
                    d_pool = [p for p in snapped_players if not d_team_u or str(p.get("team", "")).upper() == d_team_u] or snapped_players
                    dp = min(d_pool, key=lambda p: math.hypot(_foot_xy_from_player(p, src_w, src_h)[0] - float(s_raw[0]), _foot_xy_from_player(p, src_w, src_h)[1] - float(s_raw[1])))
                cp = _resolve_snapped_player(
                    int(gh["carrier_track_id"]),
                    fallback_name=gh.get("carrier_label"),
                    fallback_team=gh.get("carrier_team"),
                    max_px_radius=320.0,
                )
                tp = _resolve_snapped_player(
                    int(gh["target_track_id"]),
                    fallback_name=gh.get("target_label"),
                    fallback_team=gh.get("carrier_team"),
                    max_px_radius=320.0,
                )

                if dp:
                    dsx, dsy = _foot_xy_from_player(dp, src_w, src_h)
                else:
                    dsx, dsy = float(s_raw[0]), float(s_raw[1])
                dgx, dgy = dsx + dx_shift, dsy + dy_shift

                if cp:
                    lx1, ly1 = _foot_xy_from_player(cp, src_w, src_h)
                elif pass_network:
                    lx1, ly1 = (pass_network["carrier"]["xPct"] * 0.01 * src_w, pass_network["carrier"]["yPct"] * 0.01 * src_h)
                else:
                    lx1, ly1 = float(src_w * 0.51), float(src_h * 0.54)
                if tp:
                    lx2, ly2 = _foot_xy_from_player(tp, src_w, src_h)
                elif pass_network and pass_network.get("options"):
                    lx2, ly2 = (pass_network["options"][0]["xPct"] * 0.01 * src_w, pass_network["options"][0]["yPct"] * 0.01 * src_h)
                else:
                    lx2, ly2 = float(src_w * 0.59), float(src_h * 0.61)

                sxp, syp = _cover_pct(dsx, dsy, src_w, src_h)
                gxp, gyp = _cover_pct(dgx, dgy, src_w, src_h)
                l1xp, l1yp = _cover_pct(lx1, ly1, src_w, src_h)
                l2xp, l2yp = _cover_pct(lx2, ly2, src_w, src_h)

                ghost_sim = {
                    "defender": {
                        "label": _compact_last_name_str((dp or {}).get("name") or gh.get("defender_label")),
                        "shirtNo": _safe_shirt_no((dp or {}).get("shirt_no") if dp else gh.get("defender_shirt_no")),
                        "startXPct": sxp,
                        "startYPct": syp,
                        "ghostXPct": gxp,
                        "ghostYPct": gyp,
                        "shiftMeters": float(gh.get("shift_distance_m", 3.5)),
                    },
                    "lane": {
                        "fromXPct": l1xp,
                        "fromYPct": l1yp,
                        "toXPct": l2xp,
                        "toYPct": l2yp,
                        "carrierLabel": _compact_last_name_str((cp or {}).get("name") or gh.get("carrier_label")),
                        "targetLabel": _compact_last_name_str((tp or {}).get("name") or gh.get("target_label")),
                        "probBefore": int(gh.get("lane_prob_before", 90)),
                        "probAfter": int(gh.get("lane_prob_after", 10)),
                    },
                }
                zx, zy = clamp_zoom_centroid((l1xp + l2xp) * 0.5, (l1yp + l2yp) * 0.5)
                zoom_target = {"xPct": zx, "yPct": zy, "maxScale": zoom_max_scale}

        # --- MILESTONE L2/L3 LIVETAG PRO OVERLAYS ---
        if "paradox_hook" in layers or beat_role == "paradox_hook":
            paradox_hook_intro = {
                "homeTeam": str(focus.get("home_team") or meta["home_team"]["name"]),
                "awayTeam": str(focus.get("away_team") or meta["away_team"]["name"]),
                "scoreline": str(focus.get("scoreline") or storyboard.get("scoreline") or ""),
                "paradoxHeadline": str(focus.get("paradox_headline") or storyboard.get("headline") or ""),
                "subtitle": "LE COACH · TACTICAL BREAKDOWN",
                "statChips": list(focus.get("stat_chips") or []),
                "backgroundFrameUrl": freeze_url,
                "backgroundVideoUrl": f"{asset_base_url}/clips/{clip_name}",
            }

        if "spotlight_loupe" in layers or beat_role == "loupe_motion":
            loupe_tids = [int(t) for t in (focus.get("loupe_track_ids") or []) if t is not None]
            loupe_lbls = list(focus.get("loupe_labels") or [])
            loupe_targets: List[Dict[str, Any]] = []
            for li, ltid in enumerate(loupe_tids[:2]):
                if dense_idx is not None and dense_idx.track_meta.get(int(ltid), {}).get("is_ref"):
                    continue
                lp = p_by_tid.get(ltid)
                if lp:
                    lx, ly = _foot_xy_from_player(lp, src_w, src_h)
                    lxp, lyp = _cover_pct(lx, ly, src_w, src_h)
                    raw_l = lp.get("name") or (loupe_lbls[li] if li < len(loupe_lbls) else "")
                else:
                    lxp, lyp = (46.0 + li * 12.0, 50.0)
                    raw_l = loupe_lbls[li] if li < len(loupe_lbls) else ""
                loupe_vis: Optional[List[float]] = None
                if dense_idx is not None:
                    traj, loupe_vis = sample_composition_trajectory(
                        dense_idx=dense_idx,
                        tid=int(ltid),
                        fallback_xy_pct=(lxp, lyp),
                        seg_frames=seg_frames,
                        fps=float(fps),
                        playback_speed=video_speed,
                        source_start_frame=source_start_frame,
                        resume_start_frame=resume_start_frame,
                        freeze_frames=0,
                        freeze_frame_idx=freeze_frame_idx,
                    )
                    # Anchor initial (xPct, yPct) to first visible sample if available
                    first_vis = next((i for i, v in enumerate(loupe_vis) if v > 0.05), None)
                    if first_vis is not None and first_vis < len(traj):
                        lxp, lyp = traj[first_vis][0], traj[first_vis][1]
                else:
                    traj = _build_per_frame_trajectory(
                        track_rows=dense_samples.get(ltid),
                        fallback_xy=(lxp, lyp),
                        clip_start_abs_sec=res_abs_start,
                        seg_frames=seg_frames,
                        fps=float(fps),
                        playback_speed=video_speed,
                        freeze_frames=0,
                        freeze_abs_sec=anchor_abs_sec,
                        resume_start_abs_sec=res_abs_start,
                    )
                lt_item: Dict[str, Any] = {
                    "trackId": ltid,
                    "xPct": lxp,
                    "yPct": lyp,
                    "label": _compact_last_name_str(raw_l),
                    "radiusPx": 96,
                    "appearAtFrame": min(max(0, seg_frames - 15), li * 12),
                    "borderColor": "#FFFFFF" if li == 0 else "#FACC15",
                    "trajectory": traj,
                }
                if loupe_vis is not None:
                    lt_item["visibility"] = loupe_vis
                loupe_targets.append(lt_item)
            if not loupe_targets:
                # Fallback to nearest visible non-REF named player
                vis_named = [
                    p for p in (snapped_players or kf.get("players", []))
                    if not is_referee_role(p.get("team"), p.get("role")) and not is_generic_role_label(p.get("name"))
                ]
                if vis_named:
                    p0 = vis_named[0]
                    lx, ly = _foot_xy_from_player(p0, src_w, src_h)
                    lxp, lyp = _cover_pct(lx, ly, src_w, src_h)
                    fb_item: Dict[str, Any] = {
                        "trackId": int(p0["track_id"]),
                        "xPct": lxp,
                        "yPct": lyp,
                        "label": _compact_last_name_str(p0.get("name")),
                        "radiusPx": 96,
                        "appearAtFrame": 0,
                    }
                    if dense_idx is not None:
                        fb_traj, fb_vis = sample_composition_trajectory(
                            dense_idx=dense_idx,
                            tid=int(p0["track_id"]),
                            fallback_xy_pct=(lxp, lyp),
                            seg_frames=seg_frames,
                            fps=float(fps),
                            playback_speed=video_speed,
                            source_start_frame=source_start_frame,
                            resume_start_frame=resume_start_frame,
                            freeze_frames=0,
                            freeze_frame_idx=freeze_frame_idx,
                        )
                        fb_item["trajectory"] = fb_traj
                        fb_item["visibility"] = fb_vis
                    loupe_targets.append(fb_item)
            if loupe_targets:
                spotlight_loupe = {"targets": loupe_targets, "dimBrightness": 0.68}

        if "structure_geometry" in layers or beat_role in ("board_state_freeze", "causal_freeze"):
            # Milestone R1 + R2: On static freezes, compute formation lines & action-grounded pockets
            # DIRECTLY from exact frame-F (±1f) non-REF detections + post-freeze play [F+1..F+60]!
            if snapped_players:
                c_team_hint = str(focus.get("carrier_team") or "")
                c_tid_hint = focus.get("carrier_track_id")
                if not c_team_hint and c_tid_hint is not None and int(c_tid_hint) in p_by_tid:
                    c_team_hint = str(p_by_tid[int(c_tid_hint)].get("team") or "")
                opp_team_hint = next((t for t in attack_dirs.keys() if c_team_hint and t != c_team_hint), None)

                # Gather real post-freeze carrier & ball trajectory over [F+1 .. F+60]
                post_traj_norm: List[Tuple[float, float]] = []
                if dense_idx is not None and freeze_frame_idx is not None:
                    f_fz = int(freeze_frame_idx)
                    if c_tid_hint is not None and int(c_tid_hint) in dense_idx.tracks_by_tid:
                        t_raw_c = dense_idx.tracks_by_tid[int(c_tid_hint)]
                        for fi in range(f_fz + 1, f_fz + 61):
                            if fi in t_raw_c:
                                fx_c, fy_c, _ = t_raw_c[fi]
                                post_traj_norm.append((fx_c / float(src_w), fy_c / float(src_h)))
                    for kf_f in keyframes:
                        kf_loc_f = int(round((float(kf_f.get("abs_sec", 0.0)) - clip_start_abs_sec) * fps))
                        if f_fz <= kf_loc_f <= f_fz + 62:
                            if kf_f.get("ball_norm_xy") is not None:
                                bn_f = kf_f["ball_norm_xy"]
                                post_traj_norm.append((float(bn_f[0]), float(bn_f[1])))

                prog_lane_norm: Optional[Tuple[Tuple[float, float], Tuple[float, float]]] = None
                if pass_network and pass_network.get("options"):
                    c_nd_p = pass_network["carrier"]
                    op0_p = pass_network["options"][0]
                    prog_lane_norm = (
                        (float(c_nd_p["xPct"]) * 0.01, float(c_nd_p["yPct"]) * 0.01),
                        (float(op0_p["xPct"]) * 0.01, float(op0_p["yPct"]) * 0.01),
                    )
                ref_pts_px: List[Tuple[float, float]] = []
                ref_pts_norm: List[Tuple[float, float]] = []
                if dense_idx is not None and freeze_frame_idx is not None:
                    for df_r in (0, -1, 1):
                        rlist = dense_idx.ref_frames_by_idx.get(int(freeze_frame_idx) + df_r) or []
                        if rlist:
                            ref_pts_px = [(float(rx), float(ry)) for rx, ry in rlist]
                            ref_pts_norm = [(rx / float(src_w), ry / float(src_h)) for rx, ry in ref_pts_px]
                            break

                # Decode exact freeze frame F BGR for live >25° HSV kit-outlier + ref-occlusion filtering (Milestone U1)!
                fz_frame_bgr = (
                    _load_bgr_frame_at_idx(raw_video_path, int(freeze_frame_idx))
                    if (freeze_frame_idx is not None and raw_video_path.is_file())
                    else None
                )
                snapped_clean, _excl_refs = filter_referees_strict(
                    snapped_players,
                    frame_bgr=fz_frame_bgr,
                    hue_outlier_deg=25.0,
                    cyan_frac_thresh=0.25,
                    ref_positions_px=ref_pts_px,
                    min_ref_proximity_px=55.0,
                )
                fg = compute_formation_and_subunit_geometry(
                    snapped_clean,
                    attack_dirs,
                    ball_norm_xy=kf.get("ball_norm_xy"),
                    pressing_team=opp_team_hint,
                    w_img=src_w,
                    h_img=src_h,
                    frame_bgr=fz_frame_bgr,
                )
                zn = detect_exploitable_zones(
                    snapped_clean,
                    attack_dirs,
                    ball_norm_xy=kf.get("ball_norm_xy"),
                    possession_team=c_team_hint or None,
                    w_img=src_w,
                    h_img=src_h,
                    post_freeze_trajectory_norm=post_traj_norm,
                    progressive_lane_norm=prog_lane_norm,
                    ref_positions_norm=ref_pts_norm,
                    max_centroid_y_norm=0.72,
                )
                snap = {
                    "team_lines": fg.get("team_lines") or {},
                    "sub_units": fg.get("sub_units") or {},
                    "pressing_cage_polygon": fg.get("pressing_cage_polygon"),
                    "hatched_pockets": zn.get("hatched_pockets") or [],
                    "weak_side_isolations": zn.get("weak_side_isolations") or [],
                }
            else:
                snap = (
                    min(spatial_snaps, key=lambda s: abs(float(s.get("abs_sec", 0.0)) - anchor_abs_sec))
                    if spatial_snaps else None
                )
            connectors_out: List[Dict[str, Any]] = []
            cages_out: List[Dict[str, Any]] = []
            pockets_out: List[Dict[str, Any]] = []
            isos_out: List[Dict[str, Any]] = []
            arrows_out: List[Dict[str, Any]] = []
            reveal_sched = list(beat.get("reveal_schedule") or [])
            late_appear = min(max(12, seg_frames - 30), int(reveal_sched[1]["appear_at_frame"]) if len(reveal_sched) >= 2 else 72)

            if snap is not None:
                team_palette = {str(meta["home_team"]["short"]): "#A855F7", str(meta["away_team"]["short"]): "#F8FAFC"}
                for tm_k, tlines in (snap.get("team_lines") or {}).items():
                    if is_referee_role(tm_k):
                        continue
                    col = team_palette.get(tm_k, "#38BDF8")
                    for lkey in ("back_line", "midfield_line"):
                        l_obj = tlines.get(lkey) or {}
                        pts_s = l_obj.get("screen_points") or []
                        t_teams = list(l_obj.get("teams") or [])
                        t_tids = list(l_obj.get("track_ids") or [])
                        if any(is_referee_role(tt) for tt in t_teams):
                            ref_connector_violations += 1
                            continue
                        if dense_idx is not None and any(dense_idx.track_meta.get(int(ttid), {}).get("is_ref") for ttid in t_tids):
                            ref_connector_violations += 1
                            continue
                        if len(pts_s) >= 2:
                            pts_pct = [list(_cover_pct(pt[0], pt[1], src_w, src_h)) for pt in pts_s]
                            connectors_out.append({
                                "pointsPct": pts_pct,
                                "color": col,
                                "isSecondarySubUnit": False,
                                "appearAtFrame": 4,
                                "actorTeams": [str(tt) for tt in t_teams] if t_teams else [str(tm_k)] * len(pts_pct),
                            })
                for tm_k, sunits in (snap.get("sub_units") or {}).items():
                    if is_referee_role(tm_k):
                        continue
                    for su in sunits[:1]:
                        pts_s = su.get("screen_points") or []
                        t_teams = list(su.get("teams") or [])
                        t_tids = list(su.get("track_ids") or [])
                        if any(is_referee_role(tt) for tt in t_teams):
                            ref_connector_violations += 1
                            continue
                        if dense_idx is not None and any(dense_idx.track_meta.get(int(ttid), {}).get("is_ref") for ttid in t_tids):
                            ref_connector_violations += 1
                            continue
                        if len(pts_s) >= 2:
                            pts_pct = [list(_cover_pct(pt[0], pt[1], src_w, src_h)) for pt in pts_s]
                            connectors_out.append({
                                "pointsPct": pts_pct,
                                "color": "#F59E0B",
                                "isSecondarySubUnit": True,
                                "appearAtFrame": 10,
                                "actorTeams": [str(tt) for tt in t_teams] if t_teams else [str(tm_k)] * len(pts_pct),
                            })
                cage = snap.get("pressing_cage_polygon")
                if cage and not is_referee_role(cage.get("team")) and len(cage.get("screen_points") or []) >= 3:
                    c_pct = [list(_cover_pct(pt[0], pt[1], src_w, src_h)) for pt in cage["screen_points"]]
                    cages_out.append({"polygonPct": c_pct, "color": "#EF4444", "appearAtFrame": 6})
                if beat_role == "causal_freeze":
                    for pk in (snap.get("hatched_pockets") or [])[:1]:
                        pk_pct = [list(_cover_pct(pt[0], pt[1], src_w, src_h)) for pt in (pk.get("polygon_screen_xy") or [])]
                        if len(pk_pct) >= 3:
                            cy_pct = sum(pt[1] for pt in pk_pct) / float(len(pk_pct))
                            view_cy = _zoomed_viewport_y_pct(cy_pct, zoom_target)
                            if cy_pct <= SUPPRESS_ZONE_CENTER_Y_PCT and view_cy <= SUPPRESS_ZONE_CENTER_Y_PCT:
                                lbl_y = clamp_pill_y_above_subtitles(cy_pct, max_y_pct=MAX_ZONE_LABEL_Y_PCT)
                                pockets_out.append({
                                    "polygonPct": pk_pct,
                                    "label": "OPEN POCKET",
                                    "labelYPct": lbl_y,
                                    "appearAtFrame": late_appear,
                                    "actionGrounded": bool(pk.get("action_grounded", True)),
                                    "centroidYPct": round(cy_pct, 2),
                                })
                            else:
                                pocket_caption_collisions += 1
                    for iso in (snap.get("weak_side_isolations") or [])[:1]:
                        ic = iso.get("zone_center_screen_xy")
                        if ic:
                            ixp, iyp = _cover_pct(ic[0], ic[1], src_w, src_h)
                            view_iy = _zoomed_viewport_y_pct(iyp, zoom_target)
                            if iyp <= SUPPRESS_ZONE_CENTER_Y_PCT and view_iy <= SUPPRESS_ZONE_CENTER_Y_PCT:
                                lbl_y = clamp_pill_y_above_subtitles(iyp - 8.0, max_y_pct=MAX_ZONE_LABEL_Y_PCT)
                                isos_out.append({
                                    "centerXPct": ixp,
                                    "centerYPct": iyp,
                                    "labelYPct": lbl_y,
                                    "label": "WEAK-SIDE 1V1",
                                    "appearAtFrame": late_appear,
                                })
                if pass_network and pass_network.get("options"):
                    op0 = pass_network["options"][0]
                    c_nd = pass_network["carrier"]
                    style_kind = "ball_curved" if str(focus.get("pass_trajectory_style", "curved")) == "curved" else "ball_straight"
                    arrows_out.append({
                        "fromXPct": c_nd["xPct"],
                        "fromYPct": c_nd["yPct"],
                        "toXPct": op0["xPct"],
                        "toYPct": op0["yPct"],
                        "kind": style_kind,
                        "color": "#10B981",
                        "appearAtFrame": 12 if beat_role == "causal_freeze" else 6,
                    })
                elif beat_role == "causal_freeze" and press_zone and press_zone.get("defenders"):
                    d0 = press_zone["defenders"][0]
                    arrows_out.append({
                        "fromXPct": d0["xPct"],
                        "fromYPct": d0["yPct"],
                        "toXPct": press_zone["carrierXPct"],
                        "toYPct": press_zone["carrierYPct"],
                        "kind": "run_dashed",
                        "color": "#EF4444",
                        "appearAtFrame": late_appear,
                    })
            if connectors_out or cages_out or pockets_out or isos_out or arrows_out:
                structure_geometry = {
                    "connectors": connectors_out[:4],
                    "pressingCages": cages_out[:1],
                    "hatchedPockets": pockets_out[:1],
                    "weakSideIsolations": isos_out[:1],
                    "arrows": arrows_out[:2],
                }

        if "light_beam" in layers or beat_role == "causal_freeze":
            beam_tid = focus.get("defender_track_id") if beat.get("is_what_if") else focus.get("carrier_track_id")
            if beam_tid is None:
                beam_tid = focus.get("carrier_track_id")
            beam_lbl_hint = focus.get("defender_label") if beat.get("is_what_if") else (focus.get("carrier_label") or focus.get("defender_label"))
            bp = _resolve_snapped_player(
                int(beam_tid) if beam_tid is not None else None,
                fallback_name=beam_lbl_hint,
            )
            if bp is None and snapped_players:
                # Never fall back to (50, 52) empty grass! Snap to active ghost/pass/press actor or nearest visible player on F.
                if ghost_sim:
                    bxp, byp = float(ghost_sim["defender"]["startXPct"]), float(ghost_sim["defender"]["startYPct"])
                    beam_lbl = str(ghost_sim["defender"].get("label") or "")
                    beam_sno = ghost_sim["defender"].get("shirtNo")
                    beam_tid = None
                elif pass_network:
                    bxp, byp = float(pass_network["carrier"]["xPct"]), float(pass_network["carrier"]["yPct"])
                    beam_lbl = str(pass_network["carrier"].get("label") or "")
                    beam_sno = pass_network["carrier"].get("shirtNo")
                    beam_tid = None
                else:
                    # Pick most central non-REF visible player on F
                    bp = min(snapped_players, key=lambda p: abs(float(p["norm_xy"][0]) - 0.5) + abs(float(p["norm_xy"][1]) - 0.5))
                    bx, by = _foot_xy_from_player(bp, src_w, src_h)
                    bxp, byp = _cover_pct(bx, by, src_w, src_h)
                    beam_lbl = _compact_last_name_str(bp.get("name"))
                    beam_sno = _safe_shirt_no(bp.get("shirt_no"))
                    beam_tid = int(bp["track_id"])
            elif bp:
                bx, by = _foot_xy_from_player(bp, src_w, src_h)
                bxp, byp = _cover_pct(bx, by, src_w, src_h)
                beam_lbl = _compact_last_name_str(bp.get("name"))
                beam_sno = _safe_shirt_no(bp.get("shirt_no"))
                beam_tid = int(bp["track_id"])
            else:
                bxp, byp = (50.0, 52.0)
                beam_lbl = _compact_last_name_str(beam_lbl_hint)
                beam_sno = None
            reveal_sched = list(beat.get("reveal_schedule") or [])
            beam_appear = min(max(0, seg_frames - 20), int(reveal_sched[0]["appear_at_frame"]) if reveal_sched else 9)
            light_beams = {
                "beams": [{
                    "trackId": int(beam_tid) if beam_tid is not None else None,
                    "xPct": bxp,
                    "yPct": byp,
                    "label": beam_lbl,
                    "shirtNo": beam_sno,
                    "appearAtFrame": beam_appear,
                    "color": "#FACC15",
                }]
            }
            if zoom_target is None:
                zx, zy = clamp_zoom_centroid(bxp, byp)
                zoom_target = {"xPct": zx, "yPct": zy, "maxScale": zoom_max_scale}

        if "stats_proof_card" in layers or beat_role in ("stats_proof", "debate_cta"):
            hs = team_summary.get("home") or {}
            as_ = team_summary.get("away") or {}
            cmp_rows = [
                {"label": "POSSESSION", "homeValue": f"{hs.get('possession_pct', 50):.0f}%", "awayValue": f"{as_.get('possession_pct', 50):.0f}%", "homeNumeric": float(hs.get("possession_pct", 50)), "awayNumeric": float(as_.get("possession_pct", 50))},
                {"label": "SHOTS (ON TARGET)", "homeValue": f"{hs.get('shots', 0)} ({hs.get('shots_on_target', 0)})", "awayValue": f"{as_.get('shots', 0)} ({as_.get('shots_on_target', 0)})", "homeNumeric": float(hs.get("shots", 0)), "awayNumeric": float(as_.get("shots", 0))},
                {"label": "GK SAVES", "homeValue": str(hs.get("gk_saves", 0)), "awayValue": str(as_.get("gk_saves", 0)), "homeNumeric": float(hs.get("gk_saves", 0)), "awayNumeric": float(as_.get("gk_saves", 0))},
                {"label": "PASS ACCURACY", "homeValue": f"{hs.get('pass_accuracy_pct', 0):.0f}%", "awayValue": f"{as_.get('pass_accuracy_pct', 0):.0f}%", "homeNumeric": float(hs.get("pass_accuracy_pct", 0)), "awayNumeric": float(as_.get("pass_accuracy_pct", 0))},
                {"label": "LONG-BALL ACC", "homeValue": f"{hs.get('long_ball_accuracy_pct', 0):.0f}%", "awayValue": f"{as_.get('long_ball_accuracy_pct', 0):.0f}%", "homeNumeric": float(hs.get("long_ball_accuracy_pct", 0)), "awayNumeric": float(as_.get("long_ball_accuracy_pct", 0))},
                {"label": "PRESS RECOVERIES", "homeValue": str(hs.get("pressing_recoveries", 0)), "awayValue": str(as_.get("pressing_recoveries", 0)), "homeNumeric": float(hs.get("pressing_recoveries", 0)), "awayNumeric": float(as_.get("pressing_recoveries", 0))},
                {"label": "AERIALS WON", "homeValue": f"{hs.get('aerial_win_pct', 50):.0f}%", "awayValue": f"{as_.get('aerial_win_pct', 50):.0f}%", "homeNumeric": float(hs.get("aerial_win_pct", 50)), "awayNumeric": float(as_.get("aerial_win_pct", 50))},
            ]
            fp_id = focus.get("player_id")
            fp_prof = profiles.get(str(fp_id)) if fp_id is not None else None
            feat_proof = None
            if fp_prof:
                saves_n = int(fp_prof.get("gk_saves", 0))
                lb_l, lb_a = int(fp_prof.get("long_balls_lost", 0)), int(fp_prof.get("long_balls_attempted", 0))
                feat_proof = {
                    "playerName": str(fp_prof.get("name", "")),
                    "teamName": str(fp_prof.get("team_name", "")),
                    "shirtNo": _safe_shirt_no(fp_prof.get("shirt_no")),
                    "position": str(fp_prof.get("position", "")),
                    "headlineStatLabel": "SAVES · LONG BALLS LOST" if saves_n > 0 else "LONG BALLS LOST",
                    "headlineStatValue": f"{saves_n} SAVES · {lb_l}/{lb_a}" if saves_n > 0 else f"{lb_l}/{lb_a}",
                    "heatmap12x8": fp_prof.get("heatmap_12x8"),
                    "passMap": [
                        {"x": pm["x"], "y": pm["y"], "endX": pm["endX"], "endY": pm["endY"], "outcome": pm["outcome"], "isLongBall": bool(pm.get("is_long_ball")), "isProgressive": bool(pm.get("is_progressive"))}
                        for pm in (fp_prof.get("pass_map") or [])
                    ],
                }
            stats_proof_card = {
                "title": "FULL-MATCH TELEMETRY PROOF" if beat_role == "stats_proof" else "THE TACTICAL VERDICT",
                "homeTeam": str(hs.get("team_name") or meta["home_team"]["name"]),
                "awayTeam": str(as_.get("team_name") or meta["away_team"]["name"]),
                "scoreline": str(focus.get("scoreline") or storyboard.get("scoreline") or ""),
                "comparisonRows": cmp_rows,
                "featuredPlayer": feat_proof,
            }

        if "stat_card" in layers or "heatmap_card" in layers:
            p_name = str(focus.get("player_name", ""))
            prof = next(
                (v for v in profiles.values() if p_name.lower() and p_name.lower() in str(v.get("name", "")).lower()),
                None,
            )
            if not prof and profiles:
                prof = max(profiles.values(), key=lambda v: int(v.get("long_balls_lost", 0)))
            if prof:
                lb_lost = int(prof.get("long_balls_lost", 0))
                lb_att = int(prof.get("long_balls_attempted", 0))
                lb_pct = int(round(float(prof.get("long_ball_loss_pct", 0.0))))
                stat_card = {
                    "playerName": str(prof.get("name", p_name)),
                    "teamName": str(prof.get("team_name", "")),
                    "shirtNo": _safe_shirt_no(prof.get("shirt_no")),
                    "position": str(prof.get("position", "")),
                    "headlineStatLabel": "LONG BALLS LOST",
                    "headlineStatValue": f"{lb_lost}/{lb_att} ({lb_pct}%)",
                    "secondaryStats": [
                        {"label": "PASS ACC", "value": f"{float(prof.get('pass_accuracy_pct', 0.0)):.0f}%"},
                        {"label": "TURNOVERS", "value": str(int(prof.get("turnovers", 0)))},
                        {"label": "RECOVERIES", "value": str(int(prof.get("pressing_recoveries", 0)))},
                    ],
                    "heatmap12x8": prof.get("heatmap_12x8"),
                    "passMap": [
                        {
                            "x": pm["x"],
                            "y": pm["y"],
                            "endX": pm["endX"],
                            "endY": pm["endY"],
                            "outcome": pm["outcome"],
                            "isLongBall": bool(pm.get("is_long_ball")),
                            "isProgressive": bool(pm.get("is_progressive")),
                        }
                        for pm in (prof.get("pass_map") or [])
                    ],
                    "mode": "both",
                    "accentColor": "#38BDF8",
                }
                # Subtle ring on the featured player inside the clean raw receipt shot (skip over dimmed outro backdrop)
                if backdrop_dim_opacity <= 0.0:
                    hui_match = next(
                        (
                            p for p in (snapped_players if snapped_players else kf.get("players", []))
                            if not is_referee_role(p.get("team"), p.get("role"))
                            and prof.get("name", "").lower() in str(p.get("name", "")).lower()
                        ),
                        None,
                    )
                    if hui_match:
                        hx, hy = _foot_xy_from_player(hui_match, src_w, src_h)
                        hxp, hyp = _cover_pct(hx, hy, src_w, src_h)
                        spotlight_actors.append(_attach_actor(
                            int(hui_match["track_id"]),
                            hxp,
                            hyp,
                            _compact_last_name_str(prof.get("name")),
                            _safe_shirt_no(prof.get("shirt_no")),
                            "#38BDF8",
                            "carrier",
                        ))
                        spotlight_actors = apply_pill_cap_and_repulsion(spotlight_actors, max_pills=3, min_dy_px=34.0)

        # Extract clean raw video media (Phase A pre-roll + Phase B freeze F + Phase C F+1 resume)
        if extract_media:
            if is_continuous_chapter:
                if pre_roll_frames >= 12 and pre_roll_url:
                    _extract_speed_ramped_subclip(
                        raw_video_path=raw_video_path,
                        clip_start_sec=source_start_frame / float(fps),
                        raw_dur_sec=max(0.4, (int(freeze_frame_idx) - source_start_frame) / float(fps)),
                        target_out_sec=(pre_roll_frames / float(fps)) + 0.15,
                        playback_speed=pre_roll_speed,
                        out_mp4=assets_clips / pre_clip_name,
                        fps=fps,
                    )
                _extract_continuous_resume_subclip(
                    raw_video_path=raw_video_path,
                    resume_start_frame=resume_start_frame,
                    resume_out_sec=max(0.5, resume_frames / float(fps)),
                    slowmo_out_sec=resume_slowmo_sec,
                    slowmo_speed=resume_slowmo_speed,
                    normal_speed=resume_normal_speed,
                    out_mp4=assets_clips / clip_name,
                    fps=fps,
                )
            elif pre_roll_frames >= 12 and pre_roll_url and freeze_frame_idx is not None:
                _extract_speed_ramped_subclip(
                    raw_video_path=raw_video_path,
                    clip_start_sec=source_start_frame / float(fps),
                    raw_dur_sec=max(0.4, (int(freeze_frame_idx) - source_start_frame) / float(fps)),
                    target_out_sec=(pre_roll_frames / float(fps)) + 0.15,
                    playback_speed=pre_roll_speed,
                    out_mp4=assets_clips / pre_clip_name,
                    fps=fps,
                )
            if (not is_continuous_chapter) and resume_frames > 0:
                exact_span_sec = max(0.15, (source_end_frame - resume_start_frame) / float(fps))
                _extract_speed_ramped_subclip(
                    raw_video_path=raw_video_path,
                    clip_start_sec=resume_start_frame / float(fps),
                    raw_dur_sec=exact_span_sec if beat_role == "loupe_motion" else max(1.0, exact_span_sec),
                    target_out_sec=max(0.5, resume_frames / float(fps)) + 0.30,
                    playback_speed=video_speed,
                    out_mp4=assets_clips / clip_name,
                    fps=fps,
                )
            if wav_src.is_file():
                shutil.copy2(wav_src, assets_audio / audio_name)

        chapter_timeline: Dict[str, Any] = {
            "isContinuousChapter": bool(is_continuous_chapter or beat_role == "unfrozen_payoff"),
            "isWhatIfRewind": bool(is_what_if_rewind),
            "whatIfLabel": "WHAT-IF SIMULATION" if is_what_if_rewind else None,
            "postWhatIfDurationSec": post_whatif_sec_this_beat,
            "sourceStartFrame": int(source_start_frame),
            "freezeFrame": int(freeze_frame_idx) if freeze_frame_idx is not None else None,
            "resumeStartFrame": int(resume_start_frame),
            "sourceEndFrame": int(source_end_frame),
            "preRollFrames": int(pre_roll_frames),
            "rewindFlashFrames": int(rewind_flash_frames),
            "freezeFrames": int(freeze_frames),
            "resumeFrames": int(resume_frames),
            "preRollSpeed": float(pre_roll_speed),
            "resumeSlowmoSec": round(float(resume_slowmo_sec), 3),
            "resumeSlowmoSpeed": float(resume_slowmo_speed),
            "resumeNormalSpeed": float(resume_normal_speed),
        }

        # Milestone R3: Hard Visual Complexity Budget (<= 2 graphic types per freeze, zero spaghetti webs!)
        if beat_role == "board_state_freeze":
            # Beat A: ONLY clean grounded team rings + solid connectors for active tactical unit (<= 6 actors)
            capped_conns = _cap_connectors_to_actor_budget(
                (structure_geometry or {}).get("connectors") or [], max_actors=6
            )
            structure_geometry = (
                {
                    "connectors": capped_conns,
                    "pressingCages": [],
                    "hatchedPockets": [],
                    "weakSideIsolations": [],
                    "arrows": [],
                }
                if capped_conns
                else None
            )
            spotlight_actors = []
            spotlight_loupe = None
            pass_network = None
            ghost_sim = None
            light_beams = None
            press_zone = None

        elif beat_role == "loupe_motion":
            # Beat B: ONLY 1-2 kinematic-smoothed color spotlight loupes with track-loss fade-out
            structure_geometry = None
            spotlight_actors = []
            pass_network = None
            ghost_sim = None
            light_beams = None
            press_zone = None

        elif beat_role == "causal_freeze":
            # Beat C: Single causal mechanism ONLY (<= 2 active overlay layers):
            #   (a) Pass Network + Ghost Fix  OR  (b) Yellow Light-Beam + 1 Action-Grounded Pocket/Arrow
            if pass_network or ghost_sim:
                structure_geometry = None
                light_beams = None
                press_zone = None
                spotlight_actors = []
            else:
                # Keep ONLY <= 1 action-grounded hatched pocket (or 1 weak-side iso) + <= 1 arrow; ZERO 10-player webs!
                # Milestone F1: On screening/retreating TURNOVER_LOST causal freezes, progressively draw:
                #   (a) red screening barrier line connecting retreating central defenders, AND
                #   (b) dashed steering arrow toward the touchline trap zone!
                screening_barriers_out: List[Dict[str, Any]] = []
                pks = list((structure_geometry or {}).get("hatchedPockets") or [])[:1]
                isos = [] if pks else list((structure_geometry or {}).get("weakSideIsolations") or [])[:1]
                ars = list((structure_geometry or {}).get("arrows") or [])[:1]
                is_screening_trap = bool(
                    str(focus.get("verified_outcome") or "").upper() == "TURNOVER_LOST"
                    or int(focus.get("active_presser_count", 1) or 0) == 0
                )
                scr_pool = snapped_players if snapped_players else [
                    p for p in (kf.get("players") or [])
                    if not is_referee_role(p.get("team"), p.get("role"))
                ]
                if is_screening_trap and scr_pool:
                    c_p_scr = _resolve_snapped_player(
                        int(focus["carrier_track_id"]) if focus.get("carrier_track_id") is not None else None,
                        fallback_name=focus.get("carrier_label"),
                        fallback_team=focus.get("carrier_team"),
                    )
                    pt_scr = str(focus.get("pressing_team") or "")
                    rev_sch = list(beat.get("reveal_schedule") or [])
                    b_af = int(rev_sch[1]["appear_at_frame"]) if len(rev_sch) >= 2 else 18
                    a_af = int(rev_sch[2]["appear_at_frame"]) if len(rev_sch) >= 3 else 60
                    scr_ref_px: List[Tuple[float, float]] = []
                    if dense_idx is not None and freeze_frame_idx is not None:
                        for df_r in (0, -1, 1):
                            rl_r = dense_idx.ref_frames_by_idx.get(int(freeze_frame_idx) + df_r) or []
                            if rl_r:
                                scr_ref_px = [(float(rx), float(ry)) for rx, ry in rl_r]
                                break
                    scr_bgr = (
                        _load_bgr_frame_at_idx(raw_video_path, int(freeze_frame_idx))
                        if (freeze_frame_idx is not None and raw_video_path.is_file())
                        else None
                    )
                    scr_clean, _ = filter_referees_strict(
                        scr_pool,
                        frame_bgr=scr_bgr,
                        hue_outlier_deg=25.0,
                        cyan_frac_thresh=0.25,
                        ref_positions_px=scr_ref_px,
                        min_ref_proximity_px=55.0,
                    )
                    screening_barriers_out, trap_ars = build_screening_trap_geometry(
                        snapped_players=scr_clean,
                        carrier_player=c_p_scr,
                        pressing_team=pt_scr,
                        src_w=src_w,
                        src_h=src_h,
                        barrier_appear_frame=min(max(6, seg_frames - 45), b_af),
                        arrow_appear_frame=min(max(12, seg_frames - 30), a_af),
                    )
                    if trap_ars:
                        ars = trap_ars[:1]
                safe_isos: List[Dict[str, Any]] = []
                for iso_i in isos:
                    raw_iy = float(iso_i.get("centerYPct", 50.0))
                    view_iy = _zoomed_viewport_y_pct(raw_iy, zoom_target)
                    if raw_iy <= SUPPRESS_ZONE_CENTER_Y_PCT and view_iy <= SUPPRESS_ZONE_CENTER_Y_PCT:
                        iso_i["labelYPct"] = clamp_pill_y_above_subtitles(raw_iy - 8.0, max_y_pct=MAX_ZONE_LABEL_Y_PCT)
                        safe_isos.append(iso_i)
                isos = safe_isos
                for pk_i in pks:
                    pk_i["labelYPct"] = clamp_pill_y_above_subtitles(
                        float(pk_i.get("labelYPct", pk_i.get("centroidYPct", 50.0))),
                        max_y_pct=MAX_ZONE_LABEL_Y_PCT,
                    )
                    if float(pk_i["labelYPct"]) > MAX_ZONE_LABEL_Y_PCT:
                        zone_badge_y_violations += 1
                structure_geometry = (
                    {
                        "connectors": [],
                        "screeningBarriers": screening_barriers_out[:1],
                        "pressingCages": [],
                        "hatchedPockets": pks,
                        "weakSideIsolations": isos,
                        "arrows": ars,
                    }
                    if (screening_barriers_out or pks or isos or ars)
                    else None
                )
                press_zone = None
                spotlight_actors = []
            if len(active_overlay_layer_keys({
                "spotlightLoupe": spotlight_loupe,
                "structureGeometry": structure_geometry,
                "lightBeams": light_beams,
                "pressZone": press_zone,
                "passNetwork": pass_network,
                "ghostSimulation": ghost_sim,
                "spotlightActors": spotlight_actors,
            })) > 2:
                complexity_budget_violations += 1

        # Detect high-contrast broadcast lower-third banners across ALL beats (including Beat A freezes & Beat B loupes!)
        if beat_role in ("stats_proof", "debate_cta", "paradox_hook") or backdrop_dim_opacity >= 0.70:
            has_lt, caption_lift_px = (False, 0)
        elif raw_video_path.is_file():
            lt_start_sec = (
                (int(freeze_frame_idx) / float(fps))
                if (freeze_frame_idx is not None and freeze_frames > 0 and source_end_frame <= source_start_frame)
                else (source_start_frame / float(fps))
            )
            lt_dur_sec = max(0.5, (source_end_frame - source_start_frame) / float(fps))
            has_lt, caption_lift_px = detect_lower_third_collision(
                raw_video_path=raw_video_path,
                start_sec=lt_start_sec,
                duration_sec=lt_dur_sec,
                sample_step_sec=0.25,
                lift_px=132,
            )
        else:
            has_lt, caption_lift_px = (False, 0)

        # Milestone A3: Automatic Spoken-Name -> Live Tracked Tag Binding ("Named = Tagged On Screen")
        is_fullscreen_card = beat_role in ("paradox_hook", "stats_proof", "debate_cta", "stats_proof_outro") or backdrop_dim_opacity >= 0.70
        spoken_tags: List[Dict[str, Any]] = []
        if not is_fullscreen_card and dense_idx is not None:
            spoken_tags = bind_spoken_player_tags(
                narration_text=narr,
                audio_duration_sec=aud_sec,
                seg_frames=seg_frames,
                fps=float(fps),
                dense_idx=dense_idx,
                home_team_short=str(meta["home_team"]["short"]),
                playback_speed=video_speed,
                source_start_frame=source_start_frame,
                resume_start_frame=resume_start_frame,
                freeze_frames=freeze_frames + rewind_flash_frames,
                freeze_frame_idx=freeze_frame_idx,
                pre_roll_frames=pre_roll_frames,
                pre_roll_speed=pre_roll_speed,
                resume_slowmo_sec=resume_slowmo_sec,
                resume_slowmo_speed=resume_slowmo_speed,
                resume_normal_speed=resume_normal_speed,
            )
            spoken_bound_total += len(spoken_tags)
            spoken_expected_total += len(spoken_tags)

        # Milestone F1: Build pulsing red turnover marker on TURNOVER_LOST payoff beats (~11:44-11:46)
        turnover_marker: Optional[Dict[str, Any]] = None
        if beat_role == "unfrozen_payoff" and str(focus.get("verified_outcome") or "").upper() == "TURNOVER_LOST":
            to_kf = _find_nearest_keyframe(keyframes, anchor_abs_sec + 6.0)
            b_nxy = (to_kf or {}).get("ball_norm_xy")
            if b_nxy is not None:
                txp, typ = _cover_pct(float(b_nxy[0]) * src_w, float(b_nxy[1]) * src_h, src_w, src_h)
            elif spotlight_actors:
                txp, typ = float(spotlight_actors[0]["xPct"]), float(spotlight_actors[0]["yPct"])
            else:
                txp, typ = 55.0, 32.0
            t_start_m = max(0, min(seg_frames - 45, int(round(seg_frames * 0.55))))
            t_end_m = min(seg_frames - 1, t_start_m + int(round(2.4 * fps)))
            turnover_marker = {
                "xPct": round(_clamp(txp, 8.0, 92.0), 2),
                "yPct": round(_clamp(typ, 12.0, MAX_ZONE_LABEL_Y_PCT), 2),
                "label": "TURNOVER",
                "startFrame": t_start_m,
                "endFrame": t_end_m,
            }

        # Milestone F1/Pacing: Cap any freeze beat with < 2 progressive visual reveals to <= 7.5s
        # (ONLY when `resume_frames > 0`, so we never leave a tail past freeze without an extracted `.mp4`!)
        if freeze_frames > int(round(7.5 * fps)) and resume_frames > 0:
            prog_cnt = count_progressive_visual_reveals({
                "lightBeams": light_beams,
                "structureGeometry": structure_geometry,
                "passNetwork": pass_network,
                "ghostSimulation": ghost_sim,
            })
            if prog_cnt < 2:
                logger.warning("[Pacing] %s has only %d progressive reveals -> capping freeze to 7.5s", bid, prog_cnt)
                freeze_frames = int(round(7.5 * fps))

        # Safety assertion: never emit a non-zero tail past freeze without a real extracted video file
        if extract_media and (pre_roll_frames + rewind_flash_frames + freeze_frames) < seg_frames and not is_fullscreen_card:
            if not (assets_clips / clip_name).is_file():
                preflight_issues.append(f"{bid}: missing resume clip {clip_name} for frames [{pre_roll_frames + rewind_flash_frames + freeze_frames}..{seg_frames}]")

        director_data: Dict[str, Any] = {
            "beatId": bid,
            "beatRole": beat_role or None,
            "beatIndex": idx,
            "totalBeats": total_beats,
            "title": str(beat.get("title", "")),
            "clock": clock,
            "narrationText": narr,
            "verifiedOutcome": focus.get("verified_outcome"),
            "playbackMode": mode,
            "statBacking": str(beat.get("stat_backing", "")),
            "preRollVideoUrl": pre_roll_url,
            "videoUrl": f"{asset_base_url}/clips/{clip_name}",
            "freezeFrameUrl": freeze_url,
            "preRollFrames": int(pre_roll_frames),
            "rewindFlashFrames": int(rewind_flash_frames),
            "freezeFrames": int(freeze_frames),
            "resumeFrames": int(resume_frames),
            "durationInFrames": seg_frames,
            "audioUrl": f"{asset_base_url}/audio/director_v2/{audio_name}",
            "visualLayers": layers,
            "revealSchedule": list(beat.get("reveal_schedule") or []),
            "chapterBannerPosition": "top-center",
            "chapterBannerDurationSec": 2.5,
            "captionBottomOffsetPx": int(caption_lift_px if has_lt else 0),
            "backdropDimOpacity": round(float(backdrop_dim_opacity), 3),
            "chapterTimeline": chapter_timeline,
            "zoomTarget": zoom_target,
            "spotlightActors": spotlight_actors,
            "spokenTags": spoken_tags,
            "turnoverMarker": turnover_marker,
            "pressZone": press_zone,
            "passNetwork": pass_network,
            "ghostSimulation": ghost_sim,
            "statAndMapCard": stat_card,
            "spotlightLoupe": spotlight_loupe,
            "structureGeometry": structure_geometry,
            "lightBeams": light_beams,
            "paradoxHookIntro": paradox_hook_intro,
            "statsProofCard": stats_proof_card,
        }

        # Milestone R1: Automated <= 10px freeze-frame foot alignment & 0-REF verification
        if dense_idx is not None:
            align_rep = verify_freeze_foot_alignment(director_data, dense_idx, max_error_px=10.0)
            if align_rep.get("checked"):
                max_freeze_alignment_err_px = max(max_freeze_alignment_err_px, float(align_rep.get("max_error_px", 0.0)))
                ref_overlay_violations += int(align_rep.get("ref_hits", 0))
                if not align_rep.get("passed"):
                    freeze_alignment_violations += len(align_rep.get("violations") or [])
                    preflight_issues.extend(f"{bid}: {v}" for v in (align_rep.get("violations") or []))

        segments.append({
            "id": bid,
            "type": "clip",
            "url": f"{asset_base_url}/clips/{clip_name}",
            "videoUrl": f"{asset_base_url}/clips/{clip_name}",
            "startTime": round(timeline_cursor_sec, 4),
            "duration": round(seg_sec_exact, 4),
            "durationInFrames": seg_frames,
            "duration_frames": seg_frames,
            "freeze_frames": freeze_frames,
            "freezeFrames": freeze_frames,
            "title": str(beat.get("title", "")),
            "director_mode": True,
            "director_data": director_data,
        })
        sub_meta.append({
            "narration_text": narr,
            "timeline_start_sec": timeline_cursor_sec,
            "audio_duration_sec": aud_sec,
        })
        timeline_cursor_sec += seg_sec_exact

    # Milestone R3: Merge adjacent `stats_proof` + `debate_cta` into ONE seamless full-screen StatsProofCard segment
    # (zero raw-footage flash frames between Proof & Binary Debate Outro!)
    merged_segments: List[Dict[str, Any]] = []
    si_m = 0
    while si_m < len(segments):
        cur_seg = segments[si_m]
        cur_dd = cur_seg.get("director_data") or {}
        if (
            si_m + 1 < len(segments)
            and str(cur_dd.get("beatRole") or "") == "stats_proof"
            and str((segments[si_m + 1].get("director_data") or {}).get("beatRole") or "") == "debate_cta"
            and cur_dd.get("statsProofCard")
        ):
            nxt_seg = segments[si_m + 1]
            nxt_dd = nxt_seg.get("director_data") or {}
            proof_f = int(cur_dd["durationInFrames"])
            cta_f = int(nxt_dd["durationInFrames"])
            total_f = proof_f + cta_f
            total_dur_s = round(total_f / float(fps), 4)

            spc_merged = dict(cur_dd["statsProofCard"])
            spc_merged["seamlessEdge"] = True
            spc_merged["debatePhase"] = {
                "startFrame": proof_f,
                "title": "THE TACTICAL VERDICT",
                "question": str(nxt_dd.get("narrationText") or ""),
                "subtitle": "JOIN THE DEBATE",
            }
            audio_tracks = []
            if cur_dd.get("audioUrl"):
                audio_tracks.append({"audioUrl": cur_dd["audioUrl"], "startFrame": 0})
            if nxt_dd.get("audioUrl"):
                audio_tracks.append({"audioUrl": nxt_dd["audioUrl"], "startFrame": proof_f})

            cur_dd_new = dict(cur_dd)
            cur_dd_new["beatRole"] = "stats_proof_outro"
            cur_dd_new["title"] = "Full-Match Proof & Tactical Verdict"
            cur_dd_new["durationInFrames"] = total_f
            cur_dd_new["resumeFrames"] = total_f
            cur_dd_new["statsProofCard"] = spc_merged
            cur_dd_new["audioTracks"] = audio_tracks
            cur_dd_new["backdropDimOpacity"] = max(0.86, float(cur_dd.get("backdropDimOpacity", 0.86) or 0.86))
            cur_dd_new["captionBottomOffsetPx"] = 0

            merged_seg = dict(cur_seg)
            merged_seg["id"] = f"{cur_seg['id']}_and_{nxt_seg['id']}"
            merged_seg["duration"] = total_dur_s
            merged_seg["durationInFrames"] = total_f
            merged_seg["duration_frames"] = total_f
            merged_seg["director_data"] = cur_dd_new
            merged_segments.append(merged_seg)
            si_m += 2
        else:
            if cur_dd.get("statsProofCard"):
                cur_dd["statsProofCard"] = {**cur_dd["statsProofCard"], "seamlessEdge": True}
            merged_segments.append(cur_seg)
            si_m += 1
    segments = merged_segments
    total_merged = len(segments)
    for new_idx, seg_item in enumerate(segments, 1):
        seg_item["director_data"]["beatIndex"] = new_idx
        seg_item["director_data"]["totalBeats"] = total_merged

    # Milestone R2/R3: Verify strict non-spoiling 4-beat chronology + zero outro flash frames
    for si in range(len(segments) - 1):
        d0 = segments[si].get("director_data") or {}
        d1 = segments[si + 1].get("director_data") or {}
        r0, r1 = str(d0.get("beatRole") or ""), str(d1.get("beatRole") or "")
        ct0, ct1 = d0.get("chapterTimeline") or {}, d1.get("chapterTimeline") or {}
        if r0 == "loupe_motion" and r1 == "causal_freeze":
            if ct1.get("freezeFrame") is None or int(ct0.get("sourceEndFrame", -1)) != int(ct1["freezeFrame"]):
                spoiling_4beat_violations += 1
                preflight_issues.append(
                    f"{d0.get('beatId')}->{d1.get('beatId')}: Beat B end {ct0.get('sourceEndFrame')} != Beat C freeze {ct1.get('freezeFrame')}"
                )
        if r0 == "causal_freeze" and r1 == "unfrozen_payoff":
            if ct0.get("freezeFrame") is None or int(ct1.get("sourceStartFrame", -1)) != int(ct0["freezeFrame"]) + 1:
                spoiling_4beat_violations += 1
                preflight_issues.append(
                    f"{d0.get('beatId')}->{d1.get('beatId')}: Beat D start {ct1.get('sourceStartFrame')} != Beat C freeze+1 {int(ct0.get('freezeFrame') or 0) + 1}"
                )
        if r0 == "stats_proof" and r1 == "debate_cta":
            outro_flash_violations += 1
            preflight_issues.append("Unmerged stats_proof -> debate_cta risks raw-footage flash frame")

    subtitles = _build_subtitles_from_beats(sub_meta, highlight_vocab)

    payload = {
        "title": str(storyboard.get("headline", "TACTICAL BREAKDOWN")),
        "homeTeam": str(meta["home_team"]["name"]),
        "awayTeam": str(meta["away_team"]["name"]),
        "score": "LIVE",
        "segments": segments,
        "subtitles": subtitles,
        "durationInSeconds": round(timeline_cursor_sec, 2),
        "compositionId": "TacticalMasterclass",
        "metadata": {
            "engine": "director_b5_v2",
            "storyboard_path": str(sb_path),
            "director_mode": str(storyboard.get("source", "offline_tifo_director")),
            "raw_video_path": str(raw_video_path),
            "beats_count": len(segments),
            "total_duration_sec": round(timeline_cursor_sec, 2),
            "chronological_violations": int(chronological_violations),
            "backward_pass_lanes": int(backward_pass_lanes),
            "max_post_whatif_sec": round(float(max_post_whatif_sec), 3),
            "freeze_alignment_violations": int(freeze_alignment_violations),
            "ref_overlay_violations": int(ref_overlay_violations),
            "max_freeze_alignment_err_px": round(float(max_freeze_alignment_err_px), 2),
            "spoiling_4beat_violations": int(spoiling_4beat_violations),
            "pocket_caption_collisions": int(pocket_caption_collisions),
            "zone_badge_y_violations": int(zone_badge_y_violations),
            "ref_connector_violations": int(ref_connector_violations),
            "spoken_tags_bound": int(spoken_bound_total),
            "complexity_budget_violations": int(complexity_budget_violations),
            "outro_flash_violations": int(outro_flash_violations),
            "preflight_issues": preflight_issues,
        },
    }

    out_json = run_dir / "remotion_director_v2_payload.json"
    pacing_audit = compute_pacing_audit(payload, fps=float(fps))
    payload["metadata"]["pacing_audit"] = pacing_audit
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(
        "[Pacing] total=%.2fs | moving=%.1f%% (%.2fs) | frozen=%.1f%% (%.2fs) | max_freeze=%.2fs | intro=%.2fs | outro=%.2fs | gate=%s",
        pacing_audit["total_duration_sec"],
        pacing_audit["moving_pct"],
        pacing_audit["moving_duration_sec"],
        pacing_audit["frozen_pct"],
        pacing_audit["frozen_duration_sec"],
        pacing_audit["max_single_freeze_sec"],
        pacing_audit["intro_duration_sec"],
        pacing_audit["outro_duration_sec"],
        pacing_audit["passed_pacing_gate"],
    )
    logger.info(
        "[B5] Saved %s (%d beats, %.2fs, %d captions, preflight_issues=%d)",
        out_json,
        len(segments),
        timeline_cursor_sec,
        len(subtitles),
        len(preflight_issues),
    )
    return payload
