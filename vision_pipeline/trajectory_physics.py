"""
Milestone R1: Pixel-Exact Freeze Grounding & Human-Physics Kinematic Tracking (`vision_pipeline/trajectory_physics.py`).

Fixes two broadcast overlay failure modes:
  1. Misaligned rings on empty grass during static freezes (caused by pulling coordinates from
     coarse 1Hz `keyframes_1hz` snapshots 15-90 frames away from freeze frame `F` or including `REF`).
  2. Drifting / stranded motion spotlight loupes (caused by clamping ended/occluded tracks to their
     last known pixel coordinate without physics smoothing or visibility fade-out).

Provides:
  - `load_dense_frame_index()`: dense per-frame non-REF detections from `pass12_cache.pkl`.
  - `smooth_track_kinematics_kalman_sg()`: Constant-Velocity 2D Kalman Filter + Savitzky-Golay
    smoother with physical velocity clamping + 6-frame graceful track-loss/edge fade-out (`visibility`).
  - `sample_composition_trajectory()`: maps every Remotion composition frame to its exact native
    source frame (`round(t_sec * native_fps)`) returning `(trajectory, visibility)`.
  - `snap_freeze_frame_players()`: exact frame-`F` (`±1f` max) non-REF foot coordinate snap.
  - `verify_freeze_foot_alignment()`: automated `<= 10px` foot alignment & `0` REF auditor.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.signal import savgol_filter

from vision_pipeline.timeline_to_remotion_adapter import (
    REMOTION_H,
    REMOTION_W,
    map_point_to_remotion_cover,
)

logger = logging.getLogger("vision_pipeline.trajectory_physics")


def is_referee_role(team: Any, role: Any = "") -> bool:
    t = str(team or "").strip().upper()
    r = str(role or "").strip().upper()
    return t in ("REF", "REFEREE", "OFFICIAL", "") or r in ("REF", "REFEREE", "OFFICIAL")


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(v)))


def _foot_xy_from_bbox(bbox: List[float]) -> Tuple[float, float]:
    return 0.5 * (float(bbox[0]) + float(bbox[2])), float(bbox[3])


def map_native_to_cover_pct(
    x: float,
    y: float,
    src_w: int,
    src_h: int,
    out_w: int = REMOTION_W,
    out_h: int = REMOTION_H,
) -> Tuple[float, float]:
    cx, cy = map_point_to_remotion_cover(x, y, src_w, src_h, out_w, out_h)
    return (
        round(_clamp(100.0 * cx / float(out_w), 0.0, 100.0), 2),
        round(_clamp(100.0 * cy / float(out_h), 0.0, 100.0), 2),
    )


def map_cover_pct_to_native(
    x_pct: float,
    y_pct: float,
    src_w: int,
    src_h: int,
    out_w: int = REMOTION_W,
    out_h: int = REMOTION_H,
) -> Tuple[float, float]:
    """Exact inverse of `map_point_to_remotion_cover` for pixel-accurate alignment auditing."""
    scale = max(float(out_w) / max(1.0, float(src_w)), float(out_h) / max(1.0, float(src_h)))
    scaled_w = float(src_w) * scale
    scaled_h = float(src_h) * scale
    crop_x = (scaled_w - float(out_w)) * 0.5
    crop_y = (scaled_h - float(out_h)) * 0.5
    cx = (float(x_pct) * 0.01) * float(out_w)
    cy = (float(y_pct) * 0.01) * float(out_h)
    return (cx + crop_x) / scale, (cy + crop_y) / scale


@dataclass
class DenseFrameIndex:
    """Per-frame native detection index built from `pass12_cache.pkl` (zero REF leaks)."""

    fps: float
    src_w: int
    src_h: int
    tracks_by_tid: Dict[int, Dict[int, Tuple[float, float, List[float]]]] = field(default_factory=dict)
    frames_by_idx: Dict[int, List[Dict[str, Any]]] = field(default_factory=dict)
    ref_frames_by_idx: Dict[int, List[Tuple[float, float]]] = field(default_factory=dict)
    track_meta: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    _smoothed_cache: Dict[Tuple[int, int, int], Dict[int, Tuple[float, float, float]]] = field(default_factory=dict)

    def get_smoothed_track(
        self,
        tid: int,
        start_f: int,
        end_f: int,
        max_speed_px_per_frame: float = 32.0,
        max_gap_frames: int = 6,
        fade_frames: int = 6,
    ) -> Dict[int, Tuple[float, float, float]]:
        key = (int(tid), int(start_f), int(end_f))
        if key not in self._smoothed_cache:
            raw_map = self.tracks_by_tid.get(int(tid)) or {}
            raw_xy = {f: (xy[0], xy[1]) for f, xy in raw_map.items()}
            self._smoothed_cache[key] = smooth_track_kinematics_kalman_sg(
                raw_frame_xy=raw_xy,
                start_src_f=int(start_f),
                end_src_f=int(end_f),
                max_speed_px_per_frame=max_speed_px_per_frame,
                max_gap_frames=max_gap_frames,
                src_w=self.src_w,
                src_h=self.src_h,
                fade_frames=fade_frames,
            )
        return self._smoothed_cache[key]


def load_dense_frame_index(
    run_dir: Path,
    timeline: Dict[str, Any],
    fps: float = 30.0,
    src_w: int = 1920,
    src_h: int = 1040,
) -> Optional[DenseFrameIndex]:
    """
    Reconstructs exact per-frame player foot detections from `pass12_cache.pkl` +
    `tracking_report.json` + resolved `tactical_timeline.json` track identities.
    Strictly separates `REF` tracks out of all player frames.
    """
    run_dir = Path(run_dir)
    cache_path = run_dir / "pass12_cache.pkl"
    report_path = run_dir / "tracking_report.json"
    if not (cache_path.is_file() and report_path.is_file()):
        return None

    try:
        from vision_pipeline.pass3_identity_solver import _reconstruct_v12_tracks
    except Exception as exc:
        logger.warning("[R1] Unable to import _reconstruct_v12_tracks: %s", exc)
        return None

    report = json.loads(report_path.read_text(encoding="utf-8"))
    meta = timeline.get("metadata") or {}
    home_short = str((meta.get("home_team") or {}).get("short") or report.get("home_short") or "BAR")
    away_short = str((meta.get("away_team") or {}).get("short") or report.get("away_short") or "REA")

    # Collect resolved identities from keyframes_1hz
    id_by_tid: Dict[int, Dict[str, Any]] = {}
    for kf in (timeline.get("keyframes_1hz") or []):
        for p in (kf.get("players") or []):
            tid = int(p["track_id"])
            if tid not in id_by_tid or (p.get("name") and not id_by_tid[tid].get("name")):
                id_by_tid[tid] = {
                    "name": p.get("name"),
                    "shirt_no": p.get("shirt_no"),
                    "tier": p.get("tier", "UNKNOWN"),
                    "tts_label": p.get("tts_label"),
                    "team": p.get("team"),
                    "is_gk": bool(p.get("is_gk")),
                }

    st_h, st_r, _ = _reconstruct_v12_tracks(cache_path, report, home_short, away_short)
    idx = DenseFrameIndex(fps=float(fps), src_w=int(src_w), src_h=int(src_h))
    frames_map: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    ref_map: Dict[int, List[Tuple[float, float]]] = defaultdict(list)

    for stid_raw, hist in st_h.items():
        stid = int(stid_raw)
        role_str = str(st_r.get(stid_raw, st_r.get(stid, "")) or "").upper()
        id_info = id_by_tid.get(stid, {})
        is_gk = role_str.startswith("GK_") or bool(id_info.get("is_gk"))
        if role_str.startswith("GK_"):
            team_clean = role_str.split("_", 1)[1]
        elif role_str in (home_short.upper(), away_short.upper()):
            team_clean = role_str
        else:
            team_clean = str(id_info.get("team") or role_str or "").upper()

        is_ref = is_referee_role(team_clean, role_str)
        idx.track_meta[stid] = {
            "track_id": stid,
            "role": role_str,
            "team": "REF" if is_ref else team_clean,
            "is_gk": is_gk,
            "is_ref": is_ref,
            "name": None if is_ref else id_info.get("name"),
            "shirt_no": None if is_ref else id_info.get("shirt_no"),
            "tier": "REF" if is_ref else str(id_info.get("tier") or "UNKNOWN"),
            "tts_label": None if is_ref else id_info.get("tts_label"),
        }

        if is_ref:
            for f_i, bbox, _kb in hist:
                fx, fy = _foot_xy_from_bbox(bbox)
                ref_map[int(f_i)].append((fx, fy))
            continue

        t_dict: Dict[int, Tuple[float, float, List[float]]] = {}
        for f_i, bbox, _kb in hist:
            fi = int(f_i)
            b_list = [float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])]
            fx, fy = _foot_xy_from_bbox(b_list)
            t_dict[fi] = (fx, fy, b_list)
            nx = round(_clamp(fx / max(1.0, float(src_w)), 0.0, 1.0), 4)
            ny = round(_clamp(fy / max(1.0, float(src_h)), 0.0, 1.0), 4)
            xp, yp = map_native_to_cover_pct(fx, fy, src_w, src_h)
            frames_map[fi].append({
                "track_id": stid,
                "team": team_clean,
                "role": role_str,
                "is_gk": is_gk,
                "name": id_info.get("name"),
                "shirt_no": id_info.get("shirt_no"),
                "tier": str(id_info.get("tier") or "UNKNOWN"),
                "tts_label": id_info.get("tts_label"),
                "bbox": b_list,
                "foot_xy": [round(fx, 1), round(fy, 1)],
                "norm_xy": [nx, ny],
                "cover_pct": [xp, yp],
            })
        if t_dict:
            idx.tracks_by_tid[stid] = t_dict

    idx.frames_by_idx = dict(frames_map)
    idx.ref_frames_by_idx = dict(ref_map)
    logger.info(
        "[R1 Physics] Indexed %d non-REF tracks across %d dense frames (excluded %d REF frames)",
        len(idx.tracks_by_tid),
        len(idx.frames_by_idx),
        len(idx.ref_frames_by_idx),
    )
    return idx


def smooth_track_kinematics_kalman_sg(
    raw_frame_xy: Dict[int, Tuple[float, float]],
    start_src_f: int,
    end_src_f: int,
    max_speed_px_per_frame: float = 32.0,
    max_gap_frames: int = 6,
    sg_window: int = 7,
    sg_poly: int = 2,
    src_w: int = 1920,
    src_h: int = 1040,
    fade_frames: int = 6,
    edge_margin_pct: float = 3.0,
) -> Dict[int, Tuple[float, float, float]]:
    """
    Runs a 2D Constant-Velocity Kalman Filter with physical velocity clamping followed by
    Savitzky-Golay smoothing over native frames `[start_src_f .. end_src_f]`.

    Returns `{src_frame: (x_px, y_px, visibility)}` where:
      - `visibility` is strictly `0.0` whenever nearest real detection gap `> max_gap_frames`
        (default 6 frames) OR cover coordinate hits frame edge (`xPct < 3%` or `xPct > 97%`).
      - Transitions smoothly over `fade_frames` (default 6 frames) on track loss / edge exit.
    """
    f0 = int(start_src_f)
    f1 = max(f0, int(end_src_f))
    n_total = f1 - f0 + 1
    if not raw_frame_xy:
        return {f0 + i: (src_w * 0.5, src_h * 0.5, 0.0) for i in range(n_total)}

    det_frames = sorted(int(k) for k in raw_frame_xy.keys())
    det_arr = np.asarray(det_frames, dtype=np.int64)

    # Nearest real detection distance for every frame in [f0 .. f1]
    query_f = np.arange(f0, f1 + 1, dtype=np.int64)
    ins = np.searchsorted(det_arr, query_f)
    nearest_gap = np.full(n_total, 999999, dtype=np.int64)
    has_right = ins < len(det_arr)
    has_left = ins > 0
    nearest_gap[has_right] = np.minimum(nearest_gap[has_right], np.abs(det_arr[ins[has_right]] - query_f[has_right]))
    nearest_gap[has_left] = np.minimum(nearest_gap[has_left], np.abs(query_f[has_left] - det_arr[ins[has_left] - 1]))

    # 1) Constant-Velocity 2D Kalman Filter: state x = [px, py, vx, vy]^T
    F = np.array([
        [1.0, 0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0, 1.0],
        [0.0, 0.0, 0.94, 0.0],  # mild velocity damping prevents runaway coasting across gaps
        [0.0, 0.0, 0.0, 0.94],
    ], dtype=np.float64)
    H = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
    ], dtype=np.float64)
    Q = np.diag([2.5, 2.5, 6.0, 6.0])
    R = np.diag([16.0, 16.0])
    I4 = np.eye(4, dtype=np.float64)

    # Initialize state from first detection at or nearest to f0
    first_idx = int(np.argmin(np.abs(det_arr - f0)))
    init_xy = raw_frame_xy[int(det_arr[first_idx])]
    x_state = np.array([float(init_xy[0]), float(init_xy[1]), 0.0, 0.0], dtype=np.float64)
    P = np.diag([25.0, 25.0, 25.0, 25.0])

    xs = np.zeros(n_total, dtype=np.float64)
    ys = np.zeros(n_total, dtype=np.float64)
    was_visible = False

    for i in range(n_total):
        fi = f0 + i
        # Predict step with velocity clamping
        x_state = F @ x_state
        v_norm = math.hypot(float(x_state[2]), float(x_state[3]))
        if v_norm > float(max_speed_px_per_frame):
            scale_v = float(max_speed_px_per_frame) / v_norm
            x_state[2] *= scale_v
            x_state[3] *= scale_v
        P = F @ P @ F.T + Q

        if fi in raw_frame_xy:
            zx, zy = float(raw_frame_xy[fi][0]), float(raw_frame_xy[fi][1])
            z = np.array([zx, zy], dtype=np.float64)
            # Re-seed cleanly if re-acquiring after an extended dropout (> max_gap_frames)
            if not was_visible or (i > 0 and nearest_gap[i - 1] > max_gap_frames):
                x_state = np.array([zx, zy, 0.0, 0.0], dtype=np.float64)
                P = np.diag([16.0, 16.0, 16.0, 16.0])
            else:
                # Reject impossible single-frame teleport spikes (> 3.2 * max_speed_px_per_frame)
                innov = z - (H @ x_state)
                if float(np.linalg.norm(innov)) <= float(max_speed_px_per_frame) * 3.2:
                    S = H @ P @ H.T + R
                    K = P @ H.T @ np.linalg.inv(S)
                    x_state = x_state + K @ innov
                    P = (I4 - K @ H) @ P
                    # Clamp post-update velocity too
                    vn2 = math.hypot(float(x_state[2]), float(x_state[3]))
                    if vn2 > float(max_speed_px_per_frame):
                        x_state[2] *= float(max_speed_px_per_frame) / vn2
                        x_state[3] *= float(max_speed_px_per_frame) / vn2
            was_visible = True

        xs[i] = float(_clamp(x_state[0], 0.0, float(src_w)))
        ys[i] = float(_clamp(x_state[1], 0.0, float(src_h)))

    # 2) Compute core visibility mask: real detection within <= max_gap_frames AND away from frame edges
    core_vis = np.zeros(n_total, dtype=bool)
    for i in range(n_total):
        if nearest_gap[i] <= int(max_gap_frames):
            xp, _yp = map_native_to_cover_pct(xs[i], ys[i], src_w, src_h)
            if float(edge_margin_pct) <= xp <= (100.0 - float(edge_margin_pct)):
                core_vis[i] = True

    # 3) Savitzky-Golay smoothing across each contiguous visible segment (silky operator glide)
    win = int(sg_window)
    if win % 2 == 0:
        win += 1
    i = 0
    while i < n_total:
        if not core_vis[i]:
            i += 1
            continue
        j = i
        while j < n_total and core_vis[j]:
            j += 1
        seg_len = j - i
        if seg_len >= 5:
            eff_w = min(win, seg_len if seg_len % 2 == 1 else seg_len - 1)
            eff_p = min(int(sg_poly), eff_w - 1)
            if eff_w >= 3 and eff_p >= 1:
                xs[i:j] = np.clip(savgol_filter(xs[i:j], eff_w, eff_p), 0.0, float(src_w))
                ys[i:j] = np.clip(savgol_filter(ys[i:j], eff_w, eff_p), 0.0, float(src_h))
        i = j

    # 4) Graceful 6-frame fade-out / fade-in at track-loss & edge boundaries:
    #    - Strictly 0.0 whenever core_vis is False (gap > max_gap_frames or edge exit)!
    #    - Smooth linear ramp over the final `fade_frames` visible frames before an exit (and first on re-entry).
    vis = np.zeros(n_total, dtype=np.float64)
    ff = max(1, int(fade_frames))
    i = 0
    while i < n_total:
        if not core_vis[i]:
            i += 1
            continue
        j = i
        while j < n_total and core_vis[j]:
            j += 1
        vis[i:j] = 1.0
        # Fade in only if preceded by a dropout gap inside [f0..f1]
        if i > 0:
            for k in range(min(ff, j - i)):
                vis[i + k] = min(vis[i + k], float(k + 1) / float(ff + 1))
        # Fade out smoothly before track loss / edge exit
        if j < n_total:
            for k in range(min(ff, j - i)):
                vis[j - 1 - k] = min(vis[j - 1 - k], float(k + 1) / float(ff + 1))
        i = j

    return {
        f0 + k: (round(float(xs[k]), 2), round(float(ys[k]), 2), round(float(vis[k]), 3))
        for k in range(n_total)
    }


def sample_composition_trajectory(
    dense_idx: DenseFrameIndex,
    tid: int,
    fallback_xy_pct: Tuple[float, float],
    seg_frames: int,
    fps: float,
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
    max_gap_frames: int = 6,
    fade_frames: int = 6,
) -> Tuple[List[List[float]], List[float]]:
    """
    Maps every Remotion composition frame `0 .. seg_frames-1` to its exact native source
    frame `src_frame = round(t_sec * native_fps)` and samples the Kalman+SG smoothed
    cover coordinates `(xPct, yPct)` and `visibility` (`0.0..1.0`).
    """
    slow_out_f = int(round(max(0.0, float(resume_slowmo_sec)) * float(fps)))
    anchor_f = int(freeze_frame_idx if freeze_frame_idx is not None else resume_start_frame)

    # First map every composition frame -> exact native source frame index
    src_frames: List[int] = []
    for f_i in range(int(seg_frames)):
        if f_i < int(pre_roll_frames):
            sf = int(round(float(source_start_frame) + float(f_i) * float(pre_roll_speed)))
        elif f_i < int(pre_roll_frames) + int(freeze_frames):
            sf = anchor_f
        else:
            rf = f_i - (int(pre_roll_frames) + int(freeze_frames))
            if slow_out_f > 0:
                if rf < slow_out_f:
                    sf = int(round(float(resume_start_frame) + float(rf) * float(resume_slowmo_speed)))
                else:
                    slow_src = float(slow_out_f) * float(resume_slowmo_speed)
                    norm_src = float(rf - slow_out_f) * float(resume_normal_speed)
                    sf = int(round(float(resume_start_frame) + slow_src + norm_src))
            else:
                sf = int(round(float(resume_start_frame) + float(rf) * float(playback_speed)))
        src_frames.append(max(0, sf))

    if not src_frames:
        return [], []

    lo_f = max(0, min(src_frames) - 4)
    hi_f = max(src_frames) + 4
    smoothed = dense_idx.get_smoothed_track(
        tid=int(tid),
        start_f=lo_f,
        end_f=hi_f,
        max_gap_frames=max_gap_frames,
        fade_frames=fade_frames,
    )

    # Exact freeze-frame snap override if track exists directly on anchor_f ± 1
    freeze_snap_pct: Optional[Tuple[float, float]] = None
    t_raw = dense_idx.tracks_by_tid.get(int(tid)) or {}
    for df in (0, -1, 1):
        if (anchor_f + df) in t_raw:
            fx, fy, _bb = t_raw[anchor_f + df]
            freeze_snap_pct = map_native_to_cover_pct(fx, fy, dense_idx.src_w, dense_idx.src_h)
            break

    traj: List[List[float]] = []
    vis_list: List[float] = []
    for f_i, sf in enumerate(src_frames):
        in_freeze_slot = int(pre_roll_frames) <= f_i < int(pre_roll_frames) + int(freeze_frames)
        if in_freeze_slot and freeze_snap_pct is not None:
            traj.append([freeze_snap_pct[0], freeze_snap_pct[1]])
            vis_list.append(1.0)
            continue
        rec = smoothed.get(sf)
        if rec is None:
            traj.append([fallback_xy_pct[0], fallback_xy_pct[1]])
            vis_list.append(0.0)
        else:
            xp, yp = map_native_to_cover_pct(rec[0], rec[1], dense_idx.src_w, dense_idx.src_h)
            traj.append([xp, yp])
            vis_list.append(round(float(rec[2]), 3))

    return traj, vis_list


def snap_freeze_frame_players(
    dense_idx: DenseFrameIndex,
    freeze_frame: int,
    max_frame_delta: int = 1,
) -> List[Dict[str, Any]]:
    """
    Returns pixel-exact non-REF player detections anchored strictly to `freeze_frame`
    (searching `[0, -1, +1]` up to `max_frame_delta`, NEVER `> 1` frame away and NEVER `REF`).
    """
    f_idx = int(freeze_frame)
    deltas = [0]
    for d in range(1, max(1, int(max_frame_delta)) + 1):
        deltas.extend([-d, d])

    # Prefer the exact frame if populated; otherwise nearest ±1 strided frame
    for df in deltas:
        cand = dense_idx.frames_by_idx.get(f_idx + df)
        if cand:
            return [
                dict(p)
                for p in cand
                if not is_referee_role(p.get("team"), p.get("role"))
            ]
    return []


def verify_freeze_foot_alignment(
    director_data: Dict[str, Any],
    dense_idx: DenseFrameIndex,
    max_error_px: float = 10.0,
) -> Dict[str, Any]:
    """
    Automated pixel-alignment auditor for freeze frames:
      1. Verifies ZERO `REF` players appear in any ring, connector, pressing cage, or actor list.
      2. Verifies EVERY drawn player ring on freeze frame `F` lies within `<= max_error_px`
         (default `10.0 px`) of an actual non-REF player's bbox bottom-center on exact frame `F ± 1`.
    """
    ct = director_data.get("chapterTimeline") or {}
    freeze_f = ct.get("freezeFrame")
    fz_frames = int(director_data.get("freezeFrames", ct.get("freezeFrames", 0)) or 0)
    if freeze_f is None or fz_frames <= 0:
        return {"checked": False, "passed": True, "max_error_px": 0.0, "ref_hits": 0, "violations": []}

    snapped = snap_freeze_frame_players(dense_idx, int(freeze_f), max_frame_delta=1)
    if not snapped:
        return {"checked": True, "passed": True, "max_error_px": 0.0, "ref_hits": 0, "violations": []}

    non_ref_feet = [tuple(p["foot_xy"]) for p in snapped]
    ref_feet = list(dense_idx.ref_frames_by_idx.get(int(freeze_f), []))
    if not ref_feet:
        ref_feet = list(dense_idx.ref_frames_by_idx.get(int(freeze_f) - 1, [])) + list(dense_idx.ref_frames_by_idx.get(int(freeze_f) + 1, []))

    ring_points: List[Tuple[str, float, float, Optional[int]]] = []

    for i, a in enumerate(director_data.get("spotlightActors") or []):
        ring_points.append((f"spotlight[{i}]", float(a["xPct"]), float(a["yPct"]), a.get("trackId")))
    pz = director_data.get("pressZone")
    if pz:
        ring_points.append(("pressZone.carrier", float(pz["carrierXPct"]), float(pz["carrierYPct"]), None))
        for i, d in enumerate(pz.get("defenders") or []):
            ring_points.append((f"pressZone.def[{i}]", float(d["xPct"]), float(d["yPct"]), d.get("trackId")))
    pn = director_data.get("passNetwork")
    if pn:
        c = pn.get("carrier") or {}
        if "xPct" in c:
            ring_points.append(("passNetwork.carrier", float(c["xPct"]), float(c["yPct"]), None))
        for i, o in enumerate(pn.get("options") or []):
            ring_points.append((f"passNetwork.opt[{i}]", float(o["xPct"]), float(o["yPct"]), None))
    gh = director_data.get("ghostSimulation")
    if gh:
        d = gh.get("defender") or {}
        if "startXPct" in d:
            ring_points.append(("ghost.defenderStart", float(d["startXPct"]), float(d["startYPct"]), None))
    lb = director_data.get("lightBeams")
    if lb:
        for i, b in enumerate(lb.get("beams") or []):
            ring_points.append((f"lightBeam[{i}]", float(b["xPct"]), float(b["yPct"]), b.get("trackId")))
    sg = director_data.get("structureGeometry")
    if sg:
        for ci, cn in enumerate(sg.get("connectors") or []):
            for pi, pt in enumerate(cn.get("pointsPct") or []):
                ring_points.append((f"connector[{ci}][{pi}]", float(pt[0]), float(pt[1]), None))
        for ci, cg in enumerate(sg.get("pressingCages") or []):
            for pi, pt in enumerate(cg.get("polygonPct") or []):
                ring_points.append((f"pressingCage[{ci}][{pi}]", float(pt[0]), float(pt[1]), None))

    violations: List[str] = []
    ref_hits = 0
    worst_err = 0.0

    for tag, xp, yp, tid in ring_points:
        if tid is not None and dense_idx.track_meta.get(int(tid), {}).get("is_ref"):
            ref_hits += 1
            violations.append(f"{tag}: REF trackId={tid} leaked into overlay")
            continue
        nx, ny = map_cover_pct_to_native(xp, yp, dense_idx.src_w, dense_idx.src_h)
        min_d = min(math.hypot(nx - fx, ny - fy) for fx, fy in non_ref_feet)
        worst_err = max(worst_err, min_d)
        if min_d > float(max_error_px):
            # Check if it accidentally landed on a REF instead
            if ref_feet and min(math.hypot(nx - rx, ny - ry) for rx, ry in ref_feet) <= 10.0:
                ref_hits += 1
                violations.append(f"{tag}: ring landed directly on REF at ({nx:.1f},{ny:.1f})")
            else:
                violations.append(f"{tag}: foot alignment error {min_d:.1f}px > {max_error_px:.1f}px at F={freeze_f}")

    return {
        "checked": True,
        "passed": len(violations) == 0 and ref_hits == 0,
        "freeze_frame": int(freeze_f),
        "rings_checked": len(ring_points),
        "max_error_px": round(worst_err, 2),
        "ref_hits": ref_hits,
        "violations": violations,
    }
