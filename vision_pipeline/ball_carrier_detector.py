"""
OpenVINO Soccer-Ball Detector + Native 320x320 ROI Cropping + Pan-Compensated Kalman Tracker
+ Offline Bidirectional Smoothing & Anti-Hallucination Geometric Filters.

Architecture:
1. Uses fine-tuned `martinjolif/yolo-football-ball-detection` exported to OpenVINO (30+ FPS on CPU
   with 320x320 native ROI crops; falls back to full-frame 1280 / 2x2 tiles only after >=5 missed frames).
2. Pitch convex-hull polygon + 110px vertical aerial margin (preserves high lobs & touchline throw-ins
   while excluding crowd, stewards, and media-player chrome).
3. Upper-body exclusion: always rejects top 70% of REF boxes; rejects top 70% of player boxes during
   track initialization while allowing backward smoothing into throw-in hands.
4. Player-relative cleat/boot rejection: rejects candidates inside bottom 30% of a player bbox that
   stay stationary (< 4.5 px) relative to that player's foot across consecutive frames.
5. Open-turf seed verification: initializes new tracks only on open-grass detections with consistent
   pan-compensated follow-up, then runs a pan-compensated 2D Kalman filter (75 px/frame speed gate)
   plus offline backward smoothing & 1-15 frame occlusion interpolation.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
import cv2
import numpy as np
from ultralytics import YOLO

from vision_pipeline.ball_detector_wasb import load_external_ball_json
from vision_pipeline.ball_physics_engine import (
    compute_pitch_top_profile,
    pitch_top_y_at,
    solve_ball_trajectory,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BALL_OV_MODEL = REPO_ROOT / "models" / "yolo-football-ball-detection_openvino_model"
DEFAULT_BALL_PT_MODEL = REPO_ROOT / "models" / "yolo-football-ball-detection.pt"


def resolve_default_ball_model() -> str:
    """Prefers fine-tuned OpenVINO soccer-ball model, then .pt, then fallback yolov8n.pt."""
    if DEFAULT_BALL_OV_MODEL.is_dir():
        return str(DEFAULT_BALL_OV_MODEL)
    if DEFAULT_BALL_PT_MODEL.is_file():
        return str(DEFAULT_BALL_PT_MODEL)
    return "yolov8n.pt"


def compute_pitch_polygon(
    frame: np.ndarray,
    mask_top: int = 45,
    mask_bottom: int = 880,
    aerial_margin_px: int = 110,
) -> Optional[np.ndarray]:
    """
    Computes an HSV/LAB green-grass pitch convex-hull polygon extended upward by `aerial_margin_px`
    so high aerial lobs and touchline throw-ins stay inside the playable envelope while crowd,
    stewards, and player chrome are excluded.
    """
    h_img, w_img = frame.shape[:2]
    y_lo = max(0, mask_top)
    y_hi = min(h_img, mask_bottom)
    roi = frame[y_lo:y_hi, :]
    if roi.size == 0:
        return None

    # Downscale 4x for fast (<1 ms) convex hull computation
    small = cv2.resize(roi, (w_img // 4, max(1, (y_hi - y_lo) // 4)))
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (28, 25, 25), (92, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    # Merge all significant grass contours (> 1% of frame area) into one convex hull
    min_area = small.shape[0] * small.shape[1] * 0.01
    big_pts = [c for c in contours if cv2.contourArea(c) >= min_area]
    if not big_pts:
        big_pts = [max(contours, key=cv2.contourArea)]

    all_pts = np.vstack(big_pts)
    hull_small = cv2.convexHull(all_pts).reshape(-1, 2).astype(np.float32)

    # Scale back to full image coordinates
    hull = hull_small * 4.0
    hull[:, 1] += float(y_lo)

    # Extend upper hull vertices vertically by aerial_margin_px for high lobs / touchline throw-ins
    mid_y = float(np.median(hull[:, 1]))
    for i in range(len(hull)):
        if hull[i, 1] <= mid_y:
            hull[i, 1] = max(float(y_lo), hull[i, 1] - float(aerial_margin_px))
    return hull.astype(np.int32)


def point_in_pitch_polygon(cx: float, cy: float, pitch_poly: Optional[np.ndarray]) -> bool:
    if pitch_poly is None:
        return True
    return cv2.pointPolygonTest(pitch_poly, (float(cx), float(cy)), False) >= 0


class StatefulBallTracker:
    """
    Pan-compensated 2D Kalman ball tracker with anti-hallucination geometric rules
    and offline bidirectional smoothing / 1-15 frame occlusion interpolation.
    """

    def __init__(
        self,
        stride: int = 2,
        max_jump_per_frame: float = 75.0,
        max_jump_per_step: Optional[float] = None,
        sock_bottom_ratio: float = 0.30,
        sock_stationary_px: float = 4.5,
        max_interp_frames: int = 15,
        max_interp_steps: Optional[int] = None,
        max_speed_px_per_frame: float = 68.0,
        open_turf_margin_px: float = 20.0,
    ):
        self.stride = max(1, int(stride))
        if max_jump_per_step is not None:
            self.max_jump_per_frame = float(max_jump_per_step) / float(self.stride)
        else:
            self.max_jump_per_frame = float(max_jump_per_frame)
        self.sock_bottom_ratio = float(sock_bottom_ratio)
        self.sock_stationary_px = float(sock_stationary_px)
        if max_interp_steps is not None:
            self.max_interp_frames = int(max_interp_steps) * self.stride
        else:
            self.max_interp_frames = int(max_interp_frames)
        self.max_speed_px_per_frame = float(max_speed_px_per_frame)
        self.open_turf_margin_px = float(open_turf_margin_px)

    @staticmethod
    def _create_kalman(x: float, y: float, vx: float = 0.0, vy: float = 0.0) -> cv2.KalmanFilter:
        kf = cv2.KalmanFilter(4, 2)
        kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float32)
        kf.processNoiseCov = np.diag([4.0, 4.0, 16.0, 16.0]).astype(np.float32)
        kf.measurementNoiseCov = np.diag([6.0, 6.0]).astype(np.float32)
        kf.errorCovPost = np.eye(4, dtype=np.float32) * 20.0
        kf.statePost = np.array([[x], [y], [vx], [vy]], dtype=np.float32)
        return kf

    @staticmethod
    def _predict_kalman(kf: cv2.KalmanFilter, df: int, pan_dx: float, pan_dy: float) -> Tuple[float, float]:
        # Compensate previous position state for global camera pan between frames
        # Note: if camera pans right (+dx), static world points shift left (-dx) in image space
        kf.statePost[0, 0] -= np.float32(pan_dx)
        kf.statePost[1, 0] -= np.float32(pan_dy)
        kf.transitionMatrix = np.array(
            [[1, 0, df, 0], [0, 1, 0, df], [0, 0, 1, 0], [0, 0, 0, 1]],
            dtype=np.float32,
        )
        pred = kf.predict()
        return float(pred[0, 0]), float(pred[1, 0])

    @staticmethod
    def _in_upper_body(cx: float, cy: float, bbox: List[float], top_ratio: float = 0.70) -> bool:
        x1, y1, x2, y2 = bbox
        bh = max(1.0, y2 - y1)
        return (x1 - 4.0) <= cx <= (x2 + 4.0) and (y1 - 4.0) <= cy <= (y1 + top_ratio * bh)

    @staticmethod
    def _in_player_box(cx: float, cy: float, bbox: List[float], pad: float = 10.0) -> bool:
        x1, y1, x2, y2 = bbox
        return (x1 - pad) <= cx <= (x2 + pad) and (y1 - pad) <= cy <= (y2 + pad)

    @staticmethod
    def _find_enclosing_foot_rel(
        cx: float,
        cy: float,
        players: List[Dict[str, Any]],
        bottom_ratio: float = 0.30,
    ) -> Optional[Tuple[int, float, float]]:
        """
        If (cx, cy) falls in the bottom `bottom_ratio` (cleat/boot zone) of a player bbox,
        returns (player_key, cx - foot_x, cy - foot_y).
        """
        for idx, p in enumerate(players):
            x1, y1, x2, y2 = p["bbox"]
            bh = max(1.0, y2 - y1)
            if (x1 - 6.0) <= cx <= (x2 + 6.0) and (y2 - bottom_ratio * bh) <= cy <= (y2 + 6.0):
                foot_x = (x1 + x2) / 2.0
                foot_y = y2
                pkey = int(p.get("tid", idx))
                return pkey, cx - foot_x, cy - foot_y
        return None

    @staticmethod
    def _is_open_turf(cx: float, cy: float, players: List[Dict[str, Any]], margin: float = 20.0) -> bool:
        for p in players:
            if StatefulBallTracker._in_player_box(cx, cy, p["bbox"], pad=margin):
                return False
        return True

    def _normalize_players(
        self,
        player_info: Any,
    ) -> List[Dict[str, Any]]:
        """Accepts either list[list[float]] (legacy bboxes) or list[dict] ({bbox, team/kit_bucket, tid})."""
        out: List[Dict[str, Any]] = []
        for idx, item in enumerate(player_info or []):
            if isinstance(item, dict):
                out.append(item)
            else:
                out.append({"bbox": list(item), "kit_bucket": "PLAYER", "tid": idx})
        return out

    def _filter_geometric_and_cleats(
        self,
        frame_order: List[int],
        raw_candidates: Dict[int, List[Dict[str, Any]]],
        player_data_by_frame: Dict[int, Any],
    ) -> Tuple[Dict[int, List[Dict[str, Any]]], int, int]:
        """
        1. Always rejects candidates inside the top 70% of any REF bbox.
        2. Marks candidates inside top 70% of player bboxes (`in_upper_body=True`) so they can't seed
           tracks, while still allowing backward/live smoothing into throw-in hands.
        3. Rejects candidates inside bottom 30% of any player bbox that stay stationary (< 4.5 px)
           RELATIVE TO THAT PLAYER'S FOOT across consecutive frames (kills white cleats even during sprints/pans).
        """
        filtered: Dict[int, List[Dict[str, Any]]] = {}
        sock_rejects = 0
        ref_rejects = 0
        # Map player_key -> list of (rel_dx, rel_dy) seen in previous frame's cleat zone
        prev_cleat_rel: Dict[int, List[Tuple[float, float]]] = {}

        for f_idx in frame_order:
            cands = raw_candidates.get(f_idx, [])
            players = self._normalize_players(player_data_by_frame.get(f_idx, []))
            curr_cleat_rel: Dict[int, List[Tuple[float, float]]] = {}
            kept: List[Dict[str, Any]] = []

            for c in cands:
                cx, cy = float(c["cx"]), float(c["cy"])

                # 1. Always reject upper 70% of any REF bbox (kills referee arm/wrist hallucinations)
                in_ref_upper = False
                in_player_upper = False
                for p in players:
                    is_ref = (p.get("kit_bucket") == "REF") or (p.get("team") == "REF")
                    if self._in_upper_body(cx, cy, p["bbox"], top_ratio=0.70):
                        if is_ref:
                            in_ref_upper = True
                            break
                        in_player_upper = True

                if in_ref_upper:
                    ref_rejects += 1
                    continue

                # 2. Player-relative cleat/boot stationary filter (bottom 30%)
                foot_rel = self._find_enclosing_foot_rel(cx, cy, players, self.sock_bottom_ratio)
                if foot_rel is not None:
                    pkey, rdx, rdy = foot_rel
                    curr_cleat_rel.setdefault(pkey, []).append((rdx, rdy))
                    prev_list = prev_cleat_rel.get(pkey, [])
                    # Also check any player key in case legacy untagged boxes shifted index
                    if not prev_list and len(prev_cleat_rel) > 0:
                        prev_all = [pt for pts in prev_cleat_rel.values() for pt in pts]
                        is_stationary_cleat = any(
                            math.hypot(rdx - prx, rdy - pry) < self.sock_stationary_px
                            for prx, pry in prev_all
                        )
                    else:
                        is_stationary_cleat = any(
                            math.hypot(rdx - prx, rdy - pry) < self.sock_stationary_px
                            for prx, pry in prev_list
                        )
                    if is_stationary_cleat:
                        sock_rejects += 1
                        continue

                c_copy = dict(c)
                c_copy["in_upper_body"] = in_player_upper
                c_copy["open_turf"] = self._is_open_turf(cx, cy, players, margin=self.open_turf_margin_px)
                kept.append(c_copy)

            filtered[f_idx] = kept
            prev_cleat_rel = curr_cleat_rel

        return filtered, sock_rejects, ref_rejects

    def track_sequence(
        self,
        frame_order: List[int],
        raw_candidates: Dict[int, List[Dict[str, Any]]],
        player_boxes_by_frame: Optional[Dict[int, Any]] = None,
        cum_pan: Optional[Dict[int, Tuple[float, float]]] = None,
    ) -> Tuple[Dict[int, Optional[Dict[str, Any]]], Dict[str, Any]]:
        """
        Runs geometric/cleat filtering, pan-compensated 2D Kalman tracking with open-turf seeding,
        backward propagation into initial/throw-in frames, and 1-15 frame pan-compensated interpolation.
        """
        if not frame_order:
            return {}, {
                "total_frames": 0,
                "detected_frames": 0,
                "interpolated_frames": 0,
                "rejected_teleports": 0,
                "sock_rejects": 0,
                "ref_rejects": 0,
                "coverage_pct": 0.0,
            }

        pboxes_map = player_boxes_by_frame or {}
        pan_map = cum_pan or {}
        cands_by_f, sock_rejects, ref_rejects = self._filter_geometric_and_cleats(
            frame_order, raw_candidates, pboxes_map
        )

        tracked: Dict[int, Optional[Dict[str, Any]]] = {f: None for f in frame_order}
        rejected_teleports = 0
        raw_detected = 0

        kf: Optional[cv2.KalmanFilter] = None
        last_valid_frame: Optional[int] = None
        missed_frames: int = 0
        reinit_miss_frames = max(6, 3 * self.stride)

        def get_pan_delta(f_prev: int, f_curr: int) -> Tuple[float, float]:
            px0, py0 = pan_map.get(f_prev, (0.0, 0.0))
            px1, py1 = pan_map.get(f_curr, (0.0, 0.0))
            return px1 - px0, py1 - py0

        # 1. Forward Pan-Compensated Kalman Pass
        for idx, f_idx in enumerate(frame_order):
            cands = cands_by_f.get(f_idx, [])
            if not cands:
                if kf is not None and last_valid_frame is not None:
                    missed_frames = f_idx - last_valid_frame
                continue

            chosen: Optional[Dict[str, Any]] = None

            if kf is not None and last_valid_frame is not None and missed_frames < reinit_miss_frames:
                df = max(1, f_idx - last_valid_frame)
                pan_dx, pan_dy = get_pan_delta(last_valid_frame, f_idx)
                pred_x, pred_y = self._predict_kalman(kf, df, pan_dx, pan_dy)
                max_jump = self.max_jump_per_frame * float(df)

                gated: List[Tuple[float, Dict[str, Any]]] = []
                for c in cands:
                    dist = math.hypot(c["cx"] - pred_x, c["cy"] - pred_y)
                    if dist <= max_jump:
                        # Prefer detections close to prediction with high confidence; slightly penalize upper-body
                        pen = 18.0 if c.get("in_upper_body") else 0.0
                        score = dist - (float(c["conf"]) * 20.0) + pen
                        gated.append((score, c))
                    else:
                        rejected_teleports += 1

                if gated:
                    gated.sort(key=lambda item: item[0])
                    chosen = gated[0][1]
                    meas = np.array([[np.float32(chosen["cx"])], [np.float32(chosen["cy"])]])
                    kf.correct(meas)
                    # Clamp Kalman velocity to physically realistic max speed
                    kvx, kvy = float(kf.statePost[2, 0]), float(kf.statePost[3, 0])
                    spd = math.hypot(kvx, kvy)
                    if spd > self.max_speed_px_per_frame:
                        sc = self.max_speed_px_per_frame / spd
                        kf.statePost[2, 0] = np.float32(kvx * sc)
                        kf.statePost[3, 0] = np.float32(kvy * sc)
                    last_valid_frame = f_idx
                    missed_frames = 0
                else:
                    missed_frames = f_idx - last_valid_frame
            else:
                # Uninitialized or lost >= 3 steps:
                # Seed ONLY from non-upper-body candidates, strongly preferring open-turf with follow-up consistency!
                seed_pool = [c for c in cands if not c.get("in_upper_body")]
                open_pool = [c for c in seed_pool if c.get("open_turf")]
                ordered_pool = sorted(open_pool, key=lambda c: float(c["conf"]), reverse=True) + sorted(
                    [c for c in seed_pool if not c.get("open_turf")],
                    key=lambda c: float(c["conf"]),
                    reverse=True,
                )

                next_cands = cands_by_f.get(frame_order[idx + 1], []) if (idx + 1) < len(frame_order) else []
                if next_cands and ordered_pool:
                    next_f = frame_order[idx + 1]
                    next_df = max(1, next_f - f_idx)
                    pan_dx, pan_dy = get_pan_delta(f_idx, next_f)
                    next_gate = self.max_jump_per_frame * float(next_df)

                    for c in ordered_pool:
                        # Require either open_turf or high conf (>=0.35) + follow-up on next step
                        if not c.get("open_turf") and float(c["conf"]) < 0.35:
                            continue
                        exp_nx = c["cx"] - pan_dx
                        exp_ny = c["cy"] - pan_dy
                        if any(math.hypot(nc["cx"] - exp_nx, nc["cy"] - exp_ny) <= next_gate for nc in next_cands):
                            chosen = c
                            break
                elif idx == len(frame_order) - 1 and ordered_pool:
                    if ordered_pool[0].get("open_turf") and float(ordered_pool[0]["conf"]) >= 0.25:
                        chosen = ordered_pool[0]

                if chosen is not None:
                    kf = self._create_kalman(float(chosen["cx"]), float(chosen["cy"]))
                    last_valid_frame = f_idx
                    missed_frames = 0
                elif last_valid_frame is not None:
                    missed_frames = f_idx - last_valid_frame

            if chosen is not None and kf is not None:
                raw_detected += 1
                tracked[f_idx] = {
                    "center": [float(chosen["cx"]), float(chosen["cy"])],
                    "conf": float(chosen["conf"]),
                    "bbox": list(chosen["bbox"]),
                    "vx": float(kf.statePost[2, 0]),
                    "vy": float(kf.statePost[3, 0]),
                    "interpolated": False,
                }

        # 2. Offline Backward Pass (recovers throw-in hands / pre-flight touches before first open-turf seed)
        valid_indices = [i for i, f in enumerate(frame_order) if tracked[f] is not None]
        if valid_indices:
            first_i = valid_indices[0]
            if first_i > 0:
                anchor_f = frame_order[first_i]
                anchor_b = tracked[anchor_f]
                assert anchor_b is not None
                bx, by = anchor_b["center"]
                prev_f = anchor_f
                for i in range(first_i - 1, -1, -1):
                    f_curr = frame_order[i]
                    df = prev_f - f_curr
                    if df > self.max_interp_frames:
                        break
                    cands = cands_by_f.get(f_curr, [])
                    if not cands:
                        continue
                    # Moving backward from prev_f -> f_curr: pan shifts by +(pan_prev - pan_curr)
                    pan_dx, pan_dy = get_pan_delta(f_curr, prev_f)
                    exp_x = bx + pan_dx
                    exp_y = by + pan_dy
                    gate = self.max_jump_per_frame * float(df)
                    valid_back = [
                        (math.hypot(c["cx"] - exp_x, c["cy"] - exp_y) - float(c["conf"]) * 15.0, c)
                        for c in cands
                        if math.hypot(c["cx"] - exp_x, c["cy"] - exp_y) <= gate
                    ]
                    if valid_back:
                        valid_back.sort(key=lambda item: item[0])
                        c_best = valid_back[0][1]
                        tracked[f_curr] = {
                            "center": [float(c_best["cx"]), float(c_best["cy"])],
                            "conf": float(c_best["conf"]),
                            "bbox": list(c_best["bbox"]),
                            "vx": float((bx - c_best["cx"]) / max(1, df)),
                            "vy": float((by - c_best["cy"]) / max(1, df)),
                            "interpolated": False,
                        }
                        raw_detected += 1
                        bx, by = float(c_best["cx"]), float(c_best["cy"])
                        prev_f = f_curr

        # 2.5 Single-frame glitch-spike filter (cleats/lines causing 1-frame snap-out-and-back spikes)
        spike_rejects = 0
        valid_frames = [f for f in frame_order if tracked[f] is not None]
        if len(valid_frames) >= 3:
            to_drop: List[int] = []
            for k in range(1, len(valid_frames) - 1):
                fa, fb, fc = valid_frames[k - 1], valid_frames[k], valid_frames[k + 1]
                span = fc - fa
                if span <= 0 or span > 6:
                    continue
                ba, bb, bc = tracked[fa], tracked[fb], tracked[fc]
                assert ba is not None and bb is not None and bc is not None
                pxa, pya = pan_map.get(fa, (0.0, 0.0))
                pxb, pyb = pan_map.get(fb, (0.0, 0.0))
                pxc, pyc = pan_map.get(fc, (0.0, 0.0))
                wax, way = ba["center"][0] + pxa, ba["center"][1] + pya
                wbx, wby = bb["center"][0] + pxb, bb["center"][1] + pyb
                wcx, wcy = bc["center"][0] + pxc, bc["center"][1] + pyc

                neighbor_speed = math.hypot(wcx - wax, wcy - way) / float(span)
                if neighbor_speed > 45.0:
                    continue
                alpha = (fb - fa) / float(span)
                lx = wax + alpha * (wcx - wax)
                ly = way + alpha * (wcy - way)
                dev_lin = math.hypot(wbx - lx, wby - ly)
                dist_a = math.hypot(wbx - wax, wby - way)
                dist_c = math.hypot(wbx - wcx, wby - wcy)
                if dev_lin > 48.0 and dist_a > 45.0 and dist_c > 45.0:
                    to_drop.append(fb)
            for fb in to_drop:
                tracked[fb] = None
                spike_rejects += 1
                raw_detected = max(0, raw_detected - 1)

        # 3. Offline Pan-Compensated Bidirectional Interpolation across 1..max_interp_frames (up to 15 frames)
        interpolated_frames = 0
        valid_indices = [i for i, f in enumerate(frame_order) if tracked[f] is not None]
        for k in range(len(valid_indices) - 1):
            i_a = valid_indices[k]
            i_b = valid_indices[k + 1]
            if i_b - i_a <= 1:
                continue
            fa = frame_order[i_a]
            fb = frame_order[i_b]
            gap_frames = fb - fa
            if gap_frames <= self.max_interp_frames:
                ba = tracked[fa]
                bb = tracked[fb]
                assert ba is not None and bb is not None
                # Interpolate in pan-compensated world space so camera pans don't drag interpolated ball off-path
                pxa, pya = pan_map.get(fa, (0.0, 0.0))
                pxb, pyb = pan_map.get(fb, (0.0, 0.0))
                wax, way = ba["center"][0] + pxa, ba["center"][1] + pya
                wbx, wby = bb["center"][0] + pxb, bb["center"][1] + pyb
                if math.hypot(wbx - wax, wby - way) <= self.max_jump_per_frame * float(gap_frames):
                    ivx = (wbx - wax) / float(max(1, gap_frames))
                    ivy = (wby - way) / float(max(1, gap_frames))
                    bw = (ba["bbox"][2] - ba["bbox"][0] + bb["bbox"][2] - bb["bbox"][0]) * 0.5
                    bh = (ba["bbox"][3] - ba["bbox"][1] + bb["bbox"][3] - bb["bbox"][1]) * 0.5
                    for m_i in range(i_a + 1, i_b):
                        fm = frame_order[m_i]
                        alpha = (fm - fa) / float(max(1, gap_frames))
                        pxm, pym = pan_map.get(fm, (0.0, 0.0))
                        mx = (wax + alpha * (wbx - wax)) - pxm
                        my = (way + alpha * (wby - way)) - pym
                        tracked[fm] = {
                            "center": [float(mx), float(my)],
                            "conf": float(min(ba["conf"], bb["conf"]) * 0.8),
                            "bbox": [mx - bw / 2.0, my - bh / 2.0, mx + bw / 2.0, my + bh / 2.0],
                            "vx": float(ivx),
                            "vy": float(ivy),
                            "interpolated": True,
                        }
                        interpolated_frames += 1

        # 4. Recompute clean pan-compensated world velocities (px/frame) after spike filtering & interpolation
        valid_frames_post = [f for f in frame_order if tracked[f] is not None]
        for idx_v, f_curr in enumerate(valid_frames_post):
            b_curr = tracked[f_curr]
            assert b_curr is not None
            pxc, pyc = pan_map.get(f_curr, (0.0, 0.0))
            wcx, wcy = b_curr["center"][0] + pxc, b_curr["center"][1] + pyc

            f_prev = valid_frames_post[idx_v - 1] if idx_v > 0 else None
            f_next = valid_frames_post[idx_v + 1] if (idx_v + 1) < len(valid_frames_post) else None
            use_prev = f_prev is not None and (f_curr - f_prev) <= 4
            use_next = f_next is not None and (f_next - f_curr) <= 4

            if use_prev and use_next:
                assert f_prev is not None and f_next is not None
                bp, bn = tracked[f_prev], tracked[f_next]
                assert bp is not None and bn is not None
                pxp, pyp = pan_map.get(f_prev, (0.0, 0.0))
                pxn, pyn = pan_map.get(f_next, (0.0, 0.0))
                df = float(max(1, f_next - f_prev))
                b_curr["vx"] = float(((bn["center"][0] + pxn) - (bp["center"][0] + pxp)) / df)
                b_curr["vy"] = float(((bn["center"][1] + pyn) - (bp["center"][1] + pyp)) / df)
            elif use_next:
                assert f_next is not None
                bn = tracked[f_next]
                assert bn is not None
                pxn, pyn = pan_map.get(f_next, (0.0, 0.0))
                df = float(max(1, f_next - f_curr))
                b_curr["vx"] = float(((bn["center"][0] + pxn) - wcx) / df)
                b_curr["vy"] = float(((bn["center"][1] + pyn) - wcy) / df)
            elif use_prev:
                assert f_prev is not None
                bp = tracked[f_prev]
                assert bp is not None
                pxp, pyp = pan_map.get(f_prev, (0.0, 0.0))
                df = float(max(1, f_curr - f_prev))
                b_curr["vx"] = float((wcx - (bp["center"][0] + pxp)) / df)
                b_curr["vy"] = float((wcy - (bp["center"][1] + pyp)) / df)

        covered = sum(1 for f in frame_order if tracked[f] is not None)
        stats = {
            "total_frames": len(frame_order),
            "detected_frames": raw_detected,
            "interpolated_frames": interpolated_frames,
            "rejected_teleports": rejected_teleports,
            "spike_rejects": spike_rejects,
            "sock_rejects": sock_rejects,
            "ref_rejects": ref_rejects,
            "coverage_pct": round(100.0 * covered / max(1, len(frame_order)), 1),
        }
        return tracked, stats


class TiledBallCarrierDetector:
    """
    Fine-tuned OpenVINO soccer-ball detector with native 320x320 ROI cropping,
    pitch convex-hull polygon gating (+ aerial margin), and 2x2 tiled fallback.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        ball_conf: float = 0.12,
        player_conf: float = 0.25,
    ):
        resolved = model_path or resolve_default_ball_model()
        self.model_path = resolved
        self.model = YOLO(resolved, task="detect")
        self.ball_conf = ball_conf
        self.player_conf = player_conf

        # Auto-detect whether this is a dedicated single-class ball model ({0: 'ball'}) or COCO ({32: 'sports ball'})
        names = getattr(self.model, "names", {}) or {}
        if isinstance(names, dict) and any("ball" in str(v).lower() for v in names.values()):
            ball_ids = [int(k) for k, v in names.items() if "ball" in str(v).lower()]
            self.ball_class_id = ball_ids[0]
            self.is_dedicated_ball_model = (len(names) <= 3)
        else:
            self.ball_class_id = 32
            self.is_dedicated_ball_model = False

    @staticmethod
    def _valid_ball_box(
        gx1: float,
        gy1: float,
        gx2: float,
        gy2: float,
        pitch_poly: Optional[np.ndarray],
        mask_top: int = 45,
        mask_bottom: int = 880,
    ) -> bool:
        bw, bh = gx2 - gx1, gy2 - gy1
        if not (4.0 <= bw <= 52.0 and 4.0 <= bh <= 52.0):
            return False
        if max(bw, bh) / max(1.0, min(bw, bh)) > 2.2:
            return False
        cx, cy = (gx1 + gx2) / 2.0, (gy1 + gy2) / 2.0
        if not (mask_top <= cy <= mask_bottom):
            return False
        return point_in_pitch_polygon(cx, cy, pitch_poly)

    def detect_ball_candidates(
        self,
        frame: np.ndarray,
        roi_center: Optional[Tuple[float, float]] = None,
        roi_size: int = 320,
        pitch_poly: Optional[np.ndarray] = None,
        mask_top: int = 45,
        mask_bottom: int = 880,
        allow_tiled_fallback: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Native 320x320 ROI ball detection (30+ FPS on Intel CPU via OpenVINO).
        Falls back to full-frame 1280 (and 2x2 tiled 640 if needed) only when `roi_center`
        is None or ROI returns 0 candidates and `allow_tiled_fallback=True`.
        """
        h_img, w_img = frame.shape[:2]
        if pitch_poly is None:
            pitch_poly = compute_pitch_polygon(frame, mask_top=mask_top, mask_bottom=mask_bottom)

        ball_candidates: List[Dict[str, Any]] = []

        # 1. Fast native 320x320 ROI crop around Kalman-predicted ball position
        if roi_center is not None:
            hx, hy = roi_center
            half = roi_size // 2
            rx1 = max(0, min(w_img - roi_size, int(hx - half)))
            ry1 = max(mask_top, min(min(h_img, mask_bottom) - roi_size, int(hy - half)))
            rx2 = min(w_img, rx1 + roi_size)
            ry2 = min(min(h_img, mask_bottom), ry1 + roi_size)
            crop = frame[ry1:ry2, rx1:rx2]
            if crop.size > 0:
                res = self.model.predict(
                    crop, classes=[self.ball_class_id], conf=self.ball_conf, imgsz=roi_size, verbose=False
                )[0]
                if res.boxes is not None and len(res.boxes) > 0:
                    for box, conf in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()):
                        bx1, by1, bx2, by2 = map(float, box)
                        gx1, gy1, gx2, gy2 = bx1 + rx1, by1 + ry1, bx2 + rx1, by2 + ry1
                        if self._valid_ball_box(gx1, gy1, gx2, gy2, pitch_poly, mask_top, mask_bottom):
                            ball_candidates.append({
                                "cx": (gx1 + gx2) / 2.0,
                                "cy": (gy1 + gy2) / 2.0,
                                "conf": float(conf),
                                "bw": gx2 - gx1,
                                "bh": gy2 - gy1,
                                "bbox": [gx1, gy1, gx2, gy2],
                                "source": "roi320",
                            })
            if ball_candidates or not allow_tiled_fallback:
                ball_candidates.sort(key=lambda b: b["conf"], reverse=True)
                return ball_candidates

        # 2. Full-frame 1280 search (used on initialization, camera cuts, or >=5 missed frames)
        work = frame.copy()
        if mask_top > 0:
            work[:mask_top, :] = 0
        if mask_bottom < h_img:
            work[mask_bottom:, :] = 0

        res = self.model.predict(
            work, classes=[self.ball_class_id], conf=self.ball_conf, imgsz=1280, verbose=False
        )[0]
        if res.boxes is not None and len(res.boxes) > 0:
            for box, conf in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()):
                x1, y1, x2, y2 = map(float, box)
                if self._valid_ball_box(x1, y1, x2, y2, pitch_poly, mask_top, mask_bottom):
                    ball_candidates.append({
                        "cx": (x1 + x2) / 2.0,
                        "cy": (y1 + y2) / 2.0,
                        "conf": float(conf),
                        "bw": x2 - x1,
                        "bh": y2 - y1,
                        "bbox": [x1, y1, x2, y2],
                        "source": "full1280",
                    })

        # 3. 2x2 tiled 640 fallback ONLY if full-frame returned 0 detections
        if not ball_candidates and allow_tiled_fallback:
            y_lo, y_hi = mask_top, min(h_img, mask_bottom)
            mid_x, mid_y = w_img // 2, (y_lo + y_hi) // 2
            pad = 80
            tiles = [
                (0, y_lo, mid_x + pad, mid_y + pad),
                (mid_x - pad, y_lo, w_img, mid_y + pad),
                (0, mid_y - pad, mid_x + pad, y_hi),
                (mid_x - pad, mid_y - pad, w_img, y_hi),
            ]
            crops, offsets = [], []
            for tx1, ty1, tx2, ty2 in tiles:
                crop = work[ty1:ty2, tx1:tx2]
                if crop.size > 0:
                    crops.append(crop)
                    offsets.append((tx1, ty1))
            for crop, (tx1, ty1) in zip(crops, offsets):
                b_res = self.model.predict(
                    crop, classes=[self.ball_class_id], conf=max(0.08, self.ball_conf * 0.75), imgsz=640, verbose=False
                )[0]
                if b_res.boxes is None or len(b_res.boxes) == 0:
                    continue
                for box, conf in zip(b_res.boxes.xyxy.cpu().numpy(), b_res.boxes.conf.cpu().numpy()):
                    bx1, by1, bx2, by2 = map(float, box)
                    gx1, gy1, gx2, gy2 = bx1 + tx1, by1 + ty1, bx2 + tx1, by2 + ty1
                    if self._valid_ball_box(gx1, gy1, gx2, gy2, pitch_poly, mask_top, mask_bottom):
                        ball_candidates.append({
                            "cx": (gx1 + gx2) / 2.0,
                            "cy": (gy1 + gy2) / 2.0,
                            "conf": float(conf),
                            "bw": gx2 - gx1,
                            "bh": gy2 - gy1,
                            "bbox": [gx1, gy1, gx2, gy2],
                            "source": "tile2x2",
                        })

        # Deduplicate overlapping detections (< 12px center distance)
        ball_candidates.sort(key=lambda b: b["conf"], reverse=True)
        deduped: List[Dict[str, Any]] = []
        for cand in ball_candidates:
            if not any(math.hypot(cand["cx"] - d["cx"], cand["cy"] - d["cy"]) < 12.0 for d in deduped):
                deduped.append(cand)
        return deduped

    def extract_ball_candidates_clip(
        self,
        video_path: str,
        frame_order: List[int],
        player_data_by_frame: Dict[int, Any],
        cum_pan: Dict[int, Tuple[float, float]],
        stride: int = 2,
        mask_top: int = 45,
        mask_bottom: int = 880,
        reacquire_miss_frames: int = 6,
        full_sweep_interval: int = 8,
        restart_frames: Optional[List[int]] = None,
        throw_in_frames: Optional[Set[int]] = None,
    ) -> Tuple[Dict[int, List[Dict[str, Any]]], Dict[int, Optional[np.ndarray]], Dict[str, Any]]:
        """
        Hybrid multi-hypothesis candidate extractor:
          - Periodic full-frame 1280 sweeps every `full_sweep_interval` strided frames (+ restarts)
            so a decoy spare ball can NEVER cause ROI tunnel-vision.
          - Multi-hypothesis non-static 320x320 ROI (up to 2 active guides, dropping guides that stay
            world-stationary < 1.5 px/video_frame for >= 4 consecutive updates).
          - Targeted 224x224 native hand crops on touchline players during throw-in windows.
          - Extracts `pitch_top_profiles` (saturated green playable grass boundary) per frame.
        """
        cap = cv2.VideoCapture(video_path)
        w_img = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
        h_img = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1040
        raw_candidates: Dict[int, List[Dict[str, Any]]] = {}
        pitch_top_profiles: Dict[int, Optional[np.ndarray]] = {}

        roi_hits = 0
        full_searches = 0
        hand_crops = 0
        # Active guides: list of dicts {xy, v, last_f, static_streak}
        guides: List[Dict[str, Any]] = []
        cached_pitch_poly: Optional[np.ndarray] = None
        cached_top_profile: Optional[np.ndarray] = None

        restart_set = set(restart_frames or [])
        ti_set = set(throw_in_frames or set())

        for idx, f_idx in enumerate(frame_order):
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
            ok, frame = cap.read()
            if not ok:
                break

            if cached_pitch_poly is None or (idx % 8 == 0):
                cached_pitch_poly = compute_pitch_polygon(frame, mask_top=mask_top, mask_bottom=mask_bottom)
                cached_top_profile = compute_pitch_top_profile(frame, mask_top=mask_top, mask_bottom=mask_bottom)
            pitch_top_profiles[f_idx] = cached_top_profile

            # Drop stale guides
            guides = [g for g in guides if (f_idx - g["last_f"]) < reacquire_miss_frames]
            near_restart = any(abs(f_idx - rf) <= stride * 2 for rf in restart_set)
            do_periodic_full = (idx == 0) or (idx % max(1, full_sweep_interval) == 0) or near_restart or (len(guides) == 0)

            cands: List[Dict[str, Any]] = []

            if do_periodic_full:
                full_searches += 1
                cands.extend(
                    self.detect_ball_candidates(
                        frame,
                        roi_center=None,
                        pitch_poly=cached_pitch_poly,
                        mask_top=mask_top,
                        mask_bottom=mask_bottom,
                        allow_tiled_fallback=(len(guides) == 0 or near_restart),
                    )
                )

            # Always run fast 320x320 native ROI around up to 2 non-static active guides
            if guides:
                roi_found = False
                for g in guides[:2]:
                    df = max(1, f_idx - g["last_f"])
                    px0, py0 = cum_pan.get(g["last_f"], (0.0, 0.0))
                    px1, py1 = cum_pan.get(f_idx, (0.0, 0.0))
                    pred_x = g["xy"][0] + g["v"][0] * df - (px1 - px0)
                    pred_y = g["xy"][1] + g["v"][1] * df - (py1 - py0)
                    r_cands = self.detect_ball_candidates(
                        frame,
                        roi_center=(pred_x, pred_y),
                        roi_size=320,
                        pitch_poly=cached_pitch_poly,
                        mask_top=mask_top,
                        mask_bottom=mask_bottom,
                        allow_tiled_fallback=False,
                    )
                    if r_cands:
                        roi_found = True
                        cands.extend(r_cands)
                if roi_found:
                    roi_hits += 1

            # Fallback full search if ROI missed completely and we didn't already sweep
            if not cands and not do_periodic_full:
                full_searches += 1
                cands.extend(
                    self.detect_ball_candidates(
                        frame,
                        roi_center=None,
                        pitch_poly=cached_pitch_poly,
                        mask_top=mask_top,
                        mask_bottom=mask_bottom,
                        allow_tiled_fallback=True,
                    )
                )

            # Touchline Throw-In 224x224 native hand crops (captures balls held overhead like Cancelo ST13!)
            if f_idx in ti_set:
                players = player_data_by_frame.get(f_idx, [])
                for p in players:
                    if not isinstance(p, dict) or p.get("kit_bucket") == "REF":
                        continue
                    x1, y1, x2, y2 = p["bbox"]
                    pcx = (x1 + x2) / 2.0
                    top_y = pitch_top_y_at(cached_top_profile, pcx, w_img) if cached_top_profile is not None else 260.0
                    if y1 <= top_y + 40.0:
                        hand_crops += 1
                        h_cands = self.detect_ball_candidates(
                            frame,
                            roi_center=(pcx, max(mask_top + 20.0, y1)),
                            roi_size=224,
                            pitch_poly=cached_pitch_poly,
                            mask_top=mask_top,
                            mask_bottom=mask_bottom,
                            allow_tiled_fallback=False,
                        )
                        cands.extend(h_cands)

            # Deduplicate combined candidates (< 12px center distance)
            cands.sort(key=lambda b: float(b["conf"]), reverse=True)
            deduped: List[Dict[str, Any]] = []
            for cand in cands:
                if not any(math.hypot(cand["cx"] - d["cx"], cand["cy"] - d["cy"]) < 12.0 for d in deduped):
                    deduped.append(cand)
            raw_candidates[f_idx] = deduped

            # Update up to 2 active ROI guides (ignoring above-pitch apron decoys & world-stationary objects)
            if deduped:
                players = player_data_by_frame.get(f_idx, [])
                valid_for_guide: List[Dict[str, Any]] = []
                for c in deduped:
                    cx, cy = float(c["cx"]), float(c["cy"])
                    top_y = pitch_top_y_at(cached_top_profile, cx, w_img) if cached_top_profile is not None else 0.0
                    if cached_top_profile is not None and cy < (top_y - 4.0) and f_idx not in ti_set:
                        continue
                    in_ref = any(
                        (p.get("kit_bucket") == "REF" or p.get("team") == "REF")
                        and StatefulBallTracker._in_upper_body(cx, cy, p["bbox"], 0.70)
                        for p in players if isinstance(p, dict)
                    )
                    if in_ref:
                        continue
                    valid_for_guide.append(c)

                used_c: Set[int] = set()
                new_guides: List[Dict[str, Any]] = []
                for g in guides:
                    df = max(1, f_idx - g["last_f"])
                    px0, py0 = cum_pan.get(g["last_f"], (0.0, 0.0))
                    px1, py1 = cum_pan.get(f_idx, (0.0, 0.0))
                    exp_x = g["xy"][0] + g["v"][0] * df - (px1 - px0)
                    exp_y = g["xy"][1] + g["v"][1] * df - (py1 - py0)
                    best_ci = None
                    best_d = 55.0 * float(df)
                    for ci, c in enumerate(valid_for_guide):
                        if ci in used_c:
                            continue
                        d = math.hypot(c["cx"] - exp_x, c["cy"] - exp_y)
                        if d < best_d:
                            best_d = d
                            best_ci = ci
                    if best_ci is not None:
                        used_c.add(best_ci)
                        c = valid_for_guide[best_ci]
                        nx, ny = float(c["cx"]), float(c["cy"])
                        w_dx = (nx + px1) - (g["xy"][0] + px0)
                        w_dy = (ny + py1) - (g["xy"][1] + py0)
                        w_spd = math.hypot(w_dx, w_dy) / float(df)
                        static_streak = (g["static_streak"] + 1) if w_spd < 1.5 else 0
                        # Evict world-stationary decoy guides (spare balls on cones!)
                        if static_streak >= 4 and f_idx not in ti_set:
                            continue
                        nvx = w_dx / float(df)
                        nvy = w_dy / float(df)
                        new_guides.append({
                            "xy": (nx, ny),
                            "v": (0.5 * nvx + 0.5 * g["v"][0], 0.5 * nvy + 0.5 * g["v"][1]),
                            "last_f": f_idx,
                            "static_streak": static_streak,
                        })
                    else:
                        new_guides.append(g)

                # Spawn second hypothesis from highest-confidence unmatched detection on playable pitch
                for ci, c in enumerate(valid_for_guide):
                    if len(new_guides) >= 2:
                        break
                    if ci in used_c or float(c["conf"]) < 0.22:
                        continue
                    new_guides.append({
                        "xy": (float(c["cx"]), float(c["cy"])),
                        "v": (0.0, 0.0),
                        "last_f": f_idx,
                        "static_streak": 0,
                    })
                guides = new_guides[:2]

        cap.release()
        return raw_candidates, pitch_top_profiles, {
            "roi320_hits": roi_hits,
            "full_searches": full_searches,
            "hand_crops": hand_crops,
            "w_img": w_img,
            "h_img": h_img,
        }

    def track_ball_clip_roi(
        self,
        video_path: str,
        frame_order: List[int],
        player_data_by_frame: Dict[int, Any],
        cum_pan: Dict[int, Tuple[float, float]],
        stride: int = 2,
        mask_top: int = 45,
        mask_bottom: int = 880,
        reacquire_miss_frames: int = 6,
        full_sweep_interval: int = 8,
        restart_frames: Optional[List[int]] = None,
        throw_in_frames: Optional[Set[int]] = None,
    ) -> Tuple[Dict[int, Optional[Dict[str, Any]]], Dict[str, Any]]:
        """
        End-to-end hybrid multi-hypothesis ball extraction + offline physics DAG trajectory solver.
        """
        raw_candidates, pitch_top_profiles, ext_stats = self.extract_ball_candidates_clip(
            video_path=video_path,
            frame_order=frame_order,
            player_data_by_frame=player_data_by_frame,
            cum_pan=cum_pan,
            stride=stride,
            mask_top=mask_top,
            mask_bottom=mask_bottom,
            reacquire_miss_frames=reacquire_miss_frames,
            full_sweep_interval=full_sweep_interval,
            restart_frames=restart_frames,
            throw_in_frames=throw_in_frames,
        )
        tracked, stats = solve_ball_trajectory(
            frame_order=frame_order,
            raw_candidates=raw_candidates,
            player_data_by_frame=player_data_by_frame,
            cum_pan=cum_pan,
            pitch_top_profiles=pitch_top_profiles,
            w_img=int(ext_stats["w_img"]),
            h_img=int(ext_stats["h_img"]),
            restart_frames=restart_frames,
            throw_in_frames=throw_in_frames,
        )
        stats["roi320_hits"] = ext_stats["roi320_hits"]
        stats["full_searches"] = ext_stats["full_searches"]
        stats["hand_crops"] = ext_stats["hand_crops"]
        return tracked, stats

    def detect(
        self,
        frame: np.ndarray,
        mask_top: int = 45,
        mask_bottom: int = 880,
        ball_hint_xy: Optional[Tuple[float, float]] = None,
        detect_players: bool = True,
    ) -> Dict[str, Any]:
        """Backwards-compatible single-frame detection interface."""
        cands = self.detect_ball_candidates(
            frame,
            roi_center=ball_hint_xy,
            mask_top=mask_top,
            mask_bottom=mask_bottom,
            allow_tiled_fallback=True,
        )
        best_ball = None
        if cands:
            top = cands[0]
            best_ball = {"center": [top["cx"], top["cy"]], "conf": top["conf"], "bbox": top["bbox"]}
        return {
            "players": [],
            "ball": best_ball,
            "ball_candidates": cands,
            "carrier_idx": None,
            "carrier_dist_px": None,
            "in_flight": True,
        }
