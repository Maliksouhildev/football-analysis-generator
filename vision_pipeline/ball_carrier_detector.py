"""
Tiled Ball & Ball-Carrier Detector + Stateful 2D Constant-Velocity Ball Tracker.
- Extracts ALL turf-validated ball candidates per frame (not just top-1).
- Filters stationary white-sock false positives inside the bottom 15% of player boxes.
- Enforces physical speed gating with 2D constant-velocity prediction to eliminate teleports.
- Interpolates short 1-3 strided-frame ball dropouts for uninterrupted kick-contact matching.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np
from ultralytics import YOLO


class StatefulBallTracker:
    """
    Lightweight 2D constant-velocity ball continuity filter for touch windows.
    Rejects white-sock false positives and teleporting outliers, predicts motion across
    strided frames, and linearly interpolates short 1-3 step dropouts.
    """

    def __init__(
        self,
        stride: int = 2,
        max_jump_per_step: float = 110.0,
        sock_bottom_ratio: float = 0.15,
        sock_stationary_px: float = 6.0,
        max_interp_steps: int = 3,
        max_speed_px_per_frame: float = 65.0,
    ):
        self.stride = max(1, int(stride))
        self.max_jump_per_step = float(max_jump_per_step)
        self.sock_bottom_ratio = float(sock_bottom_ratio)
        self.sock_stationary_px = float(sock_stationary_px)
        self.max_interp_steps = int(max_interp_steps)
        self.max_speed_px_per_frame = float(max_speed_px_per_frame)

    @staticmethod
    def _in_player_sock_zone(
        cx: float,
        cy: float,
        player_boxes: List[List[float]],
        bottom_ratio: float = 0.15,
    ) -> bool:
        """Returns True if (cx, cy) falls inside the bottom 15% (sock zone) of any player bbox."""
        for x1, y1, x2, y2 in player_boxes:
            bh = max(1.0, y2 - y1)
            if (x1 - 4.0) <= cx <= (x2 + 4.0) and (y2 - bottom_ratio * bh) <= cy <= (y2 + 4.0):
                return True
        return False

    def _filter_sock_candidates(
        self,
        frame_order: List[int],
        raw_candidates: Dict[int, List[Dict[str, Any]]],
        player_boxes_by_frame: Dict[int, List[List[float]]],
    ) -> Tuple[Dict[int, List[Dict[str, Any]]], int]:
        """
        Rejects any candidate that stays stationary (< 6 px movement across 2+ consecutive frames)
        inside the bottom 15% of any player's bounding box.
        """
        filtered: Dict[int, List[Dict[str, Any]]] = {}
        sock_rejects = 0
        prev_sock_pts: List[Tuple[float, float]] = []

        for f_idx in frame_order:
            cands = raw_candidates.get(f_idx, [])
            pboxes = player_boxes_by_frame.get(f_idx, [])
            curr_sock_pts: List[Tuple[float, float]] = []
            kept: List[Dict[str, Any]] = []

            for c in cands:
                cx, cy = float(c["cx"]), float(c["cy"])
                in_sock = self._in_player_sock_zone(cx, cy, pboxes, self.sock_bottom_ratio)
                if in_sock:
                    curr_sock_pts.append((cx, cy))
                    # Check if stationary (< sock_stationary_px) relative to previous frame's sock zone
                    is_stationary = any(
                        math.hypot(cx - px, cy - py) < self.sock_stationary_px
                        for px, py in prev_sock_pts
                    )
                    if is_stationary:
                        sock_rejects += 1
                        continue
                kept.append(c)

            filtered[f_idx] = kept
            prev_sock_pts = curr_sock_pts

        return filtered, sock_rejects

    def track_sequence(
        self,
        frame_order: List[int],
        raw_candidates: Dict[int, List[Dict[str, Any]]],
        player_boxes_by_frame: Optional[Dict[int, List[List[float]]]] = None,
    ) -> Tuple[Dict[int, Optional[Dict[str, Any]]], Dict[str, Any]]:
        """
        Runs sock filtering, constant-velocity gating, consistent re-initialization after >=3 misses,
        and linear interpolation across 1-3 step dropouts.
        """
        if not frame_order:
            return {}, {
                "total_frames": 0,
                "detected_frames": 0,
                "interpolated_frames": 0,
                "rejected_teleports": 0,
                "sock_rejects": 0,
                "coverage_pct": 0.0,
            }

        pboxes_map = player_boxes_by_frame or {}
        cands_by_f, sock_rejects = self._filter_sock_candidates(frame_order, raw_candidates, pboxes_map)

        tracked: Dict[int, Optional[Dict[str, Any]]] = {f: None for f in frame_order}
        rejected_teleports = 0
        raw_detected = 0

        # Ball state: (x, y, vx, vy) with vx, vy in px/frame
        state_x: Optional[float] = None
        state_y: Optional[float] = None
        vx: float = 0.0
        vy: float = 0.0
        last_valid_frame: Optional[int] = None
        missed_steps: int = 0

        for idx, f_idx in enumerate(frame_order):
            cands = cands_by_f.get(f_idx, [])
            if not cands:
                if state_x is not None:
                    missed_steps += 1
                continue

            chosen: Optional[Dict[str, Any]] = None

            if state_x is not None and last_valid_frame is not None and missed_steps < 3:
                df = max(1, f_idx - last_valid_frame)
                stride_step = max(1.0, df / float(self.stride))
                pred_x = state_x + vx * df
                pred_y = state_y + vy * df
                max_jump = self.max_jump_per_step * stride_step

                gated: List[Tuple[float, Dict[str, Any]]] = []
                for c in cands:
                    dist = math.hypot(c["cx"] - pred_x, c["cy"] - pred_y)
                    if dist <= max_jump:
                        score = dist - (float(c["conf"]) * 15.0)
                        gated.append((score, c))
                    else:
                        rejected_teleports += 1

                if gated:
                    gated.sort(key=lambda item: item[0])
                    chosen = gated[0][1]
                    # Update constant-velocity state with clamped speed
                    new_vx = (chosen["cx"] - state_x) / float(df)
                    new_vy = (chosen["cy"] - state_y) / float(df)
                    spd = math.hypot(new_vx, new_vy)
                    if spd > self.max_speed_px_per_frame:
                        scale = self.max_speed_px_per_frame / spd
                        new_vx *= scale
                        new_vy *= scale
                    vx = 0.65 * new_vx + 0.35 * vx
                    vy = 0.65 * new_vy + 0.35 * vy
                    state_x = float(chosen["cx"])
                    state_y = float(chosen["cy"])
                    last_valid_frame = f_idx
                    missed_steps = 0
                else:
                    missed_steps += 1
            else:
                # Uninitialized or missing >= 3 consecutive steps:
                # Re-initialize from highest-confidence candidate that has a consistent follow-up on next step.
                next_cands = cands_by_f.get(frame_order[idx + 1], []) if (idx + 1) < len(frame_order) else []
                sorted_cands = sorted(cands, key=lambda c: float(c["conf"]), reverse=True)

                if next_cands:
                    next_df = max(1, frame_order[idx + 1] - f_idx)
                    next_step = max(1.0, next_df / float(self.stride))
                    next_gate = self.max_jump_per_step * next_step
                    for c in sorted_cands:
                        if any(math.hypot(c["cx"] - nc["cx"], c["cy"] - nc["cy"]) <= next_gate for nc in next_cands):
                            chosen = c
                            break
                elif idx == len(frame_order) - 1 and sorted_cands:
                    # Final frame with no lookahead available: accept high-confidence detection only
                    if float(sorted_cands[0]["conf"]) >= 0.15:
                        chosen = sorted_cands[0]

                if chosen is not None:
                    state_x = float(chosen["cx"])
                    state_y = float(chosen["cy"])
                    vx, vy = 0.0, 0.0
                    last_valid_frame = f_idx
                    missed_steps = 0
                else:
                    missed_steps += 1

            if chosen is not None:
                raw_detected += 1
                tracked[f_idx] = {
                    "center": [float(chosen["cx"]), float(chosen["cy"])],
                    "conf": float(chosen["conf"]),
                    "bbox": list(chosen["bbox"]),
                    "vx": float(vx),
                    "vy": float(vy),
                    "interpolated": False,
                }

        # Short-dropout linear interpolation (1-3 strided frames between valid gated detections)
        interpolated_frames = 0
        valid_indices = [i for i, f in enumerate(frame_order) if tracked[f] is not None]
        for k in range(len(valid_indices) - 1):
            i_a = valid_indices[k]
            i_b = valid_indices[k + 1]
            missing_steps = i_b - i_a - 1
            if 1 <= missing_steps <= self.max_interp_steps:
                fa = frame_order[i_a]
                fb = frame_order[i_b]
                ba = tracked[fa]
                bb = tracked[fb]
                assert ba is not None and bb is not None
                ax, ay = ba["center"]
                bx, by = bb["center"]
                gap_steps = max(1.0, (fb - fa) / float(self.stride))
                if math.hypot(bx - ax, by - ay) <= self.max_jump_per_step * gap_steps:
                    ivx = (bx - ax) / float(max(1, fb - fa))
                    ivy = (by - ay) / float(max(1, fb - fa))
                    bw = (ba["bbox"][2] - ba["bbox"][0] + bb["bbox"][2] - bb["bbox"][0]) * 0.5
                    bh = (ba["bbox"][3] - ba["bbox"][1] + bb["bbox"][3] - bb["bbox"][1]) * 0.5
                    for m_i in range(i_a + 1, i_b):
                        fm = frame_order[m_i]
                        alpha = (fm - fa) / float(max(1, fb - fa))
                        mx = ax + alpha * (bx - ax)
                        my = ay + alpha * (by - ay)
                        tracked[fm] = {
                            "center": [float(mx), float(my)],
                            "conf": float(min(ba["conf"], bb["conf"]) * 0.8),
                            "bbox": [mx - bw / 2.0, my - bh / 2.0, mx + bw / 2.0, my + bh / 2.0],
                            "vx": float(ivx),
                            "vy": float(ivy),
                            "interpolated": True,
                        }
                        interpolated_frames += 1

        covered = sum(1 for f in frame_order if tracked[f] is not None)
        stats = {
            "total_frames": len(frame_order),
            "detected_frames": raw_detected,
            "interpolated_frames": interpolated_frames,
            "rejected_teleports": rejected_teleports,
            "sock_rejects": sock_rejects,
            "coverage_pct": round(100.0 * covered / max(1, len(frame_order)), 1),
        }
        return tracked, stats


class TiledBallCarrierDetector:
    """Fast high-recall football & kick-contact ball-carrier detector."""

    def __init__(
        self,
        model_path: str = "yolo11x.pt",
        ball_conf: float = 0.04,
        player_conf: float = 0.25,
    ):
        self.model = YOLO(model_path)
        self.ball_conf = ball_conf
        self.player_conf = player_conf

    @staticmethod
    def _classify_kit(
        frame: np.ndarray,
        turf_mask: np.ndarray,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
    ) -> str:
        """Classifies player into REA (white), BAR (dark/purple), or REF (cyan/yellow/linesman)."""
        h_img, w_img = frame.shape[:2]
        tx1 = max(0, int(x1 + (x2 - x1) * 0.25))
        tx2 = min(w_img, int(x2 - (x2 - x1) * 0.25))
        ty1 = max(0, int(y1 + (y2 - y1) * 0.20))
        ty2 = min(h_img, int(y1 + (y2 - y1) * 0.55))
        patch = frame[ty1:ty2, tx1:tx2]
        if patch.size == 0:
            return "BAR"

        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        mean_h = float(np.mean(hsv[:, :, 0]))
        mean_s = float(np.mean(hsv[:, :, 1]))
        mean_v = float(np.mean(hsv[:, :, 2]))
        mean_b, mean_g, mean_r = [float(np.mean(patch[:, :, c])) for c in range(3)]

        if mean_v > 145 and mean_s < 70:
            return "REA"

        if (
            (mean_b - mean_r > 30 and mean_g > 125 and mean_b > 140)
            or (82 <= mean_h <= 102 and mean_s > 95 and mean_v > 140)
            or (20 <= mean_h <= 38 and mean_s > 120 and mean_v > 150)
        ):
            return "REF"

        fy = min(h_img - 1, int(y2))
        fx = min(w_img - 1, max(0, int((x1 + x2) / 2.0)))
        turf_above = int(np.sum(turf_mask[max(0, int(y1)):fy, max(0, fx - 10):min(w_img, fx + 10)] > 0))
        if y1 < 175 and turf_above < 60:
            return "REF"

        return "BAR"

    @staticmethod
    def _valid_ball(
        gx1: float, gy1: float, gx2: float, gy2: float,
        h_img: int, w_img: int, turf_dilated: np.ndarray,
    ) -> bool:
        bw, bh = gx2 - gx1, gy2 - gy1
        if not (4.0 <= bw <= 50.0 and 4.0 <= bh <= 50.0):
            return False
        if max(bw, bh) / max(1.0, min(bw, bh)) > 2.0:
            return False
        cx, cy = int((gx1 + gx2) / 2.0), int((gy1 + gy2) / 2.0)
        return 0 <= cy < h_img and 0 <= cx < w_img and turf_dilated[cy, cx] > 0

    def detect(
        self,
        frame: np.ndarray,
        mask_top: int = 45,
        mask_bottom: int = 880,
        ball_hint_xy: Optional[Tuple[float, float]] = None,
        detect_players: bool = True,
    ) -> Dict[str, Any]:
        """
        Fast player & ball detection returning ALL _valid_ball-passing candidates:
        1. Single full-frame pass (imgsz=1280) for players + ball (or ball-only if detect_players=False).
        2. If ball missed: fast 1-crop ROI around `ball_hint_xy` (or 2 left/right pitch halves).
        """
        h_img, w_img = frame.shape[:2]
        work = frame.copy()
        if mask_top > 0:
            work[:mask_top, :] = 0
        if mask_bottom < h_img:
            work[mask_bottom:, :] = 0

        hsv_full = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)
        turf_mask = cv2.inRange(hsv_full, (30, 25, 20), (90, 255, 255))
        turf_dilated = cv2.dilate(turf_mask, np.ones((25, 25), np.uint8))

        target_classes = [0, 32] if detect_players else [32]
        res = self.model.predict(work, classes=target_classes, conf=self.ball_conf, imgsz=1280, verbose=False)[0]
        players: List[Dict[str, Any]] = []
        ball_candidates: List[Dict[str, Any]] = []

        if res.boxes is not None and len(res.boxes) > 0:
            for box, cls_id, conf in zip(
                res.boxes.xyxy.cpu().numpy(),
                res.boxes.cls.cpu().numpy().astype(int),
                res.boxes.conf.cpu().numpy(),
            ):
                x1, y1, x2, y2 = map(float, box)
                if cls_id == 0 and detect_players and conf >= self.player_conf:
                    if y2 < mask_top + 20 or y1 > mask_bottom - 10:
                        continue
                    team = self._classify_kit(frame, turf_mask, x1, y1, x2, y2)
                    players.append({
                        "bbox": [x1, y1, x2, y2],
                        "foot": [(x1 + x2) / 2.0, y2],
                        "conf": float(conf),
                        "team": team,
                    })
                elif cls_id == 32:
                    if self._valid_ball(x1, y1, x2, y2, h_img, w_img, turf_dilated):
                        ball_candidates.append({
                            "cx": (x1 + x2) / 2.0,
                            "cy": (y1 + y2) / 2.0,
                            "conf": float(conf),
                            "bw": x2 - x1,
                            "bh": y2 - y1,
                            "bbox": [x1, y1, x2, y2],
                        })

        # Fast ROI / 2-half fallback ONLY if full-frame missed the ball
        if not ball_candidates:
            y_start, y_end = mask_top, min(h_img, mask_bottom)
            crops, offsets = [], []
            if ball_hint_xy is not None:
                hx, hy = ball_hint_xy
                rx1 = max(0, int(hx - 320))
                ry1 = max(y_start, int(hy - 240))
                rx2 = min(w_img, int(hx + 320))
                ry2 = min(y_end, int(hy + 240))
                if rx2 > rx1 and ry2 > ry1:
                    crops.append(work[ry1:ry2, rx1:rx2])
                    offsets.append((rx1, ry1))
            else:
                mid_x = w_img // 2
                crops = [work[y_start:y_end, 0:mid_x + 120], work[y_start:y_end, mid_x - 120:w_img]]
                offsets = [(0, y_start), (mid_x - 120, y_start)]

            if crops:
                b_results = self.model.predict(crops, classes=[32], conf=self.ball_conf, imgsz=640, verbose=False)
                for b_res, (tx1, ty1) in zip(b_results, offsets):
                    if b_res.boxes is None or len(b_res.boxes) == 0:
                        continue
                    for box, conf in zip(b_res.boxes.xyxy.cpu().numpy(), b_res.boxes.conf.cpu().numpy()):
                        bx1, by1, bx2, by2 = map(float, box)
                        gx1, gy1, gx2, gy2 = bx1 + tx1, by1 + ty1, bx2 + tx1, by2 + ty1
                        if self._valid_ball(gx1, gy1, gx2, gy2, h_img, w_img, turf_dilated):
                            ball_candidates.append({
                                "cx": (gx1 + gx2) / 2.0,
                                "cy": (gy1 + gy2) / 2.0,
                                "conf": float(conf),
                                "bw": gx2 - gx1,
                                "bh": gy2 - gy1,
                                "bbox": [gx1, gy1, gx2, gy2],
                            })

        # Deduplicate overlapping candidates from adjacent halves (NMS by center distance < 12px)
        ball_candidates.sort(key=lambda b: b["conf"], reverse=True)
        deduped: List[Dict[str, Any]] = []
        for cand in ball_candidates:
            if not any(math.hypot(cand["cx"] - d["cx"], cand["cy"] - d["cy"]) < 12.0 for d in deduped):
                deduped.append(cand)
        ball_candidates = deduped

        best_ball = None
        if ball_candidates:
            top = ball_candidates[0]
            best_ball = {
                "center": [top["cx"], top["cy"]],
                "conf": top["conf"],
                "bbox": top["bbox"],
            }

        carrier_idx = None
        carrier_dist = None
        if best_ball is not None and players:
            bx, by = best_ball["center"]
            best_d = 9999.0
            for idx, p in enumerate(players):
                if p["team"] == "REF":
                    continue
                d = math.hypot(p["foot"][0] - bx, p["foot"][1] - by)
                if d < best_d:
                    best_d = d
                    carrier_idx = idx
                    carrier_dist = d

        return {
            "players": players,
            "ball": best_ball,
            "ball_candidates": ball_candidates,
            "carrier_idx": carrier_idx,
            "carrier_dist_px": carrier_dist,
            "in_flight": carrier_dist is None or carrier_dist > 35.0,
        }

    def scan_touch_windows(
        self,
        video_path: str,
        touches: List[Dict[str, Any]],
        clip_start_sec: float,
        stride: int = 2,
        min_gap_frames: int = 12,
        pre_lag_sec: float = 1.8,
        post_lag_sec: float = 1.6,
    ) -> List[Dict[str, Any]]:
        """
        Timestamp-windowed stateful ball + feet-only kick-contact search:
        - Extracts all ball candidates inside [-pre_lag_sec, +post_lag_sec] windows.
        - Runs StatefulBallTracker (sock filtering, speed gating, dropout interpolation).
        - Anchors on perspective-scaled feet-to-ball contact radius max(25, 0.45*bbox_height).
        """
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        frame_cache: Dict[int, Dict[str, Any]] = {}
        matches: List[Dict[str, Any]] = []
        last_frame = -min_gap_frames
        last_player_name = None
        last_pos: Optional[Tuple[float, float]] = None

        ball_tracker = StatefulBallTracker(stride=stride)

        for w in touches:
            rel_sec = w["t_sec"] - clip_start_sec
            center_f = int(rel_sec * fps)
            win_start = max(0, max(last_frame + min_gap_frames, center_f - int(pre_lag_sec * fps)))
            win_end = min(total_frames - 1, center_f + int(post_lag_sec * fps))

            win_frames = [
                f_idx for f_idx in range((win_start // stride) * stride, win_end + 1, stride)
                if f_idx >= win_start
            ]
            raw_cands: Dict[int, List[Dict[str, Any]]] = {}
            pboxes_map: Dict[int, List[List[float]]] = {}

            for f_idx in win_frames:
                if f_idx not in frame_cache:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
                    ok, frame = cap.read()
                    if not ok:
                        break
                    frame_cache[f_idx] = self.detect(frame)
                res = frame_cache[f_idx]
                raw_cands[f_idx] = res["ball_candidates"]
                pboxes_map[f_idx] = [p["bbox"] for p in res["players"]]

            tracked_balls, _ = ball_tracker.track_sequence(win_frames, raw_cands, pboxes_map)

            candidates: List[Dict[str, Any]] = []
            for f_idx in win_frames:
                ball = tracked_balls.get(f_idx)
                if ball is None or f_idx not in frame_cache:
                    continue
                bx, by = ball["center"]
                res = frame_cache[f_idx]

                frame_best = None
                for p in res["players"]:
                    if p["team"] != w["team_short"]:
                        continue
                    bh = max(1.0, p["bbox"][3] - p["bbox"][1])
                    contact_radius = max(25.0, 0.45 * bh)
                    d_foot = math.hypot(p["foot"][0] - bx, p["foot"][1] - by)
                    if d_foot > contact_radius:
                        continue
                    cx = (p["bbox"][0] + p["bbox"][2]) / 2.0
                    cy = (p["bbox"][1] + p["bbox"][3]) / 2.0
                    if (
                        last_player_name
                        and w["player"] != last_player_name
                        and last_pos is not None
                        and (f_idx - last_frame) < int(1.5 * fps)
                        and math.hypot(cx - last_pos[0], cy - last_pos[1]) < 80.0
                    ):
                        continue
                    if frame_best is None or d_foot < frame_best["dist"]:
                        frame_best = {
                            "touch": w,
                            "frame": f_idx,
                            "dist": d_foot,
                            "player_box": p,
                            "ball": ball,
                            "all_players": res["players"],
                        }
                if frame_best is not None:
                    candidates.append(frame_best)
                    if len(candidates) >= 2 and frame_best["dist"] > candidates[-2]["dist"] + 4.0:
                        break
                elif len(candidates) >= 1:
                    break

            if candidates:
                best = candidates[0]
                for c in candidates[1:]:
                    if c["frame"] - best["frame"] <= int(0.45 * fps) and c["dist"] < best["dist"]:
                        best = c
                    else:
                        break
                last_frame = best["frame"]
                last_player_name = w["player"]
                pb = best["player_box"]["bbox"]
                last_pos = ((pb[0] + pb[2]) / 2.0, (pb[1] + pb[3]) / 2.0)
                matches.append(best)

        cap.release()
        return matches
