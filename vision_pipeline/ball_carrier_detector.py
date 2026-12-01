"""
Tiled Ball & Ball-Carrier Detector
Fast timestamp-windowed ball & ball-carrier detector:
- Searches [-1.8s, +0.5s] around WhoScored touch timestamps (compensating for Opta 0.5-1.5s logging lag).
- Selects the PASSER (kick-contact frame right as/before the ball departs), never the receiver 1s later.
- Runs single-pass YOLO (imgsz=1280, classes=[0, 32]) first, with fast 2-crop fallback (not 6-8 tiles).
- Filters stadium/ad-board false positives via turf-dilated mask & size/aspect checks.
- Excludes referees/linesmen via BGR cyan + HSV yellow + top-touchline checks.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np
from ultralytics import YOLO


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

        # White kit: high brightness, low saturation
        if mean_v > 145 and mean_s < 70:
            return "REA"

        # Bright cyan or yellow referee/linesman kit (strict brightness so dark BAR kits aren't caught)
        if (
            (mean_b - mean_r > 30 and mean_g > 125 and mean_b > 140)
            or (82 <= mean_h <= 102 and mean_s > 95 and mean_v > 140)
            or (20 <= mean_h <= 38 and mean_s > 120 and mean_v > 150)
        ):
            return "REF"

        # Linesman check: standing on/above top ad-board edge with minimal turf behind torso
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
    ) -> Dict[str, Any]:
        """
        Fast player & ball detection:
        1. Single full-frame pass (imgsz=1280) for players + ball.
        2. If ball missed: fast 1-crop ROI around `ball_hint_xy` (or 2 left/right pitch halves), NOT 8 tiles.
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

        # 1. Single full-frame pass for BOTH players (0) and ball (32)
        res = self.model.predict(work, classes=[0, 32], conf=self.ball_conf, imgsz=1280, verbose=False)[0]
        players: List[Dict[str, Any]] = []
        ball_candidates: List[Tuple[float, float, float, List[float]]] = []

        if res.boxes is not None and len(res.boxes) > 0:
            for box, cls_id, conf in zip(
                res.boxes.xyxy.cpu().numpy(),
                res.boxes.cls.cpu().numpy().astype(int),
                res.boxes.conf.cpu().numpy(),
            ):
                x1, y1, x2, y2 = map(float, box)
                if cls_id == 0 and conf >= self.player_conf:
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
                        ball_candidates.append(((x1 + x2) / 2.0, (y1 + y2) / 2.0, float(conf), [x1, y1, x2, y2]))

        # 2. Fast ROI / 2-half fallback ONLY if full-frame missed the ball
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
                # 2 overlapping horizontal halves (much faster than 6-8 tiles)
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
                            ball_candidates.append(((gx1 + gx2) / 2.0, (gy1 + gy2) / 2.0, float(conf), [gx1, gy1, gx2, gy2]))

        best_ball = None
        if ball_candidates:
            ball_candidates.sort(key=lambda b: b[2], reverse=True)
            best_ball = {
                "center": [ball_candidates[0][0], ball_candidates[0][1]],
                "conf": ball_candidates[0][2],
                "bbox": ball_candidates[0][3],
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
            "carrier_idx": carrier_idx,
            "carrier_dist_px": carrier_dist,
            "in_flight": carrier_dist is None or carrier_dist > 35.0,
        }

    def scan_touch_windows(
        self,
        video_path: str,
        touches: List[Dict[str, Any]],
        clip_start_sec: float,
        stride: int = 3,
        max_contact_dist_px: float = 42.0,
        min_gap_frames: int = 12,
        pre_lag_sec: float = 2.0,
        post_lag_sec: float = 0.2,
    ) -> List[Dict[str, Any]]:
        """
        Timestamp-windowed kick-contact search:
        - Searches [t_ws - pre_lag_sec, t_ws + post_lag_sec] to catch the PASSER before Opta's
          0.5-1.5s logging delay lands on the receiver.
        - Picks the EARLIEST local-minimum contact (where the ball is near the passer's foot/body
          and starts departing) so we lock the actual kick moment (e.g. 11:26), not 1s later.
        """
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        frame_cache: Dict[int, Dict[str, Any]] = {}
        matches: List[Dict[str, Any]] = []
        last_frame = -min_gap_frames
        last_player_name = None
        last_pos: Optional[Tuple[float, float]] = None
        last_ball_hint: Optional[Tuple[float, float]] = None
        last_ball_frame: int = -999

        for w in touches:
            rel_sec = w["t_sec"] - clip_start_sec
            center_f = int(rel_sec * fps)
            win_start = max(0, max(last_frame + min_gap_frames, center_f - int(pre_lag_sec * fps)))
            win_end = min(total_frames - 1, center_f + int(post_lag_sec * fps))

            candidates: List[Dict[str, Any]] = []
            for f_idx in range((win_start // stride) * stride, win_end + 1, stride):
                if f_idx < win_start:
                    continue
                if f_idx not in frame_cache:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
                    ok, frame = cap.read()
                    if not ok:
                        break
                    fresh_hint = last_ball_hint if (f_idx - last_ball_frame) <= int(1.5 * fps) else None
                    res = self.detect(frame, ball_hint_xy=fresh_hint)
                    frame_cache[f_idx] = res
                    if res["ball"] is not None:
                        last_ball_hint = tuple(res["ball"]["center"])
                        last_ball_frame = f_idx

                res = frame_cache[f_idx]
                if res["ball"] is None:
                    continue
                bx, by = res["ball"]["center"]

                frame_best = None
                for p in res["players"]:
                    if p["team"] != w["team_short"]:
                        continue
                    d_foot = math.hypot(p["foot"][0] - bx, p["foot"][1] - by)
                    cx = (p["bbox"][0] + p["bbox"][2]) / 2.0
                    cy = (p["bbox"][1] + p["bbox"][3]) / 2.0
                    d_body = min(d_foot, math.hypot(cx - bx, cy - by))
                    if d_body > max_contact_dist_px:
                        continue
                    if (
                        last_player_name
                        and w["player"] != last_player_name
                        and last_pos is not None
                        and (f_idx - last_frame) < int(1.5 * fps)
                        and math.hypot(cx - last_pos[0], cy - last_pos[1]) < 80.0
                    ):
                        continue
                    if frame_best is None or d_body < frame_best["dist"]:
                        frame_best = {
                            "touch": w,
                            "frame": f_idx,
                            "dist": d_body,
                            "player_box": p,
                            "ball": res["ball"],
                            "all_players": res["players"],
                        }
                if frame_best is not None:
                    candidates.append(frame_best)
                    # Early exit once we observe local minimum contact followed by ball departure
                    if len(candidates) >= 2 and frame_best["dist"] > candidates[-2]["dist"] + 4.0:
                        break
                    if frame_best["dist"] <= 20.0:
                        # Check one more step to confirm departure, or lock if already tight
                        pass
                elif len(candidates) >= 1:
                    # Ball already departed out of contact range after first contact! Stop immediately.
                    break

            if candidates:
                # Pick the local minimum of the FIRST contact cluster (the passer, not a later receiver!)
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
