"""
Tiled Ball & Ball-Carrier Detector
Uses overlapping high-resolution pitch tiles with YOLO11x (class 32: sports ball)
and turf-grounded filtering to reliably detect small, fast-moving footballs
and associate them with the nearest non-referee player's foot.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np
from ultralytics import YOLO


class TiledBallCarrierDetector:
    """High-recall tiled football & ball-carrier detector."""

    def __init__(
        self,
        model_path: str = "yolo11x.pt",
        ball_conf: float = 0.04,
        player_conf: float = 0.25,
        tile_rows: int = 2,
        tile_cols: int = 4,
        tile_overlap: float = 0.25,
    ):
        self.model = YOLO(model_path)
        self.ball_conf = ball_conf
        self.player_conf = player_conf
        self.tile_rows = tile_rows
        self.tile_cols = tile_cols
        self.tile_overlap = tile_overlap

    @staticmethod
    def _classify_kit(frame: np.ndarray, x1: float, y1: float, x2: float, y2: float) -> str:
        """Classifies player kit into Real Madrid (white), Barcelona (dark/purple), or REF (cyan/yellow)."""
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

        # White kit: high brightness, low saturation
        if mean_v > 145 and mean_s < 70:
            return "REA"
        # Cyan / bright yellow referee kit (must be bright so dark BAR kits aren't caught)
        if (82 <= mean_h <= 102 and mean_s > 95 and mean_v > 145) or (20 <= mean_h <= 38 and mean_s > 120 and mean_v > 150):
            return "REF"
        return "BAR"

    def detect(self, frame: np.ndarray, mask_top: int = 45, mask_bottom: int = 880) -> Dict[str, Any]:
        """Detects players, the ball (via tiled inference), and the ball-carrier."""
        h_img, w_img = frame.shape[:2]
        work = frame.copy()
        if mask_top > 0:
            work[:mask_top, :] = 0
        if mask_bottom < h_img:
            work[mask_bottom:, :] = 0

        # Build turf mask for pitch validation (rejects stadium/ad-board false positives)
        hsv_full = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)
        turf_mask = cv2.inRange(hsv_full, (30, 25, 20), (90, 255, 255))
        turf_dilated = cv2.dilate(turf_mask, np.ones((25, 25), np.uint8))

        # 1. Full-frame player detection
        p_res = self.model.predict(work, classes=[0], conf=self.player_conf, imgsz=1280, verbose=False)[0]
        players: List[Dict[str, Any]] = []
        if p_res.boxes is not None and len(p_res.boxes) > 0:
            for box, conf in zip(p_res.boxes.xyxy.cpu().numpy(), p_res.boxes.conf.cpu().numpy()):
                x1, y1, x2, y2 = map(float, box)
                if y2 < mask_top + 20 or y1 > mask_bottom - 10:
                    continue
                team = self._classify_kit(frame, x1, y1, x2, y2)
                players.append({
                    "bbox": [x1, y1, x2, y2],
                    "foot": [(x1 + x2) / 2.0, y2],
                    "conf": float(conf),
                    "team": team,
                })

        # 2. Tiled ball detection across pitch region
        y_start, y_end = mask_top, min(h_img, mask_bottom)
        pitch_h = y_end - y_start
        tile_w = int(w_img / self.tile_cols * (1 + self.tile_overlap))
        tile_h = int(pitch_h / self.tile_rows * (1 + self.tile_overlap))
        step_x = max(1, (w_img - tile_w) // max(1, self.tile_cols - 1)) if self.tile_cols > 1 else w_img
        step_y = max(1, (pitch_h - tile_h) // max(1, self.tile_rows - 1)) if self.tile_rows > 1 else pitch_h

        ball_candidates: List[Tuple[float, float, float, List[float]]] = []
        for r in range(self.tile_rows):
            ty1 = y_start + min(r * step_y, max(0, pitch_h - tile_h))
            ty2 = min(y_end, ty1 + tile_h)
            for c in range(self.tile_cols):
                tx1 = min(c * step_x, max(0, w_img - tile_w))
                tx2 = min(w_img, tx1 + tile_w)
                crop = work[ty1:ty2, tx1:tx2]
                if crop.size == 0:
                    continue
                b_res = self.model.predict(crop, classes=[32], conf=self.ball_conf, imgsz=640, verbose=False)[0]
                if b_res.boxes is None or len(b_res.boxes) == 0:
                    continue
                for box, conf in zip(b_res.boxes.xyxy.cpu().numpy(), b_res.boxes.conf.cpu().numpy()):
                    bx1, by1, bx2, by2 = map(float, box)
                    gx1, gy1, gx2, gy2 = bx1 + tx1, by1 + ty1, bx2 + tx1, by2 + ty1
                    bw, bh = gx2 - gx1, gy2 - gy1
                    if not (4.0 <= bw <= 50.0 and 4.0 <= bh <= 50.0):
                        continue
                    aspect = max(bw, bh) / max(1.0, min(bw, bh))
                    if aspect > 2.0:
                        continue
                    cx, cy = int((gx1 + gx2) / 2.0), int((gy1 + gy2) / 2.0)
                    if 0 <= cy < h_img and 0 <= cx < w_img and turf_dilated[cy, cx] > 0:
                        ball_candidates.append(((gx1 + gx2) / 2.0, (gy1 + gy2) / 2.0, float(conf), [gx1, gy1, gx2, gy2]))

        best_ball = None
        if ball_candidates:
            ball_candidates.sort(key=lambda b: b[2], reverse=True)
            best_ball = {
                "center": [ball_candidates[0][0], ball_candidates[0][1]],
                "conf": ball_candidates[0][2],
                "bbox": ball_candidates[0][3],
            }

        # 3. Associate ball-carrier (nearest non-REF player foot)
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
        }
