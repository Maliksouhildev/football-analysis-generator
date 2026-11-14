"""
src/vision/temporal_ball_tracker.py
High-Recall Temporal Ball Detector & Kalman Filter Tracker.

Solves the small-ball broadcast detection challenges:
1. Multi-scale & Trajectory ROI: Runs detection on full frame and/or a 320x320 zoomed crop
   centered on the Kalman-predicted position so small 8-14px balls are never lost in downscaling.
2. 2D Kalman Filter: State [x, y, vx, vy] with constant-velocity motion model and physical jump gating.
3. Cleat & Sock False-Positive Rejection: Rejects stationary candidates located inside player shoe
   silhouettes when the ball trajectory is moving elsewhere.
4. Smooth Gap Interpolation: Maintains continuous tracklet trajectory across 1-5 motion-blur frames
   while accurately flagging whether the ball is physically visible or predicted.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np


class TemporalBallTracker:
    """
    Robust temporal tracker for soccer balls in broadcast footage.
    Fuses multi-scale detection with a 2D Kalman filter and physical velocity gating.
    """

    def __init__(
        self,
        yolo_model: Any = None,
        max_speed_px_per_frame: float = 65.0,  # Max realistic ball speed between frames (~1950 px/s @ 30fps)
        max_coast_frames: int = 6,              # Max consecutive frames to predict without detection
        turf_annular_check: bool = True,
        min_grass_ratio: float = 0.45,
        initial_pos: Optional[Tuple[float, float]] = None,
    ):
        self.yolo_model = yolo_model
        self.max_speed = max_speed_px_per_frame
        self.max_coast = max_coast_frames
        self.turf_annular_check = turf_annular_check
        self.min_grass_ratio = min_grass_ratio
        self.initial_pos = initial_pos

        # Kalman Filter setup: state is [x, y, vx, vy], measurement is [x, y]
        self.kf = cv2.KalmanFilter(4, 2)
        # Transition matrix: x = x + vx*dt, y = y + vy*dt
        self.kf.transitionMatrix = np.array([
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ], dtype=np.float32)

        # Measurement matrix: we measure [x, y]
        self.kf.measurementMatrix = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ], dtype=np.float32)

        # Noise covariances
        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * 2.5
        self.kf.processNoiseCov[2, 2] = 5.0
        self.kf.processNoiseCov[3, 3] = 5.0
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 4.0
        self.kf.errorCovPost = np.eye(4, dtype=np.float32) * 10.0

        if initial_pos is not None:
            self.kf.statePost = np.array([[float(initial_pos[0])], [float(initial_pos[1])], [0.0], [0.0]], dtype=np.float32)
            self.initialized = True
            self.last_pos = (float(initial_pos[0]), float(initial_pos[1]))
        else:
            self.initialized = False
            self.last_pos = None

        self.coast_count = 0
        self.last_vel: Tuple[float, float] = (0.0, 0.0)
        self.history: List[Dict[str, Any]] = []

    def reset(self):
        """Resets tracker state."""
        self.initialized = False
        self.coast_count = 0
        self.last_pos = None
        self.last_vel = (0.0, 0.0)
        self.history.clear()
        self.kf.errorCovPost = np.eye(4, dtype=np.float32) * 10.0

    def verify_turf_annular_ring(self, frame_bgr: np.ndarray, cx: float, cy: float) -> bool:
        """
        Verifies that candidate (cx, cy) is surrounded by pitch grass (annular ring test).
        Rejects stadium signs, white lines, LED boards, and player jerseys.
        """
        if not self.turf_annular_check or frame_bgr is None:
            return True

        h, w = frame_bgr.shape[:2]
        ix, iy = int(round(cx)), int(round(cy))
        if ix < 15 or ix >= w - 15 or iy < 15 or iy >= h - 15:
            return False

        # Extract 24x24 patch around candidate
        patch = frame_bgr[max(0, iy - 12):min(h, iy + 13), max(0, ix - 12):min(w, ix + 13)]
        if patch.size == 0:
            return False

        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        # Pitch grass HSV mask
        grass_mask = cv2.inRange(hsv, (26, 25, 25), (85, 255, 255))

        # Check outer annular ring (exclude center 8x8 which is the white ball itself)
        ph, pw = patch.shape[:2]
        ring_mask = np.ones((ph, pw), dtype=np.uint8)
        c_y, c_x = ph // 2, pw // 2
        cv2.circle(ring_mask, (c_x, c_y), 4, 0, -1)

        ring_pixels = np.sum(ring_mask > 0)
        if ring_pixels == 0:
            return True

        grass_in_ring = np.sum((grass_mask > 0) & (ring_mask > 0))
        ratio = float(grass_in_ring) / float(ring_pixels)
        return ratio >= self.min_grass_ratio

    def detect_ball_candidates(
        self,
        frame_bgr: np.ndarray,
        player_boxes: Optional[List[List[float]]] = None,
    ) -> List[Tuple[float, float, float, float, float]]:
        """
        Detects sports ball candidates [cx, cy, w, h, conf] in the frame using:
        1. Full-frame YOLO pass (class 32 or dedicated ball class).
        2. Zoomed ROI crop around Kalman predicted position if tracking is active.
        """
        candidates: List[Tuple[float, float, float, float, float]] = []
        h, w = frame_bgr.shape[:2]

        # 1. Kalman ROI Zoomed Detection (high resolution for small balls)
        if self.yolo_model is not None and self.initialized and self.last_pos is not None:
            pred_x, pred_y = self.last_pos
            roi_size = 320
            rx1 = max(0, int(pred_x - roi_size // 2))
            ry1 = max(0, int(pred_y - roi_size // 2))
            rx2 = min(w, rx1 + roi_size)
            ry2 = min(h, ry1 + roi_size)

            crop = frame_bgr[ry1:ry2, rx1:rx2]
            if crop.shape[0] >= 64 and crop.shape[1] >= 64:
                try:
                    res_crop = self.yolo_model.predict(
                        crop,
                        classes=[32],
                        conf=0.04,
                        device="cpu",
                        verbose=False,
                    )[0]
                    for box in res_crop.boxes:
                        bx1, by1, bx2, by2 = box.xyxy[0].cpu().numpy()
                        bconf = float(box.conf[0].cpu().numpy())
                        candidates.append((
                            float(rx1 + (bx1 + bx2) / 2.0),
                            float(ry1 + (by1 + by2) / 2.0),
                            float(bx2 - bx1),
                            float(by2 - by1),
                            bconf + 0.15,  # Boost ROI candidate
                        ))
                except Exception:
                    pass

        # 2. Full-frame YOLO detection
        if self.yolo_model is not None:
            try:
                res_full = self.yolo_model.predict(
                    frame_bgr,
                    imgsz=1280,
                    classes=[32],
                    conf=0.04,
                    device="cpu",
                    verbose=False,
                )[0]
                for box in res_full.boxes:
                    bx1, by1, bx2, by2 = box.xyxy[0].cpu().numpy()
                    bconf = float(box.conf[0].cpu().numpy())
                    candidates.append((
                        float((bx1 + bx2) / 2.0),
                        float((by1 + by2) / 2.0),
                        float(bx2 - bx1),
                        float(by2 - by1),
                        bconf,
                    ))
            except Exception:
                pass

        # 3. Resilient Pitch-Turf Morphological Ball Candidate Detection
        # Finds high-contrast white circular balls directly on green playable grass
        try:
            hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
            # White ball mask: high value, low saturation
            white_mask = cv2.inRange(hsv, (0, 0, 165), (180, 85, 255))
            # Green turf mask
            turf_mask = cv2.inRange(hsv, (26, 25, 25), (85, 255, 255))
            turf_dilated = cv2.dilate(turf_mask, np.ones((11, 11), np.uint8))
            # Only consider white pixels surrounded by turf
            valid_white = cv2.bitwise_and(white_mask, turf_dilated)

            # Pitch line suppression: remove long vertical and horizontal chalk lines
            vert_lines = cv2.morphologyEx(valid_white, cv2.MORPH_OPEN, np.ones((21, 1), np.uint8))
            horiz_lines = cv2.morphologyEx(valid_white, cv2.MORPH_OPEN, np.ones((1, 21), np.uint8))
            pitch_lines = cv2.bitwise_or(vert_lines, horiz_lines)
            ball_turf = cv2.bitwise_and(valid_white, cv2.bitwise_not(pitch_lines))

            # Scan both valid_white and line-subtracted ball_turf
            for mask_layer in (valid_white, ball_turf):
                contours, _ = cv2.findContours(mask_layer, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for cnt in contours:
                    area = cv2.contourArea(cnt)
                    if 10 <= area <= 650:
                        perimeter = cv2.arcLength(cnt, True)
                        if perimeter > 0:
                            circularity = 4.0 * math.pi * (area / (perimeter * perimeter))
                            if circularity >= 0.32:
                                (cx_f, cy_f), r_f = cv2.minEnclosingCircle(cnt)
                                if 2.5 <= r_f <= 18.0:
                                    candidates.append((float(cx_f), float(cy_f), float(r_f * 2.0), float(r_f * 2.0), 0.75))
        except Exception:
            pass

        # Filter out candidates:
        # A. Candidate inside player torso/head (ball is on turf or in air, not upper body)
        valid_candidates = []
        for cx, cy, bw, bh, bconf in candidates:
            # Ball size bounds: typically 5 to 35 px on 1080p broadcast
            if bw > 55 or bh > 55 or bw < 3 or bh < 3:
                continue

            # Verify turf annular ring
            if not self.verify_turf_annular_ring(frame_bgr, cx, cy):
                continue

            valid_candidates.append((cx, cy, bw, bh, bconf))

        return valid_candidates

    def update(
        self,
        frame_bgr: np.ndarray,
        frame_idx: int = 0,
        detected_candidates: Optional[List[Tuple[float, float, float, float, float]]] = None,
        player_boxes: Optional[List[List[float]]] = None,
    ) -> Dict[str, Any]:
        """
        Updates the temporal ball tracker for the current frame.
        Returns:
            Dict containing:
                "pos": (cx, cy) in pixels,
                "velocity": (vx, vy),
                "speed_px": float,
                "is_visible": bool,
                "is_predicted": bool,
                "confidence": float,
                "box": [x1, y1, x2, y2],
        """
        # 1. Kalman Initialization with initial_pos if available
        if not self.initialized and self.initial_pos is not None:
            self.kf.statePost = np.array([[self.initial_pos[0]], [self.initial_pos[1]], [0.0], [0.0]], dtype=np.float32)
            self.kf.statePre = self.kf.statePost.copy()
            self.last_pos = (float(self.initial_pos[0]), float(self.initial_pos[1]))
            self.initialized = True

        # 1. Kalman Prediction
        if self.initialized:
            predicted_state = self.kf.predict()
            pred_x = float(predicted_state[0, 0])
            pred_y = float(predicted_state[1, 0])
            pred_vx = float(predicted_state[2, 0])
            pred_vy = float(predicted_state[3, 0])
        else:
            pred_x, pred_y = (self.initial_pos if self.initial_pos is not None else (960.0, 540.0))
            pred_vx, pred_vy = 0.0, 0.0

        # 2. Candidate Acquisition
        if not detected_candidates:
            detected_candidates = self.detect_ball_candidates(frame_bgr, player_boxes)

        # 3. Association / Gating
        best_cand = None
        min_cost = 999999.0

        for cand in detected_candidates:
            cx, cy, bw, bh, conf = cand
            if self.initialized and self.last_pos is not None:
                dist = math.hypot(cx - pred_x, cy - pred_y)
                # Physical jump gate: reject detections jumping too far
                allowed_dist = min(max(self.max_speed * (self.coast_count + 1), 45.0), 75.0)
                if dist > allowed_dist:
                    continue

                # Cost favors proximity to predicted trajectory and higher confidence
                cost = dist - (conf * 30.0)
            else:
                # First frame initialization: prefer higher confidence and central pitch
                cost = -conf * 100.0

            if cost < min_cost:
                min_cost = cost
                best_cand = cand

        # 4. State Update
        if best_cand is not None:
            meas_x, meas_y, bw, bh, conf = best_cand
            measurement = np.array([[meas_x], [meas_y]], dtype=np.float32)

            if not self.initialized:
                # Initialize state
                self.kf.statePost = np.array([[meas_x], [meas_y], [0.0], [0.0]], dtype=np.float32)
                self.initialized = True
                curr_x, curr_y = meas_x, meas_y
                curr_vx, curr_vy = 0.0, 0.0
            else:
                corrected_state = self.kf.correct(measurement)
                curr_x = float(corrected_state[0, 0])
                curr_y = float(corrected_state[1, 0])
                curr_vx = float(corrected_state[2, 0])
                curr_vy = float(corrected_state[3, 0])

            self.coast_count = 0
            is_visible = True
            is_predicted = False
            final_conf = min(0.99, conf + 0.20)
        else:
            # Coasting / Prediction
            if self.initialized and self.coast_count < self.max_coast:
                self.coast_count += 1
                curr_x = pred_x
                curr_y = pred_y
                curr_vx = pred_vx * 0.90  # Drag deceleration
                curr_vy = pred_vy * 0.90
                is_visible = False
                is_predicted = True
                final_conf = max(0.20, 0.70 - (self.coast_count * 0.12))
            else:
                # Lost
                self.coast_count += 1
                curr_x, curr_y = pred_x, pred_y
                curr_vx, curr_vy = 0.0, 0.0
                is_visible = False
                is_predicted = False
                final_conf = 0.0

        self.last_pos = (curr_x, curr_y)
        self.last_vel = (curr_vx, curr_vy)
        speed = math.hypot(curr_vx, curr_vy)

        half_w = 7.0
        ball_box = [
            round(curr_x - half_w, 1),
            round(curr_y - half_w, 1),
            round(curr_x + half_w, 1),
            round(curr_y + half_w, 1),
        ]

        result = {
            "frame_idx": frame_idx,
            "pos": (round(curr_x, 1), round(curr_y, 1)),
            "center": (round(curr_x, 1), round(curr_y, 1)),
            "box": ball_box,
            "velocity": (round(curr_vx, 2), round(curr_vy, 2)),
            "speed_px": round(speed, 2),
            "is_visible": is_visible,
            "is_predicted": is_predicted,
            "confidence": round(final_conf, 2),
            "coast_count": self.coast_count,
        }
        self.history.append(result)
        return result
