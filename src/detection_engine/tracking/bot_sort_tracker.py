"""
BoT-SORT Tracker Wrapper with Camera Motion Compensation (GMC).
Runs at 15 FPS with stride=2 and linearly interpolates to 30 FPS for smooth rendering.
Explicitly sets with_reid=False to eliminate heavy secondary neural network overhead on CPU.
"""

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np

try:
    from ultralytics.trackers.bot_sort import BOTSORT
except ImportError:
    BOTSORT = None


@dataclass
class TrackedObject:
    """Bounding box detection state on a specific frame."""
    frame_idx: int
    track_id: int
    bbox: List[float]  # [x1, y1, x2, y2]
    confidence: float
    class_id: int
    is_interpolated: bool = False


@dataclass
class TrackletCrop:
    """A crop extracted from a specific moment in a tracklet's life."""
    crop_img: np.ndarray
    frame_idx: int
    position_pct: float  # e.g., 0.2, 0.5, 0.8
    sharpness: float
    bbox: List[float]
    label: str  # "early", "peak", "late"


@dataclass
class TrackletLifecycle:
    """Complete temporal history and multi-angle biometric crops of a tracked entity."""
    track_id: int
    start_frame: int
    end_frame: int
    class_id: int = 0
    frame_indices: List[int] = field(default_factory=list)
    bboxes: List[List[float]] = field(default_factory=list)  # [x1, y1, x2, y2]
    confidences: List[float] = field(default_factory=list)
    is_interpolated: List[bool] = field(default_factory=list)

    # Identity and team attributes assigned downstream
    team: str = "unknown"  # "home", "away", "gk", "referee"
    assigned_name: Optional[str] = None
    assigned_number: Optional[int] = None
    assigned_confidence: float = 0.0

    @property
    def total_frames(self) -> int:
        return len(self.frame_indices)

    def duration_seconds(self, fps: float = 30.0) -> float:
        return self.total_frames / max(1.0, fps)

    def get_average_center(self) -> Tuple[float, float]:
        """Compute average center coordinates (cx, cy) over tracklet lifetime."""
        if not self.bboxes:
            return 0.0, 0.0
        cxs = [(b[0] + b[2]) / 2.0 for b in self.bboxes]
        cys = [(b[1] + b[3]) / 2.0 for b in self.bboxes]
        return float(np.mean(cxs)), float(np.mean(cys))

    def extract_3_angle_crops(
        self,
        frame_cache: Dict[int, np.ndarray],
        min_box_dim: int = 24,
    ) -> List[TrackletCrop]:
        """
        Extract 3 distinct temporal angle crops:
        1) Early (~20% lifespan)
        2) Peak sharpness and area (optimal front/back visibility)
        3) Late (~80% lifespan, spaced >= 10 frames from peak)
        """
        non_interp_entries = [
            (f_idx, bbox)
            for f_idx, bbox, interp in zip(self.frame_indices, self.bboxes, self.is_interpolated)
            if not interp and f_idx in frame_cache
        ]

        if not non_interp_entries:
            # Fallback to any cached frames
            non_interp_entries = [
                (f_idx, bbox)
                for f_idx, bbox in zip(self.frame_indices, self.bboxes)
                if f_idx in frame_cache
            ]

        if not non_interp_entries:
            return []

        # Score each entry by sharpness * area
        scored_entries = []
        for f_idx, bbox in non_interp_entries:
            frame = frame_cache[f_idx]
            h, w = frame.shape[:2]
            x1, y1, x2, y2 = [int(v) for v in bbox]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            crop_w, crop_h = x2 - x1, y2 - y1

            if crop_w < min_box_dim or crop_h < min_box_dim:
                continue

            crop = frame[y1:y2, x1:x2]
            # Focus Laplacian sharpness on 22% to 48% torso height (avoids collar/neck edge and shorts waistband)
            torso_y1 = int(crop_h * 0.22)
            torso_y2 = int(crop_h * 0.48)
            if torso_y2 > torso_y1 + 5:
                gray = cv2.cvtColor(crop[torso_y1:torso_y2, :], cv2.COLOR_BGR2GRAY)
            else:
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            area = crop_w * crop_h
            score = sharpness * (area ** 0.5)

            scored_entries.append((f_idx, bbox, crop, sharpness, score))

        if not scored_entries:
            return []

        # Find Peak sharpness/size
        peak_idx = int(np.argmax([s[4] for s in scored_entries]))
        peak_entry = scored_entries[peak_idx]

        # Early candidate: near the first 25% of timeline
        early_target = len(scored_entries) // 4
        early_candidates = scored_entries[:max(1, early_target + 1)]
        early_entry = max(early_candidates, key=lambda s: s[3])

        # Late candidate: near the last 25% of timeline, spaced at least 5 indices away
        late_target = (len(scored_entries) * 3) // 4
        late_candidates = scored_entries[min(len(scored_entries) - 1, late_target):]
        if not late_candidates:
            late_candidates = scored_entries[-1:]
        late_entry = max(late_candidates, key=lambda s: s[3])

        total_span = max(1, len(self.frame_indices))

        crops = [
            TrackletCrop(
                crop_img=early_entry[2],
                frame_idx=early_entry[0],
                position_pct=round((early_entry[0] - self.start_frame) / total_span, 2),
                sharpness=round(early_entry[3], 1),
                bbox=early_entry[1],
                label="early",
            ),
            TrackletCrop(
                crop_img=peak_entry[2],
                frame_idx=peak_entry[0],
                position_pct=round((peak_entry[0] - self.start_frame) / total_span, 2),
                sharpness=round(peak_entry[3], 1),
                bbox=peak_entry[1],
                label="peak",
            ),
            TrackletCrop(
                crop_img=late_entry[2],
                frame_idx=late_entry[0],
                position_pct=round((late_entry[0] - self.start_frame) / total_span, 2),
                sharpness=round(late_entry[3], 1),
                bbox=late_entry[1],
                label="late",
            ),
        ]
        return crops


class _DetectionsWrapper:
    """NumPy detection structure compatible with Ultralytics tracker update."""
    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray):
        self.xyxy = xyxy.astype(np.float32)
        if len(xyxy) > 0:
            x1, y1, x2, y2 = xyxy[:, 0], xyxy[:, 1], xyxy[:, 2], xyxy[:, 3]
            self.xywh = np.stack([(x1 + x2) / 2.0, (y1 + y2) / 2.0, x2 - x1, y2 - y1], axis=1)
        else:
            self.xywh = np.empty((0, 4), dtype=np.float32)
        self.conf = conf.astype(np.float32)
        self.cls = cls.astype(np.float32)

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, idx):
        return _DetectionsWrapper(self.xyxy[idx], self.conf[idx], self.cls[idx])


class _FallbackGMC:
    """Standalone Camera Motion Compensation via OpenCV Sparse Optical Flow."""
    def __init__(self, method: str = "sparseOptFlow"):
        self.method = method
        self.prev_frame = None
        self.prev_pts = None

    def apply(self, img, dets=None):
        if img is None:
            return np.eye(2, 3, dtype=np.float32)
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img
        if self.prev_frame is None:
            self.prev_frame = gray
            self.prev_pts = cv2.goodFeaturesToTrack(gray, maxCorners=1000, qualityLevel=0.01, minDistance=8)
            return np.eye(2, 3, dtype=np.float32)

        if self.prev_pts is not None and len(self.prev_pts) >= 4:
            p1, st, err = cv2.calcOpticalFlowPyrLK(self.prev_frame, gray, self.prev_pts, None)
            if st is not None:
                valid_prev = self.prev_pts[st.flatten() == 1]
                valid_curr = p1[st.flatten() == 1]
                if len(valid_prev) >= 4:
                    H, _ = cv2.estimateAffinePartial2D(valid_prev, valid_curr)
                    self.prev_frame = gray
                    self.prev_pts = cv2.goodFeaturesToTrack(gray, maxCorners=1000, qualityLevel=0.01, minDistance=8)
                    if H is not None:
                        return H.astype(np.float32)

        self.prev_frame = gray
        self.prev_pts = cv2.goodFeaturesToTrack(gray, maxCorners=1000, qualityLevel=0.01, minDistance=8)
        return np.eye(2, 3, dtype=np.float32)


class _FallbackTrack:
    """Internal state for tracked bounding box during fallback tracking."""
    def __init__(self, track_id: int, bbox: np.ndarray, conf: float, cls_id: int):
        self.track_id = track_id
        self.bbox = np.array(bbox, dtype=np.float32).copy()
        self.conf = float(conf)
        self.cls_id = int(cls_id)
        self.lost_frames = 0

    def predict(self, warp: np.ndarray):
        pts = np.array([[self.bbox[0], self.bbox[1]], [self.bbox[2], self.bbox[3]]], dtype=np.float32)
        pts_hom = np.hstack([pts, np.ones((2, 1), dtype=np.float32)])
        warped = pts_hom @ warp.T
        x1 = min(warped[0, 0], warped[1, 0])
        y1 = min(warped[0, 1], warped[1, 1])
        x2 = max(warped[0, 0], warped[1, 0])
        y2 = max(warped[0, 1], warped[1, 1])
        self.bbox = np.array([x1, y1, x2, y2], dtype=np.float32)


class _FallbackBoTSORT:
    """Lightweight fallback BoTSORT when Ultralytics is not available."""
    def __init__(self, parent):
        self.parent = parent
        self.gmc = _FallbackGMC(method="sparseOptFlow")
        self.encoder = None
        self.next_id = 1
        self.active_tracks: List[_FallbackTrack] = []

    def update(self, dets, img=None):
        warp = self.gmc.apply(img)
        self.parent._last_gmc_warp = warp.copy().astype(np.float32)

        boxes = dets.xyxy if hasattr(dets, "xyxy") else np.empty((0, 4))
        confs = dets.conf if hasattr(dets, "conf") else np.empty(0)
        classes = dets.cls if hasattr(dets, "cls") else np.empty(0)

        if len(boxes) == 0:
            for t in self.active_tracks:
                t.predict(warp)
                t.lost_frames += 1
            self.active_tracks = [t for t in self.active_tracks if t.lost_frames <= self.parent.track_buffer]
            return np.empty((0, 8), dtype=np.float32)

        # Warp existing tracks with camera motion
        for t in self.active_tracks:
            t.predict(warp)

        matched_track_indices = set()
        matched_det_indices = set()
        out_tracks = []

        if self.active_tracks:
            n_t = len(self.active_tracks)
            n_d = len(boxes)
            iou_mat = np.zeros((n_t, n_d), dtype=np.float32)

            for i, t in enumerate(self.active_tracks):
                tb = t.bbox
                t_area = max(1.0, float((tb[2] - tb[0]) * (tb[3] - tb[1])))
                for j, db in enumerate(boxes):
                    d_area = max(1.0, float((db[2] - db[0]) * (db[3] - db[1])))
                    ix1 = max(float(tb[0]), float(db[0]))
                    iy1 = max(float(tb[1]), float(db[1]))
                    ix2 = min(float(tb[2]), float(db[2]))
                    iy2 = min(float(tb[3]), float(db[3]))
                    iw = max(0.0, ix2 - ix1)
                    ih = max(0.0, iy2 - iy1)
                    inter = iw * ih
                    union = t_area + d_area - inter
                    iou = inter / union if union > 0 else 0.0
                    iou_mat[i, j] = iou

            try:
                from scipy.optimize import linear_sum_assignment
                row_ind, col_ind = linear_sum_assignment(1.0 - iou_mat)
                for r, c in zip(row_ind, col_ind):
                    if iou_mat[r, c] >= 0.15:
                        t = self.active_tracks[r]
                        t.bbox = np.array(boxes[c], dtype=np.float32)
                        t.conf = float(confs[c]) if c < len(confs) else 0.9
                        t.cls_id = int(classes[c]) if c < len(classes) else 0
                        t.lost_frames = 0
                        matched_track_indices.add(r)
                        matched_det_indices.add(c)
                        out_tracks.append([boxes[c][0], boxes[c][1], boxes[c][2], boxes[c][3], t.track_id, t.conf, t.cls_id, c])
            except Exception:
                pass

        # Handle unmatched detections (new tracks)
        for j, box in enumerate(boxes):
            if j not in matched_det_indices:
                conf = float(confs[j]) if j < len(confs) else 0.9
                if conf >= self.parent.track_low_thresh:
                    tid = self.next_id
                    self.next_id += 1
                    cls_id = int(classes[j]) if j < len(classes) else 0
                    new_t = _FallbackTrack(tid, box, conf, cls_id)
                    self.active_tracks.append(new_t)
                    out_tracks.append([box[0], box[1], box[2], box[3], tid, conf, cls_id, j])

        # Age unmatched active tracks
        for i, t in enumerate(self.active_tracks):
            if i not in matched_track_indices:
                t.lost_frames += 1

        self.active_tracks = [t for t in self.active_tracks if t.lost_frames <= self.parent.track_buffer]
        return np.array(out_tracks, dtype=np.float32) if out_tracks else np.empty((0, 8), dtype=np.float32)


class BoTSORTTracker:
    """
    Production BoT-SORT Tracker.
    Features:
    - with_reid=False: Zero secondary neural network overhead on CPU.
    - gmc_method="sparseOptFlow": Camera Motion Compensation via sparse optical flow.
    - Stride=2 (15 FPS inference) with linear bounding box interpolation to 30 FPS.
    - Tracklet lifecycle tracking across the duration of a camera shot.
    """

    def __init__(
        self,
        stride: int = 2,
        track_high_thresh: float = 0.45,
        track_low_thresh: float = 0.10,
        new_track_thresh: float = 0.50,
        track_buffer: int = 25,
        match_thresh: float = 0.85,
    ):
        self.stride = stride
        self.track_high_thresh = track_high_thresh
        self.track_low_thresh = track_low_thresh
        self.new_track_thresh = new_track_thresh
        self.track_buffer = track_buffer
        self.match_thresh = match_thresh

        self.tracker = self._build_tracker()
        self.lifecycles: Dict[int, TrackletLifecycle] = {}
        self.gmc_history: Dict[int, np.ndarray] = {}
        self._last_strided_tracks: Dict[int, List[float]] = {}
        self._last_strided_frame_idx: Optional[int] = None

    def _build_tracker(self) -> Any:
        self._last_gmc_warp = np.eye(2, 3, dtype=np.float32)
        if BOTSORT is not None:
            args = SimpleNamespace(
                track_high_thresh=self.track_high_thresh,
                track_low_thresh=self.track_low_thresh,
                new_track_thresh=self.new_track_thresh,
                track_buffer=self.track_buffer,
                match_thresh=self.match_thresh,
                fuse_score=True,
                gmc_method="sparseOptFlow",  # Sparse Optical Flow CMC
                proximity_thresh=0.5,
                appearance_thresh=0.25,
                with_reid=False,  # CRITICAL: Disable heavy Re-ID neural net on CPU
                model="auto",
            )
            tracker = BOTSORT(args)

            # Intercept tracker.gmc.apply to capture the actual camera motion warp
            # computed during tracker.update() without causing a duplicate call
            if hasattr(tracker, "gmc") and tracker.gmc is not None and getattr(tracker.gmc, "apply", None) is not None:
                orig_gmc_apply = tracker.gmc.apply

                def intercepted_apply(*gmc_args, **gmc_kwargs):
                    warp = orig_gmc_apply(*gmc_args, **gmc_kwargs)
                    if warp is not None and isinstance(warp, np.ndarray) and warp.shape == (2, 3):
                        self._last_gmc_warp = warp.copy().astype(np.float32)
                    else:
                        self._last_gmc_warp = np.eye(2, 3, dtype=np.float32)
                    return warp

                tracker.gmc.apply = intercepted_apply

            return tracker
        else:
            return _FallbackBoTSORT(self)

    def reset(self):
        """Reset tracker state upon camera cut."""
        self.tracker = self._build_tracker()
        self.lifecycles.clear()
        self.gmc_history.clear()
        self._last_gmc_warp = np.eye(2, 3, dtype=np.float32)
        self._last_strided_tracks.clear()
        self._last_strided_frame_idx = None

    def update(
        self,
        raw_boxes_xyxy: np.ndarray,
        confidences: np.ndarray,
        classes: Optional[np.ndarray] = None,
        frame: Optional[np.ndarray] = None,
        frame_idx: int = 0,
    ) -> List[TrackedObject]:
        """Convenience alias for single-stride or strided updates."""
        if classes is None:
            classes = np.zeros(len(raw_boxes_xyxy), dtype=np.float32)
        return self.update_strided(
            frame=frame,
            raw_boxes_xyxy=raw_boxes_xyxy,
            confidences=confidences,
            classes=classes,
            frame_idx=frame_idx,
        )

    def update_strided(
        self,
        frame: np.ndarray,
        raw_boxes_xyxy: np.ndarray,
        confidences: np.ndarray,
        classes: np.ndarray,
        frame_idx: int,
    ) -> List[TrackedObject]:
        """
        Execute BoT-SORT update on an active strided frame.
        """
        if len(raw_boxes_xyxy) == 0:
            dets = _DetectionsWrapper(np.empty((0, 4)), np.empty(0), np.empty(0))
        else:
            dets = _DetectionsWrapper(raw_boxes_xyxy, confidences, classes)

        # BoT-SORT update with sparse optical flow on current frame
        tracks = self.tracker.update(dets, img=frame)
        current_tracked_objects: List[TrackedObject] = []
        current_frame_boxes: Dict[int, List[float]] = {}

        if tracks is not None and len(tracks) > 0:
            for row in tracks:
                # row format: [x1, y1, x2, y2, track_id, score, cls, idx]
                x1, y1, x2, y2 = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                track_id = int(row[4])
                score = float(row[5])
                cls_id = int(row[6])
                bbox = [x1, y1, x2, y2]

                current_frame_boxes[track_id] = bbox
                obj = TrackedObject(
                    frame_idx=frame_idx,
                    track_id=track_id,
                    bbox=bbox,
                    confidence=score,
                    class_id=cls_id,
                    is_interpolated=False,
                )
                current_tracked_objects.append(obj)

                # Update lifecycle
                if track_id not in self.lifecycles:
                    self.lifecycles[track_id] = TrackletLifecycle(
                        track_id=track_id,
                        start_frame=frame_idx,
                        end_frame=frame_idx,
                        class_id=cls_id,
                        frame_indices=[frame_idx],
                        bboxes=[bbox],
                        confidences=[score],
                        is_interpolated=[False],
                    )
                else:
                    lc = self.lifecycles[track_id]
                    lc.end_frame = frame_idx
                    lc.frame_indices.append(frame_idx)
                    lc.bboxes.append(bbox)
                    lc.confidences.append(score)
                    lc.is_interpolated.append(False)

        # Capture GMC camera motion transform for frame_idx from the tracker update
        self.gmc_history[frame_idx] = self._last_gmc_warp.copy()

        self._last_strided_tracks = current_frame_boxes
        self._last_strided_frame_idx = frame_idx
        return current_tracked_objects

    def interpolate_intermediate(
        self,
        frame_idx: int,
        next_strided_idx: int,
        next_boxes: Dict[int, List[float]],
    ) -> List[TrackedObject]:
        """
        Linearly interpolate bounding boxes between previous and next strided frame.
        """
        if self._last_strided_frame_idx is None or self._last_strided_frame_idx >= next_strided_idx:
            return []

        t0 = self._last_strided_frame_idx
        t1 = next_strided_idx
        alpha = float(frame_idx - t0) / float(t1 - t0)

        interpolated_objects: List[TrackedObject] = []
        for track_id, box1 in next_boxes.items():
            if track_id in self._last_strided_tracks:
                box0 = self._last_strided_tracks[track_id]
                # Linear blend of (x1, y1, x2, y2)
                interp_box = [
                    float(box0[i] + alpha * (box1[i] - box0[i]))
                    for i in range(4)
                ]

                obj = TrackedObject(
                    frame_idx=frame_idx,
                    track_id=track_id,
                    bbox=interp_box,
                    confidence=0.85,
                    class_id=0,
                    is_interpolated=True,
                )
                interpolated_objects.append(obj)

                # Add to lifecycle
                if track_id in self.lifecycles:
                    lc = self.lifecycles[track_id]
                    lc.frame_indices.append(frame_idx)
                    lc.bboxes.append(interp_box)
                    lc.confidences.append(0.85)
                    lc.is_interpolated.append(True)

        return interpolated_objects

    def stitch_lifecycles(
        self,
        frame_cache: Dict[int, np.ndarray],
        max_gap_frames: int = 45,
        max_dist_px: float = 85.0,
    ) -> int:
        """
        Stitches tracklets in self.lifecycles using BoT-SORT GMC warp accumulation,
        velocity damping (0.85^Delta_t), and Bhattacharyya boot appearance gating.
        """
        return stitch_tracklets_gmc(
            lifecycles=self.lifecycles,
            gmc_history=self.gmc_history,
            frame_cache=frame_cache,
            max_gap_frames=max_gap_frames,
            max_spatial_dist_px=max_dist_px,
        )


# =============================================================================
# Module 3 Algorithmic Stitching & Appearance Utilities
# =============================================================================

def extract_boot_histogram(frame: np.ndarray, bbox: List[float]) -> Optional[np.ndarray]:
    """
    Extract boot region histogram from bottom 15% of bounding box.
    Filters out ONLY green turf (Hue 32..85, Sat >= 35, Val >= 35).
    CRITICAL: Does NOT apply white-line color threshold mask, preserving white boots and socks!
    Guard: if fg_pixels < 15, returns None (skip appearance gate to avoid 0/0 NaN).
    Returns L1-normalized 2D HSV histogram (16x16).
    """
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    box_w, box_h = x2 - x1, y2 - y1

    if box_w < 6 or box_h < 15:
        return None

    # Bottom 15% for boots/socks
    boot_y1 = y1 + int(box_h * 0.85)
    boot_y2 = y2
    if boot_y2 <= boot_y1:
        return None

    boot_roi = frame[boot_y1:boot_y2, x1:x2]
    hsv = cv2.cvtColor(boot_roi, cv2.COLOR_BGR2HSV)

    # Turf green mask
    turf_mask = cv2.inRange(hsv, (32, 35, 35), (85, 255, 255))
    fg_mask = cv2.bitwise_not(turf_mask)

    fg_pixels = cv2.countNonZero(fg_mask)
    if fg_pixels < 15:
        # Minimum foreground pixel guard: prevents 0/0 NaN in histogram correlation
        return None

    hist = cv2.calcHist([hsv], [0, 1], fg_mask, [16, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=1.0, norm_type=cv2.NORM_L1)
    return hist


def compare_boot_histograms(
    hist1: Optional[np.ndarray],
    hist2: Optional[np.ndarray],
    min_sim_thresh: float = 0.70,
) -> Tuple[bool, float]:
    """
    Compares two boot histograms using Bhattacharyya distance on L1-normalized histograms.
    Similarity = 1.0 - d_Bhattacharyya (range [0.0, 1.0]).
    If either histogram is None (fewer than 15 foreground pixels), appearance gate is bypassed.
    """
    if hist1 is None or hist2 is None:
        # Minimum foreground pixel guard: skip appearance gate
        return True, 1.0

    d_bhatt = float(cv2.compareHist(hist1, hist2, cv2.HISTCMP_BHATTACHARYYA))
    sim = max(0.0, 1.0 - d_bhatt)
    return (sim >= min_sim_thresh), sim


def accumulate_gmc_warp(gmc_history: Dict[int, np.ndarray], t1: int, t2: int) -> np.ndarray:
    """
    Accumulates 2x3 affine warps from frame t1 to frame t2 into a single 3x3 homography matrix.
    T = prod_{t=t1+1}^{t2} [M_t; 0 0 1].
    """
    T = np.eye(3, dtype=np.float64)
    if t1 == t2 or not gmc_history:
        return T

    if t2 > t1:
        # Collect recorded warps strictly between t1 and t2 in ascending order
        keys = sorted([k for k in gmc_history.keys() if t1 < k <= t2])
        for f in keys:
            M = gmc_history[f]
            if M is None:
                continue
            M3 = np.eye(3, dtype=np.float64)
            M3[:2, :] = M
            T = M3 @ T
    else:
        # Collect recorded warps between t2 and t1 in descending order
        keys = sorted([k for k in gmc_history.keys() if t2 < k <= t1], reverse=True)
        for f in keys:
            M = gmc_history[f]
            if M is None:
                continue
            M3 = np.eye(3, dtype=np.float64)
            M3[:2, :] = M
            try:
                inv_M3 = np.linalg.inv(M3)
                T = inv_M3 @ T
            except np.linalg.LinAlgError:
                pass

    return T


def stitch_tracklets_gmc(
    lifecycles: Dict[int, TrackletLifecycle],
    gmc_history: Dict[int, np.ndarray],
    frame_cache: Dict[int, np.ndarray],
    max_gap_frames: int = 45,
    max_spatial_dist_px: float = 85.0,
    min_boot_sim: float = 0.70,
) -> int:
    """
    Stitches fragmented tracklets using:
    1. Hard Team-ID gating: merges allowed only if teams match.
    2. Camera Motion Compensation (GMC) warp accumulation from t1 to t2.
    3. Exponential velocity damping (gamma = 0.85^Delta_t) to prevent 900px overshoot during camera pans.
    4. Boot appearance gating using Bhattacharyya distance with fg_pixels >= 15 guard.
    """
    if len(lifecycles) < 2:
        return 0

    stitched_count = 0
    merged_ids = set()

    sorted_lcs = sorted(lifecycles.values(), key=lambda lc: lc.start_frame)

    for i, lc_a in enumerate(sorted_lcs):
        if lc_a.track_id in merged_ids:
            continue

        best_b = None
        min_stitch_dist = float("inf")

        t1 = lc_a.end_frame
        bbox_a = lc_a.bboxes[-1]
        p_a = np.array([(bbox_a[0] + bbox_a[2]) / 2.0, (bbox_a[1] + bbox_a[3]) / 2.0], dtype=np.float64)

        # Estimate player's terminal velocity vector (px/frame)
        v_player = np.zeros(2, dtype=np.float64)
        if len(lc_a.bboxes) >= 2 and len(lc_a.frame_indices) >= 2:
            dt_tail = float(max(1, lc_a.frame_indices[-1] - lc_a.frame_indices[-2]))
            p_prev = np.array([
                (lc_a.bboxes[-2][0] + lc_a.bboxes[-2][2]) / 2.0,
                (lc_a.bboxes[-2][1] + lc_a.bboxes[-2][3]) / 2.0,
            ], dtype=np.float64)
            v_player = (p_a - p_prev) / dt_tail
            # Clip player velocity to physically plausible range (max 15 px/frame)
            v_mag = np.linalg.norm(v_player)
            if v_mag > 15.0:
                v_player = (v_player / v_mag) * 15.0

        for j in range(i + 1, len(sorted_lcs)):
            lc_b = sorted_lcs[j]
            if lc_b.track_id in merged_ids or lc_b.track_id == lc_a.track_id:
                continue

            t2 = lc_b.start_frame
            gap = t2 - t1

            if gap <= 0:
                continue
            if gap > max_gap_frames:
                break

            # Hard Team-ID gating: reject cross-team merges
            if lc_a.team != "unknown" and lc_b.team != "unknown" and lc_a.team != lc_b.team:
                continue

            # Warp p_a into frame t2 coordinates using accumulated GMC warp
            T_warp = accumulate_gmc_warp(gmc_history, t1, t2)
            p_a_hom = np.array([p_a[0], p_a[1], 1.0], dtype=np.float64)
            p_warped_hom = T_warp @ p_a_hom
            w_div = max(1e-6, p_warped_hom[2])
            p_cam2 = np.array([p_warped_hom[0] / w_div, p_warped_hom[1] / w_div], dtype=np.float64)

            # Exponential velocity damping (gamma = 0.85^Delta_t)
            # Integrated displacement: sum_{tau=0}^{gap-1} 0.85^tau = (1 - 0.85^gap) / (1 - 0.85)
            damp_sum = (1.0 - (0.85 ** gap)) / (1.0 - 0.85)
            p_pred = p_cam2 + v_player * damp_sum

            # Target position of tracklet B at t2
            bbox_b = lc_b.bboxes[0]
            p_b = np.array([(bbox_b[0] + bbox_b[2]) / 2.0, (bbox_b[1] + bbox_b[3]) / 2.0], dtype=np.float64)

            spatial_dist = float(np.linalg.norm(p_pred - p_b))
            if spatial_dist > max_spatial_dist_px:
                continue

            # Boot appearance gating
            f1_img = frame_cache.get(t1)
            f2_img = frame_cache.get(t2)
            if f1_img is not None and f2_img is not None:
                hist_a = extract_boot_histogram(f1_img, bbox_a)
                hist_b = extract_boot_histogram(f2_img, bbox_b)
                passes_boot, _ = compare_boot_histograms(hist_a, hist_b, min_sim_thresh=min_boot_sim)
                if not passes_boot:
                    continue

            if spatial_dist < min_stitch_dist:
                min_stitch_dist = spatial_dist
                best_b = lc_b

        if best_b is not None:
            # Stitch tracklet B into tracklet A
            lc_a.end_frame = best_b.end_frame
            lc_a.frame_indices.extend(best_b.frame_indices)
            lc_a.bboxes.extend(best_b.bboxes)
            lc_a.confidences.extend(best_b.confidences)
            lc_a.is_interpolated.extend(best_b.is_interpolated)
            if lc_a.team == "unknown" and best_b.team != "unknown":
                lc_a.team = best_b.team

            merged_ids.add(best_b.track_id)
            stitched_count += 1

    # Remove stitched tracklets
    for tid in merged_ids:
        lifecycles.pop(tid, None)

    return stitched_count
