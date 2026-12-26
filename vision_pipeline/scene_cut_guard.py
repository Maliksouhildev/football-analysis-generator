"""
Scene-Cut & Non-Tactical Replay Guard (Milestone P2).

Keeps multi-minute and full 90-minute broadcast tracking clean by:
  1. Detecting hard broadcast camera cuts using HSV H-S histogram chi-square distance
     and downscaled grayscale frame MAD spikes (with debounce cooldown).
  2. Classifying each shot as `TACTICAL_WIDE` vs `NON_TACTICAL` (close-ups, crowd shots,
     replays) when green turf ratio < 0.25 or detected players < 5 persists for >= 10 frames.
  3. Emitting deterministic reset signals on every camera cut so callers cleanly close
     active Pass 1 tracks, reset `phaseCorrelate`, increment ball `segment_id`, and skip
     `NON_TACTICAL` frames so replays never corrupt tracking or WhoScored sync.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


TACTICAL_WIDE = "TACTICAL_WIDE"
NON_TACTICAL = "NON_TACTICAL"


@dataclass
class ShotDecision:
    frame_idx: int
    is_cut: bool
    shot_class: str
    skip_frame: bool
    shot_id: int
    ball_segment_id: int
    chi_square: float
    frame_mad: float
    turf_ratio: float
    detected_players: int
    reset_phase_correlate: bool
    close_active_tracks: bool
    reason: str = ""


def compute_hsv_hs_hist(frame_bgr: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Computes a normalized 32x16 Hue-Saturation histogram for chi-square cut detection."""
    small = cv2.resize(frame_bgr, (160, 90), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hist_mask = None
    if mask is not None:
        hist_mask = cv2.resize(mask, (160, 90), interpolation=cv2.INTER_NEAREST)
    hist = cv2.calcHist([hsv], [0, 1], hist_mask, [32, 16], [0, 180, 0, 256]).astype(np.float32)
    total = float(hist.sum())
    if total > 1e-6:
        hist /= total
    return hist


def hsv_chi_square_distance(h1: np.ndarray, h2: np.ndarray) -> float:
    """Symmetric chi-square distance between two normalized histograms (0 = identical)."""
    denom = h1 + h2 + 1e-8
    diff = h1 - h2
    return float(0.5 * np.sum((diff * diff) / denom))


def compute_green_turf_ratio(
    frame_bgr: np.ndarray,
    mask_top: int = 0,
    mask_bottom: Optional[int] = None,
) -> float:
    """Fraction of pixels inside the playable ROI matching football pitch green HSV range."""
    h_img = frame_bgr.shape[0]
    y0 = max(0, int(mask_top))
    y1 = min(h_img, int(mask_bottom) if mask_bottom is not None else h_img)
    if y1 <= y0:
        return 0.0
    roi = frame_bgr[y0:y1, :]
    small = cv2.resize(roi, (160, max(16, int(round(90 * (y1 - y0) / max(1, h_img))))), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    turf = cv2.inRange(hsv, (30, 25, 20), (90, 255, 255))
    return float(np.count_nonzero(turf)) / float(max(1, turf.size))


@dataclass
class SceneCutGuard:
    """
    Stateful per-frame camera-cut detector and TACTICAL_WIDE / NON_TACTICAL classifier.

    Parameters
    ----------
    chi_sq_thresh : float
        HSV H-S chi-square distance above which a camera cut is triggered.
    mad_thresh : float
        Downscaled grayscale Mean Absolute Difference (0..255) above which a cut is triggered.
    min_turf_ratio : float
        Minimum green turf fraction required for a `TACTICAL_WIDE` shot (default 0.25).
    min_players : int
        Minimum detected pitch players required for a `TACTICAL_WIDE` shot (default 5).
    non_tactical_min_frames : int
        Consecutive failing frames required to classify a shot as `NON_TACTICAL` (default 10).
    recovery_min_frames : int
        Consecutive passing frames required to return from `NON_TACTICAL` to `TACTICAL_WIDE`.
    cut_cooldown_frames : int
        Minimum video-frame gap between consecutive triggered cuts (prevents flash double-triggers).
    """

    chi_sq_thresh: float = 0.35
    mad_thresh: float = 34.0
    min_turf_ratio: float = 0.25
    min_players: int = 5
    non_tactical_min_frames: int = 10
    recovery_min_frames: int = 3
    cut_cooldown_frames: int = 4

    shot_id: int = 0
    ball_segment_id: int = 0
    shot_class: str = TACTICAL_WIDE
    cut_frames: List[int] = field(default_factory=list)
    skipped_non_tactical_frames: List[int] = field(default_factory=list)
    non_tactical_spans: List[Tuple[int, int]] = field(default_factory=list)

    _prev_hist: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    _prev_gray: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    _last_cut_frame: int = field(default=-10**9, init=False, repr=False)
    _low_streak: int = field(default=0, init=False, repr=False)
    _ok_streak: int = field(default=0, init=False, repr=False)
    _non_tactical_start: Optional[int] = field(default=None, init=False, repr=False)

    def evaluate_frame(
        self,
        frame_idx: int,
        frame_bgr: np.ndarray,
        detected_players: int,
        turf_ratio: Optional[float] = None,
        mask_top: int = 0,
        mask_bottom: Optional[int] = None,
    ) -> ShotDecision:
        """
        Evaluates a broadcast frame for (a) camera cut and (b) TACTICAL_WIDE vs NON_TACTICAL.

        Returns a `ShotDecision` carrying exact reset signals for Pass 1, phaseCorrelate,
        and Pass 2A ball `segment_id`.
        """
        small_gray = cv2.resize(
            cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY),
            (160, 90),
            interpolation=cv2.INTER_AREA,
        )
        hist = compute_hsv_hs_hist(frame_bgr)

        if turf_ratio is None:
            eff_turf = compute_green_turf_ratio(frame_bgr, mask_top=mask_top, mask_bottom=mask_bottom)
        else:
            eff_turf = float(turf_ratio)

        chi_sq = 0.0
        mad = 0.0
        is_cut = False
        reasons: List[str] = []

        if self._prev_hist is not None and self._prev_gray is not None:
            chi_sq = hsv_chi_square_distance(self._prev_hist, hist)
            mad = float(np.mean(np.abs(small_gray.astype(np.float32) - self._prev_gray.astype(np.float32))))
            cooldown_ok = (frame_idx - self._last_cut_frame) >= self.cut_cooldown_frames
            # Trigger on strong chi-square OR strong MAD (paired with mild secondary change to ignore white flashes)
            if cooldown_ok and (
                chi_sq >= self.chi_sq_thresh
                or (mad >= self.mad_thresh and chi_sq >= self.chi_sq_thresh * 0.45)
                or mad >= self.mad_thresh * 1.45
            ):
                is_cut = True
                reasons.append(f"camera_cut(chi2={chi_sq:.3f},mad={mad:.1f})")

        self._prev_hist = hist
        self._prev_gray = small_gray

        if is_cut:
            self.shot_id += 1
            self.ball_segment_id += 1
            self._last_cut_frame = int(frame_idx)
            self.cut_frames.append(int(frame_idx))
            # Reset hysteresis streaks cleanly at every hard camera cut
            self._low_streak = 0
            self._ok_streak = 0
            if self._non_tactical_start is not None:
                self.non_tactical_spans.append((self._non_tactical_start, int(frame_idx) - 1))
                self._non_tactical_start = None
            # Fresh cut immediately resets class based on the new shot's turf + players
            if eff_turf < self.min_turf_ratio or int(detected_players) < self.min_players:
                self._low_streak = 1
                self.shot_class = TACTICAL_WIDE if self.non_tactical_min_frames > 1 else NON_TACTICAL
            else:
                self.shot_class = TACTICAL_WIDE

        passes_tactical = (eff_turf >= self.min_turf_ratio) and (int(detected_players) >= self.min_players)
        if passes_tactical:
            self._low_streak = 0
            self._ok_streak += 1
            if self.shot_class == NON_TACTICAL and (self._ok_streak >= self.recovery_min_frames or is_cut):
                self.shot_class = TACTICAL_WIDE
                if self._non_tactical_start is not None:
                    self.non_tactical_spans.append((self._non_tactical_start, int(frame_idx) - 1))
                    self._non_tactical_start = None
                reasons.append("recovered_tactical_wide")
        else:
            self._ok_streak = 0
            self._low_streak += 1
            fail_tag = f"turf={eff_turf:.2f}<{self.min_turf_ratio}" if eff_turf < self.min_turf_ratio else f"players={detected_players}<{self.min_players}"
            if self._low_streak >= self.non_tactical_min_frames:
                if self.shot_class != NON_TACTICAL:
                    self._non_tactical_start = int(frame_idx)
                    self.ball_segment_id += 1
                self.shot_class = NON_TACTICAL
                reasons.append(f"non_tactical({fail_tag},streak={self._low_streak})")

        skip = self.shot_class == NON_TACTICAL
        if skip:
            self.skipped_non_tactical_frames.append(int(frame_idx))

        return ShotDecision(
            frame_idx=int(frame_idx),
            is_cut=is_cut,
            shot_class=self.shot_class,
            skip_frame=skip,
            shot_id=self.shot_id,
            ball_segment_id=self.ball_segment_id,
            chi_square=round(chi_sq, 4),
            frame_mad=round(mad, 2),
            turf_ratio=round(eff_turf, 4),
            detected_players=int(detected_players),
            reset_phase_correlate=is_cut,
            close_active_tracks=is_cut,
            reason="; ".join(reasons),
        )

    def finalize(self, last_frame_idx: int) -> Dict[str, Any]:
        """Closes any open NON_TACTICAL span and returns compact telemetry."""
        if self._non_tactical_start is not None:
            self.non_tactical_spans.append((self._non_tactical_start, int(last_frame_idx)))
            self._non_tactical_start = None
        return {
            "total_shots": self.shot_id + 1,
            "camera_cuts": len(self.cut_frames),
            "cut_frames": list(self.cut_frames),
            "final_ball_segment_id": self.ball_segment_id,
            "skipped_non_tactical_count": len(self.skipped_non_tactical_frames),
            "non_tactical_spans": [list(sp) for sp in self.non_tactical_spans],
        }


def apply_cut_segment_breaks(
    ball_cache: Dict[int, Optional[Dict[str, Any]]],
    cut_frames: Sequence[int],
) -> Dict[int, Optional[Dict[str, Any]]]:
    """
    Re-indexes `segment_id` monotonically across every camera cut frame so no ball
    interpolation or rendering line can ever bridge across a broadcast scene cut.
    """
    cuts_sorted = sorted(set(int(cf) for cf in cut_frames if cf is not None))
    if not cuts_sorted or not ball_cache:
        return ball_cache

    new_seg = 0
    prev_old_seg: Optional[int] = None
    prev_f: Optional[int] = None
    cut_ptr = 0

    for f_idx in sorted(ball_cache.keys()):
        crossed_cut = False
        while cut_ptr < len(cuts_sorted) and f_idx >= cuts_sorted[cut_ptr]:
            if prev_f is not None:
                crossed_cut = True
            cut_ptr += 1

        entry = ball_cache[f_idx]
        if entry is None:
            prev_f = f_idx
            continue
        old_seg = entry.get("segment_id")
        if crossed_cut or (prev_old_seg is not None and old_seg != prev_old_seg):
            new_seg += 1
        entry["segment_id"] = new_seg
        prev_old_seg = old_seg
        prev_f = f_idx

    return ball_cache
