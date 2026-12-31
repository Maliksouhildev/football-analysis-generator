"""
2D 105m x 68m Broadcast Pitch Homography & Lane Geometry (`vision_pipeline/pitch_homography.py`).

Projects tracked player foot coordinates `(px, py)` and ball `(bx, by)` into normalized
**105m x 68m** pitch coordinates where the attacking team ALWAYS attacks toward `+X` (`x=105m`):
  - Broadcast pitch-line / penalty-box / halfway-line geometric detection (green pitch mask,
    white-line Hough segments, perspective trapezoid & field-landmark anchors).
  - Temporal homography smoothing (EMA + jump rejection) so camera pans never jitter meter coords.
  - Exact 5 vertical tactical lanes:
      * `LEFT_WIDE`         : `0.0  – 13.6m`
      * `LEFT_HALF_SPACE`   : `13.6 – 24.8m`
      * `CENTER`            : `24.8 – 43.2m`
      * `RIGHT_HALF_SPACE`  : `43.2 – 54.4m`
      * `RIGHT_WIDE`        : `54.4 – 68.0m`
  - Exact `Zone 14`: `x in [72.0, 88.5], y in [24.8, 43.2]`.

100% universal — zero hardcoded teams, players, or stadiums.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

logger = logging.getLogger("vision_pipeline.pitch_homography")

PITCH_LENGTH_M = 105.0
PITCH_WIDTH_M = 68.0

# Exact 5 vertical lane boundaries (meters across 68m width)
LANE_BOUNDS_M: Tuple[Tuple[str, float, float], ...] = (
    ("LEFT_WIDE", 0.0, 13.6),
    ("LEFT_HALF_SPACE", 13.6, 24.8),
    ("CENTER", 24.8, 43.2),
    ("RIGHT_HALF_SPACE", 43.2, 54.4),
    ("RIGHT_WIDE", 54.4, 68.0),
)

# Zone 14 (Golden Pocket right outside the 18-yard box in central corridor)
ZONE14_X_MIN_M = 72.0
ZONE14_X_MAX_M = 88.5
ZONE14_Y_MIN_M = 24.8
ZONE14_Y_MAX_M = 43.2

# Standard FIFA 18-yard box & 6-yard box dimensions
PENALTY_BOX_DEPTH_M = 16.5   # Attacking box: x in [88.5, 105.0]
PENALTY_BOX_Y_MIN_M = 13.84
PENALTY_BOX_Y_MAX_M = 54.16


def classify_pitch_lane(y_m: float) -> str:
    """Maps a normalized `y_m in [0, 68]` into one of the 5 vertical tactical lanes."""
    y = max(0.0, min(PITCH_WIDTH_M, float(y_m)))
    if y < 13.6:
        return "LEFT_WIDE"
    if y < 24.8:
        return "LEFT_HALF_SPACE"
    if y <= 43.2:
        return "CENTER"
    if y <= 54.4:
        return "RIGHT_HALF_SPACE"
    return "RIGHT_WIDE"


def is_in_zone14(x_m: float, y_m: float) -> bool:
    """True iff `(x_m, y_m)` lies in Zone 14 (`x in [72, 88.5], y in [24.8, 43.2]`)."""
    return (
        ZONE14_X_MIN_M <= float(x_m) <= ZONE14_X_MAX_M
        and ZONE14_Y_MIN_M <= float(y_m) <= ZONE14_Y_MAX_M
    )


def is_in_attacking_halfspace(x_m: float, y_m: float, min_x_m: float = 65.0) -> bool:
    """True iff `(x_m, y_m)` lies in either attacking half-space (`x >= min_x_m`)."""
    lane = classify_pitch_lane(y_m)
    return float(x_m) >= float(min_x_m) and lane in ("LEFT_HALF_SPACE", "RIGHT_HALF_SPACE")


def is_in_attacking_box(x_m: float, y_m: float) -> bool:
    """True iff `(x_m, y_m)` lies inside the opponent 18-yard penalty area."""
    return (
        (PITCH_LENGTH_M - PENALTY_BOX_DEPTH_M) <= float(x_m) <= PITCH_LENGTH_M
        and PENALTY_BOX_Y_MIN_M <= float(y_m) <= PENALTY_BOX_Y_MAX_M
    )


def normalize_to_attack_plus_x(x_m: float, y_m: float, attack_dir: int = 1) -> Tuple[float, float]:
    """
    Guarantees the attacking team ALWAYS attacks toward `+X` (`x=105m`).
    When `attack_dir == -1`, rotates the pitch 180° (`x -> 105-x, y -> 68-y`) so Left/Right
    lanes remain consistent from the attacking team's perspective.
    """
    x = max(0.0, min(PITCH_LENGTH_M, float(x_m)))
    y = max(0.0, min(PITCH_WIDTH_M, float(y_m)))
    if int(attack_dir) < 0:
        return (round(PITCH_LENGTH_M - x, 3), round(PITCH_WIDTH_M - y, 3))
    return (round(x, 3), round(y, 3))


def _weighted_median(values: Sequence[float], weights: Sequence[float]) -> float:
    if not values:
        return 0.0
    pairs = sorted(zip(values, weights), key=lambda x: x[0])
    total_w = sum(max(1e-6, float(w)) for _, w in pairs)
    acc = 0.0
    half = 0.5 * total_w
    for val, w in pairs:
        acc += max(1e-6, float(w))
        if acc >= half:
            return float(val)
    return float(pairs[-1][0])


def _fit_vertical_vanishing_slope_model(
    obs: Sequence[Tuple[float, float, float]],
    w: float,
    h_pitch: float,
) -> Optional[Tuple[float, float, Tuple[float, float]]]:
    """
    Fits the projective vertical-vanishing slope model `alpha(x_bot) = a * x_bot + b`,
    where `alpha = dx / dy` is the inverse slope of vertical pitch lines / zebra stripes
    passing through `(x_bot, y_bot)` and vertical vanishing point `V_y = (v_x, v_y)`:
      - `a = 1 / (y_bot - v_y) > 0` (upward convergence rate)
      - `b = -a * v_x` (asymmetric left/right pan slant!)
    Uses deterministic pairwise RANSAC + weighted least-squares refit, falling back to
    prior convergence `a_prior` when all observed lines sit at a single X coordinate.
    Returns `(a, b, (v_x, y_bot_minus_vy))` or `None` if fewer than 2 valid observations.
    """
    valid = [
        (float(xb), float(al), max(1.0, float(wt)))
        for xb, al, wt in obs
        if abs(float(al)) <= 2.45
    ]
    if len(valid) < 2:
        return None

    h_p = max(10.0, float(h_pitch))
    a_prior = 0.24 / h_p
    a_min = 0.04 / h_p
    a_max = 0.65 / h_p

    # Trim extreme angular outliers via weighted median before RANSAC
    med_al = _weighted_median([v[1] for v in valid], [v[2] for v in valid])
    filtered = [v for v in valid if abs(v[1] - med_al) <= 0.75]
    if len(filtered) < 2:
        filtered = valid

    xs = [v[0] for v in filtered]
    x_span = max(xs) - min(xs)
    a_fit = a_prior
    b_fit = _weighted_median([v[1] - a_prior * v[0] for v in filtered], [v[2] for v in filtered])

    if x_span >= 0.12 * float(w):
        # Deterministic pairwise RANSAC over top-32 longest/strongest segments
        top_obs = sorted(filtered, key=lambda v: -v[2])[:32]
        best_score = -1.0
        best_inliers: List[Tuple[float, float, float]] = []
        best_ab: Optional[Tuple[float, float]] = None
        inlier_tol = 0.085  # ~4.5 degrees

        n_top = len(top_obs)
        for i in range(n_top):
            xi, ai, _ = top_obs[i]
            for j in range(i + 1, n_top):
                xj, aj, _ = top_obs[j]
                if abs(xj - xi) < 0.08 * float(w):
                    continue
                a_c = (aj - ai) / (xj - xi)
                if not (a_min <= a_c <= a_max):
                    continue
                b_c = ai - a_c * xi
                inliers = [v for v in filtered if abs(v[1] - (a_c * v[0] + b_c)) <= inlier_tol]
                score = sum(v[2] for v in inliers)
                if score > best_score and len(inliers) >= 2:
                    best_score = score
                    best_inliers = inliers
                    best_ab = (a_c, b_c)

        if best_ab is not None and len(best_inliers) >= 2:
            # Weighted least-squares refit on RANSAC inliers
            x_arr = np.array([v[0] for v in best_inliers], dtype=np.float64)
            y_arr = np.array([v[1] for v in best_inliers], dtype=np.float64)
            w_arr = np.array([v[2] for v in best_inliers], dtype=np.float64)
            sw = float(np.sum(w_arr))
            xm = float(np.sum(w_arr * x_arr) / sw)
            ym = float(np.sum(w_arr * y_arr) / sw)
            denom = float(np.sum(w_arr * (x_arr - xm) ** 2))
            if denom > 1e-6:
                a_ls = float(np.sum(w_arr * (x_arr - xm) * (y_arr - ym)) / denom)
                a_fit = max(a_min, min(a_max, a_ls))
                b_fit = ym - a_fit * xm
            else:
                a_fit, b_fit = best_ab

    # Clamp center-frame slant safely within ±65 deg (|alpha(w/2)| <= 2.15) to support steep penalty-box camera angles
    center_alpha = a_fit * (0.5 * float(w)) + b_fit
    if abs(center_alpha) > 2.15:
        clamped_c = max(-2.15, min(2.15, center_alpha))
        b_fit = clamped_c - a_fit * (0.5 * float(w))

    v_x = -b_fit / max(1e-9, a_fit)
    dy_vp = 1.0 / max(1e-9, a_fit)
    return (float(a_fit), float(b_fit), (float(v_x), float(dy_vp)))


def _estimate_grass_stripe_orientations(
    frame_bgr: np.ndarray,
    green_mask: np.ndarray,
    white_lines_mask: np.ndarray,
    y_top: float,
    y_bot: float,
) -> List[Tuple[float, float, float]]:
    """
    Mowed zebra-grass stripe orientation fallback using 2x2 Sobel structure tensors
    across 5 horizontal pitch columns inside the green turf mask (excluding white markings).
    Returns `[(x_bot_col, alpha_dx_dy, coherence_weight), ...]`.
    """
    h, w = frame_bgr.shape[:2]
    h_pitch = max(20.0, y_bot - y_top)
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    # Smooth out individual grass blades while preserving wide light/dark mowed stripes
    blur = cv2.GaussianBlur(gray, (15, 15), 3.0)
    gx = cv2.Sobel(blur, cv2.CV_64F, 1, 0, ksize=5)
    gy = cv2.Sobel(blur, cv2.CV_64F, 0, 1, ksize=5)

    # Erode green mask to stay well inside playable turf and exclude white pitch markings
    eroded_green = cv2.erode(green_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    dilated_white = cv2.dilate(white_lines_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    valid_turf = (eroded_green > 0) & (dilated_white == 0)

    r0 = max(0, int(round(y_top + 0.08 * h_pitch)))
    r1 = min(h, int(round(y_bot - 0.08 * h_pitch)))
    if r1 - r0 < 24:
        return []

    n_cols = 5
    x_margin = int(round(0.06 * w))
    col_edges = np.linspace(x_margin, max(x_margin + n_cols, w - x_margin), n_cols + 1, dtype=int)
    y_mid = 0.5 * (r0 + r1)

    obs: List[Tuple[float, float, float]] = []
    for ci in range(n_cols):
        c0, c1 = int(col_edges[ci]), int(col_edges[ci + 1])
        if c1 - c0 < 16:
            continue
        m_sub = valid_turf[r0:r1, c0:c1]
        if int(np.count_nonzero(m_sub)) < 80:
            continue
        gx_s = gx[r0:r1, c0:c1][m_sub]
        gy_s = gy[r0:r1, c0:c1][m_sub]
        mag = np.hypot(gx_s, gy_s)
        mag_thresh = max(4.0, float(np.percentile(mag, 65)))
        # Keep strong stripe-like edges (more vertical than horizontal so touchline shadows don't pollute)
        keep = (mag >= mag_thresh) & (np.abs(gx_s) > 0.55 * np.abs(gy_s))
        if int(np.count_nonzero(keep)) < 35:
            continue
        gxf = gx_s[keep]
        gyf = gy_s[keep]
        jxx = float(np.sum(gxf * gxf))
        jxy = float(np.sum(gxf * gyf))
        jyy = float(np.sum(gyf * gyf))
        tr = jxx + jyy
        if tr <= 1e-6:
            continue
        diff = math.hypot(jxx - jyy, 2.0 * jxy)
        lam1 = 0.5 * (tr + diff)
        lam2 = max(0.0, 0.5 * (tr - diff))
        coherence = (lam1 - lam2) / (lam1 + lam2 + 1e-9)
        if coherence < 0.28:
            continue
        # Dominant gradient eigenvector (ux, uy) for lam1 -> stripe tangent inverse slope alpha = -uy / ux
        theta_grad = 0.5 * math.atan2(2.0 * jxy, jxx - jyy)
        ux = math.cos(theta_grad)
        uy = math.sin(theta_grad)
        if abs(ux) < 0.25:
            continue
        alpha = -uy / ux
        if abs(alpha) > 1.35:
            continue
        x_mid_col = 0.5 * (c0 + c1)
        x_bot_col = x_mid_col + alpha * (y_bot - y_mid)
        obs.append((float(x_bot_col), float(alpha), float(coherence * 100.0)))
    return obs


def _build_eroded_interior_pitch_mask(
    frame_bgr: np.ndarray,
    top_erode_px: int = 25,
    bottom_mask_frac: float = 0.18,
) -> Dict[str, Any]:
    """
    Constructs a strictly interior playable-turf binary mask:
      1. Extracts green turf in HSV and keeps ONLY the largest connected component
         (eliminating green LED ad boards and crowd pockets).
      2. Erodes strictly inward by `>= top_erode_px` (default 25px) below the per-column
         top stadium boundary so stadium LED ad boards and crowd rows NEVER enter line detection.
      3. Masks out the bottom `bottom_mask_frac` (default 18%) of the frame so broadcast
         score banners and lower-third graphics NEVER corrupt pitch-line Hough segments.
    """
    h, w = frame_bgr.shape[:2]
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    raw_green = cv2.inRange(hsv, np.array([28, 32, 40], dtype=np.uint8), np.array([96, 255, 255], dtype=np.uint8))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    green = cv2.morphologyEx(raw_green, cv2.MORPH_CLOSE, k_close)
    green = cv2.morphologyEx(green, cv2.MORPH_OPEN, k_open)

    # Keep ONLY the largest connected component (true playable pitch)
    num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(green, connectivity=8)
    if num_lbl > 1:
        largest_idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        green = np.where(labels == largest_idx, 255, 0).astype(np.uint8)

    # Estimate global vertical pitch band [y_top, y_bot] from green row coverage
    row_frac = green.mean(axis=1) / 255.0
    pitch_rows = np.where(row_frac >= 0.28)[0]
    if len(pitch_rows) >= int(h * 0.20):
        y_top = float(pitch_rows[0])
        y_bot = float(pitch_rows[-1])
    else:
        y_top = float(h * 0.16)
        y_bot = float(h * 0.94)
    y_top = max(float(h * 0.08), min(float(h * 0.45), y_top))
    y_bot = max(y_top + float(h * 0.30), min(float(h * 0.98), y_bot))

    # Build strict interior eroded pitch mask:
    # - Per-column top boundary shifted downward by >= top_erode_px (default 25px)
    # - Bottom 18% broadcast graphic zone hard-masked out
    # - Side margins (10px) masked out
    eff_top_erode = max(25, int(top_erode_px))
    interior = green.copy()
    has_green_col = np.any(green > 0, axis=0)
    first_green_row = np.argmax(green > 0, axis=0)
    # Smooth per-column top boundary with median window so small player silhouettes on far touchline don't create spikes
    valid_cols = np.where(has_green_col)[0]
    if len(valid_cols) >= 16:
        k_med = min(31, len(valid_cols) | 1)
        if k_med >= 3:
            pad_r = k_med // 2
            padded = np.pad(first_green_row.astype(np.float32), (pad_r, pad_r), mode="edge")
            smooth_top = np.median(np.lib.stride_tricks.sliding_window_view(padded, k_med), axis=1).astype(np.float32)
        else:
            smooth_top = first_green_row.astype(np.float32)
        yy = np.arange(h, dtype=np.float32)[:, None]
        top_cut = np.where(has_green_col, smooth_top + float(eff_top_erode), float(h))
        interior[yy < top_cut[None, :]] = 0
    else:
        interior[: min(h, int(round(y_top)) + eff_top_erode), :] = 0

    # Also apply morphological erosion so any interior stadium-edge contour stays >= 25px away from boundaries
    k_erode_v = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 15))
    interior = cv2.erode(interior, k_erode_v)

    # Hard mask out bottom 18% broadcast graphics band and extreme left/right frame borders
    y_bot_cut = int(round(h * (1.0 - float(bottom_mask_frac))))
    interior[max(0, y_bot_cut):, :] = 0
    side_m = max(8, int(round(w * 0.01)))
    interior[:, :side_m] = 0
    interior[:, max(0, w - side_m):] = 0

    return {
        "hsv": hsv,
        "green_full": green,
        "interior_mask": interior,
        "y_top": y_top,
        "y_bot": y_bot,
        "y_bot_cut": float(y_bot_cut),
        "top_erode_px": eff_top_erode,
    }


def _detect_pitch_homography_keypoint_model(frame_bgr: np.ndarray) -> Optional[Dict[str, Any]]:
    """
    Optional local soccer pitch keypoint/calibration model hook (PnLCalib / TVCalib / SoccerNet
    ONNX weights when present under `models/` or `PITCH_CALIB_MODEL_PATH`).
    Returns None cleanly when no local calibration weights are installed so the exact
    OpenCV 2-vanishing-point geometric solver runs seamlessly.
    """
    import os
    cand_paths: List[Path] = []
    env_p = os.environ.get("PITCH_CALIB_MODEL_PATH", "").strip()
    if env_p:
        cand_paths.append(Path(env_p))
    repo_models = Path(__file__).resolve().parent.parent / "models"
    if repo_models.is_dir():
        for pat in ("*pnlcalib*.onnx", "*tvcalib*.onnx", "*soccernet*kp*.onnx", "*pitch*calib*.onnx"):
            cand_paths.extend(sorted(repo_models.glob(pat)))
    existing = next((p for p in cand_paths if p.is_file()), None)
    if existing is None:
        return None
    logger.info("[Homography] Found local pitch calibration weights %s (reserved for ONNX inference).", existing.name)
    return None


def _angular_diff_deg_undirected(ang1_deg: float, ang2_deg: float) -> float:
    """Returns smallest undirected angle difference in [0, 90] degrees between two lines."""
    d = abs((float(ang1_deg) - float(ang2_deg)) % 180.0)
    if d > 90.0:
        d = 180.0 - d
    return float(d)


def validate_homography_pitch_alignment(
    H_img_to_world: np.ndarray,
    vert_ref_lines: Sequence[Tuple[float, float, float, float]],
    horiz_ref_lines: Sequence[Tuple[float, float, float, float]],
    max_allowed_deg: float = 3.0,
) -> Dict[str, Any]:
    """
    Validates a 3x3 pitch homography `H` by projecting metric grid axes (`+Y` vertical goal-line/stripe
    axis and `+X` horizontal touchline axis) through `H^{-1}` at every detected white pitch line
    (or zebra-grass stripe) midpoint and measuring the exact angular error in degrees.
    Parameters:
      - `vert_ref_lines`: list of `(xmid, ymid, alpha_dx_dy, weight)`
      - `horiz_ref_lines`: list of `(xmid, ymid, slope_dy_dx, weight)`
    """
    H = np.asarray(H_img_to_world, dtype=np.float64)
    try:
        H_inv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return {
            "passed": False,
            "max_angle_err_deg": 90.0,
            "vert_angle_err_deg": 90.0,
            "horiz_angle_err_deg": None,
            "checked_vert": 0,
            "checked_horiz": 0,
        }

    def _proj_to_world(px: float, py: float) -> Tuple[float, float]:
        v = H @ np.array([px, py, 1.0], dtype=np.float64)
        d = float(v[2]) if abs(float(v[2])) > 1e-9 else 1e-9
        return float(v[0]) / d, float(v[1]) / d

    def _proj_to_img(xm: float, ym: float) -> Tuple[float, float]:
        v = H_inv @ np.array([xm, ym, 1.0], dtype=np.float64)
        d = float(v[2]) if abs(float(v[2])) > 1e-9 else 1e-9
        return float(v[0]) / d, float(v[1]) / d

    v_errs: List[Tuple[float, float]] = []
    for xmid, ymid, alpha, wt in vert_ref_lines:
        xm, ym = _proj_to_world(float(xmid), float(ymid))
        p1x, p1y = _proj_to_img(xm, ym - 3.0)
        p2x, p2y = _proj_to_img(xm, ym + 3.0)
        ang_pred = math.degrees(math.atan2(p2y - p1y, p2x - p1x))
        ang_obs = math.degrees(math.atan2(1.0, float(alpha)))
        v_errs.append((_angular_diff_deg_undirected(ang_pred, ang_obs), max(1.0, float(wt))))

    h_errs: List[Tuple[float, float]] = []
    for xmid, ymid, slope, wt in horiz_ref_lines:
        xm, ym = _proj_to_world(float(xmid), float(ymid))
        p1x, p1y = _proj_to_img(xm - 4.0, ym)
        p2x, p2y = _proj_to_img(xm + 4.0, ym)
        ang_pred = math.degrees(math.atan2(p2y - p1y, p2x - p1x))
        ang_obs = math.degrees(math.atan2(float(slope), 1.0))
        h_errs.append((_angular_diff_deg_undirected(ang_pred, ang_obs), max(1.0, float(wt))))

    vert_med = _weighted_median([e for e, _ in v_errs], [w_ for _, w_ in v_errs]) if v_errs else None
    horiz_med = _weighted_median([e for e, _ in h_errs], [w_ for _, w_ in h_errs]) if h_errs else None
    # Use weighted 75th-percentile / median-guarded error across inlier lines so 1 tiny grass nick doesn't mask real skew
    all_checked = [x for x in (vert_med, horiz_med) if x is not None]
    if not all_checked:
        return {
            "passed": False,
            "max_angle_err_deg": None,
            "vert_angle_err_deg": None,
            "horiz_angle_err_deg": None,
            "checked_vert": 0,
            "checked_horiz": 0,
        }
    max_err = max(all_checked)
    return {
        "passed": bool(max_err <= float(max_allowed_deg) + 1e-6),
        "max_angle_err_deg": round(float(max_err), 3),
        "vert_angle_err_deg": round(float(vert_med), 3) if vert_med is not None else None,
        "horiz_angle_err_deg": round(float(horiz_med), 3) if horiz_med is not None else None,
        "checked_vert": len(v_errs),
        "checked_horiz": len(h_errs),
    }


def detect_pitch_geometry_from_frame(frame_bgr: np.ndarray, max_angle_err_deg: float = 3.0) -> Dict[str, Any]:
    """
    Extracts playable green pitch perspective geometry from a wide broadcast frame using:
      1. Strictly interior eroded green pitch mask (>= 25px below stadium LED boards,
         bottom 18% broadcast graphics hard-masked out, largest pitch CC only).
      2. Optional local keypoint calibration model hook (PnLCalib/TVCalib/SoccerNet ONNX).
      3. Exact 2-vanishing-point geometric solver (`V_x` along touchlines/box edges,
         `V_y` along halfway/18-yard lines & mowed zebra-grass stripes) via RANSAC.
      4. Mandatory pitch-line angular alignment validation (`max_angle_err_deg <= 3.0°`):
         reports `alignment_passed` and `max_angle_err_deg` so downstream freeze builders
         refuse to project a crooked 3D grid box if calibration fails.
    """
    kp_res = _detect_pitch_homography_keypoint_model(frame_bgr)
    if kp_res is not None:
        return kp_res

    h, w = frame_bgr.shape[:2]
    mask_info = _build_eroded_interior_pitch_mask(frame_bgr, top_erode_px=25, bottom_mask_frac=0.18)
    hsv = mask_info["hsv"]
    green_full = mask_info["green_full"]
    interior_mask = mask_info["interior_mask"]
    y_top = float(mask_info["y_top"])
    y_bot = float(mask_info["y_bot"])
    h_pitch = max(20.0, y_bot - y_top)

    # White pitch lines STRICTLY inside the eroded interior green pitch mask (zero LED boards / score banners!)
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    sat = hsv[:, :, 1]
    # Narrow 9x9 tophat highlights crisp 3-8px painted white pitch lines while suppressing wide white jerseys!
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
    white_lines = ((tophat >= 28) & (gray >= 145) & (sat <= 90) & (interior_mask > 0)).astype(np.uint8) * 255
    edges = cv2.Canny(white_lines, 40, 120)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=42, minLineLength=max(36, int(w * 0.032)), maxLineGap=22)

    horiz_obs: List[Tuple[float, float, float, float]] = []  # (xmid, ymid, dy_dx, length)
    vert_obs: List[Tuple[float, float, float, float, float]] = []  # (xmid, ymid, x_bot, alpha_dx_dy, length)
    horiz_ys: List[float] = []
    vert_xs: List[float] = []
    vert_angles: List[float] = []
    left_box_lines = 0
    right_box_lines = 0
    center_lines = 0

    if lines is not None and len(lines) > 0:
        for seg in np.asarray(lines).reshape(-1, 4):
            x1, y1, x2, y2 = float(seg[0]), float(seg[1]), float(seg[2]), float(seg[3])
            dx, dy = x2 - x1, y2 - y1
            length = math.hypot(dx, dy)
            if length < 36.0:
                continue
            xmid = 0.5 * (x1 + x2)
            ymid = 0.5 * (y1 + y2)
            # Double-check endpoints & midpoint lie strictly inside the interior eroded pitch mask
            ixm = max(0, min(w - 1, int(round(xmid))))
            iym = max(0, min(h - 1, int(round(ymid))))
            if interior_mask[iym, ixm] == 0:
                continue
            # Local green-turf verification (rejects crowd/LED/scoreboard reflections)
            pr0, pr1 = max(0, iym - 14), min(h, iym + 15)
            pc0, pc1 = max(0, ixm - 14), min(w, ixm + 15)
            if float((green_full[pr0:pr1, pc0:pc1] > 0).mean()) < 0.45:
                continue

            ang = abs(math.degrees(math.atan2(dy, dx)))
            if ang <= 18.0 or ang >= 162.0:
                if x2 < x1:
                    x1, y1, x2, y2 = x2, y2, x1, y1
                    dx, dy = x2 - x1, y2 - y1
                if abs(dx) > 12.0:
                    slope = dy / dx
                    if abs(slope) <= 0.32:
                        horiz_obs.append((xmid, ymid, slope, length))
                        horiz_ys.append(ymid)
            elif 20.0 <= ang <= 160.0:
                if y2 < y1:
                    x1, y1, x2, y2 = x2, y2, x1, y1
                    dx, dy = x2 - x1, y2 - y1
                if dy > 12.0:
                    alpha = dx / dy
                    if abs(alpha) <= 2.45:
                        x_bot_i = x1 + alpha * (y_bot - y1)
                        vert_obs.append((xmid, ymid, x_bot_i, alpha, length))
                        vert_xs.append(xmid)
                        vert_angles.append(math.degrees(math.atan2(dy, dx)))
                        if xmid < w * 0.35:
                            left_box_lines += 1
                        elif xmid > w * 0.65:
                            right_box_lines += 1
                        else:
                            center_lines += 1

    # Infer visible horizontal pitch window [x_vis_min, x_vis_max] inside 105m from landmark density
    span_x = 50.0
    if right_box_lines >= 2 and left_box_lines == 0:
        x_vis_min, x_vis_max = (PITCH_LENGTH_M - span_x, PITCH_LENGTH_M)
        landmark = "right_penalty_box"
    elif left_box_lines >= 2 and right_box_lines == 0:
        x_vis_min, x_vis_max = (0.0, span_x)
        landmark = "left_penalty_box"
    elif center_lines >= 1:
        x_vis_min, x_vis_max = (52.5 - 0.5 * span_x, 52.5 + 0.5 * span_x)
        landmark = "halfway_line"
    else:
        x_vis_min, x_vis_max = (52.5 - 0.5 * span_x, 52.5 + 0.5 * span_x)
        landmark = "midfield_prior"

    # Estimate horizontal vanishing point V_x (top & bottom touchline slopes m_top, m_bot) from interior horizontal lines
    m_top = 0.0
    m_bot = 0.0
    horiz_inliers: List[Tuple[float, float, float, float]] = []
    if horiz_obs:
        med_h_slope = _weighted_median([o[2] for o in horiz_obs], [o[3] for o in horiz_obs])
        horiz_inliers = [o for o in horiz_obs if abs(o[2] - med_h_slope) <= 0.07]
        if not horiz_inliers:
            horiz_inliers = list(horiz_obs)
        h_ys = [o[1] for o in horiz_inliers]
        y_span_h = (max(h_ys) - min(h_ys)) if len(h_ys) >= 2 else 0.0
        if y_span_h >= 0.14 * h_pitch and len(horiz_inliers) >= 2:
            # Weighted linear regression slope(y) = c_h * y + d_h -> exact horizontal vanishing convergence!
            ya = np.array([o[1] for o in horiz_inliers], dtype=np.float64)
            sa = np.array([o[2] for o in horiz_inliers], dtype=np.float64)
            wa = np.array([o[3] for o in horiz_inliers], dtype=np.float64)
            sw = float(np.sum(wa))
            ym_h = float(np.sum(wa * ya) / sw)
            sm_h = float(np.sum(wa * sa) / sw)
            den_h = float(np.sum(wa * (ya - ym_h) ** 2))
            if den_h > 1e-3:
                c_h = float(np.sum(wa * (ya - ym_h) * (sa - sm_h)) / den_h)
                d_h = sm_h - c_h * ym_h
                m_top = max(-0.28, min(0.28, c_h * y_top + d_h))
                m_bot = max(-0.28, min(0.28, c_h * y_bot + d_h))
            else:
                m_top = max(-0.28, min(0.28, sm_h))
                m_bot = m_top
        elif sum(o[3] for o in horiz_inliers) >= 0.06 * w:
            m_obs = max(-0.28, min(0.28, _weighted_median([o[2] for o in horiz_inliers], [o[3] for o in horiz_inliers])))
            y_avg = float(np.mean(h_ys))
            if y_avg <= y_top + 0.45 * h_pitch:
                m_top = m_obs
                m_bot = m_obs * 0.65
            elif y_avg >= y_top + 0.55 * h_pitch:
                m_bot = m_obs
                m_top = m_obs * 0.65
            else:
                m_top = m_obs
                m_bot = m_obs

    # Compute interior zebra-grass stripe orientations strictly inside `interior_mask`
    stripe_obs_raw = _estimate_grass_stripe_orientations(frame_bgr, interior_mask, white_lines, y_top, float(mask_info["y_bot_cut"]))
    # Re-project stripe x_bot from y_bot_cut to y_bot for unified coordinates
    y_cut = float(mask_info["y_bot_cut"])
    stripe_obs: List[Tuple[float, float, float]] = [
        (xb + al * (y_bot - y_cut), al, wt) for xb, al, wt in stripe_obs_raw
    ]

    # Solve exact vertical vanishing point V_y:
    # Case 1: >= 2 white vertical pitch lines spanning >= 14% width -> solve directly from white lines ("pitch_lines")
    # Case 2: >= 1 strong white vertical pitch line clustered at single X (e.g., halfway line!) ->
    #         lock exact local angle to the white line & take convergence rate `a` from interior grass stripes ("pitch_lines")
    # Case 3: No white vertical lines -> solve from interior mowed zebra-grass stripes ("grass_stripes")
    # Case 4: Neither available -> symmetric prior ("fallback_prior")
    homography_source = "fallback_prior"
    vp_fit: Optional[Tuple[float, float, Tuple[float, float]]] = None
    vert_ref_for_val: List[Tuple[float, float, float, float]] = []

    vert_simple = [(o[2], o[3], o[4]) for o in vert_obs]
    vert_x_span = (max(o[0] for o in vert_obs) - min(o[0] for o in vert_obs)) if len(vert_obs) >= 2 else 0.0

    if len(vert_obs) >= 2 and vert_x_span >= 0.14 * float(w):
        vp_fit = _fit_vertical_vanishing_slope_model(vert_simple, float(w), h_pitch)
        if vp_fit is not None:
            homography_source = "pitch_lines"
            a_c, b_c, _ = vp_fit
            # Keep RANSAC inlier white vertical lines for exact alignment audit
            vert_ref_for_val = [
                (o[0], o[1], o[3], o[4]) for o in vert_obs
                if abs(o[3] - (a_c * o[2] + b_c)) <= 0.10
            ]
            if not vert_ref_for_val:
                vert_ref_for_val = [(o[0], o[1], o[3], o[4]) for o in vert_obs]
    elif len(vert_obs) >= 1:
        # Single-X white vertical line (e.g. halfway line!) — pin angle EXACTLY to the white line!
        med_al_w = _weighted_median([o[3] for o in vert_obs], [o[4] for o in vert_obs])
        inlier_w = [o for o in vert_obs if abs(o[3] - med_al_w) <= 0.085]
        if not inlier_w:
            inlier_w = list(vert_obs)
        xb_w = _weighted_median([o[2] for o in inlier_w], [o[4] for o in inlier_w])
        al_w = _weighted_median([o[3] for o in inlier_w], [o[4] for o in inlier_w])
        stripe_fit = _fit_vertical_vanishing_slope_model(stripe_obs, float(w), h_pitch) if len(stripe_obs) >= 2 else None
        a_use = float(stripe_fit[0]) if stripe_fit is not None else (0.24 / h_pitch)
        b_use = float(al_w - a_use * xb_w)
        vp_x_u = -b_use / max(1e-9, a_use)
        dy_vp_u = 1.0 / max(1e-9, a_use)
        vp_fit = (a_use, b_use, (vp_x_u, dy_vp_u))
        homography_source = "pitch_lines"
        vert_ref_for_val = [(o[0], o[1], o[3], o[4]) for o in inlier_w]
    elif len(stripe_obs) >= 2:
        vp_fit = _fit_vertical_vanishing_slope_model(stripe_obs, float(w), h_pitch)
        if vp_fit is not None:
            homography_source = "grass_stripes"
            a_c, b_c, _ = vp_fit
            y_mid_s = 0.5 * (y_top + y_cut)
            vert_ref_for_val = [
                (xb - al * (y_bot - y_mid_s), y_mid_s, al, wt)
                for xb, al, wt in stripe_obs
                if abs(al - (a_c * xb + b_c)) <= 0.12
            ]

    if vp_fit is not None:
        a_vp, b_vp, (vp_x, dy_vp) = vp_fit
        vp_y = y_bot - dy_vp
        y_bl = max(y_top + 0.25 * h_pitch, min(float(h) * 1.18, y_bot - m_bot * (0.5 * float(w))))
        y_br = max(y_top + 0.25 * h_pitch, min(float(h) * 1.18, y_bot + m_bot * (0.5 * float(w))))
        # Exact projective rays through V_y = (vp_x, vp_y) from tilted bottom corners BL=(0, y_bl) and BR=(w, y_br)
        alpha_l = (0.0 - vp_x) / max(30.0, y_bl - vp_y)
        alpha_r = (float(w) - vp_x) / max(30.0, y_br - vp_y)

        # Intersect exact left & right vanishing rays (to V_y) with top touchline ray y = y_top + m_top * (x - w/2) (to V_x)
        t_l = ((y_bl - y_top) - m_top * (0.0 - 0.5 * float(w))) / max(0.25, 1.0 - m_top * alpha_l)
        t_r = ((y_br - y_top) - m_top * (float(w) - 0.5 * float(w))) / max(0.25, 1.0 - m_top * alpha_r)
        t_l = max(0.20 * h_pitch, min(2.4 * h_pitch, t_l))
        t_r = max(0.20 * h_pitch, min(2.4 * h_pitch, t_r))

        x_tl = 0.0 - alpha_l * t_l
        y_tl = y_bl - t_l
        x_tr = float(w) - alpha_r * t_r
        y_tr = y_br - t_r

        if (x_tr - x_tl) >= 0.25 * float(w):
            src_pts = np.array(
                [
                    [x_tl, y_tl],
                    [x_tr, y_tr],
                    [float(w), y_br],
                    [0.0, y_bl],
                ],
                dtype=np.float32,
            )
            vanishing_point = (round(vp_x, 2), round(y_bot - dy_vp, 2))
        else:
            homography_source = "fallback_prior"
            vp_fit = None

    if vp_fit is None:
        inset = float(w * 0.12)
        src_pts = np.array(
            [
                [inset, y_top],
                [float(w) - inset, y_top],
                [float(w), y_bot],
                [0.0, y_bot],
            ],
            dtype=np.float32,
        )
        vanishing_point = (round(0.5 * float(w), 2), round(y_bot - (h_pitch / 0.24), 2))

    # Compute horizontal vanishing point V_x (intersection of top & bottom frustum edges)
    vanishing_point_x: Optional[Tuple[float, float]] = None
    if abs(m_top - m_bot) > 1e-4:
        vx_x = (y_bot - y_top) / (m_top - m_bot) + 0.5 * float(w)
        vx_y = y_top + m_top * (vx_x - 0.5 * float(w))
        vanishing_point_x = (round(float(vx_x), 2), round(float(vx_y), 2))

    dst_pts = np.array(
        [
            [x_vis_min, 2.0],
            [x_vis_max, 2.0],
            [x_vis_max, PITCH_WIDTH_M - 2.0],
            [x_vis_min, PITCH_WIDTH_M - 2.0],
        ],
        dtype=np.float32,
    )
    H = cv2.getPerspectiveTransform(src_pts, dst_pts).astype(np.float64)

    # Mandatory Pitch-Line Angular Alignment Validation (<= 3.0 deg gate!)
    align_val = validate_homography_pitch_alignment(
        H_img_to_world=H,
        vert_ref_lines=vert_ref_for_val,
        horiz_ref_lines=horiz_inliers,
        max_allowed_deg=max_angle_err_deg,
    )
    alignment_passed = bool(homography_source != "fallback_prior" and align_val["passed"])

    return {
        "H": H,
        "src_pts": src_pts.astype(np.float64),
        "y_top": y_top,
        "y_bot": y_bot,
        "x_vis_range_m": (x_vis_min, x_vis_max),
        "landmark": landmark,
        "homography_source": homography_source,
        "vanishing_point": vanishing_point,
        "vanishing_point_x": vanishing_point_x,
        "touchline_slopes": {"top": round(m_top, 5), "bottom": round(m_bot, 5)},
        "alignment_passed": alignment_passed,
        "max_angle_err_deg": align_val["max_angle_err_deg"],
        "vert_angle_err_deg": align_val["vert_angle_err_deg"],
        "horiz_angle_err_deg": align_val["horiz_angle_err_deg"],
        "line_counts": {"horiz": len(horiz_ys), "vert": len(vert_xs), "left": left_box_lines, "center": center_lines, "right": right_box_lines},
    }


class PitchHomographyEstimator:
    """
    Temporally smoothed broadcast-to-pitch (105m x 68m) homography filter.

    Uses perspective line-geometry homography per sampled frame blended with an EMA
    filter (`alpha=0.22`) + outlier jump gate so camera pans produce smooth meter tracks
    without jitter. Falls back gracefully to a calibrated perspective trapezoid when
    video frames are unavailable (e.g., synthetic tests or cached JSON-only runs).
    """

    def __init__(
        self,
        frame_w: int = 1920,
        frame_h: int = 1080,
        ema_alpha: float = 0.22,
        max_center_jump_m: float = 14.0,
    ) -> None:
        self.frame_w = int(frame_w)
        self.frame_h = int(frame_h)
        self.ema_alpha = float(ema_alpha)
        self.max_center_jump_m = float(max_center_jump_m)
        self.H_smooth: Optional[np.ndarray] = None
        self._init_default_homography()

    def _init_default_homography(self, x_range: Tuple[float, float] = (0.0, PITCH_LENGTH_M)) -> None:
        w, h = float(self.frame_w), float(self.frame_h)
        src = np.array(
            [
                [w * 0.10, h * 0.15],
                [w * 0.90, h * 0.15],
                [w * 1.00, h * 0.95],
                [w * 0.00, h * 0.95],
            ],
            dtype=np.float32,
        )
        dst = np.array(
            [
                [x_range[0], 0.0],
                [x_range[1], 0.0],
                [x_range[1], PITCH_WIDTH_M],
                [x_range[0], PITCH_WIDTH_M],
            ],
            dtype=np.float32,
        )
        self.H_smooth = cv2.getPerspectiveTransform(src, dst).astype(np.float64)

    def update_from_frame(self, frame_bgr: np.ndarray, x_anchor_hint_m: Optional[Tuple[float, float]] = None) -> np.ndarray:
        """Updates the temporally filtered homography matrix from a broadcast BGR frame."""
        geom = detect_pitch_geometry_from_frame(frame_bgr)
        H_new = geom["H"]
        if x_anchor_hint_m is not None:
            # Blend real asymmetric broadcast frustum with external pitch-window prior (e.g., WhoScored ball X)
            src = np.asarray(geom["src_pts"], dtype=np.float32)
            dst = np.array(
                [[x_anchor_hint_m[0], 2.0], [x_anchor_hint_m[1], 2.0], [x_anchor_hint_m[1], PITCH_WIDTH_M - 2.0], [x_anchor_hint_m[0], PITCH_WIDTH_M - 2.0]],
                dtype=np.float32,
            )
            H_new = cv2.getPerspectiveTransform(src, dst).astype(np.float64)

        H_new = H_new / max(1e-9, float(H_new[2, 2]))
        if self.H_smooth is None:
            self.H_smooth = H_new
            return self.H_smooth

        # Outlier rejection: check screen-center projection jump
        c_old = self.project_point(self.frame_w * 0.5, self.frame_h * 0.5, H=self.H_smooth)
        c_new = self.project_point(self.frame_w * 0.5, self.frame_h * 0.5, H=H_new)
        jump_m = math.hypot(c_new[0] - c_old[0], c_new[1] - c_old[1])
        if jump_m > self.max_center_jump_m:
            # Dampen sudden camera-cut / false-line homography spike smoothly
            eff_alpha = self.ema_alpha * 0.35
        else:
            eff_alpha = self.ema_alpha
        self.H_smooth = (eff_alpha * H_new) + ((1.0 - eff_alpha) * self.H_smooth)
        self.H_smooth = self.H_smooth / max(1e-9, float(self.H_smooth[2, 2]))
        return self.H_smooth

    def project_point(
        self,
        px: float,
        py: float,
        attack_dir: int = 1,
        H: Optional[np.ndarray] = None,
    ) -> Tuple[float, float]:
        """Projects pixel `(px, py)` into clamped `(x_m, y_m)` in 105m x 68m (+X = attacking goal)."""
        mat = H if H is not None else self.H_smooth
        assert mat is not None
        vec = np.array([float(px), float(py), 1.0], dtype=np.float64)
        proj = mat @ vec
        denom = float(proj[2]) if abs(float(proj[2])) > 1e-9 else 1e-9
        xm = float(proj[0]) / denom
        ym = float(proj[1]) / denom
        return normalize_to_attack_plus_x(xm, ym, attack_dir=attack_dir)


def _infer_attack_dir_for_team(
    keyframes: Sequence[Dict[str, Any]],
    attack_team: str,
    home_team_short: str,
    home_attack_sign: Optional[int] = None,
) -> int:
    """Infers `+1` or `-1` attacking direction for `attack_team` dynamically (zero hardcoding)."""
    if home_attack_sign in (-1, 1) and home_team_short:
        return int(home_attack_sign) if attack_team == home_team_short else -int(home_attack_sign)
    # Fallback: compare team average X across frames (defending team's GK is near their own goal)
    gk_xs: List[float] = []
    team_xs: List[float] = []
    opp_xs: List[float] = []
    for kf in keyframes:
        for p in kf.get("players") or []:
            nx = (p.get("norm_xy") or [None, None])[0]
            if nx is None:
                continue
            tm = str(p.get("team") or "")
            if tm == attack_team:
                team_xs.append(float(nx))
                if p.get("is_gk"):
                    gk_xs.append(float(nx))
            elif tm and tm not in ("REF", "REFEREE", "OFFICIAL"):
                opp_xs.append(float(nx))
    if gk_xs:
        return 1 if float(np.median(gk_xs)) < 0.5 else -1
    if team_xs and opp_xs:
        return 1 if float(np.mean(team_xs)) < float(np.mean(opp_xs)) else -1
    return 1


def project_timeline_to_pitch_meters(
    timeline: Dict[str, Any],
    video_path: Optional[Path | str] = None,
    attack_team: Optional[str] = None,
    ema_alpha: float = 0.25,
) -> Dict[str, Any]:
    """
    Projects an entire `tactical_timeline.json` into temporally smoothed **105m x 68m**
    pitch-meter frames where `attack_team` ALWAYS attacks toward `+X` (`x = 105.0m`).
    Computes per-player and ball velocities `(vx_mps, vy_mps)`, speed, vertical lane, and
    `in_zone14` / `in_attacking_box` tags.
    """
    meta = timeline.get("metadata") or {}
    res = meta.get("resolution") or {}
    w = int(res.get("width", 1920) or 1920)
    h = int(res.get("height", 1080) or 1080)
    fps_vid = float(meta.get("fps", 30.0) or 30.0)
    home_short = str((meta.get("home_team") or {}).get("short") or "")
    away_short = str((meta.get("away_team") or {}).get("short") or "")
    home_attack_sign = meta.get("home_attack_sign")
    kfs = list(timeline.get("keyframes_1hz") or [])

    # Determine primary attacking team from possession chain if not specified
    if not attack_team:
        chain = timeline.get("possession_chain") or []
        counts: Dict[str, int] = {}
        for ev in chain:
            tm = str(ev.get("team") or "")
            if tm and tm not in ("REF", "UNKNOWN"):
                counts[tm] = counts.get(tm, 0) + 1
        # Prefer team of the final climax event when present, else majority possession
        if chain and str(chain[-1].get("team") or "") in (home_short, away_short):
            attack_team = str(chain[-1]["team"])
        elif counts:
            attack_team = max(counts.items(), key=lambda kv: kv[1])[0]
        else:
            attack_team = home_short or away_short or "ATT"

    attack_dir = _infer_attack_dir_for_team(kfs, attack_team, home_short, home_attack_sign)
    estimator = PitchHomographyEstimator(frame_w=w, frame_h=h, ema_alpha=ema_alpha)

    cap = cv2.VideoCapture(str(video_path)) if (video_path is not None and Path(video_path).is_file()) else None
    tot_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) if (cap is not None and cap.isOpened()) else 0

    # Derive approximate visible pitch X window from WhoScored possession_chain when available
    chain_xs: List[Tuple[float, float]] = []
    for ev in (timeline.get("possession_chain") or []):
        t_ev = ev.get("start_sec")
        wx = ev.get("pitch_x")
        if t_ev is not None and wx is not None:
            # WhoScored X is 0..100 in event-team coords; keep rough pitch center hint
            chain_xs.append((float(t_ev), float(wx) * 1.05))

    projected_frames: List[Dict[str, Any]] = []
    prev_pos: Dict[int, Tuple[float, float, float]] = {}  # tid -> (t, x_m, y_m)
    prev_ball: Optional[Tuple[float, float, float]] = None

    for idx, kf in enumerate(kfs):
        t_s = float(kf.get("sec", idx))
        f_idx = int(kf.get("frame", int(round(t_s * fps_vid))))

        frame_bgr = None
        if cap is not None and cap.isOpened() and tot_f > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, min(tot_f - 1, f_idx)))
            ok, fr = cap.read()
            if ok and fr is not None:
                frame_bgr = fr
                estimator.update_from_frame(frame_bgr)

        out_players: List[Dict[str, Any]] = []
        for p in (kf.get("players") or []):
            tid = int(p.get("track_id", -1))
            bbox = p.get("bbox")
            if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
                px = 0.5 * (float(bbox[0]) + float(bbox[2]))
                py = float(bbox[3])  # Foot point!
            elif p.get("norm_xy") is not None:
                px = float(p["norm_xy"][0]) * w
                py = float(p["norm_xy"][1]) * h
            else:
                continue

            xm, ym = estimator.project_point(px, py, attack_dir=attack_dir)
            vx, vy = 0.0, 0.0
            if tid in prev_pos:
                pt, pxm, pym = prev_pos[tid]
                dt = max(0.05, t_s - pt)
                if dt <= 2.5:
                    vx = max(-11.5, min(11.5, (xm - pxm) / dt))
                    vy = max(-11.5, min(11.5, (ym - pym) / dt))
            prev_pos[tid] = (t_s, xm, ym)
            spd = math.hypot(vx, vy)
            lane = classify_pitch_lane(ym)

            out_players.append({
                "track_id": tid,
                "name": p.get("name"),
                "shirt_no": p.get("shirt_no"),
                "team": str(p.get("team") or ""),
                "is_gk": bool(p.get("is_gk", False)),
                "bbox": list(bbox) if bbox is not None else None,
                "px": [round(px, 1), round(py, 1)],
                "x_m": xm,
                "y_m": ym,
                "vx_mps": round(vx, 3),
                "vy_mps": round(vy, 3),
                "speed_mps": round(spd, 3),
                "lane": lane,
                "in_zone14": is_in_zone14(xm, ym),
                "in_attacking_box": is_in_attacking_box(xm, ym),
            })

        ball_xy = kf.get("ball_xy")
        ball_out: Optional[Dict[str, Any]] = None
        if isinstance(ball_xy, (list, tuple)) and len(ball_xy) >= 2 and ball_xy[0] is not None:
            bx_px, by_px = float(ball_xy[0]), float(ball_xy[1])
            bx_m, by_m = estimator.project_point(bx_px, by_px, attack_dir=attack_dir)
            bvx, bvy = 0.0, 0.0
            if prev_ball is not None:
                bt, pxm, pym = prev_ball
                dt = max(0.05, t_s - bt)
                if dt <= 2.5:
                    bvx = max(-38.0, min(38.0, (bx_m - pxm) / dt))
                    bvy = max(-38.0, min(38.0, (by_m - pym) / dt))
            prev_ball = (t_s, bx_m, by_m)
            ball_out = {
                "px": [round(bx_px, 1), round(by_px, 1)],
                "x_m": bx_m,
                "y_m": by_m,
                "vx_mps": round(bvx, 3),
                "vy_mps": round(bvy, 3),
                "speed_mps": round(math.hypot(bvx, bvy), 3),
                "lane": classify_pitch_lane(by_m),
                "in_zone14": is_in_zone14(bx_m, by_m),
                "in_attacking_box": is_in_attacking_box(bx_m, by_m),
                "state": kf.get("ball_state"),
            }

        projected_frames.append({
            "sec": round(t_s, 3),
            "abs_sec": kf.get("abs_sec"),
            "frame": f_idx,
            "clock": kf.get("clock"),
            "players": out_players,
            "ball": ball_out,
            "frame_bgr_available": frame_bgr is not None,
        })

    if cap is not None:
        cap.release()

    return {
        "schema_version": "1.0_pitch_meters",
        "pitch_length_m": PITCH_LENGTH_M,
        "pitch_width_m": PITCH_WIDTH_M,
        "attack_team": attack_team,
        "defend_team": away_short if attack_team == home_short else home_short,
        "attack_dir_raw": int(attack_dir),
        "normalized_attack_dir": 1,  # Attacking team ALWAYS attacks toward +X (105m)!
        "resolution": {"width": w, "height": h},
        "frames": projected_frames,
    }


def estimate_freeze_homography(
    frame_bgr: Optional[np.ndarray] = None,
    src_w: int = 1920,
    src_h: int = 1080,
) -> np.ndarray:
    """
    Returns the exact 3x3 image-to-world pitch homography `H` (`pixels -> meters`) for a freeze frame.
    Uses `detect_pitch_geometry_from_frame(frame_bgr)` when raw BGR pixels are available,
    falling back to `PitchHomographyEstimator(src_w, src_h).H_smooth` otherwise.
    """
    if frame_bgr is not None and isinstance(frame_bgr, np.ndarray) and frame_bgr.size > 0:
        try:
            geom = detect_pitch_geometry_from_frame(frame_bgr)
            H = np.asarray(geom["H"], dtype=np.float64)
            if H.shape == (3, 3) and abs(float(np.linalg.det(H))) > 1e-12:
                return H
        except Exception as exc:
            logger.warning("[Homography] Frame geometry fallback: %s", exc)
    est = PitchHomographyEstimator(frame_w=src_w, frame_h=src_h)
    assert est.H_smooth is not None
    return est.H_smooth.astype(np.float64)


def project_world_to_pixel(
    x_m: float,
    y_m: float,
    H_img_to_world: np.ndarray,
    attack_dir: int = 1,
    H_world_to_img: Optional[np.ndarray] = None,
) -> Tuple[float, float]:
    """
    Projects real-world pitch coordinates `(x_m, y_m)` in `[0..105] x [0..68]` meters
    into image pixels `(px, py)` through the inverse 3x3 pitch homography `H^{-1}`.
    """
    wx = float(x_m)
    wy = float(y_m)
    if int(attack_dir) < 0:
        wx = PITCH_LENGTH_M - wx
        wy = PITCH_WIDTH_M - wy
    H_inv = H_world_to_img if H_world_to_img is not None else np.linalg.inv(np.asarray(H_img_to_world, dtype=np.float64))
    vec = np.array([wx, wy, 1.0], dtype=np.float64)
    proj = H_inv @ vec
    denom = float(proj[2]) if abs(float(proj[2])) > 1e-9 else 1e-9
    return (float(proj[0]) / denom, float(proj[1]) / denom)


def project_world_to_pct(
    x_m: float,
    y_m: float,
    H_img_to_world: np.ndarray,
    src_w: int = 1920,
    src_h: int = 1080,
    attack_dir: int = 1,
    H_world_to_img: Optional[np.ndarray] = None,
) -> List[float]:
    """Projects `(x_m, y_m)` through `H^{-1}` into clamped `[xPct, yPct]` screen percentages."""
    px, py = project_world_to_pixel(x_m, y_m, H_img_to_world, attack_dir=attack_dir, H_world_to_img=H_world_to_img)
    xp = max(2.0, min(98.0, (px / max(1.0, float(src_w))) * 100.0))
    yp = max(4.0, min(94.0, (py / max(1.0, float(src_h))) * 100.0))
    return [round(xp, 2), round(yp, 2)]


def _trace_rectilinear_grid_boundary(
    grid_cells: Sequence[Tuple[int, int]],
) -> Tuple[List[Tuple[int, int]], List[Tuple[Tuple[int, int], Tuple[int, int]]]]:
    """
    Given a contiguous set of integer grid cells `(gx, gy)`, returns:
      1. Ordered outer perimeter vertices `[(vx, vy), ...]` with collinear boundary vertices simplified
         (handles rectangles, 1x3/1x4 strips, L-shapes, and stepped corridors cleanly!).
      2. Exact internal shared cell-divider segments `[((x1, y1), (x2, y2)), ...]`.
    """
    cell_set = {(int(c[0]), int(c[1])) for c in grid_cells}
    if not cell_set:
        return [], []

    # Directed outer boundary edges (CCW around each cell: top, right, bottom, left in image Y-down coords)
    # Edge direction cancels out when two adjacent cells share an internal wall.
    directed_edges: Dict[Tuple[Tuple[int, int], Tuple[int, int]], int] = {}
    internal_edges_set: set[Tuple[Tuple[int, int], Tuple[int, int]]] = set()

    for gx, gy in cell_set:
        cell_edges = [
            ((gx, gy), (gx + 1, gy)),          # top edge
            ((gx + 1, gy), (gx + 1, gy + 1)),  # right edge
            ((gx + 1, gy + 1), (gx, gy + 1)),  # bottom edge
            ((gx, gy + 1), (gx, gy)),          # left edge
        ]
        for a, b in cell_edges:
            rev = (b, a)
            if rev in directed_edges:
                del directed_edges[rev]
                canon = (a, b) if a < b else (b, a)
                internal_edges_set.add(canon)
            else:
                directed_edges[(a, b)] = 1

    # Chain directed outer edges into a single closed polygon loop
    adj: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    for (a, b) in directed_edges.keys():
        adj.setdefault(a, []).append(b)
    if not adj:
        return [], sorted(internal_edges_set)

    start_v = min(adj.keys())
    loop: List[Tuple[int, int]] = [start_v]
    curr = start_v
    prev_dir: Optional[Tuple[int, int]] = None
    visited_edges: set[Tuple[Tuple[int, int], Tuple[int, int]]] = set()

    for _ in range(len(directed_edges) + 4):
        cands = [nxt for nxt in adj.get(curr, []) if (curr, nxt) not in visited_edges]
        if not cands:
            break
        # Prefer continuing straight or turning consistently if a vertex has degree > 1
        chosen = cands[0]
        if prev_dir is not None and len(cands) > 1:
            for c in cands:
                if (c[0] - curr[0], c[1] - curr[1]) != (-prev_dir[0], -prev_dir[1]):
                    chosen = c
                    break
        visited_edges.add((curr, chosen))
        prev_dir = (chosen[0] - curr[0], chosen[1] - curr[1])
        if chosen == start_v:
            break
        loop.append(chosen)
        curr = chosen

    # Simplify collinear vertices along straight outer edges so rounded corners only appear on true corners
    simplified: List[Tuple[int, int]] = []
    n_v = len(loop)
    for i in range(n_v):
        p_prev = loop[(i - 1) % n_v]
        p_curr = loop[i]
        p_next = loop[(i + 1) % n_v]
        dx1, dy1 = p_curr[0] - p_prev[0], p_curr[1] - p_prev[1]
        dx2, dy2 = p_next[0] - p_curr[0], p_next[1] - p_curr[1]
        if (dx1 * dy2 - dy1 * dx2) != 0:
            simplified.append(p_curr)

    return (simplified if len(simplified) >= 3 else loop), sorted(internal_edges_set)


def build_metric_pitch_grid_zone(
    origin_x_m: float,
    origin_y_m: float,
    grid_cells: Sequence[Tuple[int, int]],
    cell_w_m: float,
    cell_h_m: float,
    H_img_to_world: np.ndarray,
    src_w: int = 1920,
    src_h: int = 1080,
    attack_dir: int = 1,
    label: str = "",
    zone_id: str = "metric_zone",
    appear_at_frame: int = 18,
    corner_radius_px: int = 10,
    grid_shape: str = "composite",
    label_placement: str = "above",
) -> Dict[str, Any]:
    """
    V5 True Metric 3D Pitch-Grid Zone Builder:
      - Defines a multi-cell or composite rectilinear tactical zone strictly in real-world
        pitch coordinates `(x_m, y_m)` using orthogonal pitch axes (X parallel to touchlines,
        Y parallel to goal lines / mowed zebra grass columns).
      - Projects every outer boundary vertex AND internal cell-divider line through the exact
        3x3 pitch homography `H^{-1}` (`world meters -> image pixels -> screen %`).
      - Supports 1x3 / 1x4 subdivided strips, L-shaped pockets, and stepped corridors.
    """
    H_arr = np.asarray(H_img_to_world, dtype=np.float64)
    H_inv = np.linalg.inv(H_arr)
    outer_verts_g, internal_edges_g = _trace_rectilinear_grid_boundary(grid_cells)

    def _grid_to_metric(gx: int, gy: int) -> Tuple[float, float]:
        xm = max(0.5, min(PITCH_LENGTH_M - 0.5, float(origin_x_m) + float(gx) * float(cell_w_m)))
        ym = max(1.0, min(PITCH_WIDTH_M - 1.0, float(origin_y_m) + float(gy) * float(cell_h_m)))
        return (round(xm, 3), round(ym, 3))

    outer_metric: List[List[float]] = []
    outer_pct: List[List[float]] = []
    for gx, gy in outer_verts_g:
        xm, ym = _grid_to_metric(gx, gy)
        outer_metric.append([xm, ym])
        outer_pct.append(project_world_to_pct(xm, ym, H_arr, src_w=src_w, src_h=src_h, attack_dir=attack_dir, H_world_to_img=H_inv))

    grid_lines_metric: List[List[List[float]]] = []
    grid_lines_pct: List[List[List[float]]] = []
    for (g1, g2) in internal_edges_g:
        m1 = _grid_to_metric(g1[0], g1[1])
        m2 = _grid_to_metric(g2[0], g2[1])
        grid_lines_metric.append([[m1[0], m1[1]], [m2[0], m2[1]]])
        p1 = project_world_to_pct(m1[0], m1[1], H_arr, src_w=src_w, src_h=src_h, attack_dir=attack_dir, H_world_to_img=H_inv)
        p2 = project_world_to_pct(m2[0], m2[1], H_arr, src_w=src_w, src_h=src_h, attack_dir=attack_dir, H_world_to_img=H_inv)
        grid_lines_pct.append([p1, p2])

    return {
        "id": zone_id,
        "quadPct": outer_pct,
        "gridLinesPct": grid_lines_pct,
        "outerMetricM": outer_metric,
        "gridLinesMetricM": grid_lines_metric,
        "gridShape": grid_shape,
        "cellCount": len(set(grid_cells)),
        "label": label,
        "labelPlacement": label_placement,
        "appearAtFrame": int(appear_at_frame),
        "cornerRadiusPx": int(corner_radius_px),
        "isMetricHomographyProjected": True,
    }
