"""
tests/test_isolated_ball_carrier_detector.py
================================================================================
Unit & Regression Tests for Isolated Ball & Ball Carrier Detection Engine.
================================================================================
"""

import math
from pathlib import Path
import cv2
import numpy as np
import pytest

from src.vision.isolated_ball_carrier_detector import IsolatedBallCarrierDetector

REPO_ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = REPO_ROOT / "test_data" / "clasico_eval_dataset"


@pytest.fixture(scope="module")
def detector():
    return IsolatedBallCarrierDetector(yolo_model_path="yolov8x.pt")


def test_turf_segmentation_synthetic(detector):
    """Verifies that pitch grass is correctly segmented and upper touchline found."""
    # Create synthetic frame: top 200px is dark crowd/banners, bottom 880px is green grass
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    frame[:200, :] = (30, 30, 30)  # crowd
    # Grass BGR: approx (35, 130, 45) -> HSV approx H=63, S=186, V=130
    frame[200:, :] = (35, 130, 45)

    turf_mask, upper_touchline_y = detector.segment_pitch_turf(frame)
    assert upper_touchline_y <= 210
    assert turf_mask[500, 960] == 255
    assert turf_mask[50, 960] == 0


def test_annular_ring_verification(detector):
    """Verifies that circular balls surrounded by green turf pass annular verification."""
    # Create green grass patch with white ball in center
    frame = np.full((100, 100, 3), (35, 130, 45), dtype=np.uint8)
    # White ball at (50, 50) radius 4
    cv2.circle(frame, (50, 50), 4, (255, 255, 255), -1)

    ratio = detector.verify_turf_annular_ring(frame, 50.0, 50.0)
    assert ratio >= 0.80

    # Create solid white patch (e.g. ad board / jersey)
    white_frame = np.full((100, 100, 3), (255, 255, 255), dtype=np.uint8)
    ratio_white = detector.verify_turf_annular_ring(white_frame, 50.0, 50.0)
    assert ratio_white == 0.0


def test_kit_classification(detector):
    """Verifies referee (cyan), Real Madrid (white), and Barcelona (Blaugrana) kit classification."""
    # Referee cyan jersey: BGR approx (220, 180, 40)
    cyan_torso = np.full((30, 20, 3), (220, 180, 40), dtype=np.uint8)
    res_ref = detector._classify_kit(cyan_torso)
    assert res_ref["is_referee"] is True
    assert res_ref["team"] == "referee"

    # Real Madrid white jersey: BGR (240, 240, 240)
    white_torso = np.full((30, 20, 3), (240, 240, 240), dtype=np.uint8)
    res_rma = detector._classify_kit(white_torso)
    assert res_rma["is_referee"] is False
    assert res_rma["team"] == "Real Madrid"

    # Barcelona Blaugrana jersey: dark garnet/navy (40, 15, 60)
    barca_torso = np.full((30, 20, 3), (40, 15, 60), dtype=np.uint8)
    res_bar = detector._classify_kit(barca_torso)
    assert res_bar["is_referee"] is False
    assert res_bar["team"] == "FC Barcelona"


@pytest.mark.skipif(not (EVAL_DIR / "frame_01_min00_kickoff.jpg").exists(), reason="Dataset not found")
def test_frame_01_pedri_kickoff(detector):
    """Verifies ground truth on Frame 01: Pedri (#8) on ball at (627, 290)."""
    img = cv2.imread(str(EVAL_DIR / "frame_01_min00_kickoff.jpg"))
    res = detector.process_frame(img, match_clock="00:34")

    ball = res["ball"]
    assert ball is not None, "Ball must be detected on Frame 01"
    assert abs(ball["pos"][0] - 626.7) <= 15.0, f"Ball X out of range: {ball['pos']}"
    assert abs(ball["pos"][1] - 290.1) <= 15.0, f"Ball Y out of range: {ball['pos']}"
    assert ball["turf_ratio"] >= 0.80

    carrier = res["ball_carrier"]
    assert carrier is not None, "Ball carrier must be detected on Frame 01"
    assert carrier["name"] == "Pedri"
    assert carrier["number"] == 8
    assert carrier["team"] == "FC Barcelona"
    assert carrier["dist_px"] <= 35.0


@pytest.mark.skipif(not (EVAL_DIR / "frame_02_min30_shape_30m37s.jpg").exists(), reason="Dataset not found")
def test_frame_02_yamal_wing(detector):
    """Verifies ground truth on Frame 02: Lamine Yamal (#10) on ball at (1099, 965)."""
    img = cv2.imread(str(EVAL_DIR / "frame_02_min30_shape_30m37s.jpg"))
    res = detector.process_frame(img, match_clock="30:37")

    ball = res["ball"]
    assert ball is not None, "Ball must be detected on Frame 02"
    assert abs(ball["pos"][0] - 1098.9) <= 25.0, f"Ball X out of range: {ball['pos']}"
    assert abs(ball["pos"][1] - 964.5) <= 25.0, f"Ball Y out of range: {ball['pos']}"

    carrier = res["ball_carrier"]
    assert carrier is not None, "Ball carrier must be detected on Frame 02"
    assert carrier["name"] == "Lamine Yamal"
    assert carrier["number"] == 10
    assert carrier["team"] == "FC Barcelona"


@pytest.mark.skipif(not (EVAL_DIR / "frame_05_min62_duel_62m44s.png").exists(), reason="Dataset not found")
def test_frame_05_cucurella_duel(detector):
    """Verifies ground truth on Frame 05: Marc Cucurella (#17) on ball at (561, 458)."""
    img = cv2.imread(str(EVAL_DIR / "frame_05_min62_duel_62m44s.png"))
    res = detector.process_frame(img, match_clock="62:44")

    ball = res["ball"]
    assert ball is not None, "Ball must be detected on Frame 05"
    assert abs(ball["pos"][0] - 560.8) <= 25.0, f"Ball X out of range: {ball['pos']}"
    assert abs(ball["pos"][1] - 458.2) <= 25.0, f"Ball Y out of range: {ball['pos']}"

    carrier = res["ball_carrier"]
    assert carrier is not None, "Ball carrier must be detected on Frame 05"
    assert carrier["name"] == "Marc Cucurella"
    assert carrier["number"] == 17
    assert carrier["team"] == "Real Madrid"
