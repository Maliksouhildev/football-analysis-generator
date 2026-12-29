"""Unit tests for Golden Plate: action_anchor, pitch_homography, and 28 tactical archetypes."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from vision_pipeline.action_anchor import _validate_climax_result, anchor_climax_action
from vision_pipeline.pitch_homography import (
    PITCH_LENGTH_M,
    PITCH_WIDTH_M,
    PitchHomographyEstimator,
    classify_pitch_lane,
    is_in_zone14,
    normalize_to_attack_plus_x,
)
from vision_pipeline.tactical_archetypes import (
    ALL_ARCHETYPE_IDS,
    detect_all_tactical_archetypes,
)


def _mk_player(
    tid: int,
    team: str,
    x_m: float,
    y_m: float,
    vx: float = 0.0,
    vy: float = 0.0,
    name: str | None = None,
    is_gk: bool = False,
) -> dict:
    return {
        "track_id": tid,
        "team": team,
        "name": name or f"P{tid}",
        "is_gk": is_gk,
        "x_m": float(x_m),
        "y_m": float(y_m),
        "vx_mps": float(vx),
        "vy_mps": float(vy),
        "speed_mps": float((vx * vx + vy * vy) ** 0.5),
    }


def _mk_plate(frames: list[dict], attack_team: str = "ATT", defend_team: str = "DEF") -> dict:
    return detect_all_tactical_archetypes(
        {
            "attack_team": attack_team,
            "defend_team": defend_team,
            "frames": frames,
        }
    )


def _find(plate: dict, aid: str) -> dict | None:
    return next((d for d in plate["archetypes"] if d["archetype_id"] == aid), None)


class TestGoldenPlateEngine(unittest.TestCase):
    def test_00_universal_zero_hardcoding_and_registry(self) -> None:
        self.assertGreaterEqual(len(ALL_ARCHETYPE_IDS), 26)
        required_26 = {
            "LOW_BLOCK", "MID_BLOCK", "HIGH_PRESS", "GEGENPRESS", "PRESSING_TRIGGER",
            "COVER_SHADOW", "BROKEN_PRESS_LINK", "OFFSIDE_TRAP", "MAN_VS_ZONAL",
            "REST_DEFENSE", "COMPACTNESS_SCORE", "RUN_IN_BEHIND", "VACATED_SPACE_DUMMY",
            "OVERLAP_UNDERLAP", "THIRD_MAN_RUN", "FALSE_9_DROP", "PINNING",
            "RAUMDEUTER_ARRIVAL", "BETWEEN_THE_LINES", "ZONE14_OR_HALFSPACE",
            "LINE_BREAKING_PASS", "OVERLOAD_TO_ISOLATE", "CUT_BACK", "COUNTERATTACK",
            "DIRECT_SECOND_BALL", "INVERTED_FB_BOX_MID", "POSITIONAL_GRID_SUPERIORITY",
            "TIKI_TAKA_PROBE",
        }
        self.assertTrue(required_26.issubset(set(ALL_ARCHETYPE_IDS)))
        for mod_p in (
            Path("vision_pipeline/action_anchor.py"),
            Path("vision_pipeline/pitch_homography.py"),
            Path("vision_pipeline/tactical_archetypes.py"),
        ):
            src = mod_p.read_text(encoding="utf-8").lower()
            for forbidden in ("barcelona", "real madrid", "mbapp", "valverde", "lunin", "el clasico"):
                self.assertNotIn(forbidden, src, f"Hardcoded match string '{forbidden}' in {mod_p}")

    def test_01_pitch_homography_lanes_zone14_and_plus_x_normalization(self) -> None:
        self.assertEqual(classify_pitch_lane(5.0), "LEFT_WIDE")
        self.assertEqual(classify_pitch_lane(18.0), "LEFT_HALF_SPACE")
        self.assertEqual(classify_pitch_lane(34.0), "CENTER")
        self.assertEqual(classify_pitch_lane(48.0), "RIGHT_HALF_SPACE")
        self.assertEqual(classify_pitch_lane(62.0), "RIGHT_WIDE")

        self.assertTrue(is_in_zone14(80.0, 34.0))
        self.assertFalse(is_in_zone14(65.0, 34.0))
        self.assertFalse(is_in_zone14(80.0, 18.0))

        self.assertEqual(normalize_to_attack_plus_x(20.0, 10.0, attack_dir=1), (20.0, 10.0))
        self.assertEqual(normalize_to_attack_plus_x(20.0, 10.0, attack_dir=-1), (85.0, 58.0))

        est = PitchHomographyEstimator(frame_w=1920, frame_h=1080)
        x1, y1 = est.project_point(960, 540, attack_dir=1)
        self.assertTrue(0.0 <= x1 <= PITCH_LENGTH_M and 0.0 <= y1 <= PITCH_WIDTH_M)

    def test_02_low_block_and_compactness(self) -> None:
        frames = []
        for t in range(5):
            defs = [
                _mk_player(11, "DEF", 92.0, 20.0),
                _mk_player(12, "DEF", 93.0, 30.0),
                _mk_player(13, "DEF", 93.0, 40.0),
                _mk_player(14, "DEF", 92.0, 50.0),
                _mk_player(15, "DEF", 82.0, 24.0),
                _mk_player(16, "DEF", 81.0, 34.0),
                _mk_player(17, "DEF", 82.0, 44.0),
                _mk_player(99, "REF", 50.0, 34.0),  # Must be excluded!
            ]
            atts = [_mk_player(1, "ATT", 68.0, 34.0), _mk_player(2, "ATT", 75.0, 18.0)]
            frames.append({"sec": float(t), "players": atts + defs, "ball": {"x_m": 69.0, "y_m": 34.0}})
        plate = _mk_plate(frames)
        lb = _find(plate, "LOW_BLOCK")
        self.assertIsNotNone(lb, f"LOW_BLOCK missing: {[d['archetype_id'] for d in plate['archetypes']]}")
        self.assertGreaterEqual(lb["confidence"], 75)
        self.assertGreater(plate["referees_excluded_count"], 0)
        self.assertIsNotNone(_find(plate, "COMPACTNESS_SCORE"))

    def test_03_high_press_and_broken_press_link(self) -> None:
        frames = []
        for t in range(4):
            atts = [_mk_player(1, "ATT", 24.0, 34.0), _mk_player(2, "ATT", 42.0, 34.0)]
            defs = [
                _mk_player(11, "DEF", 30.0 - t * 0.5, 34.0, vx=-3.0, vy=0.0),  # Active presser closing carrier
                _mk_player(12, "DEF", 32.0 - t * 0.5, 28.0, vx=-2.5, vy=1.5),  # 2nd high presser
                _mk_player(13, "DEF", 34.0 - t * 0.5, 40.0, vx=-2.2, vy=-1.2), # 3rd high presser
            ]
            frames.append({"sec": float(t), "players": atts + defs, "ball": {"x_m": 24.5, "y_m": 34.0}})
        plate_hp = _mk_plate(frames)
        hp = _find(plate_hp, "HIGH_PRESS")
        self.assertIsNotNone(hp)
        self.assertEqual(hp["metrics"]["pressers_count"], 3)

        # Broken press link: 1 presser jumps, nearest support sits 15m away passive
        frames_bp = []
        for t in range(3):
            atts = [_mk_player(1, "ATT", 35.0, 34.0), _mk_player(2, "ATT", 52.0, 34.0)]
            defs = [
                _mk_player(11, "DEF", 41.0, 34.0, vx=-3.2, vy=0.0),  # Lead presser jumps
                _mk_player(12, "DEF", 58.0, 34.0, vx=0.1, vy=0.0),   # Passive support 17m behind!
            ]
            frames_bp.append({"sec": float(t), "players": atts + defs, "ball": {"x_m": 35.2, "y_m": 34.0}})
        plate_bp = _mk_plate(frames_bp)
        bp = _find(plate_bp, "BROKEN_PRESS_LINK")
        self.assertIsNotNone(bp)
        self.assertGreaterEqual(bp["metrics"]["press_split_gap_m"], 15.0)

    def test_04_cover_shadow(self) -> None:
        frames = []
        for t in range(3):
            atts = [
                _mk_player(1, "ATT", 40.0, 34.0),  # Carrier
                _mk_player(2, "ATT", 60.0, 34.0),  # Forward option
            ]
            defs = [
                _mk_player(11, "DEF", 47.0, 34.4, vx=-1.5, vy=0.0),  # Directly in cover shadow lane!
            ]
            frames.append({"sec": float(t), "players": atts + defs, "ball": {"x_m": 40.3, "y_m": 34.0}})
        plate = _mk_plate(frames)
        cs = _find(plate, "COVER_SHADOW")
        self.assertIsNotNone(cs)
        self.assertLessEqual(cs["metrics"]["lane_block_perp_dist_m"], 1.0)

    def test_05_run_in_behind_untracked_and_tracked(self) -> None:
        # Untracked sprint in behind
        f_un = [
            {
                "sec": float(t),
                "players": [
                    _mk_player(1, "ATT", 74.0 + t * 6.0, 22.0, vx=6.0, vy=0.0),
                    _mk_player(11, "DEF", 76.0 + t * 1.0, 27.0, vx=1.0, vy=0.0),
                ],
                "ball": {"x_m": 60.0, "y_m": 30.0},
            }
            for t in range(3)
        ]
        p_un = _mk_plate(f_un)
        r_un = _find(p_un, "RUN_IN_BEHIND")
        self.assertIsNotNone(r_un)
        self.assertEqual(r_un["sub_tag"], "UNTRACKED")

        # Tracked sprint in behind
        f_tr = [
            {
                "sec": float(t),
                "players": [
                    _mk_player(1, "ATT", 74.0 + t * 5.5, 22.0, vx=5.5, vy=0.0),
                    _mk_player(11, "DEF", 75.5 + t * 5.0, 23.0, vx=5.0, vy=0.0),
                ],
                "ball": {"x_m": 60.0, "y_m": 30.0},
            }
            for t in range(3)
        ]
        p_tr = _mk_plate(f_tr)
        r_tr = _find(p_tr, "RUN_IN_BEHIND")
        self.assertIsNotNone(r_tr)
        self.assertEqual(r_tr["sub_tag"], "TRACKED")

    def test_06_vacated_space_dummy_run(self) -> None:
        frames = [
            {
                "sec": 0.0,
                "players": [
                    _mk_player(1, "ATT", 72.0, 34.0, vx=0.0, vy=4.0),  # Dummy runner starts at (72, 34)
                    _mk_player(11, "DEF", 74.0, 34.0, vx=0.0, vy=3.5), # CB tightly marking him
                    _mk_player(2, "ATT", 60.0, 34.0, vx=4.5, vy=0.0),  # Exploiter trailing
                ],
                "ball": {"x_m": 58.0, "y_m": 34.0},
            },
            {
                "sec": 1.0,
                "players": [
                    _mk_player(1, "ATT", 73.0, 40.0, vx=1.0, vy=6.0),
                    _mk_player(11, "DEF", 75.0, 39.5, vx=1.0, vy=5.5),
                    _mk_player(2, "ATT", 66.0, 34.0, vx=6.0, vy=0.0),
                ],
                "ball": {"x_m": 65.0, "y_m": 34.0},
            },
            {
                "sec": 2.0,
                "players": [
                    _mk_player(1, "ATT", 74.0, 46.0, vx=1.0, vy=6.0),  # Dragged 12m wide!
                    _mk_player(11, "DEF", 75.5, 45.0, vx=0.5, vy=5.5), # CB dragged 11m away!
                    _mk_player(2, "ATT", 72.5, 34.0, vx=6.0, vy=0.0),  # Exploiter enters vacated (72, 34)!
                ],
                "ball": {"x_m": 72.5, "y_m": 34.0},
            },
        ]
        plate = _mk_plate(frames)
        vac = _find(plate, "VACATED_SPACE_DUMMY")
        self.assertIsNotNone(vac)
        self.assertGreaterEqual(vac["metrics"]["dummy_drag_m"], 10.0)

    def test_07_line_breaking_pass_counts_lines_and_defenders(self) -> None:
        defs = [
            _mk_player(11, "DEF", 58.0, 26.0),
            _mk_player(12, "DEF", 58.5, 36.0),
            _mk_player(13, "DEF", 58.0, 44.0),  # Midfield line (~58m)
            _mk_player(14, "DEF", 73.0, 24.0),
            _mk_player(15, "DEF", 73.5, 35.0),
            _mk_player(16, "DEF", 73.0, 45.0),  # Back line (~73m)
        ]
        frames = [
            {
                "sec": 0.0,
                "players": [_mk_player(1, "ATT", 46.0, 34.0), _mk_player(2, "ATT", 82.0, 34.0)] + defs,
                "ball": {"x_m": 46.2, "y_m": 34.0},
            },
            {
                "sec": 1.2,
                "players": [_mk_player(1, "ATT", 47.0, 34.0), _mk_player(2, "ATT", 82.0, 34.0)] + defs,
                "ball": {"x_m": 81.8, "y_m": 34.0},
            },
        ]
        plate = _mk_plate(frames)
        lbp = _find(plate, "LINE_BREAKING_PASS")
        self.assertIsNotNone(lbp)
        self.assertEqual(lbp["metrics"]["lines_broken"], 2)
        self.assertEqual(lbp["metrics"]["defenders_bypassed"], 6)

    def test_08_overload_to_isolate(self) -> None:
        frames = [
            {
                "sec": 0.0,
                "players": [
                    _mk_player(1, "ATT", 62.0, 10.0),
                    _mk_player(2, "ATT", 64.0, 14.0),
                    _mk_player(3, "ATT", 60.0, 18.0),
                    _mk_player(4, "ATT", 66.0, 22.0),
                    _mk_player(5, "ATT", 72.0, 60.0),  # Far weak-side isolated winger!
                    _mk_player(11, "DEF", 67.0, 12.0),
                    _mk_player(12, "DEF", 68.0, 18.0),
                    _mk_player(13, "DEF", 70.0, 26.0),
                    _mk_player(14, "DEF", 74.0, 42.0),
                ],
                "ball": {"x_m": 62.2, "y_m": 10.2},
            },
            {
                "sec": 1.5,
                "players": [
                    _mk_player(1, "ATT", 62.0, 10.0),
                    _mk_player(2, "ATT", 64.0, 14.0),
                    _mk_player(3, "ATT", 60.0, 18.0),
                    _mk_player(4, "ATT", 66.0, 22.0),
                    _mk_player(5, "ATT", 74.0, 60.0),
                    _mk_player(11, "DEF", 67.0, 12.0),
                    _mk_player(12, "DEF", 68.0, 18.0),
                    _mk_player(13, "DEF", 70.0, 26.0),
                    _mk_player(14, "DEF", 74.0, 44.0),
                ],
                "ball": {"x_m": 73.8, "y_m": 59.8},
            },
        ]
        plate = _mk_plate(frames)
        oti = _find(plate, "OVERLOAD_TO_ISOLATE")
        self.assertIsNotNone(oti)
        self.assertGreaterEqual(oti["confidence"], 80)

    def test_09_cut_back(self) -> None:
        frames = [
            {
                "sec": 0.0,
                "players": [
                    _mk_player(1, "ATT", 100.5, 16.0),  # Deep wide byline
                    _mk_player(2, "ATT", 93.0, 34.0),   # Penalty-spot runner
                    _mk_player(11, "DEF", 99.0, 26.0),
                ],
                "ball": {"x_m": 100.4, "y_m": 16.2},
            },
            {
                "sec": 1.0,
                "players": [
                    _mk_player(1, "ATT", 100.5, 16.0),
                    _mk_player(2, "ATT", 93.0, 34.0),
                    _mk_player(11, "DEF", 99.0, 28.0),
                ],
                "ball": {"x_m": 93.1, "y_m": 33.9},
            },
        ]
        plate = _mk_plate(frames)
        cb = _find(plate, "CUT_BACK")
        self.assertIsNotNone(cb)
        self.assertLess(cb["metrics"]["pullback_dx_m"], -2.0)

    def test_10_counterattack(self) -> None:
        frames = [
            {
                "sec": float(t),
                "players": [
                    _mk_player(1, "ATT", 32.0 + t * 11.0, 34.0, vx=8.0, vy=0.0),
                    _mk_player(2, "ATT", 38.0 + t * 11.0, 24.0, vx=8.0, vy=0.0),
                    _mk_player(11, "DEF", 76.0, 32.0, vx=-1.0, vy=0.0),
                    _mk_player(12, "DEF", 78.0, 40.0, vx=-1.0, vy=0.0),
                ],
                "ball": {"x_m": 32.2 + t * 11.0, "y_m": 34.0},
            }
            for t in range(5)
        ]
        plate = _mk_plate(frames)
        ca = _find(plate, "COUNTERATTACK")
        self.assertIsNotNone(ca)
        self.assertGreaterEqual(ca["metrics"]["vertical_gain_m"], 30.0)
        self.assertGreaterEqual(ca["metrics"]["progression_mps"], 8.0)

    def test_11_action_anchor_ocr_clamping_and_24s_slice_guarantee(self) -> None:
        # Verify OCR guard rejects post-goal replay timestamps past scoreboard flip
        res = _validate_climax_result(
            {"t_climax_sec": 5870, "finish_type": "1v1 low finish", "reasoning": "replay", "confidence": 90},
            buf_start_sec=5800.0,
            buf_end_sec=5880.0,
            ocr_info={"score_change_detected": True, "score_change_video_sec": 5858.0},
            source="test",
        )
        self.assertTrue(res["ocr_adjusted"])
        self.assertLessEqual(res["t_climax_sec"], 5858)

        # Synthetic 30s green-pitch video -> verify anchor_climax_action produces exact [t_climax-20, t_climax+4]
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            vid_p = td_p / "synth.mp4"
            vw = cv2.VideoWriter(str(vid_p), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 180))
            for f in range(300):
                fr = np.full((180, 320, 3), (40, 130, 45), dtype=np.uint8)
                vw.write(fr)
            vw.release()

            rep = anchor_climax_action(
                video_path=vid_p,
                t_approx_sec=24.0,
                out_dir=td_p / "anchor_out",
                event_type="GOAL",
                buffer_pre_sec=15.0,
                buffer_post_sec=5.0,
                use_ocr=True,
                ocr_fn=lambda _crop: "HOM 1 2 AWY 87:00",
                llm_fn=lambda _p, _imgs: {"t_climax_sec": 22, "finish_type": "1v1 low finish", "reasoning": "ball crosses line at t=22s", "confidence": 94},
            )
            self.assertEqual(rep["climax"]["t_climax_sec"], 22)
            self.assertAlmostEqual(rep["slice"]["climax_local_sec"], 20.0, places=1)
            self.assertAlmostEqual(rep["slice"]["slice_duration_sec"], 24.0, places=1)
            self.assertTrue(Path(rep["slice"]["slice_path"]).is_file())


if __name__ == "__main__":
    unittest.main()
