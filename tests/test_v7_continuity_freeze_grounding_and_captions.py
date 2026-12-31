"""
V7 Continuity, Penalty-Box Homography, Grounded Freeze 1/2 Dilemma Overlays,
+1 Relevance Filter, Lower-Third Score-Wipe Subtitle Lift & Pronunciation Tests.
"""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from vision_pipeline.audio_mastering import apply_pronunciation_overrides
from vision_pipeline.fullmatch_documentary_builder import (
    _enforce_grounded_discs_and_arrows,
    detect_bottom_banner_lift_windows,
    map_golden_plate_overlays_to_beat,
    validate_golden_plate_render_gate,
)
from vision_pipeline.pitch_homography import (
    detect_pitch_geometry_from_frame,
    estimate_freeze_homography,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestV7ContinuityFreezeGroundingAndCaptions(unittest.TestCase):
    def test_1_monotonic_continuity_gate_rejects_backward_source_rewind(self) -> None:
        base_payload = {
            "title": "TEST",
            "homeTeam": "HOM",
            "awayTeam": "AWY",
            "segments": [
                {
                    "id": "gp_02_freeze_cause1",
                    "durationInFrames": 150,
                    "freezeFrames": 150,
                    "director_data": {
                        "beatId": "gp_02_freeze_cause1",
                        "beatType": "freeze",
                        "beatRole": "causal_freeze",
                        "freezeSourceSec": 15.10,
                        "overlayCount": 3,
                        "freezeFrames": 150,
                        "resumeFrames": 0,
                        "durationInFrames": 150,
                    },
                },
                {
                    "id": "gp_03_live_transition",
                    "durationInFrames": 240,
                    "freezeFrames": 0,
                    "director_data": {
                        "beatId": "gp_03_live_transition",
                        "beatType": "live",
                        "beatRole": "unfrozen_payoff",
                        "sourceStartSec": 13.60,  # 1.50s BACKWARD rewind!
                        "playbackRate": 1.0,
                        "overlayCount": 1,
                        "freezeFrames": 0,
                        "resumeFrames": 240,
                        "durationInFrames": 240,
                    },
                },
            ],
            "subtitles": [{"word": "GO", "startMs": 0, "endMs": 400}],
            "metadata": {
                "director_mode": "gemini_2.5_flash",
                "t_climax_s": 20.0,
                "slice_duration_s": 24.0,
            },
        }
        with self.assertRaises(RuntimeError) as ctx:
            validate_golden_plate_render_gate(base_payload, fps=30.0)
        self.assertIn("ContinuityGate failed", str(ctx.exception))

        # Advancing sourceStartSec >= freezeSourceSec passes cleanly!
        base_payload["segments"][1]["director_data"]["sourceStartSec"] = 15.10
        res = validate_golden_plate_render_gate(base_payload, fps=30.0)
        self.assertTrue(res["passed"])

    def test_2_steep_penalty_box_homography_passes_3deg_gate(self) -> None:
        w, h = 1280, 720
        img = np.full((h, w, 3), (22, 24, 28), dtype=np.uint8)
        y_top, y_bot = int(h * 0.16), int(h * 0.96)
        # Tilted right-pan penalty box converging to V_y=(-950, -520) and sloped touchlines
        vp_x, vp_y = -950.0, -520.0
        m_top, m_bot = -0.06, -0.20
        y_tl = int(round(y_top - m_top * (w * 0.5)))
        y_tr = int(round(y_top + m_top * (w * 0.5)))
        poly = np.array([[0, y_tl], [w - 1, y_tr], [w - 1, y_bot], [0, y_bot]], dtype=np.int32)
        cv2.fillPoly(img, [poly], (42, 134, 48))

        # Draw 18-yard vertical line, 6-yard line, and goal line radiating from (vp_x, vp_y)
        for xb in (w * 0.38, w * 0.72, w * 0.96):
            al = (xb - vp_x) / (y_bot - vp_y)
            xt = xb - al * (y_bot - y_top)
            cv2.line(img, (int(round(xt)), y_top + 25), (int(round(xb)), y_bot - 10), (244, 244, 244), 5, cv2.LINE_AA)
        # Draw top & bottom 18-yard horizontal box edges
        for y_ref, sl in ((int(h * 0.36), -0.10), (int(h * 0.68), -0.16)):
            cv2.line(
                img,
                (int(w * 0.30), int(round(y_ref - sl * w * 0.25))),
                (int(w * 0.88), int(round(y_ref + sl * w * 0.33))),
                (244, 244, 244),
                5,
                cv2.LINE_AA,
            )

        geom = detect_pitch_geometry_from_frame(img, max_angle_err_deg=3.0)
        self.assertEqual(geom["homography_source"], "pitch_lines")
        self.assertTrue(geom["alignment_passed"], f"Expected penalty-box alignment_passed=True, got {geom}")
        self.assertLessEqual(float(geom["max_angle_err_deg"]), 3.0)

    def test_3_freeze2_three_actors_option_arrows_foot_grounding_and_22m_def_line(self) -> None:
        H = estimate_freeze_homography(None, src_w=1920, src_h=1080)
        # Carrier + free runner Mbappé + close defender Cubarsí + 1 nearby CB + 1 distant midfielder (far left!)
        snap = [
            {"track_id": 13, "name": "Eduardo Camavinga", "team": "REA", "is_gk": False, "pct": [72.0, 52.0]},
            {"track_id": 2, "name": "Kylian Mbappé", "team": "REA", "is_gk": False, "pct": [54.0, 40.0]},
            {"track_id": 27, "name": "Pau Cubarsí", "team": "BAR", "is_gk": False, "pct": [70.0, 58.0]},
            {"track_id": 28, "name": "Alejandro Balde", "team": "BAR", "is_gk": False, "pct": [68.0, 44.0]},
            {"track_id": 99, "name": "Pedri", "team": "BAR", "is_gk": False, "pct": [12.0, 56.0]},  # >22m distant midfielder!
        ]
        ov = map_golden_plate_overlays_to_beat(
            beat_type="freeze",
            player_tags=[],
            archetype={"archetype_id": "CUT_BACK_ISOLATION"},
            seg_frames=150,
            beat_play_start_s=19.0,
            beat_play_end_s=19.0,
            freeze_snapshot_players=snap,
            causal_context={"phase": "box_1v1_cutback_lane", "carrier": "Eduardo Camavinga", "beaten_defender": "Pau Cubarsí", "unmarked_runner": "Kylian Mbappé"},
            attack_team="REA",
            defend_team="BAR",
            zone_x_m=94.5,
            freeze_homography_H=H,
            freeze_homography_valid=True,
        )
        dkf = ov["dkFalcon"]
        # 1) 3D metric zone rendered
        self.assertEqual(len(dkf["zones"]), 1)
        self.assertEqual(dkf["zones"][0]["label"], "PENALTY SPOT POCKET")
        # 2) ALL 3 dilemma actors tagged
        tag_labels = {t["label"] for t in dkf["tags"]}
        self.assertTrue({"CAMAVINGA", "MBAPPÉ", "CUBARSÍ"}.issubset(tag_labels), f"Missing actor tag in {tag_labels}")
        # 3) BOTH option arrows drawn: 1 dashed pass arrow + 1 solid drive/shot arrow
        self.assertTrue(any(a.get("dashed") is True for a in dkf["arrows"]), f"Missing dashed pass arrow: {dkf['arrows']}")
        self.assertTrue(any(a.get("dashed") is False for a in dkf["arrows"]), f"Missing solid shot/drive arrow: {dkf['arrows']}")
        # 4) Distant midfielder (xPct=12%) MUST NOT appear in defensive backline threat_link
        def_web = next(w for w in dkf["webs"] if w["id"] == "def_threat_line")
        self.assertTrue(all(pt[0] > 50.0 for pt in def_web["pointsPct"]), f"Distant midfielder leaked into def_threat_line: {def_web['pointsPct']}")

        # 5) Empty-grass disc & arrow origin (>2.5% from any player foot) MUST be rejected!
        bad_discs = [{"id": "d_ok", "xPct": 72.4, "yPct": 52.2}, {"id": "d_grass", "xPct": 40.0, "yPct": 70.0}]
        bad_arrows = [{"id": "a_ok", "fromXPct": 72.0, "fromYPct": 52.0, "toXPct": 82.0, "toYPct": 44.0}, {"id": "a_grass", "fromXPct": 40.0, "fromYPct": 70.0, "toXPct": 60.0, "toYPct": 60.0}]
        g_discs, g_arrows = _enforce_grounded_discs_and_arrows(bad_discs, bad_arrows, snap, max_dist_pct=2.5)
        self.assertEqual([d["id"] for d in g_discs], ["d_ok"])
        self.assertEqual([a["id"] for a in g_arrows], ["a_ok"])

    def test_4_freeze1_suppresses_distant_plus1_badge_and_always_tags_carrier(self) -> None:
        H = estimate_freeze_homography(None, src_w=1920, src_h=1080)
        # Active unnamed carrier at xPct=72%, ONLY defender is 35+ yards behind at xPct=14%!
        snap = [
            {"track_id": 101, "name": None, "team": "REA", "is_gk": False, "pct": [72.0, 48.0]},
            {"track_id": 102, "name": None, "team": "REA", "is_gk": False, "pct": [64.0, 38.0]},
            {"track_id": 201, "name": "Trailing Def", "team": "BAR", "is_gk": False, "pct": [14.0, 74.0]},  # >20m behind!
        ]
        ov = map_golden_plate_overlays_to_beat(
            beat_type="freeze",
            player_tags=[],
            archetype={"archetype_id": "LINE_BREAKING_PASS"},
            seg_frames=150,
            beat_play_start_s=14.0,
            beat_play_end_s=14.0,
            freeze_snapshot_players=snap,
            causal_context={"phase": "throughball_splits_high_line"},
            attack_team="REA",
            defend_team="BAR",
            freeze_homography_H=H,
            freeze_homography_valid=True,
        )
        dkf = ov["dkFalcon"]
        labels = [t["label"] for t in dkf["tags"]]
        # +1 badge MUST be suppressed on defender >20m behind the play!
        self.assertNotIn("+1", labels)
        self.assertEqual(len(dkf["radars"]), 0)
        # Primary ball carrier MUST ALWAYS be spotlighted with a ground disc, WITHOUT printing generic 'CARRIER'!
        self.assertNotIn("CARRIER", labels)
        self.assertTrue(any(d.get("trackId") == 101 for d in dkf["discs"]))

    def test_5_lower_third_banner_windows_pronunciation_and_tsx_wiring(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # Clean green frame -> ZERO lift windows
            clean_jpg = td_p / "clean.jpg"
            cv2.imwrite(str(clean_jpg), np.full((720, 1280, 3), (42, 134, 48), dtype=np.uint8))
            self.assertEqual(detect_bottom_banner_lift_windows(clean_jpg), [])

            # Broadcast frame with high-contrast La Liga score banner in y=[84%, 93%], x=[34%, 66%]
            banner_img = np.full((720, 1280, 3), (42, 134, 48), dtype=np.uint8)
            cv2.rectangle(banner_img, (440, 608), (840, 668), (22, 22, 26), -1)
            cv2.rectangle(banner_img, (600, 616), (680, 660), (242, 242, 242), -1)
            banner_jpg = td_p / "banner.jpg"
            cv2.imwrite(str(banner_jpg), banner_img)
            wins = detect_bottom_banner_lift_windows(banner_jpg, lift_px=148)
            self.assertEqual(len(wins), 1)
            self.assertEqual(wins[0]["liftPx"], 148)

        # Updated pronunciation rules
        tts_txt = apply_pronunciation_overrides("Mbappé receives the square ball from Camavinga.")
        self.assertIn("Mbah-pay", tts_txt)
        self.assertNotIn("Em-bah-pay", tts_txt)
        self.assertIn("Kah-mah-ving-gah", tts_txt)

        # TSX wiring checks
        tm_tsx = (REPO_ROOT / "src/rendering/remotion/TacticalMasterclass.tsx").read_text(encoding="utf-8")
        dkf_tsx = (REPO_ROOT / "src/rendering/remotion/components/DkFalconPitchOverlay.tsx").read_text(encoding="utf-8")
        self.assertIn("captionLiftWindows", tm_tsx)
        self.assertIn("spec.dashed", dkf_tsx)


if __name__ == "__main__":
    unittest.main()
