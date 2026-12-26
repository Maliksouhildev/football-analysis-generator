import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from vision_pipeline.pass3_identity_solver import (
    _whoscored_xy_to_screen_norm,
    auto_lock_goalkeepers,
    compute_formation_priors,
    extract_track_contact_sheets,
)


def _sample_rosters():
    return {
        "home": {
            "team_id": 65,
            "name": "Barcelona",
            "short": "BAR",
            "formation": "4-3-3",
            "active_players": [
                {"player_id": 1, "name": "Joan García", "shirtNo": 1, "position": "GK", "is_gk": True},
                {"player_id": 2, "name": "João Cancelo", "shirtNo": 2, "position": "DL", "is_gk": False},
                {"player_id": 3, "name": "Pau Cubarsí", "shirtNo": 5, "position": "DC", "is_gk": False},
                {"player_id": 4, "name": "Lamine Yamal", "shirtNo": 10, "position": "FWR", "is_gk": False},
                {"player_id": 5, "name": "Zero EventSub", "shirtNo": 99, "position": "MC", "is_gk": False},
            ],
        },
        "away": {
            "team_id": 52,
            "name": "Real Madrid",
            "short": "REA",
            "formation": "4-2-3-1",
            "active_players": [
                {"player_id": 101, "name": "Andrii Lunin", "shirtNo": 13, "position": "GK", "is_gk": True},
                {"player_id": 102, "name": "Dean Huijsen", "shirtNo": 4, "position": "DC", "is_gk": False},
                {"player_id": 103, "name": "Kylian Mbappé", "shirtNo": 10, "position": "FW", "is_gk": False},
            ],
        },
    }


class TestPass3IdentityPrep(unittest.TestCase):
    def test_gk_1of1_autolock_locks_detected_and_excludes_both_gks(self):
        rosters = _sample_rosters()
        track_history = {
            376: [(f, [200.0, 400.0, 240.0, 500.0], "GK") for f in range(0, 60, 2)],
            # Overlapping shorter GK_BAR duplicate fragment -> must NOT double-lock
            377: [(f, [220.0, 400.0, 260.0, 500.0], "GK") for f in range(10, 30, 2)],
            # Away GK off-screen (no GK_REA track) -> must still be excluded from unknown pool
            14: [(f, [600.0, 300.0, 640.0, 400.0], "DARK") for f in range(0, 60, 2)],
        }
        tid_roles = {376: "GK_BAR", 377: "GK_BAR", 14: "BAR"}

        gk_locks, excluded, status = auto_lock_goalkeepers(tid_roles, track_history, rosters)
        self.assertEqual(list(gk_locks.keys()), [376])
        self.assertEqual(gk_locks[376]["name"], "Joan García")
        self.assertEqual(gk_locks[376]["status"], "CERTAIN")
        self.assertAlmostEqual(gk_locks[376]["conf"], 0.98)
        self.assertEqual(gk_locks[376]["source"], "gk_1of1_autolock")
        self.assertTrue(status["BAR"]["locked"])
        self.assertFalse(status["REA"]["locked"])
        # BOTH starting GKs excluded immediately from unknown candidate pool!
        self.assertEqual(excluded["BAR"], {"Joan García"})
        self.assertEqual(excluded["REA"], {"Andrii Lunin"})

    def test_compute_formation_priors_attack_sign_and_row_normalization(self):
        rosters = _sample_rosters()
        ws_payload = {
            "events": [
                # Home BAR GK near own left goal when home_attack_sign=+1
                {"period": {"value": 1}, "teamId": 65, "playerId": 1, "x": 10.0, "y": 50.0},
                # Home BAR DL Cancelo (left-back -> y=88 => top touchline yn=0.12 when attacking L->R)
                {"period": {"value": 1}, "teamId": 65, "playerId": 2, "x": 35.0, "y": 88.0},
                # Home BAR DC Cubarsí central-deep
                {"period": {"value": 1}, "teamId": 65, "playerId": 3, "x": 30.0, "y": 50.0},
                # Home BAR FWR Yamal high-right (y=15 => bottom touchline yn=0.85)
                {"period": {"value": 1}, "teamId": 65, "playerId": 4, "x": 75.0, "y": 15.0},
                # Away REA DC Huijsen (own left goal in WhoScored x=30, flipped to x=0.70 when home_attack_sign=+1!)
                {"period": {"value": 1}, "teamId": 52, "playerId": 102, "x": 30.0, "y": 50.0},
                # Away REA FW Mbappé (WhoScored x=75, flipped to x=0.25)
                {"period": {"value": 1}, "teamId": 52, "playerId": 103, "x": 75.0, "y": 50.0},
                # Shootout event (period 16) MUST be ignored
                {"period": {"value": 16}, "teamId": 65, "playerId": 3, "x": 99.0, "y": 99.0},
            ]
        }

        # Verify coordinate orientation helper directly
        self.assertAlmostEqual(_whoscored_xy_to_screen_norm(75.0, 15.0, +1)[0], 0.75)
        self.assertAlmostEqual(_whoscored_xy_to_screen_norm(75.0, 15.0, +1)[1], 0.85)
        self.assertAlmostEqual(_whoscored_xy_to_screen_norm(75.0, 15.0, -1)[0], 0.25)
        self.assertAlmostEqual(_whoscored_xy_to_screen_norm(75.0, 15.0, -1)[1], 0.15)

        # Locked BAR anchor = Cancelo at screen x=672 (0.35*1920), y=229 (0.12*748.8 + 145.6)
        # Unnamed BAR track 50 sits deep-center right below Cancelo (near Cubarsí!)
        # Unnamed BAR track 51 sits far forward-bottom (near Yamal!)
        track_history = {
            14: [(f, [652.0, 185.0, 692.0, 285.0], "DARK") for f in range(0, 40, 2)],   # Locked Cancelo
            50: [(f, [556.0, 470.0, 596.0, 570.0], "DARK") for f in range(0, 40, 2)],   # Near Cubarsí (0.30, 0.50)
            51: [(f, [1420.0, 730.0, 1460.0, 830.0], "DARK") for f in range(0, 40, 2)], # Near Yamal (0.75, 0.85)
            52: [(f, [1320.0, 470.0, 1360.0, 570.0], "LIGHT") for f in range(0, 40, 2)],# Near Huijsen (0.70, 0.50)
            53: [(f, [800.0, 400.0, 840.0, 500.0], "DARK") for f in range(0, 10, 2)],   # < 15 hits -> excluded!
        }
        tid_roles = {14: "BAR", 50: "BAR", 51: "BAR", 52: "REA", 53: "BAR"}
        certain = {
            14: {"tid": 14, "name": "João Cancelo", "team_short": "BAR", "prop_span": [0, 38], "span_frames": [0, 38]}
        }

        with tempfile.TemporaryDirectory() as td:
            ws_path = Path(td) / "ws.json"
            ws_path.write_text(json.dumps(ws_payload), encoding="utf-8")

            res_pos = compute_formation_priors(
                ws_json_path=ws_path,
                rosters=rosters,
                track_history=track_history,
                tid_roles=tid_roles,
                certain_by_tid=certain,
                home_attack_sign=+1,
                min_hits=15,
                prior_weight=0.20,
                excluded_names_by_team={"BAR": {"Joan García"}, "REA": {"Andrii Lunin"}},
            )
            self.assertAlmostEqual(res_pos["prior_weight"], 0.20)
            # Zero-event player gets fallback coordinates (no NaN)
            z_pos = res_pos["player_avg_positions"]["BAR"]["Zero EventSub"]
            self.assertEqual(z_pos["source"], "role_fallback")
            self.assertTrue(np.isfinite(z_pos["x"]) and np.isfinite(z_pos["y"]))
            # Shootout ignored: Cubarsí stays at x=0.30, y=0.50
            self.assertAlmostEqual(res_pos["player_avg_positions"]["BAR"]["Pau Cubarsí"]["x"], 0.30, delta=0.01)

            bar_pm = res_pos["p_position_matrix"]["BAR"]
            self.assertEqual(bar_pm["track_ids"], [50, 51])  # 53 excluded (<15 hits), 14 locked
            self.assertNotIn("Joan García", bar_pm["candidates"])
            self.assertNotIn("João Cancelo", bar_pm["candidates"])
            mat = np.asarray(bar_pm["matrix"], dtype=np.float64)
            self.assertTrue(np.all(np.isfinite(mat)))
            self.assertTrue(np.all(mat > 0.0))  # Soft prior: never hard-zero
            for row in mat:
                self.assertAlmostEqual(float(np.sum(row)), 1.0, places=4)
            idx_cub = bar_pm["candidates"].index("Pau Cubarsí")
            idx_yam = bar_pm["candidates"].index("Lamine Yamal")
            self.assertEqual(int(np.argmax(mat[0])), idx_cub)
            self.assertEqual(int(np.argmax(mat[1])), idx_yam)

            # Flip home_attack_sign=-1 -> away Huijsen flips from x=0.70 to x=0.30!
            res_neg = compute_formation_priors(
                ws_json_path=ws_path, rosters=rosters, track_history=track_history,
                tid_roles=tid_roles, certain_by_tid=certain, home_attack_sign=-1,
            )
            self.assertAlmostEqual(res_neg["player_avg_positions"]["REA"]["Dean Huijsen"]["x"], 0.30, delta=0.01)
            self.assertAlmostEqual(res_neg["player_avg_positions"]["BAR"]["Pau Cubarsí"]["x"], 0.70, delta=0.01)

    def test_extract_track_contact_sheets_isolation_sharpness_and_strips(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            vid_path = td_path / "synth.mp4"
            w_img, h_img = 640, 360
            writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (w_img, h_img))

            # Build 20 frames (f=0..19):
            #  - f=0: flat gray blurry box
            #  - f=2: super-sharp checkerboard box, BUT crowded with peer overlap IoU > 0.5 -> MUST BE SKIPPED!
            #  - f=4..18: sharp checkerboard isolated boxes (growing slightly so later frames rank higher)
            track_history = {205: [], 305: [], 999: [], 10: []}
            tid_roles = {205: "BAR", 305: "REA", 999: "BAR", 10: "BAR"}
            for f in range(20):
                frame = np.full((h_img, w_img, 3), (40, 90, 40), dtype=np.uint8)
                bw = 30 + f
                bh = 60 + f * 2
                x1, y1 = 100, 100
                x2, y2 = x1 + bw, y1 + bh
                if f == 0:
                    frame[y1:y2, x1:x2] = (120, 120, 120)  # blurry / flat
                else:
                    yy, xx = np.mgrid[0:bh, 0:bw]
                    pat = (((xx // 2) + (yy // 2)) % 2) * 235 + 10
                    frame[y1:y2, x1:x2, 0] = pat
                    frame[y1:y2, x1:x2, 1] = pat
                    frame[y1:y2, x1:x2, 2] = 240 - pat

                track_history[205].append((f, [float(x1), float(y1), float(x2), float(y2)], "DARK"))
                if f == 2:
                    # Crowded overlapping peer -> IoU ~ 0.65 >= 0.10!
                    track_history[10].append((f, [float(x1 + 8), float(y1), float(x2 + 8), float(y2)], "DARK"))
                if f < 10:
                    track_history[999].append((f, [400.0, 100.0, 440.0, 190.0], "DARK"))  # < 15 hits -> excluded!
                # REA track 305 (18 hits, strictly isolated on right side)
                if f < 18:
                    frame[100:180, 500:540] = (230, 230, 230)
                    track_history[305].append((f, [500.0, 100.0, 540.0, 180.0], "LIGHT"))
                writer.write(frame)
            writer.release()

            res = extract_track_contact_sheets(
                video_path=str(vid_path),
                track_history=track_history,
                tid_roles=tid_roles,
                certain_by_tid={},
                team_shorts=["BAR", "REA"],
                out_dir=td_path / "pass3_strips",
                min_hits=15,
                top_k=5,
                iou_thresh=0.10,
                upscale=2.0,
                cell_size=(140, 228),
            )
            bar_img_p = Path(res["strip_files"]["BAR"])
            rea_img_p = Path(res["strip_files"]["REA"])
            self.assertTrue(bar_img_p.is_file())
            self.assertTrue(rea_img_p.is_file())
            bar_img = cv2.imread(str(bar_img_p))
            self.assertEqual(bar_img.shape[1], 240 + 5 * (140 + 4) + 8)

            # Verify short track 999 excluded, crowded f=2 & blurry f=0 NOT in Top 5 for ST205!
            self.assertNotIn("999", res["tracks"])
            crops_205 = res["tracks"]["205"]["selected_crops"]
            self.assertEqual(len(crops_205), 5)
            sel_frames_205 = [c["frame"] for c in crops_205]
            self.assertNotIn(2, sel_frames_205)
            self.assertNotIn(0, sel_frames_205)
            for c in crops_205:
                self.assertLess(c["max_peer_iou"], 0.10)
            # Ranked descending by laplacian_variance * bbox_area
            scores = [c["score"] for c in crops_205]
            self.assertEqual(scores, sorted(scores, reverse=True))


if __name__ == "__main__":
    unittest.main()
