"""Unit tests for Milestone B5 + V1 director_mode Remotion builder, UI hygiene, and pre-flight audit."""

from __future__ import annotations

import json
import math
from pathlib import Path
import unittest

from scripts.run_director_v2_breakdown import run_preflight_audit
from vision_pipeline.director_remotion_builder import (
    _compact_last_name_label,
    _tokenize_caption_text,
    apply_pill_cap_and_repulsion,
    build_director_v2_remotion_payload,
    clamp_zoom_centroid,
    compute_max_post_freeze_overlap_sec,
    detect_lower_third_collision,
    is_generic_role_label,
)
from vision_pipeline.tactical_director import generate_chronological_clip_documentary


class TestDirectorV2RemotionBuilder(unittest.TestCase):
    def test_v1_generic_role_suppression_cap_and_repulsion(self) -> None:
        self.assertTrue(is_generic_role_label("a Barcelona midfielder"))
        self.assertTrue(is_generic_role_label("A REAL MADRID FORWARD"))
        self.assertTrue(is_generic_role_label("the Barcelona goalkeeper"))
        self.assertEqual(_compact_last_name_label({"name": "Federico Valverde"}), "VALVERDE")
        self.assertEqual(_compact_last_name_label({"name": "a Barcelona midfielder"}), "")

        actors = [
            {"xPct": 50.0, "yPct": 50.0, "label": "Federico Valverde", "role": "carrier"},
            {"xPct": 50.5, "yPct": 50.2, "label": "a Barcelona midfielder", "role": "presser"},
            {"xPct": 50.2, "yPct": 50.4, "label": "João Cancelo", "role": "presser"},
            {"xPct": 50.4, "yPct": 50.3, "label": "Pedri González", "role": "presser"},
            {"xPct": 50.6, "yPct": 50.1, "label": "Fermín López", "role": "presser"},
        ]
        cleaned = apply_pill_cap_and_repulsion(actors, max_pills=3, min_dy_px=34.0)
        shown = [a for a in cleaned if a.get("showPill")]
        self.assertLessEqual(len(shown), 3)
        self.assertEqual(len(shown), 3)
        # Generic midfielder must be ring-only (no pill, empty label)
        self.assertFalse(cleaned[1]["showPill"])
        self.assertEqual(cleaned[1]["label"], "")
        # All visible pills use compact LAST NAME ONLY and maintain min_dy >= 34px
        ys = sorted(a["yPct"] * 10.8 + a["pillOffsetY"] for a in shown)
        for i in range(1, len(ys)):
            self.assertGreaterEqual(ys[i] - ys[i - 1], 33.9)

    def test_v1_and_b5_payload_invariants_and_all_overlays(self) -> None:
        run_dir = Path("output/screen_rec_171709_v13_prod")
        raw_video = Path(r"F:\screenshots\Screen Recording 2026-12-01 171709.mp4")
        if not (run_dir / "director_storyboard.json").is_file():
            self.skipTest("v13_prod artifacts not present")

        payload = build_director_v2_remotion_payload(
            run_dir=run_dir,
            raw_video_path=raw_video,
            extract_media=False,
        )
        audit = run_preflight_audit(payload, require_chronological=False)
        self.assertTrue(audit["passed"], msg=f"Preflight issues: {audit['issues']}")
        self.assertEqual(audit["zero_badges"], 0)
        self.assertEqual(audit["dead_freezes"], 0)
        self.assertEqual(audit["generic_pills"], 0)
        self.assertLessEqual(audit["max_concurrent_pills"], 3)
        self.assertEqual(audit["missing_trajectories"], 0)
        self.assertEqual(audit["bad_banners"], 0)
        self.assertTrue(audit["overlays_seen"]["pass_network"])
        self.assertTrue(audit["overlays_seen"]["ghost_simulation"])
        self.assertTrue(audit["overlays_seen"]["stat_and_map_card"])
        self.assertGreaterEqual(len(payload["segments"]), 5)
        self.assertGreater(len(payload["subtitles"]), 40)

        # Verify setup beat carries top-center 2.5s banner and 0 unmentioned decorative pills
        setup_dd = payload["segments"][0]["director_data"]
        self.assertEqual(setup_dd["chapterBannerPosition"], "top-center")
        self.assertEqual(setup_dd["chapterBannerDurationSec"], 2.5)
        self.assertEqual(audit["unmentioned_decorative_pills"], 0)
        self.assertEqual(len([a for a in setup_dd["spotlightActors"] if a.get("showPill")]), 0)

        # Verify tracked beats carry real per-frame trajectories that move over time
        tracked_dds = [s["director_data"] for s in payload["segments"] if s["director_data"].get("spotlightActors")]
        self.assertGreaterEqual(len(tracked_dds), 1)
        traj = tracked_dds[0]["spotlightActors"][0]["trajectory"]
        self.assertEqual(len(traj), tracked_dds[0]["durationInFrames"])
        dx_total = max(abs(pt[0] - traj[0][0]) + abs(pt[1] - traj[0][1]) for pt in traj)
        self.assertGreater(dx_total, 0.5, msg="Tracked beat trajectory should actually follow player motion")

        # Verify press beat hides generic midfielder pills and keeps <= 3 compact pills
        press_dd = next(s["director_data"] for s in payload["segments"] if s["director_data"].get("pressZone"))
        shown_press = [a for a in press_dd["spotlightActors"] if a.get("showPill")]
        self.assertLessEqual(len(shown_press), 3)
        for a in press_dd["spotlightActors"]:
            self.assertFalse(a["label"] and is_generic_role_label(a["label"]))

        # Verify TSX banner uses top-center (left: '50%')
        tsx = Path("src/rendering/remotion/components/DirectorBeatView.tsx").read_text(encoding="utf-8")
        self.assertIn("left: '50%'", tsx)
        self.assertIn("translate(-50%", tsx)

        # Verify Dean Huijsen receipt card carries real heatmap + pass map
        receipt = next(s for s in payload["segments"] if s["director_data"].get("statAndMapCard"))
        card = receipt["director_data"]["statAndMapCard"]
        self.assertIn("6/7", card["headlineStatValue"])
        self.assertEqual(len(card["heatmap12x8"]), 8)
        self.assertGreater(len(card["passMap"]), 10)

        # Verify ghost simulation probability drops sharply
        ghost_seg = next(s for s in payload["segments"] if s["director_data"].get("ghostSimulation"))
        lane = ghost_seg["director_data"]["ghostSimulation"]["lane"]
        self.assertGreater(lane["probBefore"] - lane["probAfter"], 50)

    def test_v2_continuous_f_plus_1_zero_duplicate_replays_and_audio_sync(self) -> None:
        run_dir = Path("output/screen_rec_171709_v13_prod")
        raw_video = Path(r"F:\screenshots\Screen Recording 2026-12-01 171709.mp4")
        if not (run_dir / "director_storyboard.json").is_file():
            self.skipTest("v13_prod artifacts not present")

        storyboard = json.loads((run_dir / "director_storyboard.json").read_text(encoding="utf-8"))
        payload = build_director_v2_remotion_payload(
            run_dir=run_dir,
            raw_video_path=raw_video,
            extract_media=False,
        )
        audit = run_preflight_audit(payload, require_chronological=False)
        self.assertTrue(audit["passed"], msg=f"Preflight issues: {audit['issues']}")
        self.assertEqual(audit["broken_f_plus_1"], 0)
        self.assertEqual(audit["dead_freezes"], 0)
        self.assertLessEqual(audit["max_post_freeze_overlap_sec"], 2.0)

        continuous_chapters = []
        what_if_chapters = []
        for seg, sb_beat in zip(payload["segments"], storyboard["beats"]):
            dd = seg["director_data"]
            ct = dd["chapterTimeline"]
            # (c) 0 dead freezes > 4.5s (135 frames @ 30fps)
            self.assertLessEqual(ct["freezeFrames"], 135)
            # Strict audio-video sync: segment_frames >= ceil((wav_sec + 0.45) * 30)
            wav_sec = float(sb_beat.get("audio_duration_sec", 0.0))
            if wav_sec > 0:
                self.assertGreaterEqual(dd["durationInFrames"], math.ceil((wav_sec + 0.45) * 30.0))

            if ct["isContinuousChapter"]:
                continuous_chapters.append(ct)
                # (a) Exact Phase B -> Phase C continuity: resume_start_frame == freeze_frame + 1
                self.assertIsNotNone(ct["freezeFrame"])
                self.assertEqual(ct["resumeStartFrame"], ct["freezeFrame"] + 1)
                self.assertGreater(ct["preRollFrames"], 0)
                self.assertGreater(ct["freezeFrames"], 0)
                self.assertGreater(ct["resumeFrames"], 0)
                self.assertAlmostEqual(ct["resumeSlowmoSpeed"], 0.55, places=2)
                self.assertAlmostEqual(ct["resumeNormalSpeed"], 1.0, places=2)
            if ct["isWhatIfRewind"]:
                what_if_chapters.append(ct)
                self.assertEqual(ct["whatIfLabel"], "WHAT-IF SIMULATION")
                self.assertEqual(ct["rewindFlashFrames"], 9)  # 0.3s @ 30fps
                self.assertLessEqual(ct["freezeFrames"], 135)

        self.assertGreaterEqual(len(continuous_chapters), 2)
        self.assertGreaterEqual(len(what_if_chapters), 1)
        # (b) 0 duplicate post-freeze source spans > 2.0s
        self.assertLessEqual(compute_max_post_freeze_overlap_sec(payload["segments"], fps=30.0), 2.0)

    def test_t2_zoom_clamp_caption_spacing_and_lower_third_lift(self) -> None:
        # 1) Zoom centroid clamping strictly within [18%, 82%]
        self.assertEqual(clamp_zoom_centroid(2.0, 99.0), (18.0, 82.0))
        self.assertEqual(clamp_zoom_centroid(-10.0, 120.0), (18.0, 82.0))
        self.assertEqual(clamp_zoom_centroid(51.2, 48.7), (51.2, 48.7))

        # 2) Zero concatenated caption tokens (em-dash split, hyphen preserved)
        toks = _tokenize_caption_text("immediate counter-press with 3 defenders hard—behind them, Valverde runs.")
        self.assertIn("counter-press", toks)
        self.assertIn("hard", toks)
        self.assertIn("behind", toks)
        self.assertTrue(all("—" not in t and "–" not in t for t in toks))
        self.assertFalse(any("hardbehind" in t.lower() or "immediatecounter" in t.lower() for t in toks))

        # 3) Empirical lower-third lift detection on real 11:51-12:04 clip (51.0..64.0s)
        raw_video = Path(r"F:\screenshots\Screen Recording 2026-12-01 171709.mp4")
        if raw_video.is_file():
            hit_lt, lift_px = detect_lower_third_collision(raw_video, start_sec=51.0, duration_sec=13.0)
            self.assertTrue(hit_lt, "Expected DAZN lower-third banner detection on 11:51-12:04")
            self.assertGreaterEqual(lift_px, 100)
            clean_lt, clean_lift = detect_lower_third_collision(raw_video, start_sec=12.0, duration_sec=8.0)
            self.assertFalse(clean_lt)
            self.assertEqual(clean_lift, 0)

        # 4) Verify payload zoomTarget clamping + non-concatenated subtitle tokens
        run_dir = Path("output/screen_rec_171709_v13_prod")
        if (run_dir / "director_storyboard.json").is_file():
            payload = build_director_v2_remotion_payload(run_dir=run_dir, raw_video_path=raw_video, extract_media=False)
            for seg in payload["segments"]:
                zt = seg["director_data"].get("zoomTarget")
                if zt:
                    self.assertTrue(18.0 <= zt["xPct"] <= 82.0)
                    self.assertTrue(18.0 <= zt["yPct"] <= 82.0)
                    self.assertAlmostEqual(zt["maxScale"], 1.40, places=2)
            for sub in payload["subtitles"]:
                w = sub["word"]
                self.assertNotIn("—", w)
                self.assertNotIn("–", w)
                self.assertNotIn("IMMEDIATECOUNTER", w)
                self.assertNotIn("COUNTER-PRESSWITH", w)

    def test_t3_chronological_v3_documentary_and_dimmed_outro(self) -> None:
        run_dir = Path("output/screen_rec_171709_v13_prod")
        raw_video = Path(r"F:\screenshots\Screen Recording 2026-12-01 171709.mp4")
        if not (run_dir / "tactical_analysis_enriched.json").is_file():
            self.skipTest("v13_prod artifacts not present")

        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            sb_out = Path(tmp) / "director_documentary_v3_clip.json"
            sb = generate_chronological_clip_documentary(
                dossier_path=run_dir / "match_dossier.json",
                enriched_path=run_dir / "tactical_analysis_enriched.json",
                out_path=sb_out,
                api_key="",
                force_regenerate=True,
            )
            self.assertEqual(len(sb["chapters"]), 4)
            self.assertEqual(len(sb["beats"]), 5)
            self.assertEqual(sb["beats"][-1]["backdrop_dim_opacity"], 0.72)

            payload = build_director_v2_remotion_payload(
                run_dir=run_dir,
                raw_video_path=raw_video,
                extract_media=False,
                storyboard_path=sb_out,
            )
            audit = run_preflight_audit(payload)
            self.assertTrue(audit["passed"], msg=f"T3 preflight issues: {audit['issues']}")
            self.assertEqual(audit["chronological_violations"], 0)
            self.assertEqual(audit["backward_pass_lanes"], 0)
            self.assertEqual(audit["broken_f_plus_1"], 0)
            self.assertEqual(audit["unmentioned_decorative_pills"], 0)
            self.assertEqual(audit["generic_pills"], 0)
            self.assertEqual(audit["zero_badges"], 0)
            self.assertEqual(payload["segments"][-1]["director_data"]["backdropDimOpacity"], 0.72)
            # Ensure outro starts strictly after what-if start frame
            prev_s = payload["segments"][-2]["director_data"]["chapterTimeline"]["sourceStartFrame"]
            out_s = payload["segments"][-1]["director_data"]["chapterTimeline"]["sourceStartFrame"]
            self.assertGreater(out_s, prev_s)


if __name__ == "__main__":
    unittest.main()
