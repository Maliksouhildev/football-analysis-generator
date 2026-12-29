"""Integration tests for Milestone L5: Zero-Touch Full-Match Daily Factory."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile
import unittest

import cv2

from scripts.run_daily_match_factory import (
    load_checkpoint,
    run_daily_match_factory,
)


class TestDailyMatchFactory(unittest.TestCase):
    def test_daily_factory_selective_slicing_checkpoint_resume_publish_pack_and_thumbnail(self) -> None:
        src_run = Path("output/screen_rec_171709_v13_prod")
        ws_json = Path("output/el_clasico_1993934/whoscored_raw_1993934.json")
        raw_video = Path(r"F:\screenshots\Screen Recording 2026-12-01 171709.mp4")
        if not (src_run / "tactical_timeline.json").is_file() or not ws_json.is_file() or not raw_video.is_file():
            self.skipTest("v13_prod tracking/WhoScored/video assets not present")

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "daily_clasico"
            out_dir.mkdir(parents=True, exist_ok=True)
            # Pre-seed cached tracking timeline so integration test verifies factory stages fast without re-running YOLO
            shutil.copy2(src_run / "tactical_timeline.json", out_dir / "tactical_timeline.json")

            res = run_daily_match_factory(
                video_path=raw_video,
                whoscored_path=ws_json,
                out_dir=out_dir,
                video_start_sec=660.0,
                max_windows=4,
                skip_render=True,
                skip_tts=True,
                force=True,
                allow_offline_fallback=True,
            )

            # 1) Crash-resumable checkpoint_state.json records all 6 stages
            cp = load_checkpoint(out_dir)
            for st in ("rich_dossier", "selective_slice", "tracking_and_math", "director_and_audio", "render_and_master", "publish_pack"):
                self.assertIn(st, cp["completed_stages"])

            # 2) Selective slicing yields strictly non-overlapping windows
            wins = res["slice_info"]["windows"]
            self.assertGreaterEqual(len(wins), 1)
            for i in range(len(wins) - 1):
                self.assertGreater(wins[i + 1]["start_frame"], wins[i]["end_frame"])

            # 3) Publish pack schema: SEO title, timestamped YT chapters starting at 00:00, binary debate CTA
            pub_p = out_dir / "publish_pack.json"
            self.assertTrue(pub_p.is_file())
            pub = json.loads(pub_p.read_text(encoding="utf-8"))
            self.assertGreater(len(pub["seo_title"]), 20)
            self.assertGreaterEqual(len(pub["youtube_chapters"]), 4)
            self.assertEqual(pub["youtube_chapters"][0]["timestamp"], "00:00")
            self.assertIn("?", pub["binary_debate_cta"])
            self.assertIn("CHAPTERS:", pub["description"])

            # 4) Sharpest 1920x1080 zoomed thumbnail generated cleanly
            thumb_p = out_dir / "thumbnail_best.jpg"
            self.assertTrue(thumb_p.is_file())
            img = cv2.imread(str(thumb_p))
            self.assertIsNotNone(img)
            self.assertEqual(img.shape[:2], (1080, 1920))

            # 5) Second run resumes cleanly from checkpoint_state.json without re-running finished stages
            res2 = run_daily_match_factory(
                video_path=raw_video,
                whoscored_path=ws_json,
                out_dir=out_dir,
                video_start_sec=660.0,
                max_windows=4,
                skip_render=True,
                skip_tts=True,
                force=False,
                allow_offline_fallback=True,
            )
            self.assertEqual(res2["publish_pack"]["seo_title"], pub["seo_title"])


if __name__ == "__main__":
    unittest.main()
