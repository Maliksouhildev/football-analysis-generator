"""Unit tests for Golden-Plate strict 1.0x real-time tactical director."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from vision_pipeline.tactical_director import (
    emit_spoken_player_tags,
    find_bias_violations,
    find_climax_spoiler_violations,
    generate_golden_plate_director_script,
    load_out_of_roster_players,
    resolve_climax_scorer_from_metadata,
    validate_golden_plate_director_script,
)


def _write_fixtures(td_p: Path) -> tuple[Path, Path, Path]:
    vid_p = td_p / "slice.mp4"
    vw = cv2.VideoWriter(str(vid_p), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 180))
    for _ in range(240):  # 24.0s clip
        vw.write(np.full((180, 320, 3), (45, 130, 50), dtype=np.uint8))
    vw.release()

    gp_p = td_p / "golden_plate.json"
    gp_p.write_text(
        json.dumps({
            "attack_team": "AWY",
            "defend_team": "HOM",
            "climax_anchor": {
                "climax": {"t_climax_sec": 5863, "finish_type": "close-range tap-in"},
                "slice": {"slice_duration_sec": 24.0, "climax_local_sec": 20.0},
            },
            "archetypes": [
                {
                    "archetype_id": "COVER_SHADOW",
                    "peak_t_s": 7.0,
                    "confidence": 95,
                    "metrics": {"lane_block_perp_dist_m": 0.4},
                    "involved_players": [{"track_id": 11, "name": "Marcus Vance", "team": "AWY", "x_m": 58.0, "y_m": 34.0, "px": [600.0, 400.0]}],
                },
                {
                    "archetype_id": "RUN_IN_BEHIND",
                    "sub_tag": "UNTRACKED",
                    "peak_t_s": 14.0,
                    "confidence": 96,
                    "metrics": {"runner_vx_mps": 8.1},
                    "involved_players": [{"track_id": 9, "name": "Leo Mercer", "team": "AWY", "x_m": 82.0, "y_m": 28.0, "px": [1100.0, 420.0]}],
                },
            ],
        }),
        encoding="utf-8",
    )

    tl_p = td_p / "tactical_timeline.json"
    kfs = []
    for t in range(25):
        kfs.append({
            "sec": float(t),
            "players": [
                {"track_id": 11, "name": "Marcus Vance", "team": "AWY", "bbox": [580 + t * 5, 320, 620 + t * 5, 400], "x_m": 55.0 + t * 0.8, "y_m": 34.0},
                {"track_id": 9, "name": "Leo Mercer", "team": "AWY", "bbox": [900 + t * 8, 340, 940 + t * 8, 420], "x_m": 72.0 + t * 1.1, "y_m": 28.0},
            ],
        })
    tl_p.write_text(
        json.dumps({"metadata": {"fps": 30.0, "match_clock_range": {"duration_sec": 24.0}}, "keyframes_1hz": kfs}),
        encoding="utf-8",
    )
    return gp_p, tl_p, vid_p


class TestGoldenPlateDirector(unittest.TestCase):
    def test_bias_lock_blocks_inflammatory_punditry(self) -> None:
        for bad in ("An undeserved lead", "They grabbed a lucky win", "A smash-and-grab robbery", "Stolen at the death"):
            self.assertGreaterEqual(len(find_bias_violations(bad)), 1, f"Should block bias phrase: {bad}")
        self.assertEqual(find_bias_violations("Both sides executed clear tactical plans with decisive timing."), [])

    def test_non_spoiler_sync_gate_blocks_premature_climax(self) -> None:
        self.assertGreaterEqual(len(find_climax_spoiler_violations("He scores a huge goal!", play_end_s=12.0, t_climax_s=20.0)), 1)
        self.assertGreaterEqual(len(find_climax_spoiler_violations("A great save keeps them level", play_end_s=15.0, t_climax_s=20.0)), 1)
        # Inside climax beat (play_end_s >= t_climax_s) -> allowed!
        self.assertEqual(find_climax_spoiler_violations("He finishes the close-range tap-in.", play_end_s=24.0, t_climax_s=20.0), [])

    def test_validate_rejects_slowmo_04x_stretching(self) -> None:
        bad_script = {
            "t_climax_s": 20.0,
            "beats": [
                {"beat_id": "b1", "beat_type": "live", "play_start_s": 0.0, "play_end_s": 24.0, "playbackRate": 0.4, "is_climax_beat": True, "narration_text": "Clean buildup."},
            ],
        }
        errs = validate_golden_plate_director_script(bad_script)
        self.assertTrue(any("playbackRate=0.40" in e for e in errs), errs)

    def test_strict_live_gate_blocks_missing_key(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            gp_p, tl_p, vid_p = _write_fixtures(td_p)
            empty_env = td_p / "empty.env"
            empty_env.write_text("# empty\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                generate_golden_plate_director_script(
                    golden_plate_path=gp_p,
                    timeline_path=tl_p,
                    video_path=vid_p,
                    out_path=td_p / "fail.json",
                    dotenv_path=empty_env,
                    allow_offline_fallback=False,
                )

    def test_end_to_end_1x_realtime_spoilers_bias_and_player_tags(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            gp_p, tl_p, vid_p = _write_fixtures(td_p)

            def _fake_llm(_prompt: str, strip_path: Path | None) -> dict:
                # Confirm 1fps timestamped strip was actually built and passed!
                self.assertIsNotNone(strip_path)
                self.assertTrue(strip_path.is_file())
                return {
                    "narrations": {
                        "gp_01_live_buildup": "AWY moves the ball calmly because Marcus Vance pulls the midfield out, leaving the central corridor open.",
                        "gp_02_freeze_cause1": "A lucky press fails — actually that cover shadow denies the central lane cleanly.",
                        "gp_03_live_transition": "Play resumes smoothly because Leo Mercer pins the back line, forcing defenders deeper ahead of the ball.",
                        "gp_04_freeze_cause2": "Leo Mercer bursts into space before he scores a goal.",  # Intentional spoiler -> must sanitize!
                        "gp_05_live_climax": "Because the far post is left unmarked, Leo Mercer arrives cleanly for a close-range tap-in.",
                    }
                }

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                script = generate_golden_plate_director_script(
                    golden_plate_path=gp_p,
                    timeline_path=tl_p,
                    video_path=vid_p,
                    out_path=td_p / "gp_script.json",
                    allow_offline_fallback=False,
                    llm_fn=_fake_llm,
                )

            self.assertEqual(script["director_mode"], "gemini_2.5_flash")
            self.assertIn("director_mode=gemini_2.5_flash", buf.getvalue())
            self.assertEqual(validate_golden_plate_director_script(script), [])

            # Check strict 1.0x playbackRate on ALL live beats + mandatory playerTags
            live_beats = [b for b in script["beats"] if b["beat_type"] == "live"]
            self.assertGreaterEqual(len(live_beats), 2)
            for lb in live_beats:
                self.assertEqual(lb["playbackRate"], 1.0)
            for b in script["beats"]:
                self.assertEqual(find_bias_violations(b["narration_text"]), [])
                self.assertEqual(find_climax_spoiler_violations(b["narration_text"], b["play_end_s"], script["t_climax_s"]), [])

            # Check spoken names produced playerTag events
            b1 = next(b for b in script["beats"] if b["beat_id"] == "gp_01_live_buildup")
            self.assertTrue(any(t["name"] == "Marcus Vance" and t["event"] == "playerTag" for t in b1["playerTags"]))
            b5 = next(b for b in script["beats"] if b["is_climax_beat"])
            self.assertTrue(any(t["name"] == "Leo Mercer" and t["event"] == "playerTag" for t in b5["playerTags"]))
            self.assertTrue(all(t["anchor_px"] is not None for t in b5["playerTags"]))

            # Direct helper smoke test
            tags = emit_spoken_player_tags(
                "Vance feeds Mercer in space.",
                play_start_s=2.0,
                play_end_s=8.0,
                fps=30.0,
                verified_players=[{"track_id": 11, "name": "Marcus Vance", "team": "AWY"}, {"track_id": 9, "name": "Leo Mercer", "team": "AWY"}],
                keyframes=json.loads(tl_p.read_text(encoding="utf-8"))["keyframes_1hz"],
            )
            self.assertEqual(len(tags), 2)

    def test_climax_scorer_fallback_and_subbed_off_roster_filter(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            rep_p = td_p / "tracking_report.json"
            rep_p.write_text(
                json.dumps({
                    "anchor_records": [
                        {"status": "LOCKED", "clock": "86:44", "t_ws": 5204, "player": "Jude Bellingham", "team_short": "REA", "type": "TakeOn"},
                        {"status": "AMBIGUOUS_CLUSTER", "clock": "86:54", "t_ws": 5214, "player": "Kylian Mbappé", "team_short": "REA", "type": "Goal"},
                    ]
                }),
                encoding="utf-8",
            )
            ws_p = td_p / "whoscored_raw.json"
            ws_p.write_text(
                json.dumps({
                    "home": {"players": [{"name": "Xavi Espart", "isFirstEleven": True, "subbedOutExpandedMinute": 29}]},
                    "away": {
                        "players": [
                            {"name": "Bernardo Silva", "isFirstEleven": True, "subbedOutExpandedMinute": 82},
                            {"name": "Eduardo Camavinga", "isFirstEleven": False, "subbedInExpandedMinute": 82, "subbedOutExpandedMinute": None},
                            {"name": "Kylian Mbappé", "isFirstEleven": True, "subbedOutExpandedMinute": None},
                        ]
                    },
                }),
                encoding="utf-8",
            )
            scorer = resolve_climax_scorer_from_metadata(tracking_report_path=rep_p)
            self.assertIsNotNone(scorer)
            self.assertEqual(scorer["name"], "Kylian Mbappé")
            self.assertEqual(scorer["pass2b_status"], "AMBIGUOUS_CLUSTER")

            out_set = load_out_of_roster_players(ws_p, clip_minute=86.5)
            self.assertIn("bernardo silva", out_set)
            self.assertIn("xavi espart", out_set)
            self.assertNotIn("eduardo camavinga", out_set)
            self.assertNotIn("kylian mbappe", out_set)


if __name__ == "__main__":
    unittest.main()
