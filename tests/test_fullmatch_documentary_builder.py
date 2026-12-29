"""Tests for the 6-chapter full-match documentary builder (`>= 420s`, live LLM gate, pacing)."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from vision_pipeline.director_remotion_builder import compute_pacing_audit
from vision_pipeline.fullmatch_documentary_builder import (
    build_fullmatch_remotion_payload,
    generate_fullmatch_documentary,
)
from vision_pipeline.tactical_director import (
    FREEZE_BEAT_MAX_SEC,
    INTRO_MAX_SEC,
    OUTRO_MAX_SEC,
    find_textbook_definition_violations,
)


def _write_fake_fullmatch_inputs(td_p: Path) -> tuple[Path, Path]:
    dossier_p = td_p / "rich_match_dossier.json"
    manifest_p = td_p / "selective_slices.json"
    dossier_p.write_text(
        json.dumps({
            "metadata": {
                "home_team": {"name": "Barcelona", "short": "BAR"},
                "away_team": {"name": "Real Madrid", "short": "REA"},
            },
            "team_summary": {
                "home": {"team_name": "Barcelona", "goals": 1, "possession_pct": 62.0, "shots": 18, "gk_saves": 2, "pass_accuracy_pct": 89.0},
                "away": {"team_name": "Real Madrid", "goals": 2, "possession_pct": 38.0, "shots": 11, "gk_saves": 7, "pass_accuracy_pct": 81.0},
            },
            "paradox_hooks": [{"headline": "Real Madrid won despite 62% Barcelona possession"}],
            "substitutions": [],
        }),
        encoding="utf-8",
    )
    windows = []
    for i, (cr, title, ctype) in enumerate([
        ("06:14-06:36", "Lunin key goalkeeper save", "SHOT_ON_TARGET_OR_SAVE"),
        ("14:25-14:47", "Second early save", "SHOT_ON_TARGET_OR_SAVE"),
        ("17:19-17:41", "Box chance transition", "SHOT_ON_TARGET_OR_SAVE"),
        ("40:19-40:44", "Mbappe opening goal", "GOAL"),
        ("60:09-60:34", "Raphinha equalizer", "GOAL"),
        ("86:30-86:54", "Mbappe late winner", "GOAL"),
    ], 1):
        windows.append({
            "story_id": f"climax_{i:02d}",
            "arc_title": title,
            "consequence_type": ctype,
            "period": 1 if i <= 4 else 2,
            "clock_range": cr,
            "duration_sec": 25.0,
            "slice_path": str(td_p / f"slice_{i:02d}.mp4"),
        })
    manifest_p.write_text(json.dumps({"windows": windows}), encoding="utf-8")
    return dossier_p, manifest_p


class TestFullmatchDocumentaryBuilder(unittest.TestCase):
    def test_strict_live_gate_blocks_missing_key(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            dos_p, man_p = _write_fake_fullmatch_inputs(td_p)
            missing_env = td_p / "empty.env"
            missing_env.write_text("# empty\n", encoding="utf-8")
            with self.assertRaises(RuntimeError) as ctx:
                generate_fullmatch_documentary(
                    rich_dossier_path=dos_p,
                    slice_manifest_path=man_p,
                    out_path=td_p / "fm_fail.json",
                    dotenv_path=missing_env,
                    allow_offline_fallback=False,
                )
            self.assertIn(str(missing_env), str(ctx.exception))

    def test_6chapter_live_gemini_documentary_hits_7min_and_pacing_gates(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            dos_p, man_p = _write_fake_fullmatch_inputs(td_p)
            narrations = {"fm_00_paradox": "Real Madrid absorbed wave after wave of pressure and still left with all three points."}
            titles = {}
            for i in range(1, 7):
                cid = f"fm_ch{i:02d}"
                titles[cid] = f"Turning Point {i}"
                narrations[f"{cid}_01_buildup"] = "Watch how both midfields contest the central lane before the switch opens wide."
                narrations[f"{cid}_02_board"] = "Four defenders lock tight while the weak side stretches."
                narrations[f"{cid}_03_loupe"] = "The runner darts across the shoulder as the midfielder receives facing forward."
                narrations[f"{cid}_04_causal"] = "Why does this pocket crack open right now?"
                narrations[f"{cid}_05_payoff"] = "The vertical pass lands in stride, forcing the goalkeeper into action and shifting momentum immediately across both halves of the pitch."
            narrations["fm_99_outro"] = "Possession belonged to Barcelona, yet clinical finishing won the night. Which turning point mattered most?"

            fake_resp = mock.MagicMock()
            fake_resp.status_code = 200
            fake_resp.json.return_value = {
                "usageMetadata": {"promptTokenCount": 2100, "candidatesTokenCount": 840, "totalTokenCount": 2940},
                "candidates": [{"content": {"parts": [{"text": json.dumps({"chapter_titles": titles, "narrations": narrations})}]}}],
            }
            stdout_buf = io.StringIO()
            with mock.patch("vision_pipeline.fullmatch_documentary_builder.requests.post", return_value=fake_resp):
                with contextlib.redirect_stdout(stdout_buf):
                    sb = generate_fullmatch_documentary(
                        rich_dossier_path=dos_p,
                        slice_manifest_path=man_p,
                        out_path=td_p / "fm_live.json",
                        target_chapters=6,
                        min_duration_sec=420.0,
                        api_key="dummy-live-key",
                        allow_offline_fallback=False,
                    )

            self.assertEqual(sb["director_mode"], "gemini_2.5_flash")
            self.assertIn("director_mode=gemini_2.5_flash", stdout_buf.getvalue())
            self.assertIn("total_tokens=2940", stdout_buf.getvalue())
            self.assertEqual(len([c for c in sb["chapters"] if c["chapter_type"] == "tactical_fullmatch"]), 6)
            for b in sb["beats"]:
                self.assertEqual(find_textbook_definition_violations(b["narration_text"]), [])

            payload = build_fullmatch_remotion_payload(
                storyboard_path=td_p / "fm_live.json",
                run_dir=td_p,
                docker_renders_dir=td_p / "renders",
                extract_media=False,
            )
            pa = compute_pacing_audit(payload, fps=30.0)
            self.assertGreaterEqual(pa["total_duration_sec"], 420.0)
            self.assertGreaterEqual(pa["moving_pct"], 60.0)
            self.assertLessEqual(pa["frozen_pct"], 40.0)
            self.assertLessEqual(pa["max_single_freeze_sec"], FREEZE_BEAT_MAX_SEC)
            self.assertLessEqual(pa["intro_duration_sec"], INTRO_MAX_SEC)
            self.assertLessEqual(pa["outro_duration_sec"], OUTRO_MAX_SEC)
            self.assertTrue(pa["passed_pacing_gate"])


if __name__ == "__main__":
    unittest.main()
