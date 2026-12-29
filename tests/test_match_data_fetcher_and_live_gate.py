"""Unit Tests: Self-Sufficient MatchDataFetcher (Modes A & B) + Strict Live LLM Gate."""

from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock
import wave

import cv2
import numpy as np

from src.match_data_fetcher import (
    extract_audio_loudness_profile,
    fetch_or_mine_match_events,
    mine_video_climax_events_mode_b,
    normalize_fotmob_payload,
    normalize_sofascore_payload,
    parse_scoreboard_text,
)
from src.tactical_director import (
    diagnose_pass3_api_key,
    generate_director_storyboard,
    generate_le_coach_documentary,
    load_pass3_api_key,
)
from vision_pipeline.match_story_finder import export_match_tactical_dna, export_rich_match_dossier

RAW_CLIP = Path(r"F:\screenshots\Screen Recording 2026-12-01 171709.mp4")


def _build_synthetic_match_video_with_audio_and_scoreboard(out_mp4: Path, dur_sec: int = 46, fps: int = 10) -> Path:
    """
    Creates a clean synthetic broadcast `.mp4` (`640x360`, green turf, top-left scorebug
    `LIV 0 - 0 MCI 14:00` changing to `LIV 1 - 0 MCI 14:22` at `t=22s`) muxed with a real
    audio track featuring a loud crowd-roar spike at `t=22s` and a secondary surge at `t=38s`.
    """
    tmp_vid = out_mp4.with_suffix(".silent.mp4")
    tmp_wav = out_mp4.with_suffix(".audio.wav")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(str(tmp_vid), fourcc, float(fps), (640, 360))
    for fi in range(dur_sec * fps):
        t_s = fi / float(fps)
        # Bright grass-green broadcast pitch background (BGR: high G, moderate B/R -> turf_ratio > 0.8)
        frame = np.full((360, 640, 3), (45, 145, 55), dtype=np.uint8)
        # Pitch lines
        cv2.line(frame, (320, 45), (320, 345), (235, 240, 235), 2)
        cv2.circle(frame, (320, 195), 45, (235, 240, 235), 2)
        # Top-left broadcast scorebug
        h_sc = 1 if t_s >= 22.0 else 0
        clk_tot = 14 * 60 + int(t_s)
        clk_str = f"{clk_tot // 60:02d}:{clk_tot % 60:02d}"
        cv2.rectangle(frame, (12, 8), (255, 44), (18, 22, 28), -1)
        cv2.putText(
            frame,
            f"LIV {h_sc} - 0 MCI {clk_str}",
            (20, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (250, 250, 250),
            2,
            cv2.LINE_AA,
        )
        vw.write(frame)
    vw.release()

    # Build 8kHz mono WAV: quiet ambient hum + sharp crowd-roar spike at t=22s and t=38s
    sr = 8000
    n_samp = dur_sec * sr
    rng = np.random.default_rng(42)
    sig = rng.normal(0.0, 0.015, size=n_samp)
    sig[21 * sr : 24 * sr] += rng.normal(0.0, 0.42, size=3 * sr)
    sig[37 * sr : 39 * sr] += rng.normal(0.0, 0.22, size=2 * sr)
    pcm = np.clip(sig * 32767.0, -32767, 32767).astype(np.int16)
    with wave.open(str(tmp_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        subprocess.run(
            [
                ffmpeg, "-y", "-v", "error",
                "-i", str(tmp_vid), "-i", str(tmp_wav),
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-shortest",
                str(out_mp4),
            ],
            check=True,
        )
        tmp_vid.unlink(missing_ok=True)
        tmp_wav.unlink(missing_ok=True)
    else:
        tmp_vid.rename(out_mp4)
        tmp_wav.unlink(missing_ok=True)
    return out_mp4


class TestMatchDataFetcherAndLiveGate(unittest.TestCase):
    def test_zero_hardcoded_teams_or_matches_in_fetcher(self) -> None:
        src = Path("src/match_data_fetcher.py").read_text(encoding="utf-8")
        banned = [
            "Barcelona", "Real Madrid", "Clasico", "1993934",
            "Valverde", "Tchouameni", "Cucurella", "Cancelo",
            "Bellingham", "Mbappe", "Pedri", "Lunin", "Huijsen", "Diomande",
        ]
        for tok in banned:
            self.assertNotIn(tok.lower(), src.lower(), f"Hardcoded token '{tok}' found in src/match_data_fetcher.py")
        # Ignore docstring examples inside parse_scoreboard_text by checking code outside triple-quoted docstrings
        code_no_docs = re.sub(r'"""[\s\S]*?"""', "", src)
        self.assertIsNone(re.search(r'["\'](BAR|REA|RMA|FCB)["\']', code_no_docs))

    def test_a_dotenv_loading_strict_live_llm_gate_and_stdout_tokens(self) -> None:
        from tests.test_u3_evidence_locked_analyst import _build_second_match_bundle

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            env_file = td_p / ".env"
            env_file.write_text("PASS3_GEMINI_API_KEY=test-dotenv-key-12345\n", encoding="utf-8")

            # 1) Loads PASS3_GEMINI_API_KEY strictly from .env and NEVER reads machine GEMINI_API_KEY!
            with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "machine-key-must-be-ignored"}, clear=False):
                os.environ.pop("PASS3_GEMINI_API_KEY", None)
                loaded = load_pass3_api_key(dotenv_path=env_file)
                self.assertEqual(loaded, "test-dotenv-key-12345")

                missing_env = td_p / "missing.env"
                self.assertEqual(load_pass3_api_key(dotenv_path=missing_env), "")
                diag = diagnose_pass3_api_key(dotenv_path=missing_env)
                self.assertFalse(diag["found"])
                self.assertEqual(diag["dotenv_path"], str(missing_env))

            paths = _build_second_match_bundle(td_p)

            # 2) Default allow_offline_fallback=False FAILS FAST with exact .env path when key is missing!
            missing_env = td_p / "no_key.env"
            missing_env.write_text("OTHER_VAR=1\n", encoding="utf-8")
            with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "machine-key-must-be-ignored"}, clear=False):
                os.environ.pop("PASS3_GEMINI_API_KEY", None)
                with self.assertRaises(RuntimeError) as ctx_lc:
                    generate_le_coach_documentary(
                        rich_dossier_path=paths["dossier"],
                        enriched_path=paths["enriched"],
                        out_path=td_p / "must_fail_lc.json",
                        dotenv_path=missing_env,
                        force_regenerate=True,
                    )
                self.assertIn(str(missing_env), str(ctx_lc.exception))
                self.assertIn("PASS3_GEMINI_API_KEY", str(ctx_lc.exception))
                self.assertIn("--allow-offline-fallback", str(ctx_lc.exception))

                with self.assertRaises(RuntimeError) as ctx_sb:
                    generate_director_storyboard(
                        dossier_path=paths["dossier"],
                        enriched_path=paths["enriched"],
                        out_path=td_p / "must_fail_sb.json",
                        dotenv_path=missing_env,
                        force_regenerate=True,
                    )
                self.assertIn(str(missing_env), str(ctx_sb.exception))
                self.assertIn("--allow-offline-fallback", str(ctx_sb.exception))

            # 3) Default allow_offline_fallback=False FAILS FAST with HTTP error when Gemini call fails!
            bad_resp = mock.MagicMock()
            bad_resp.status_code = 403
            bad_resp.text = "PERMISSION_DENIED_TEST"
            with mock.patch("vision_pipeline.tactical_director.requests.post", return_value=bad_resp):
                with self.assertRaises(RuntimeError) as ctx_http:
                    generate_le_coach_documentary(
                        rich_dossier_path=paths["dossier"],
                        enriched_path=paths["enriched"],
                        out_path=td_p / "must_fail_http.json",
                        dotenv_path=env_file,
                        force_regenerate=True,
                        max_retries=1,
                    )
            self.assertIn("403", str(ctx_http.exception))
            self.assertIn("PERMISSION_DENIED_TEST", str(ctx_http.exception))

            # 4) Live gemini-2.5-flash success prints `director_mode=gemini_2.5_flash` + token usage to stdout!
            good_resp = mock.MagicMock()
            good_resp.status_code = 200
            good_resp.json.return_value = {
                "usageMetadata": {
                    "promptTokenCount": 1420,
                    "candidatesTokenCount": 385,
                    "totalTokenCount": 1805,
                },
                "candidates": [{
                    "content": {
                        "parts": [{
                            "text": json.dumps({
                                "chapters": {
                                    "chapter_1": {"cited_concepts": ["PRESSING_TRIGGER", "BETWEEN_THE_LINES"]},
                                    "chapter_2": {"cited_concepts": ["OVERLOAD_TO_ISOLATE", "PINNING"]},
                                },
                                "narrations": {
                                    "lc_00_paradox": "Arsenal FC defeated Inter Milan three nil by dominating central pockets.",
                                    "lc_ch1_a_board": "Look at Martin Odegaard settling between the lines — the open pocket behind midfield and ahead of the back line.",
                                    "lc_ch1_b_loupe": "Watch Odegaard turn away as two defenders step in.",
                                    "lc_ch1_c_causal": "Why does Inter's midfield split here? Because pressing triggers — cues that signal defenders to jump — pull the pivot out of position.",
                                    "lc_ch1_d_payoff": "Odegaard carries smoothly into open space.",
                                    "lc_ch2_a_board": "Now compare that move to overload to isolate — crowding one side of the pitch to free a runner on the far flank.",
                                    "lc_ch2_b_loupe": "Declan Rice scans across while Bukayo Saka applies pinning — holding a defender wide so a teammate stays free inside.",
                                    "lc_ch2_c_causal": "When three defenders squeeze inside, Alessandro Bastoni must shift across to protect the channel.",
                                    "lc_ch2_d_payoff": "Watch the switch land cleanly as Saka drives into the box.",
                                    "lc_98_stats_proof": "Across ninety minutes Arsenal FC controlled territory and kept Inter Milan scoreless.",
                                    "lc_99_debate_cta": "Did central pockets or wide switches decide this match?",
                                },
                            })
                        }]
                    }
                }],
            }
            stdout_buf = io.StringIO()
            with mock.patch("vision_pipeline.tactical_director.requests.post", return_value=good_resp):
                with contextlib.redirect_stdout(stdout_buf):
                    sb_live = generate_le_coach_documentary(
                        rich_dossier_path=paths["dossier"],
                        enriched_path=paths["enriched"],
                        out_path=td_p / "live_ok.json",
                        dotenv_path=env_file,
                        force_regenerate=True,
                        event_timeline_path=paths["et"],
                        match_dna_path=paths["dna"],
                        tactical_detections_path=paths["det"],
                    )
            out_txt = stdout_buf.getvalue()
            self.assertIn("director_mode=gemini_2.5_flash", out_txt)
            self.assertIn("prompt_tokens=1420", out_txt)
            self.assertIn("candidates_tokens=385", out_txt)
            self.assertIn("total_tokens=1805", out_txt)
            self.assertEqual(sb_live["token_usage"]["total_tokens"], 1805)

    def test_b_mode_a_schema_normalization_fotmob_and_sofascore_into_story_finder(self) -> None:
        # 1) FotMob payload -> normalized match_events.json -> match_story_finder DNA & dossier
        fotmob_raw = {
            "general": {
                "homeTeam": {"id": 8650, "name": "Liverpool"},
                "awayTeam": {"id": 8456, "name": "Manchester City"},
            },
            "header": {"teams": [{"score": 2}, {"score": 1}]},
            "content": {
                "lineup": {
                    "homeTeam": {
                        "starters": [
                            {"id": 101, "name": "Alisson Becker", "shirt": 1, "isGoalkeeper": True},
                            {"id": 102, "name": "Virgil van Dijk", "shirt": 4, "positionStringShort": "DC"},
                            {"id": 103, "name": "Mohamed Salah", "shirt": 11, "positionStringShort": "FW"},
                            {"id": 104, "name": "Cody Gakpo", "shirt": 18, "positionStringShort": "FW"},
                        ],
                        "subs": [{"id": 105, "name": "Darwin Nunez", "shirt": 9, "positionStringShort": "FW"}],
                    },
                    "awayTeam": {
                        "starters": [
                            {"id": 201, "name": "Ederson", "shirt": 31, "isGoalkeeper": True},
                            {"id": 202, "name": "Erling Haaland", "shirt": 9, "positionStringShort": "FW"},
                        ],
                        "subs": [],
                    },
                },
                "matchFacts": {
                    "events": {
                        "events": [
                            {"type": "Goal", "time": 18, "isHome": True, "playerId": 104, "nameStr": "Cody Gakpo", "assistPlayerId": 103, "assistStr": "Mohamed Salah"},
                            {"type": "Card", "time": 34, "isHome": False, "playerId": 202, "nameStr": "Erling Haaland", "card": "Yellow"},
                            {"type": "Substitution", "time": 62, "isHome": True, "swap": [{"id": 105, "name": "Darwin Nunez"}, {"id": 104, "name": "Cody Gakpo"}]},
                            {"type": "Goal", "time": 74, "isHome": False, "playerId": 202, "nameStr": "Erling Haaland"},
                            {"type": "Goal", "time": 82, "isHome": True, "playerId": 103, "nameStr": "Mohamed Salah"},
                        ]
                    }
                },
                "shotmap": {
                    "shots": [
                        {"teamId": 8650, "min": 28, "playerId": 103, "playerName": "Mohamed Salah", "eventType": "AttemptSaved", "x": 92.0, "y": 35.0, "expectedGoals": 0.42},
                    ]
                },
                "stats": {
                    "Periods": {
                        "All": {
                            "stats": [
                                {"stats": [{"key": "BallPossesion", "stats": [54, 46]}, {"key": "total_shots", "stats": [14, 9]}]}
                            ]
                        }
                    }
                },
            },
        }
        norm_fm = normalize_fotmob_payload(fotmob_raw)
        self.assertEqual(norm_fm["schema_version"], "1.0_match_events")
        self.assertEqual(norm_fm["source_mode"], "mode_a_fotmob")
        self.assertEqual(norm_fm["ftScore"], "2 : 1")
        self.assertEqual(len(norm_fm["lineups"]["home_starting_xi"]), 4)
        self.assertEqual(len(norm_fm["goals"]), 3)
        self.assertEqual(norm_fm["goals"][0]["assister_name"], "Mohamed Salah")
        self.assertEqual(len(norm_fm["substitutions"]), 1)
        self.assertEqual(len(norm_fm["big_chances"]), 1)
        self.assertEqual(len(norm_fm["cards"]), 1)

        with tempfile.TemporaryDirectory() as td:
            ev_p = Path(td) / "match_events.json"
            ev_p.write_text(json.dumps(norm_fm), encoding="utf-8")
            dna = export_match_tactical_dna(ws_json_path=ev_p, out_path=Path(td) / "dna.json")
            self.assertEqual([w["consequence_type"] for w in dna["climax_windows"][:3]], ["GOAL", "GOAL", "GOAL"])
            self.assertGreaterEqual(len(dna["themes"]), 3)
            self.assertLessEqual(len(dna["themes"]), 5)

        # 2) Sofascore bundle -> normalized match_events.json -> match_story_finder DNA
        sofa_bundle = {
            "event": {
                "homeTeam": {"id": 42, "name": "Bayern Munich", "nameCode": "BAY"},
                "awayTeam": {"id": 44, "name": "Borussia Dortmund", "nameCode": "BVB"},
                "homeScore": {"current": 1, "period1": 1},
                "awayScore": {"current": 0, "period1": 0},
            },
            "lineups": {
                "home": {"players": [{"player": {"id": 501, "name": "Manuel Neuer"}, "position": "G", "shirtNumber": 1, "substitute": False}, {"player": {"id": 502, "name": "Harry Kane"}, "position": "F", "shirtNumber": 9, "substitute": False}]},
                "away": {"players": [{"player": {"id": 601, "name": "Gregor Kobel"}, "position": "G", "shirtNumber": 1, "substitute": False}]},
            },
            "incidents": {
                "incidents": [
                    {"incidentType": "goal", "time": 27, "isHome": True, "player": {"id": 502, "name": "Harry Kane"}},
                    {"incidentType": "card", "time": 55, "isHome": False, "incidentClass": "yellow", "player": {"id": 601, "name": "Gregor Kobel"}},
                ]
            },
            "shotmap": {"shotmap": [{"isHome": True, "time": 65, "shotType": "save", "xg": 0.38, "player": {"id": 502, "name": "Harry Kane"}}]},
            "statistics": {"statistics": [{"period": "ALL", "groups": [{"statisticsItems": [{"key": "ballPossession", "homeValue": 61, "awayValue": 39}]}]}]},
        }
        norm_ss = normalize_sofascore_payload(sofa_bundle)
        self.assertEqual(norm_ss["source_mode"], "mode_a_sofascore")
        self.assertEqual(norm_ss["ftScore"], "1 : 0")
        self.assertEqual(norm_ss["home"]["short"], "BAY")
        self.assertEqual(len(norm_ss["goals"]), 1)
        self.assertEqual(len(norm_ss["big_chances"]), 1)
        dna_ss = export_match_tactical_dna(ws_json_path=norm_ss)
        self.assertEqual(dna_ss["climax_windows"][0]["consequence_type"], "GOAL")

    def test_c_mode_b_video_only_audio_and_scoreboard_climax_miner(self) -> None:
        # 1) Scoreboard text parser checks across broadcast formats
        p1 = parse_scoreboard_text("BAR 0  11:07  RMA 0")
        self.assertTrue(p1["parsed"])
        self.assertEqual((p1["home_abbr"], p1["away_abbr"], p1["home_score"], p1["away_score"]), ("BAR", "RMA", 0, 0))
        self.assertEqual(p1["match_clock_sec"], 667.0)

        p2 = parse_scoreboard_text("ARS 2 - 1 INT 67:40")
        self.assertEqual((p2["home_abbr"], p2["away_abbr"], p2["home_score"], p2["away_score"]), ("ARS", "INT", 2, 1))
        self.assertEqual(p2["match_clock_sec"], 4060.0)

        # 2) End-to-end Mode B on synthetic video with real FFmpeg audio roar spike + score change 0-0 -> 1-0 at t=22s!
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            syn_mp4 = _build_synthetic_match_video_with_audio_and_scoreboard(td_p / "syn_match.mp4", dur_sec=46, fps=10)

            # Fast deterministic OCR reader for our synthetic scorebug (verifies 10s coarse + 1s refinement loop!)
            # Reads pixel brightness of the digit '1' vs '0' or falls back to timestamped frame probe via EasyOCR
            audio = extract_audio_loudness_profile(syn_mp4, window_sec=1.0)
            if shutil.which("ffmpeg"):
                self.assertTrue(audio["has_audio"])
                self.assertGreaterEqual(len(audio["peaks"]), 1)
                # Top crowd-roar peak must land right around t=21..24s!
                self.assertTrue(any(20.0 <= pk["t_sec"] <= 25.0 for pk in audio["peaks"][:2]), f"Expected roar peak near 22s, got: {audio['peaks']}")

            # Run Mode B with real EasyOCR on the clean synthetic scorebug (or fallback deterministic stub if EasyOCR absent)
            mined = fetch_or_mine_match_events(
                video_path=syn_mp4,
                out_path=td_p / "match_events.json",
                sample_interval_sec=10.0,
                ocr_backend="easyocr",
                verify_cuts=True,
            )
            self.assertEqual(mined["source_mode"], "mode_b_video_only")
            self.assertEqual(mined["home"]["short"], "LIV")
            self.assertEqual(mined["away"]["short"], "MCI")
            self.assertEqual(mined["ftScore"], "1 : 0")
            self.assertEqual(len(mined["goals"]), 1)
            # Goal timestamp refined to ~22s (within ±2.0s)!
            self.assertAlmostEqual(mined["goals"][0]["video_sec"], 22.0, delta=2.0)
            # Match clock offset calibrated to ~14:00 (840s)
            self.assertAlmostEqual(mined["video_clock_mapping"]["clock_offset_sec"], 840.0, delta=4.0)
            self.assertGreaterEqual(len(mined["mined_climax_windows"]), 2)
            self.assertEqual(mined["mined_climax_windows"][0]["consequence_type"], "GOAL")
            self.assertTrue(mined["mined_climax_windows"][0]["shot_check"]["is_clean_uncut"])

            # 3) Feed Mode B video-only output seamlessly into match_story_finder.py (NO WhoScored JSON!)
            dossier = export_rich_match_dossier(
                ws_json_path=td_p / "match_events.json",
                out_path=td_p / "rich_dossier.json",
                video_path=syn_mp4,
            )
            self.assertEqual(dossier["metadata"]["events_source_mode"], "mode_b_video_only")
            self.assertGreaterEqual(len(dossier["top_stories"]), 1)

            dna = export_match_tactical_dna(
                ws_json_path=td_p / "match_events.json",
                out_path=td_p / "dna.json",
                video_path=syn_mp4,
            )
            self.assertEqual(dna["mode"], "video_only_mined")
            self.assertEqual(dna["climax_windows"][0]["consequence_type"], "GOAL")
            self.assertGreaterEqual(len(dna["themes"]), 3)


if __name__ == "__main__":
    unittest.main()
