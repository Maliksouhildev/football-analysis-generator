"""Automated Acceptance Gates G1–G7 from AUDIT_FLAWS_REPORT.md."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from vision_pipeline.audio_mastering import (
    apply_pronunciation_overrides,
    ensure_tactical_sfx_bank,
    load_pronunciation_lexicon,
)
from vision_pipeline.full_clip_tracker_sync import load_whoscored_context
from vision_pipeline.fullmatch_documentary_builder import (
    _px_to_pct,
    map_golden_plate_overlays_to_beat,
    validate_golden_plate_render_gate,
)
from vision_pipeline.tactical_director import (
    emit_spoken_player_tags,
    find_filler_violations,
    load_whoscored_clip_chain,
)
from vision_pipeline.team_kit_classifier import (
    assign_gk_team_roles,
    infer_home_attack_sign_from_events,
    promote_contiguous_gk_fragments,
)


class TestAuditGatesG1toG7(unittest.TestCase):
    # --- GATE G1: WhoScored Singular Substitution Keys & Roster Parity ---
    def test_gate_g1_whoscored_singular_sub_keys_and_real_el_clasico_87(self) -> None:
        ws_real = Path("output/el_clasico_1993934/whoscored_raw_1993934.json")
        if ws_real.is_file():
            ctx = load_whoscored_context(ws_real, clip_start_sec=5192.0, clip_end_sec=5216.0)
            away_names = {p["name"] for p in ctx["rosters"]["away"]["active_players"]}
            home_names = {p["name"] for p in ctx["rosters"]["home"]["active_players"]}
            self.assertIn("Eduardo Camavinga", away_names)
            self.assertIn("Denzel Dumfries", away_names)
            self.assertIn("Alejandro Balde", home_names)
            self.assertIn("Frenkie de Jong", home_names)
            self.assertNotIn("Bernardo Silva", away_names)
            self.assertNotIn("Federico Valverde", away_names)
            self.assertNotIn("Xavi Espart", home_names)
            self.assertNotIn("Fermín López", home_names)
        else:
            with tempfile.TemporaryDirectory() as td:
                ws_p = Path(td) / "ws.json"
                ws_p.write_text(
                    json.dumps({
                        "playerIdNameDictionary": {"1": "Bernardo Silva", "2": "Eduardo Camavinga"},
                        "home": {"teamId": 1, "name": "Barcelona", "players": []},
                        "away": {
                            "teamId": 2,
                            "name": "Real Madrid",
                            "players": [
                                {"playerId": 1, "name": "Bernardo Silva", "isFirstEleven": True, "subbedOutExpandedMinute": 82, "position": "MC"},
                                {"playerId": 2, "name": "Eduardo Camavinga", "isFirstEleven": False, "subbedInExpandedMinute": 82, "subbedOutExpandedMinute": None, "position": "MC"},
                            ],
                        },
                        "events": [],
                    }),
                    encoding="utf-8",
                )
                ctx = load_whoscored_context(ws_p, 5192.0, 5216.0)
                away_names = {p["name"] for p in ctx["rosters"]["away"]["active_players"]}
                self.assertIn("Eduardo Camavinga", away_names)
                self.assertNotIn("Bernardo Silva", away_names)

    # --- GATE G2: 2nd-Half GK Role & Contiguous GK Fragment Promotion ---
    def test_gate_g2_second_half_gk_role_and_fragment_promotion(self) -> None:
        stitched_kit = {51: "GK", 56: "LIGHT", 13: "LIGHT"}
        stitched_history = {
            51: [(850, [1580, 320, 1630, 400], "GK"), (906, [1520, 360, 1570, 440], "GK")],
            56: [(920, [1480, 410, 1530, 495], "LIGHT"), (970, [1510, 520, 1570, 610], "LIGHT")],
            13: [(500, [800, 400, 840, 490], "LIGHT"), (960, [1460, 510, 1510, 600], "LIGHT")],
        }
        promoted = promote_contiguous_gk_fragments(stitched_kit, stitched_history, fps=50.0, w_img=1920)
        self.assertEqual(promoted, [56])
        self.assertEqual(stitched_kit[56], "GK")
        self.assertEqual(stitched_kit[13], "LIGHT")

        # 2nd-half attacking event: REA (away) shoots at x=96 while ball is on right side of screen (bx=1520)
        events = [{"team_short": "REA", "x": 96.0, "t_sec": 5214, "type": "Goal"}]
        ball_cache = {1080: {"center": [1520.0, 520.0], "predicted_only": False}}
        sign = infer_home_attack_sign_from_events(events, ball_cache, "BAR", "REA", clip_start_sec=5192.0, fps=50.0, w_img=1920)
        self.assertEqual(sign, -1)

        roles = assign_gk_team_roles(
            stitched_kit=stitched_kit,
            stitched_history=stitched_history,
            kit_to_team={"LIGHT": "REA", "DARK": "BAR", "REF": "REF", "GK": "GK"},
            home_short="BAR",
            away_short="REA",
            home_attack_sign=1,  # Even if caller passes stale +1, events override to -1!
            w_img=1920,
            events_in_clip=events,
            ball_cache=ball_cache,
            clip_start_sec=5192.0,
            fps=50.0,
        )
        self.assertEqual(roles[51], "GK_BAR")
        self.assertEqual(roles[56], "GK_BAR")
        self.assertEqual(roles[13], "REA")

    # --- GATE G3: No 72% Vertical Clamp + Dense >=15Hz Trajectories + 2.5s-4.5s Tag Persistence ---
    def test_gate_g3_no_72pct_clamp_and_dense_live_tags(self) -> None:
        # Foreground player standing at y=920px on 1080p -> 85.19%, NOT clamped to 72%!
        xp, yp = _px_to_pct([960.0, 920.0], src_w=1920, src_h=1080)
        self.assertAlmostEqual(xp, 50.0, places=1)
        self.assertGreater(yp, 84.0)

        # Dense 20Hz trajectory produces dense per-frame tracking and 2.5s–4.5s window persistence
        dense = {"2": [[round(18.0 + i * 0.05, 3), 800.0 + i * 10.0, 480.0 + i] for i in range(100)]}
        tags = emit_spoken_player_tags(
            "Kylian Mbappé finishes the cut-back cleanly.",
            play_start_s=19.0,
            play_end_s=24.0,
            fps=30.0,
            verified_players=[{"track_id": 2, "name": "Kylian Mbappé", "team": "REA"}],
            keyframes=[],
            dense_tracks=dense,
            player_involvement_windows={"Kylian Mbappé": (19.3, 23.0)},
        )
        self.assertEqual(len(tags), 1)
        self.assertGreaterEqual(tags[0]["end_sec"] - tags[0]["start_sec"], 2.5)
        self.assertGreaterEqual(len(tags[0]["trajectory"]), 40)

    # --- GATE G4: WhoScored Assist Chain Extraction & Banned Filler Detection ---
    def test_gate_g4_whoscored_chain_and_filler_filter(self) -> None:
        self.assertGreaterEqual(len(find_filler_violations("Movement creates space against a disciplined defensive block.")), 2)
        self.assertEqual(find_filler_violations("Arda Güler threads a thirty-meter through-ball behind Barcelona's high line."), [])

        ws_real = Path("output/el_clasico_1993934/whoscored_raw_1993934.json")
        if ws_real.is_file():
            ch = load_whoscored_clip_chain(ws_real, clip_start_sec=5192.0, clip_end_sec=5216.0, baseline_offset_sec=-0.6)
            self.assertIsNotNone(ch["decisive_throughball"])
            self.assertEqual(ch["decisive_throughball"]["player"], "Arda Güler")
            self.assertIsNotNone(ch["decisive_assist"])
            self.assertEqual(ch["decisive_assist"]["player"], "Eduardo Camavinga")
            self.assertIsNotNone(ch["decisive_goal"])
            self.assertEqual(ch["decisive_goal"]["player"], "Kylian Mbappé")

    # --- GATE G5: Broadcast Freeze Visual Composition (Zoom + Dim + Multi-Spotlight + Layered + Staggered) ---
    def test_gate_g5_freeze_layered_telestrator_zoom_dim_and_stagger(self) -> None:
        snap = [
            {"track_id": 13, "name": "Eduardo Camavinga", "team": "REA", "is_gk": False, "px": [1520, 600], "pct": [79.17, 55.56]},
            {"track_id": 27, "name": "Pau Cubarsí", "team": "BAR", "is_gk": False, "px": [1490, 720], "pct": [77.60, 66.67]},
            {"track_id": 8, "name": "João Cancelo", "team": "BAR", "is_gk": False, "px": [1100, 480], "pct": [57.29, 44.44]},
            {"track_id": 31, "name": "Raphinha", "team": "BAR", "is_gk": False, "px": [1560, 580], "pct": [81.25, 53.70]},
            {"track_id": 2, "name": "Kylian Mbappé", "team": "REA", "is_gk": False, "px": [830, 490], "pct": [43.23, 45.37]},
        ]
        ov = map_golden_plate_overlays_to_beat(
            beat_type="freeze",
            player_tags=[],
            archetype=None,
            seg_frames=160,
            beat_play_start_s=19.3,
            beat_play_end_s=19.3,
            fps=30.0,
            freeze_snapshot_players=snap,
            causal_context={
                "phase": "box_1v1_cutback_lane",
                "carrier": "Eduardo Camavinga",
                "beaten_defender": "Pau Cubarsí",
                "unmarked_runner": "Kylian Mbappé",
            },
            attack_team="REA",
            defend_team="BAR",
        )
        self.assertGreaterEqual(ov["zoomTarget"]["maxScale"], 1.25)
        self.assertGreaterEqual(ov["backdropDimOpacity"], 0.28)
        self.assertLessEqual(ov["backdropDimOpacity"], 0.38)
        self.assertIsNone(ov["lightBeams"])
        self.assertIsNone(ov["structureGeometry"])
        dkf = ov["dkFalcon"]
        self.assertIsNotNone(dkf)
        self.assertGreaterEqual(len(dkf["discs"]), 3)
        self.assertGreaterEqual(len(dkf["webs"]), 1)
        self.assertGreaterEqual(len(dkf["zones"]), 1)
        self.assertGreaterEqual(len(dkf["arrows"]), 2)
        self.assertGreaterEqual(len(dkf["radars"]), 1)
        appear_frames = [
            dkf["webs"][0]["appearAtFrame"],
            dkf["zones"][0]["appearAtFrame"],
            dkf["arrows"][0]["appearAtFrame"],
            dkf["arrows"][1]["appearAtFrame"],
        ]
        self.assertGreaterEqual(max(appear_frames) - min(appear_frames), 50)

    # --- GATE G6 & G7: Subtitle Schema, Pronunciation Lexicon, SFX Bank & Public Hygiene Gate ---
    def test_gate_g6_g7_subtitles_hygiene_pronunciation_and_sfx(self) -> None:
        lex = load_pronunciation_lexicon()
        tts = apply_pronunciation_overrides("Tied 1-1: Kylian Mbappé, Arda Güler, Eduardo Camavinga, Pau Cubarsí for Real Madrid.", lexicon=lex)
        self.assertIn("one-one", tts)
        self.assertIn("Kill-ee-an", tts)
        self.assertIn("Em-bah-pay", tts)
        self.assertIn("Ar-dah", tts)
        self.assertIn("Kah-mah-vin-gah", tts)
        self.assertIn("Koo-bar-see", tts)
        self.assertIn("Reh-al Mah-drid", tts)

        with tempfile.TemporaryDirectory() as td:
            bank = ensure_tactical_sfx_bank(Path(td))
            for k in ("freeze_whoosh", "spotlight_swell", "draw_tick", "tension_riser", "goal_impact"):
                self.assertIn(k, bank)
                self.assertTrue(bank[k].is_file())

        # Gate G6 rejects legacy {text, start, end} subtitles
        bad_sub_payload = {
            "title": "EL CLÁSICO · TACTICAL BREAKDOWN",
            "segments": [
                {
                    "id": "b1",
                    "durationInFrames": 180,
                    "freezeFrames": 0,
                    "director_data": {"beatId": "b1", "beatRole": "unfrozen_payoff", "beatType": "live", "playbackRate": 1.0, "freezeFrames": 0, "resumeFrames": 180, "durationInFrames": 180, "overlayCount": 1},
                }
            ],
            "subtitles": [{"text": "legacy", "start": 0.0, "end": 0.5}],
            "metadata": {"engine": "broadcast_tactical_v2", "director_mode": "gemini_2.5_flash", "t_climax_s": 20.0, "slice_duration_s": 24.0},
        }
        with self.assertRaises(RuntimeError) as ctx6:
            validate_golden_plate_render_gate(bad_sub_payload, fps=30.0, public_mode=True)
        self.assertIn("Gate G6", str(ctx6.exception))

        # Gate G7 rejects leaked debug chrome
        bad_chrome_payload = dict(bad_sub_payload)
        bad_chrome_payload["title"] = "GOLDEN PLATE · DETERMINISTIC PROOF"
        bad_chrome_payload["subtitles"] = [{"word": "Clean", "startMs": 0, "endMs": 400, "highlight": False}]
        with self.assertRaises(RuntimeError) as ctx7:
            validate_golden_plate_render_gate(bad_chrome_payload, fps=30.0, public_mode=True)
        self.assertIn("Gate G7", str(ctx7.exception))


if __name__ == "__main__":
    unittest.main()
