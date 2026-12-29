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
    active_overlay_layer_keys,
    apply_pill_cap_and_repulsion,
    build_director_v2_remotion_payload,
    clamp_pill_y_above_subtitles,
    clamp_zoom_centroid,
    compute_max_post_freeze_overlap_sec,
    detect_lower_third_collision,
    is_generic_role_label,
    validate_livetag_pro_props,
)
from vision_pipeline.tactical_director import (
    LE_COACH_4BEAT_ROLES,
    find_meta_narration_violations,
    generate_chronological_clip_documentary,
    generate_le_coach_documentary,
    validate_le_coach_documentary,
)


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

    def test_l2_livetag_pro_schemas_reveal_bounds_and_subtitle_pill_clamp(self) -> None:
        # 1) Bottom pill clamping strictly <= 74% (prevents bottom pills colliding with subtitles & TV banners)
        self.assertEqual(clamp_pill_y_above_subtitles(94.5), 74.0)
        self.assertEqual(clamp_pill_y_above_subtitles(74.0), 74.0)
        self.assertEqual(clamp_pill_y_above_subtitles(42.3), 42.3)

        bottom_actors = [
            {"xPct": 50.0, "yPct": 93.0, "label": "Marc Cucurella", "role": "carrier"},
        ]
        clamped = apply_pill_cap_and_repulsion(bottom_actors, max_pills=3, min_dy_px=34.0)
        final_y_pct = (clamped[0]["yPct"] * 10.8 + clamped[0]["pillOffsetY"]) / 10.8
        self.assertLessEqual(final_y_pct, 74.05)

        # 2) Valid full LiveTag Pro prop bundle passes schema + progressive reveal bounds
        valid_dd = {
            "durationInFrames": 360,
            "freezeFrames": 126,
            "spotlightLoupe": {
                "targets": [
                    {"xPct": 48.0, "yPct": 52.0, "label": "Valv", "radiusPx": 96, "appearAtFrame": 6},
                    {"xPct": 62.0, "yPct": 88.0, "label": "Cucu", "radiusPx": 96, "appearAtFrame": 18},
                ]
            },
            "structureGeometry": {
                "connectors": [
                    {"pointsPct": [[30, 22], [32, 50], [31, 76]], "color": "#FFFFFF"},
                    {"pointsPct": [[48, 42], [52, 56]], "color": "#F59E0B", "isSecondarySubUnit": True},
                ],
                "pressingCages": [{"polygonPct": [[42, 35], [56, 36], [58, 56], [44, 58]], "appearAtFrame": 10}],
                "hatchedPockets": [{"polygonPct": [[34, 30], [46, 30], [46, 65], [34, 65]], "appearAtFrame": 20}],
                "weakSideIsolations": [{"centerXPct": 64, "centerYPct": 66, "labelYPct": 62, "label": "1v1 ISOLATION", "appearAtFrame": 24}],
                "arrows": [
                    {"fromXPct": 50, "fromYPct": 52, "toXPct": 64, "toYPct": 82, "kind": "ball_curved", "appearAtFrame": 26},
                    {"fromXPct": 44, "fromYPct": 40, "toXPct": 49, "toYPct": 50, "kind": "run_dashed", "appearAtFrame": 12},
                ],
            },
            "lightBeams": {"beams": [{"xPct": 48.0, "yPct": 52.0, "label": "VALVERDE", "appearAtFrame": 30}]},
            "paradoxHookIntro": {
                "homeTeam": "Barcelona",
                "awayTeam": "Real Madrid",
                "scoreline": "1 - 2",
                "paradoxHeadline": "Real Madrid won 2-1 despite 62% Barcelona possession & 18 shots",
            },
            "statsProofCard": {
                "homeTeam": "Barcelona",
                "awayTeam": "Real Madrid",
                "comparisonRows": [
                    {"label": "POSSESSION", "homeValue": "62%", "awayValue": "38%", "homeNumeric": 62, "awayNumeric": 38},
                ],
            },
        }
        self.assertEqual(validate_livetag_pro_props(valid_dd), [])

        # 3) Out-of-bounds progressive reveal frame & invalid arrow kind MUST be caught
        bad_dd = json.loads(json.dumps(valid_dd))
        bad_dd["lightBeams"]["beams"][0]["appearAtFrame"] = 999
        bad_dd["structureGeometry"]["arrows"][0]["kind"] = "wavy_invalid"
        errs = validate_livetag_pro_props(bad_dd)
        self.assertGreaterEqual(len(errs), 2)

        # 4) Verify all 5 TSX components exist and enforce MAX_PILL_Y_PCT / 0.78 subtitle guard
        comp_dir = Path("src/rendering/remotion/components")
        for fname in (
            "SpotlightLoupeOverlay.tsx",
            "StructureGeometryOverlay.tsx",
            "LightBeamOverlay.tsx",
            "ParadoxHookIntro.tsx",
            "StatsProofCard.tsx",
        ):
            self.assertTrue((comp_dir / fname).is_file(), f"Missing {fname}")
        self.assertIn("0.74", (comp_dir / "PassNetworkOverlay.tsx").read_text(encoding="utf-8"))
        self.assertIn("0.74", (comp_dir / "DirectorBeatView.tsx").read_text(encoding="utf-8"))

    def test_l3_le_coach_4beat_loop_progressive_reveals_and_post_whatif_cap(self) -> None:
        run_dir = Path("output/screen_rec_171709_v13_prod")
        raw_video = Path(r"F:\screenshots\Screen Recording 2026-12-01 171709.mp4")
        rich_p = run_dir / "rich_match_dossier.json"
        enr_p = run_dir / "tactical_analysis_enriched.json"
        if not (rich_p.is_file() and enr_p.is_file()):
            self.skipTest("v13_prod rich dossier/enriched artifacts not present")

        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            sb_out = Path(tmp) / "le_coach_documentary.json"
            sb = generate_le_coach_documentary(
                rich_dossier_path=rich_p,
                enriched_path=enr_p,
                out_path=sb_out,
                api_key="",
                force_regenerate=True,
                allow_offline_fallback=True,
            )
            self.assertEqual(validate_le_coach_documentary(sb), [])
            tactical_chs = [c for c in sb["chapters"] if c["chapter_type"] == "tactical_4beat"]
            self.assertGreaterEqual(len(tactical_chs), 2)
            for ch in tactical_chs:
                self.assertEqual(tuple(b["beat_role"] for b in ch["beats"]), LE_COACH_4BEAT_ROLES)

            payload = build_director_v2_remotion_payload(
                run_dir=run_dir,
                raw_video_path=raw_video,
                extract_media=False,
                storyboard_path=sb_out,
            )
            audit = run_preflight_audit(payload)
            self.assertTrue(audit["passed"], msg=f"L3 preflight issues: {audit['issues']}")
            self.assertEqual(audit["chronological_violations"], 0)
            self.assertEqual(audit["backward_pass_lanes"], 0)
            self.assertEqual(audit["broken_f_plus_1"], 0)
            self.assertEqual(audit["max_post_freeze_overlap_sec"], 0.0)
            self.assertLessEqual(audit["max_post_whatif_sec"], 6.0)
            self.assertGreaterEqual(audit["max_post_whatif_sec"], 4.5)

            segs = payload["segments"]
            # Beat 0: Paradox Hook Intro
            self.assertIsNotNone(segs[0]["director_data"]["paradoxHookIntro"])
            self.assertIn("Real Madrid", segs[0]["director_data"]["paradoxHookIntro"]["paradoxHeadline"])

            # Verify 4-beat sequence overlays & progressive reveals in Beat C (`causal_freeze`)
            causal_dds = [s["director_data"] for s in segs if s["director_data"].get("beatRole") == "causal_freeze"]
            loupe_dds = [s["director_data"] for s in segs if s["director_data"].get("beatRole") == "loupe_motion"]
            board_dds = [s["director_data"] for s in segs if s["director_data"].get("beatRole") == "board_state_freeze"]
            self.assertGreaterEqual(len(board_dds), 2)
            self.assertGreaterEqual(len(loupe_dds), 2)
            self.assertGreaterEqual(len(causal_dds), 2)
            for bdd in board_dds:
                # R3 Beat A: ONLY clean grounded team rings + connectors (<= 6 actors), ZERO pockets/arrows/ghosts/cages
                self.assertEqual(active_overlay_layer_keys(bdd), ["structureGeometry"])
                sg_a = bdd["structureGeometry"]
                self.assertEqual(sg_a["hatchedPockets"], [])
                self.assertEqual(sg_a["arrows"], [])
                self.assertEqual(sg_a["pressingCages"], [])
                total_pts = sum(len(c["pointsPct"]) for c in sg_a["connectors"])
                self.assertLessEqual(total_pts, 6)
            for ldd in loupe_dds:
                # R3 Beat B: ONLY 1-2 tracked color loupes, ZERO formation lines
                self.assertEqual(active_overlay_layer_keys(ldd), ["spotlightLoupe"])
                self.assertIsNone(ldd["structureGeometry"])
                self.assertGreaterEqual(len(ldd["spotlightLoupe"]["targets"]), 1)
                self.assertLessEqual(len(ldd["spotlightLoupe"]["targets"]), 2)
            for cdd in causal_dds:
                # R3 Beat C: Hard <= 2 graphic types budget!
                # Either (a) Pass Network + Ghost Fix (no web, no beam) OR (b) Light-Beam + 1 pocket/arrow (no web)
                active_k = active_overlay_layer_keys(cdd)
                self.assertLessEqual(len(active_k), 2, f"{cdd['beatId']} exceeded 2-layer budget: {active_k}")
                self.assertAlmostEqual(cdd["zoomTarget"]["maxScale"], 1.38, places=2)
                if cdd.get("passNetwork") or cdd.get("ghostSimulation"):
                    self.assertIsNone(cdd["structureGeometry"], "NEVER draw formation web under Pass Network + Ghost!")
                    self.assertIsNone(cdd["lightBeams"])
                else:
                    self.assertIsNotNone(cdd["lightBeams"])
                    sg_c = cdd.get("structureGeometry")
                    if sg_c is not None:
                        self.assertEqual(sg_c["connectors"], [])
                        self.assertEqual(sg_c["pressingCages"], [])
                        self.assertLessEqual(len(sg_c["hatchedPockets"]), 1)
                        self.assertLessEqual(len(sg_c["arrows"]), 1)
                    beam_af = cdd["lightBeams"]["beams"][0]["appearAtFrame"]
                    later_afs = [
                        item.get("appearAtFrame", 0)
                        for k in ("hatchedPockets", "weakSideIsolations", "arrows")
                        for item in ((sg_c or {}).get(k) or [])
                    ] + [
                        int(rs.get("appear_at_frame", 0))
                        for rs in (cdd.get("revealSchedule") or [])[1:]
                    ]
                    self.assertTrue(any(af >= beam_af + 45 for af in later_afs), f"Missing progressive stagger in {cdd['beatId']}: beam={beam_af}, later={later_afs}")

            # R3 Seamless Full-Screen Proof -> Debate Outro (ONE continuous segment, 0 raw flash frames!)
            self.assertEqual(audit["complexity_budget_violations"], 0)
            self.assertEqual(audit["outro_flash_violations"], 0)
            proof_dd = next(s["director_data"] for s in segs if s["director_data"].get("beatRole") == "stats_proof_outro")
            self.assertGreaterEqual(proof_dd["backdropDimOpacity"], 0.80)
            spc = proof_dd["statsProofCard"]
            self.assertIsNotNone(spc)
            self.assertTrue(spc.get("seamlessEdge"))
            self.assertIsNotNone(spc.get("debatePhase"))
            self.assertGreater(spc["debatePhase"]["startFrame"], 0)
            self.assertEqual(len(proof_dd.get("audioTracks") or []), 2)
            self.assertGreaterEqual(len(spc["comparisonRows"]), 6)
            self.assertIsNotNone(spc["featuredPlayer"])
            proof_ch = next(c for c in sb["chapters"] if c["chapter_type"] == "stats_proof")
            self.assertEqual(spc["featuredPlayer"]["playerName"], proof_ch["featured_players"][0]["name"])

            # R4 Natural Broadcast Commentary: 0 robotic stage directions!
            self.assertEqual(audit["meta_narration_violations"], 0)
            self.assertGreaterEqual(len(find_meta_narration_violations("Freeze the board and then unfreeze it.")), 2)
            for b_item in sb["beats"]:
                self.assertEqual(find_meta_narration_violations(b_item["narration_text"]), [], b_item["narration_text"])

            # R3 Universal Lower-Third Caption Lift: active on 12:03-12:05 (ch2 Beat A & Beat B)!
            if raw_video.is_file():
                ch2_a = next(s["director_data"] for s in segs if s["director_data"].get("beatId") == "lc_ch2_a_board")
                ch2_b = next(s["director_data"] for s in segs if s["director_data"].get("beatId") == "lc_ch2_b_loupe")
                self.assertGreaterEqual(ch2_a["captionBottomOffsetPx"], 100, f"Expected lift on {ch2_a['beatId']} (12:04)")
                self.assertGreaterEqual(ch2_b["captionBottomOffsetPx"], 100, f"Expected lift on {ch2_b['beatId']} (12:04-12:06)")

            # Milestone R2: Strict non-spoiling 4-beat chronology + action-grounded pockets
            self.assertEqual(audit["spoiling_4beat_violations"], 0)
            self.assertEqual(audit["pocket_caption_collisions"], 0)
            checked_chapters = 0
            for idx_s in range(len(segs) - 3):
                r4 = tuple(segs[idx_s + k]["director_data"].get("beatRole") for k in range(4))
                if r4 == ("board_state_freeze", "loupe_motion", "causal_freeze", "unfrozen_payoff"):
                    ct_a = segs[idx_s]["director_data"]["chapterTimeline"]
                    ct_b = segs[idx_s + 1]["director_data"]["chapterTimeline"]
                    ct_c = segs[idx_s + 2]["director_data"]["chapterTimeline"]
                    ct_d = segs[idx_s + 3]["director_data"]["chapterTimeline"]
                    # Beat A freezes at t_setup <= F - 15 (target F - 75); Beat B plays strictly [t_setup -> F]
                    self.assertEqual(ct_a["freezeFrame"], ct_b["sourceStartFrame"])
                    self.assertEqual(ct_b["sourceEndFrame"], ct_c["freezeFrame"], "Beat B must stop at exact frame F (zero spoiler!)")
                    self.assertEqual(ct_d["sourceStartFrame"], ct_c["freezeFrame"] + 1, "Beat D must resume strictly at F + 1")
                    self.assertLess(ct_a["freezeFrame"], ct_c["freezeFrame"])
                    # Every drawn hatched pocket on Beat C must be action-grounded and clear of captions (yPct <= 72%)
                    sg_c = segs[idx_s + 2]["director_data"].get("structureGeometry") or {}
                    for pk in sg_c.get("hatchedPockets") or []:
                        self.assertTrue(pk.get("actionGrounded", False))
                        self.assertLessEqual(float(pk.get("centroidYPct", 100.0)), 72.0)
                    checked_chapters += 1
            self.assertGreaterEqual(checked_chapters, 2)


if __name__ == "__main__":
    unittest.main()
