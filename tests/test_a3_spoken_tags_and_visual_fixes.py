"""Milestone A3 Unit Tests: 'Named = Tagged On Screen', strict REF exclusion, and safe zone-label bounds."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

from scripts.run_director_v2_breakdown import run_preflight_audit
from vision_pipeline.director_remotion_builder import (
    MAX_ZONE_LABEL_Y_PCT,
    SUPPRESS_ZONE_CENTER_Y_PCT,
    _zoomed_viewport_y_pct,
    bind_spoken_player_tags,
    build_director_v2_remotion_payload,
    compute_word_timings_for_beat,
    extract_spoken_name_windows,
    validate_livetag_pro_props,
)
from vision_pipeline.tactical_math_engine import compute_formation_and_subunit_geometry
from vision_pipeline.trajectory_physics import (
    DenseFrameIndex,
    load_dense_frame_index,
    sample_composition_trajectory,
)


def _make_synthetic_dense_idx() -> DenseFrameIndex:
    idx = DenseFrameIndex(fps=30.0, src_w=1920, src_h=1040)
    # Valverde tracked frames 100..280 (away REA), Cucurella tracked only 100..110 (early fade-out)
    # Official tracked frames 100..280 (must NEVER bind!)
    idx.track_meta = {
        24: {"track_id": 24, "team": "REA", "role": "REA", "is_ref": False, "name": "Federico Valverde", "shirt_no": 8},
        25: {"track_id": 25, "team": "BAR", "role": "BAR", "is_ref": False, "name": "João Cancelo", "shirt_no": 2},
        99: {"track_id": 99, "team": "OFFICIAL", "role": "OFFICIAL", "is_ref": True, "name": "Mateu Lahoz", "shirt_no": None},
        30: {"track_id": 30, "team": "REA", "role": "REA", "is_ref": False, "name": "Marc Cucurella", "shirt_no": 3},
        # Track 240 has same name Valverde but only visible in frames 500..560 (wrong window!)
        240: {"track_id": 240, "team": "REA", "role": "REA", "is_ref": False, "name": "Federico Valverde", "shirt_no": 8},
    }
    idx.tracks_by_tid = {
        24: {f: (800.0 + (f - 100) * 1.5, 500.0, [780.0, 420.0, 820.0, 500.0]) for f in range(100, 281)},
        25: {f: (1100.0, 520.0, [1080.0, 440.0, 1120.0, 520.0]) for f in range(100, 281)},
        99: {f: (950.0, 480.0, [930.0, 400.0, 970.0, 480.0]) for f in range(100, 281)},
        30: {f: (1300.0, 540.0, [1280.0, 460.0, 1320.0, 540.0]) for f in range(500, 520)},  # Off-screen during beat
        240: {f: (300.0, 500.0, [280.0, 420.0, 320.0, 500.0]) for f in range(500, 561)},
    }
    return idx


class TestA3SpokenTagsAndVisualFixes(unittest.TestCase):
    def test_spoken_name_windows_exact_bounds(self) -> None:
        narr = "Watch Federico Valverde's touch, then Aurélien Tchouaméni switches to João Cancelo."
        timings = compute_word_timings_for_beat(narr, audio_duration_sec=5.0, fps=30.0)
        wins = extract_spoken_name_windows(
            timings,
            ["Federico Valverde", "Aurélien Tchouaméni", "João Cancelo", "Pedri"],
            seg_frames=165,
        )
        by_name = {w["playerName"]: w for w in wins}
        self.assertEqual(set(by_name.keys()), {"Federico Valverde", "Aurélien Tchouaméni", "João Cancelo"})
        for w in wins:
            expected_s = max(0, w["wordStartFrame"] - 9)
            expected_e = min(164, w["wordEndFrame"] + 36)
            self.assertEqual(w["startFrame"], expected_s)
            self.assertEqual(w["endFrame"], expected_e)

    def test_bind_spoken_player_tags_live_beat_d_and_ref_exclusion(self) -> None:
        dense_idx = _make_synthetic_dense_idx()
        narr = "Federico Valverde shakes off Mateu Lahoz and slips it past João Cancelo while Marc Cucurella stays wide."
        tags = bind_spoken_player_tags(
            narration_text=narr,
            audio_duration_sec=4.5,
            seg_frames=150,
            fps=30.0,
            dense_idx=dense_idx,
            home_team_short="BAR",
            playback_speed=1.0,
            source_start_frame=110,
            resume_start_frame=110,
            freeze_frames=0,
        )
        by_name = {t["playerName"]: t for t in tags}
        # Visible tracked players bind with the active trackId (tid=24 NOT tid=240!)
        self.assertEqual(set(by_name.keys()), {"Federico Valverde", "João Cancelo"})
        self.assertEqual(by_name["Federico Valverde"]["trackId"], 24)
        self.assertEqual(by_name["Federico Valverde"]["label"], "VALVERDE")
        self.assertEqual(by_name["Federico Valverde"]["shirtNo"], 8)
        self.assertEqual(by_name["João Cancelo"]["trackId"], 25)
        self.assertEqual(by_name["João Cancelo"]["label"], "CANCELO")
        # OFFICIAL & off-screen Cucurella strictly excluded
        self.assertNotIn("Mateu Lahoz", by_name)
        self.assertNotIn("Marc Cucurella", by_name)
        for t in tags:
            self.assertEqual(t["startFrame"], max(0, t["wordStartFrame"] - 9))
            self.assertEqual(t["endFrame"], min(149, t["wordEndFrame"] + 36))
            self.assertEqual(len(t["trajectory"]), 150)
            self.assertEqual(len(t["visibility"]), 150)

    def test_strict_ref_exclusion_in_formation_connectors(self) -> None:
        players = [
            {"track_id": 1, "team": "REA", "role": "REA", "name": "Defender 1", "norm_xy": [0.35, 0.25]},
            {"track_id": 2, "team": "REA", "role": "REA", "name": "Defender 2", "norm_xy": [0.35, 0.45]},
            {"track_id": 3, "team": "REA", "role": "REA", "name": "Defender 3", "norm_xy": [0.35, 0.65]},
            {"track_id": 4, "team": "REA", "role": "REA", "name": "Mid 1", "norm_xy": [0.55, 0.35]},
            {"track_id": 91, "team": "REF", "role": "REF", "name": None, "norm_xy": [0.50, 0.40]},
            {"track_id": 92, "team": "REFEREE", "role": "REFEREE", "name": None, "norm_xy": [0.40, 0.50]},
            {"track_id": 93, "team": "OFFICIAL", "role": "OFFICIAL", "name": None, "norm_xy": [0.45, 0.20]},
            {"track_id": 94, "team": "REA", "role": "OFFICIAL", "name": None, "norm_xy": [0.48, 0.55]},
        ]
        fg = compute_formation_and_subunit_geometry(players, {"REA": 1})
        banned_tids = {91, 92, 93, 94}
        for tm, lines in fg["team_lines"].items():
            self.assertNotIn(tm.upper(), ("REF", "REFEREE", "OFFICIAL"))
            for lkey in ("back_line", "midfield_line"):
                tids = set(lines[lkey]["track_ids"])
                self.assertEqual(tids & banned_tids, set())
                for t in lines[lkey]["teams"]:
                    self.assertNotIn(t.upper(), ("REF", "REFEREE", "OFFICIAL"))
        for tm, sunits in fg["sub_units"].items():
            self.assertNotIn(tm.upper(), ("REF", "REFEREE", "OFFICIAL"))
            for su in sunits:
                self.assertEqual(set(su["track_ids"]) & banned_tids, set())
        if fg["pressing_cage_polygon"]:
            self.assertEqual(set(fg["pressing_cage_polygon"]["track_ids"]) & banned_tids, set())

        # Validator rejects injected REF actorTeam in connectors
        bad_dd = {
            "durationInFrames": 120,
            "structureGeometry": {
                "connectors": [{"pointsPct": [[30, 40], [50, 50]], "color": "#FFFFFF", "actorTeams": ["REA", "OFFICIAL"]}],
            },
        }
        errs = validate_livetag_pro_props(bad_dd)
        self.assertTrue(any("REF" in e for e in errs))

    def test_zone_badge_y_clamping_and_suppression(self) -> None:
        # Zoomed viewport projection: zooming onto Valverde at y=35% (1.38x) pushes y=74% down off bottom
        view_y = _zoomed_viewport_y_pct(74.0, {"xPct": 55.0, "yPct": 35.0, "maxScale": 1.38})
        self.assertGreater(view_y, SUPPRESS_ZONE_CENTER_Y_PCT)

        # Validator rejects zone badges below yPct > 68% or centers below > 72%
        bad_zone_dd = {
            "durationInFrames": 120,
            "structureGeometry": {
                "hatchedPockets": [{"polygonPct": [[30, 60], [50, 60], [50, 75], [30, 75]], "label": "OPEN POCKET", "labelYPct": 71.0}],
                "weakSideIsolations": [{"centerXPct": 68.0, "centerYPct": 74.0, "label": "WEAK-SIDE 1V1", "labelYPct": 69.0}],
            },
        }
        errs = validate_livetag_pro_props(bad_zone_dd)
        self.assertTrue(any("hatchedPockets[0].labelYPct" in e for e in errs))
        self.assertTrue(any("weakSideIsolations[0].centerYPct" in e for e in errs))
        self.assertTrue(any("weakSideIsolations[0].labelYPct" in e for e in errs))
        self.assertEqual(MAX_ZONE_LABEL_Y_PCT, 68.0)

    def test_real_el_clasico_le_coach_payload_a3_gates(self) -> None:
        run_dir = Path("output/screen_rec_171709_v13_prod")
        raw_video = Path(r"F:\screenshots\Screen Recording 2026-12-01 171709.mp4")
        sb_path = run_dir / "le_coach_documentary.json"
        if not (sb_path.is_file() and (run_dir / "pass12_cache.pkl").is_file()):
            self.skipTest("El Clasico v13_prod artifacts not present")

        tl = json.loads((run_dir / "tactical_timeline.json").read_text(encoding="utf-8"))
        meta = tl["metadata"]
        fps = float(meta.get("fps", 30.0))
        dense_idx = load_dense_frame_index(
            run_dir, tl, fps=fps, src_w=int(meta["resolution"]["width"]), src_h=int(meta["resolution"]["height"])
        )
        payload = build_director_v2_remotion_payload(
            run_dir=run_dir,
            raw_video_path=raw_video,
            extract_media=False,
            storyboard_path=sb_path,
        )
        audit = run_preflight_audit(payload)
        self.assertTrue(audit["passed"], f"Preflight failed: {audit['issues']}")
        self.assertEqual(audit["ref_connector_violations"], 0)
        self.assertEqual(audit["zone_badge_y_violations"], 0)
        self.assertEqual(audit["bad_spoken_tag_windows"], 0)
        self.assertGreater(audit["spoken_tags_bound"], 0)

        # Independently prove 100% of spoken players visible in pass12_cache.pkl are tagged!
        all_names = sorted({m["name"] for m in dense_idx.track_meta.values() if m.get("name") and not m.get("is_ref")})
        expected_pairs = 0
        matched_pairs = 0
        for seg in payload["segments"]:
            dd = seg["director_data"]
            if dd.get("beatRole") in ("paradox_hook", "stats_proof", "debate_cta", "stats_proof_outro"):
                continue
            narr = str(dd.get("narrationText") or "")
            dur_f = int(dd["durationInFrames"])
            ct = dd["chapterTimeline"]
            wt = compute_word_timings_for_beat(narr, max(0.5, dur_f / fps - 0.45), fps=fps)
            wins = extract_spoken_name_windows(wt, all_names, seg_frames=dur_f)
            bound_by_name = {t["playerName"]: t for t in (dd.get("spokenTags") or [])}
            for w in wins:
                nm = w["playerName"]
                tids = [tid for tid, m in dense_idx.track_meta.items() if m.get("name") == nm and not m.get("is_ref")]
                is_vis = False
                for tid in tids:
                    _tr, vis = sample_composition_trajectory(
                        dense_idx=dense_idx,
                        tid=tid,
                        fallback_xy_pct=(50.0, 50.0),
                        seg_frames=dur_f,
                        fps=fps,
                        playback_speed=float(ct.get("resumeNormalSpeed", 1.0)),
                        source_start_frame=int(ct["sourceStartFrame"]),
                        resume_start_frame=int(ct["resumeStartFrame"]),
                        freeze_frames=int(ct.get("freezeFrames", 0)) + int(ct.get("rewindFlashFrames", 0)),
                        freeze_frame_idx=ct.get("freezeFrame"),
                        pre_roll_frames=int(ct.get("preRollFrames", 0)),
                        pre_roll_speed=float(ct.get("preRollSpeed", 1.0)),
                        resume_slowmo_sec=float(ct.get("resumeSlowmoSec", 0.0)),
                        resume_slowmo_speed=float(ct.get("resumeSlowmoSpeed", 0.55)),
                        resume_normal_speed=float(ct.get("resumeNormalSpeed", 1.0)),
                    )
                    if max(vis[w["startFrame"]: min(len(vis), w["endFrame"] + 1)] or [0.0]) > 0.05:
                        is_vis = True
                        break
                if is_vis:
                    expected_pairs += 1
                    if nm in bound_by_name:
                        matched_pairs += 1

        self.assertGreater(expected_pairs, 0)
        self.assertEqual(matched_pairs, expected_pairs)


if __name__ == "__main__":
    unittest.main()
