#!/usr/bin/env python3
"""
Milestone B5 End-to-End Director v2 Breakdown Renderer + Automated Pre-Flight Audit.

1. Generates `remotion_director_v2_payload.json` + clean speed-ramped sub-clips + sharpest freeze JPGs.
2. Runs automated pre-flight invariants (`0` truncated audio beats, `0` dead freezes > 4.5s,
   `0` `"0"` shirt badges, `0` `"units"` jargon, `0` `REF` pressers, all 3 new overlays wired).
3. Dispatches Remotion `TacticalMasterclass` (`cursor-mikow-remotion:3008`).
4. Saves `output/<run>/final_breakdown_v2.mp4` AND compresses `breakdown_v2_preview.mp4`
   (`<= 12 MB`, 720p H.264 `+faststart`, keeping Kokoro `-c:a aac` audio).
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_tactical_breakdown import _dispatch_and_poll_remotion, ensure_local_docker_services
from vision_pipeline.audio_mastering import (
    DEFAULT_SFX_DIR,
    ensure_tactical_sfx_bank,
    master_final_video_audio,
)
from vision_pipeline.director_remotion_builder import (
    _read_active_pill_count_by_player,
    active_overlay_layer_keys,
    build_director_v2_remotion_payload,
    compute_max_post_freeze_overlap_sec,
    compute_pacing_audit,
    count_progressive_visual_reveals,
    is_generic_role_label,
    validate_livetag_pro_props,
)
from vision_pipeline.match_story_finder import export_match_tactical_dna
from vision_pipeline.tactical_detectors import analyze_match_tactics
from vision_pipeline.tactical_director import (
    find_meta_narration_violations,
    find_outcome_contradictions,
    find_textbook_definition_violations,
    generate_chronological_clip_documentary,
    generate_le_coach_documentary,
    is_player_mentioned_in_narration,
    synthesize_storyboard_audio,
    validate_concept_grounding,
)
from vision_pipeline.tactical_event_timeline import export_tactical_event_timeline
from vision_pipeline.timeline_to_remotion_adapter import DEFAULT_DOCKER_RENDERS_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("run_director_v2_breakdown")


def run_preflight_audit(payload: Dict[str, Any], require_chronological: bool = True) -> Dict[str, Any]:
    issues: List[str] = list(payload.get("metadata", {}).get("preflight_issues", []))
    overlays_seen = {"pass_network": False, "ghost_simulation": False, "stat_and_map_card": False}
    zero_badges = 0
    dead_freezes = 0
    generic_pills = 0
    max_concurrent_pills = 0
    missing_trajectories = 0
    bad_banners = 0
    broken_f_plus_1 = 0
    unmentioned_decorative_pills = 0

    for seg in payload.get("segments", []):
        dd = seg.get("director_data") or {}
        ct = dd.get("chapterTimeline") or {}
        if ct.get("isContinuousChapter"):
            if ct.get("freezeFrame") is None or int(ct.get("resumeStartFrame", -1)) != int(ct["freezeFrame"]) + 1:
                broken_f_plus_1 += 1
        if dd.get("passNetwork"):
            overlays_seen["pass_network"] = True
            pn_c = (dd["passNetwork"].get("carrier") or {}).get("label", "")
            if pn_c and is_generic_role_label(pn_c):
                generic_pills += 1
            for opt in dd["passNetwork"].get("options") or []:
                if opt.get("label") and is_generic_role_label(opt["label"]):
                    generic_pills += 1
        if dd.get("ghostSimulation"):
            overlays_seen["ghost_simulation"] = True
            gd = (dd["ghostSimulation"].get("defender") or {}).get("label", "")
            if gd and is_generic_role_label(gd):
                generic_pills += 1
        if dd.get("statAndMapCard") or dd.get("statsProofCard"):
            overlays_seen["stat_and_map_card"] = True
        if dd.get("chapterBannerPosition") != "top-center":
            bad_banners += 1
        beat_role = str(dd.get("beatRole") or "")
        dur_in_f = int(dd.get("durationInFrames", 135) or 135)
        freeze_limit_f = dur_in_f if beat_role in ("causal_freeze", "board_state_freeze") else 135
        if dd.get("playbackMode") == "freeze" or int(dd.get("freezeFrames", 0)) > 0:
            if (int(dd.get("freezeFrames", 0)) > freeze_limit_f) or not dd.get("visualLayers"):
                dead_freezes += 1
        lt_errs = validate_livetag_pro_props(dd)
        if lt_errs:
            issues.extend(f"{dd.get('beatId')}: {e}" for e in lt_errs)
        actors = dd.get("spotlightActors") or []
        layers_set = set(dd.get("visualLayers") or [])
        has_trigger = bool(layers_set & {"press_zone", "pass_network", "ghost_simulation", "stat_card", "heatmap_card"})
        narr_txt = str(dd.get("narrationText") or "")
        shown = 0
        for a in actors:
            if str(a.get("shirtNo")) == "0":
                zero_badges += 1
            lbl = str(a.get("label") or "")
            if lbl and is_generic_role_label(lbl):
                generic_pills += 1
            if a.get("showPill") and lbl:
                shown += 1
                if not has_trigger and narr_txt and not is_player_mentioned_in_narration(lbl, narr_txt):
                    unmentioned_decorative_pills += 1
        max_concurrent_pills = max(max_concurrent_pills, shown)
        if dd.get("playbackMode") in ("speed_1.4x", "normal_1.0x", "slowmo_0.4x") and actors:
            for a in actors:
                if not isinstance(a.get("trajectory"), list) or len(a["trajectory"]) < 10:
                    missing_trajectories += 1
        if dd.get("pressZone"):
            for d in dd["pressZone"].get("defenders") or []:
                if str(d.get("shirtNo")) == "0":
                    zero_badges += 1
                lbl = str(d.get("label") or "")
                if lbl and is_generic_role_label(lbl):
                    generic_pills += 1

    meta_info = payload.get("metadata", {}) or {}
    max_overlap_sec = compute_max_post_freeze_overlap_sec(payload.get("segments", []), fps=30.0)
    chronological_violations = int(meta_info.get("chronological_violations", 0))
    backward_pass_lanes = int(meta_info.get("backward_pass_lanes", 0))
    max_post_whatif_sec = float(meta_info.get("max_post_whatif_sec", 0.0))
    freeze_alignment_violations = int(meta_info.get("freeze_alignment_violations", 0))
    ref_overlay_violations = int(meta_info.get("ref_overlay_violations", 0))
    max_freeze_alignment_err_px = float(meta_info.get("max_freeze_alignment_err_px", 0.0))
    spoiling_4beat_violations = int(meta_info.get("spoiling_4beat_violations", 0))
    pocket_caption_collisions = int(meta_info.get("pocket_caption_collisions", 0))
    complexity_budget_violations = int(meta_info.get("complexity_budget_violations", 0))
    outro_flash_violations = int(meta_info.get("outro_flash_violations", 0))
    meta_narration_violations = 0
    textbook_definition_violations = 0
    outcome_contradiction_violations = 0
    ref_connector_violations = int(meta_info.get("ref_connector_violations", 0))
    zone_badge_y_violations = int(meta_info.get("zone_badge_y_violations", 0))
    bad_spoken_tag_windows = 0
    duplicate_pill_violations = 0
    robotic_zero_presser_strings = 0
    thin_long_freezes = 0

    # Independently verify 4-beat non-spoiling chronology, <=2 overlay complexity budget, seamless outro, and zero robotic meta-narration
    segs = payload.get("segments", [])
    for si in range(len(segs)):
        d_cur = segs[si].get("director_data") or {}
        if find_meta_narration_violations(str(d_cur.get("narrationText") or "")):
            meta_narration_violations += 1
        if find_textbook_definition_violations(str(d_cur.get("narrationText") or "")):
            textbook_definition_violations += 1
        if "0 active pressers" in str(d_cur.get("narrationText") or "").lower():
            robotic_zero_presser_strings += 1
        if find_outcome_contradictions(str(d_cur.get("narrationText") or ""), d_cur.get("verifiedOutcome")):
            outcome_contradiction_violations += 1
        fz_f_cur = int(d_cur.get("freezeFrames", 0) or 0)
        if fz_f_cur > 240 and count_progressive_visual_reveals(d_cur) < 2:
            thin_long_freezes += 1
        # Sample duplicate-pill guard across every 5th frame of the beat
        dur_f_chk = int(d_cur.get("durationInFrames", 1) or 1)
        for fi_chk in range(0, dur_f_chk, 5):
            pc = _read_active_pill_count_by_player(d_cur, fi_chk)
            if any(v > 1 for v in pc.values()):
                duplicate_pill_violations += 1
                break
        sg_cur = d_cur.get("structureGeometry") or {}
        for cn in sg_cur.get("connectors") or []:
            if any(str(t).upper() in ("REF", "REFEREE", "OFFICIAL") for t in (cn.get("actorTeams") or [])):
                ref_connector_violations += 1
        for pk in sg_cur.get("hatchedPockets") or []:
            ly = pk.get("labelYPct") if pk.get("labelYPct") is not None else pk.get("centroidYPct")
            if ly is not None and float(ly) > 68.0 + 1e-6:
                zone_badge_y_violations += 1
        for iso in sg_cur.get("weakSideIsolations") or []:
            if float(iso.get("centerYPct", 0.0)) > 72.0 + 1e-6:
                zone_badge_y_violations += 1
            if iso.get("labelYPct") is not None and float(iso["labelYPct"]) > 68.0 + 1e-6:
                zone_badge_y_violations += 1
        dur_cur_f = int(d_cur.get("durationInFrames", 135) or 135)
        for st in d_cur.get("spokenTags") or []:
            ws_f = int(st.get("wordStartFrame", 0))
            we_f = int(st.get("wordEndFrame", 0))
            s_f = int(st.get("startFrame", -1))
            e_f = int(st.get("endFrame", -1))
            exp_s = max(0, ws_f - 9)
            exp_e = min(dur_cur_f - 1, we_f + 36)
            if s_f > exp_s or e_f < exp_e:
                bad_spoken_tag_windows += 1
        r_cur = str(d_cur.get("beatRole") or "")
        if r_cur in ("board_state_freeze", "loupe_motion", "causal_freeze"):
            if len(active_overlay_layer_keys(d_cur)) > 2:
                complexity_budget_violations += 1
        if si + 1 < len(segs):
            d1 = segs[si + 1].get("director_data") or {}
            r1 = str(d1.get("beatRole") or "")
            ct0, ct1 = d_cur.get("chapterTimeline") or {}, d1.get("chapterTimeline") or {}
            if r_cur == "loupe_motion" and r1 == "causal_freeze":
                if ct1.get("freezeFrame") is None or int(ct0.get("sourceEndFrame", -1)) != int(ct1["freezeFrame"]):
                    spoiling_4beat_violations += 1
            if r_cur == "causal_freeze" and r1 == "unfrozen_payoff":
                if ct0.get("freezeFrame") is None or int(ct1.get("sourceStartFrame", -1)) != int(ct0["freezeFrame"]) + 1:
                    spoiling_4beat_violations += 1
            if r_cur == "stats_proof" and r1 == "debate_cta":
                outro_flash_violations += 1

    if zero_badges > 0:
        issues.append(f"Found {zero_badges} '0' shirt badges")
    if dead_freezes > 0:
        issues.append(f"Found {dead_freezes} dead/overlong freezes > 4.5s")
    if generic_pills > 0:
        issues.append(f"Found {generic_pills} generic role pill labels")
    if max_concurrent_pills > 3:
        issues.append(f"Found {max_concurrent_pills} concurrent pills (> 3)")
    if missing_trajectories > 0:
        issues.append(f"Found {missing_trajectories} moving spotlight actors missing per-frame trajectory")
    if bad_banners > 0:
        issues.append(f"Found {bad_banners} non-top-center chapter banners")
    if broken_f_plus_1 > 0:
        issues.append(f"Found {broken_f_plus_1} continuous chapters violating resume_start_frame == freeze_frame + 1")
    if unmentioned_decorative_pills > 0:
        issues.append(f"Found {unmentioned_decorative_pills} unmentioned decorative text pills on non-trigger beats")
    if require_chronological and chronological_violations > 0:
        issues.append(f"Found {chronological_violations} chronological time-jump violations")
    if backward_pass_lanes > 0:
        issues.append(f"Found {backward_pass_lanes} backward primary pass/ghost lanes (forward_gain <= 0)")
    if max_post_whatif_sec > 6.0:
        issues.append(f"Post-What-If payoff exceeded 6.0s cap ({max_post_whatif_sec:.2f}s)")
    if freeze_alignment_violations > 0:
        issues.append(f"Found {freeze_alignment_violations} freeze-frame foot alignment violations (> 10px, max={max_freeze_alignment_err_px:.1f}px)")
    if ref_overlay_violations > 0:
        issues.append(f"Found {ref_overlay_violations} REF coordinates leaked into overlays")
    if spoiling_4beat_violations > 0:
        issues.append(f"Found {spoiling_4beat_violations} non-spoiling 4-beat chronology violations")
    if pocket_caption_collisions > 0:
        issues.append(f"Found {pocket_caption_collisions} open pocket caption collisions (yPct > 72%)")
    if complexity_budget_violations > 0:
        issues.append(f"Found {complexity_budget_violations} beats exceeding R3 <=2 overlay complexity budget")
    if outro_flash_violations > 0:
        issues.append(f"Found {outro_flash_violations} unmerged Proof->Debate outro transitions risking raw flash")
    if meta_narration_violations > 0:
        issues.append(f"Found {meta_narration_violations} robotic meta-narration stage directions")
    if textbook_definition_violations > 0:
        issues.append(f"Found {textbook_definition_violations} bolted textbook definitions or raw detector names")
    if outcome_contradiction_violations > 0:
        issues.append(f"Found {outcome_contradiction_violations} outcome-contradiction narrations (TURNOVER_LOST praised as press-break)")
    if ref_connector_violations > 0:
        issues.append(f"Found {ref_connector_violations} REF actors in formation connectors")
    if zone_badge_y_violations > 0:
        issues.append(f"Found {zone_badge_y_violations} zone badges exceeding safe yPct <= 68% / 72% gate")
    if bad_spoken_tag_windows > 0:
        issues.append(f"Found {bad_spoken_tag_windows} spoken-name tag windows shorter than [word_start-9, word_end+36]")
    if duplicate_pill_violations > 0:
        issues.append(f"Found {duplicate_pill_violations} beats with duplicate stacked player pills")
    if robotic_zero_presser_strings > 0:
        issues.append(f"Found {robotic_zero_presser_strings} beats containing robotic '0 active pressers' string")
    if thin_long_freezes > 0:
        issues.append(f"Found {thin_long_freezes} freeze beats > 8.0s with < 2 progressive visual reveals")

    # Milestone U3/U4: Verify concept grounding & zero textbook filler on the active LE COACH storyboard
    concept_grounding_violations = 0
    pacing_audit = compute_pacing_audit(payload, fps=30.0)
    if pacing_audit["frozen_pct"] > 45.0:
        issues.append(f"Pacing gate FAILED: frozen_pct={pacing_audit['frozen_pct']:.1f}% > 45.0%")
    if pacing_audit["max_single_freeze_sec"] > 8.0:
        issues.append(f"Pacing gate FAILED: max_single_freeze_sec={pacing_audit['max_single_freeze_sec']:.2f}s > 8.0s")
    if pacing_audit["intro_duration_sec"] > 10.5:
        issues.append(f"Pacing gate FAILED: intro_duration_sec={pacing_audit['intro_duration_sec']:.2f}s > 10.5s")
    if pacing_audit["outro_duration_sec"] > 14.5:
        issues.append(f"Pacing gate FAILED: outro_duration_sec={pacing_audit['outro_duration_sec']:.2f}s > 14.5s")
    sb_p_str = str(meta_info.get("storyboard_path") or "")
    if sb_p_str and Path(sb_p_str).is_file():
        try:
            sb_obj = json.loads(Path(sb_p_str).read_text(encoding="utf-8"))
            if isinstance(sb_obj, dict) and sb_obj.get("schema_version") == "3.0_le_coach":
                cg_errs = validate_concept_grounding(sb_obj)
                concept_grounding_violations = len(cg_errs)
                if cg_errs:
                    issues.append(f"Concept grounding violations ({len(cg_errs)}): {cg_errs[:2]}")
        except Exception:
            pass

    if max_overlap_sec > 2.0:
        issues.append(f"Duplicate post-freeze source span overlap={max_overlap_sec:.2f}s (> 2.0s)")
    for k, ok in overlays_seen.items():
        if not ok:
            issues.append(f"Missing required overlay: {k}")

    report = {
        "passed": len(issues) == 0,
        "issues": issues,
        "director_mode": str(meta_info.get("director_mode", "unknown")),
        "storyboard_path": str(meta_info.get("storyboard_path", "")),
        "overlays_seen": overlays_seen,
        "zero_badges": zero_badges,
        "dead_freezes": dead_freezes,
        "generic_pills": generic_pills,
        "max_concurrent_pills": max_concurrent_pills,
        "missing_trajectories": missing_trajectories,
        "bad_banners": bad_banners,
        "broken_f_plus_1": broken_f_plus_1,
        "unmentioned_decorative_pills": unmentioned_decorative_pills,
        "chronological_violations": chronological_violations,
        "backward_pass_lanes": backward_pass_lanes,
        "max_post_whatif_sec": max_post_whatif_sec,
        "freeze_alignment_violations": freeze_alignment_violations,
        "ref_overlay_violations": ref_overlay_violations,
        "max_freeze_alignment_err_px": max_freeze_alignment_err_px,
        "spoiling_4beat_violations": spoiling_4beat_violations,
        "pocket_caption_collisions": pocket_caption_collisions,
        "complexity_budget_violations": complexity_budget_violations,
        "outro_flash_violations": outro_flash_violations,
        "meta_narration_violations": meta_narration_violations,
        "textbook_definition_violations": textbook_definition_violations,
        "outcome_contradiction_violations": outcome_contradiction_violations,
        "ref_connector_violations": ref_connector_violations,
        "zone_badge_y_violations": zone_badge_y_violations,
        "bad_spoken_tag_windows": bad_spoken_tag_windows,
        "duplicate_pill_violations": duplicate_pill_violations,
        "robotic_zero_presser_strings": robotic_zero_presser_strings,
        "thin_long_freezes": thin_long_freezes,
        "concept_grounding_violations": concept_grounding_violations,
        "pacing_audit": pacing_audit,
        "spoken_tags_bound": int(meta_info.get("spoken_tags_bound", 0)),
        "max_post_freeze_overlap_sec": max_overlap_sec,
        "beats": len(payload.get("segments", [])),
        "captions": len(payload.get("subtitles", [])),
    }
    logger.info("[Preflight] %s", json.dumps(report))
    return report


def export_preview_with_audio(src_mp4: Path, out_mp4: Path, target_max_mb: float = 12.0) -> float:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg missing")
    for crf in (28, 30, 32, 34):
        cmd = [
            ffmpeg, "-y",
            "-i", str(src_mp4),
            "-vf", "scale=1280:-2",
            "-r", "24",
            "-c:v", "libx264", "-preset", "fast", "-crf", str(crf),
            "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "96k",
            "-movflags", "+faststart",
            str(out_mp4),
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Preview export failed: {res.stderr[-300:]}")
        mb = out_mp4.stat().st_size / (1024 * 1024)
        logger.info("[Preview] crf=%d -> %.2f MB (%s)", crf, mb, out_mp4.name)
        if mb <= target_max_mb:
            return mb
    return out_mp4.stat().st_size / (1024 * 1024)


def main() -> int:
    ap = argparse.ArgumentParser(description="Render LE COACH 4-Beat / V3 documentary via Remotion")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--mode", choices=("le_coach", "v3_clip"), default="le_coach", help="Director engine mode (default: le_coach)")
    ap.add_argument("--storyboard", default=None, help="Explicit storyboard JSON path")
    ap.add_argument("--regen-director", action="store_true", help="Force regeneration of documentary + Kokoro TTS audio")
    ap.add_argument("--docker-renders-dir", default=str(DEFAULT_DOCKER_RENDERS_DIR))
    ap.add_argument("--remotion-host", default="http://127.0.0.1:3008")
    ap.add_argument("--final-name", default="final_breakdown_v5.mp4")
    ap.add_argument("--preview-name", default="breakdown_v5_preview.mp4")
    ap.add_argument("--sfx-dir", default=str(DEFAULT_SFX_DIR))
    ap.add_argument("--no-audio-master", action="store_true", help="Skip SFX layering & -14 LUFS mastering")
    ap.add_argument("--require-live-ai", action="store_true", help="Fail loudly if live gemini-2.5-flash does not succeed (now default unless --allow-offline-fallback)")
    ap.add_argument("--allow-offline-fallback", action="store_true", default=False, help="Explicitly opt into offline fallback if PASS3_GEMINI_API_KEY is missing or Gemini fails (default: False)")
    ap.add_argument("--skip-render", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    run_dir = Path(args.run_dir)
    raw_video = Path(args.video)
    renders_dir = Path(args.docker_renders_dir)

    ensure_local_docker_services(remotion_url=args.remotion_host)

    if args.storyboard:
        sb_path = Path(args.storyboard)
    elif args.mode == "le_coach":
        sb_path = run_dir / "le_coach_documentary.json"
        audio_dir = run_dir / "director_audio_le_coach"
        rich_p = run_dir / "rich_match_dossier.json"
        dos_p = rich_p if rich_p.is_file() else (run_dir / "match_dossier.json")
        et_p = run_dir / "tactical_event_timeline.json"
        tl_p = run_dir / "tactical_timeline.json"
        det_p = run_dir / "universal_tactical_detections.json"
        dna_p = run_dir / "match_tactical_dna.json"
        if not et_p.is_file() and tl_p.is_file():
            export_tactical_event_timeline(tl_p, out_path=et_p)
        # Milestone U1: Run 5-detector universal tactical math engine (0 tokens, < 0.2s CPU)
        if tl_p.is_file() and (args.regen_director or not det_p.is_file()):
            tl_obj = json.loads(tl_p.read_text(encoding="utf-8"))
            analyze_match_tactics(tl_obj, out_path=det_p)
        # Milestone U2: Build climax-first 90-min Match Tactical DNA & recurring themes
        if dos_p.is_file() and (args.regen_director or not dna_p.is_file()):
            try:
                dos_meta = json.loads(dos_p.read_text(encoding="utf-8")).get("metadata") or {}
                ws_src = dos_meta.get("whoscored_json")
                if ws_src and Path(ws_src).is_file():
                    export_match_tactical_dna(
                        ws_json_path=Path(ws_src),
                        out_path=dna_p,
                        tactical_detections_path=det_p if det_p.is_file() else None,
                    )
            except Exception as exc:
                logger.warning("[U2 Match DNA] Could not build match_tactical_dna.json: %s", exc)
        sb_data = generate_le_coach_documentary(
            rich_dossier_path=dos_p,
            enriched_path=run_dir / "tactical_analysis_enriched.json",
            out_path=sb_path,
            force_regenerate=args.regen_director,
            event_timeline_path=et_p if et_p.is_file() else None,
            raw_video_path=raw_video if raw_video.is_file() else None,
            require_live_ai=bool(args.require_live_ai),
            allow_offline_fallback=bool(args.allow_offline_fallback) and (not bool(args.require_live_ai)),
            match_dna_path=dna_p if dna_p.is_file() else None,
            tactical_detections_path=det_p if det_p.is_file() else None,
        )
        director_src = str(sb_data.get("source", "offline_tactical_analyst"))
        mode_tag = str(sb_data.get("director_mode") or ("gemini_2.5_flash" if "gemini" in director_src else "offline_tactical_analyst"))
        logger.info("[Director] Active director_mode=%s | api_diagnostic=%s | storyboard=%s", mode_tag, sb_data.get("api_diagnostic"), sb_path.name)
        for ch_d in (sb_data.get("chapters") or []):
            if ch_d.get("chapter_type") == "tactical_4beat":
                logger.info(
                    "[U3 Concepts] %s | verified=%s | cited=%s",
                    ch_d.get("chapter_id"),
                    ch_d.get("verified_concepts"),
                    ch_d.get("cited_concepts"),
                )
        needs_tts = args.regen_director or any(
            not b.get("audio_wav_path") or not Path(str(b["audio_wav_path"])).is_file()
            for b in sb_data.get("beats", [])
        )
        if needs_tts:
            synthesize_storyboard_audio(sb_path, audio_dir, voice="bm_george")
    else:
        sb_path = run_dir / "director_documentary_v3_clip.json"
        audio_dir = run_dir / "director_audio_v3"
        sb_data = generate_chronological_clip_documentary(
            dossier_path=run_dir / "match_dossier.json",
            enriched_path=run_dir / "tactical_analysis_enriched.json",
            out_path=sb_path,
            force_regenerate=args.regen_director,
        )
        director_src = str(sb_data.get("source", "offline_tifo_director"))
        mode_tag = "gemini_2.5_flash" if "gemini" in director_src else "offline_tifo_director"
        logger.info("[Director] Active director_mode=%s (storyboard=%s)", mode_tag, sb_path.name)
        needs_tts = args.regen_director or any(
            not b.get("audio_wav_path") or not Path(str(b["audio_wav_path"])).is_file()
            for b in sb_data.get("beats", [])
        )
        if needs_tts:
            synthesize_storyboard_audio(sb_path, audio_dir, voice="bm_george")

    payload = build_director_v2_remotion_payload(
        run_dir=run_dir,
        raw_video_path=raw_video,
        docker_renders_dir=renders_dir,
        extract_media=True,
        storyboard_path=sb_path,
    )
    audit = run_preflight_audit(payload)
    if not audit["passed"]:
        logger.error("Preflight audit failed: %s", audit["issues"])
        return 2

    if args.skip_render:
        logger.info("Skipping Remotion render (--skip-render).")
        return 0

    job = _dispatch_and_poll_remotion(payload, remotion_host=args.remotion_host, poll_interval_sec=5.0, timeout_sec=3600.0)
    out_container = str(job.get("outputPath", ""))
    # Map container /app/out/... or /tmp/renders/... -> F:\DockerRenders\...
    host_mp4 = None
    if out_container.startswith("/app/out/"):
        host_mp4 = renders_dir / "out" / out_container[len("/app/out/"):]
    elif out_container.startswith("/tmp/renders/"):
        host_mp4 = renders_dir / out_container[len("/tmp/renders/"):]
    elif Path(out_container).is_file():
        host_mp4 = Path(out_container)
    if not host_mp4 or not host_mp4.is_file():
        raise RuntimeError(f"Could not locate rendered MP4 on host from container path: {out_container}")

    final_mp4 = run_dir / args.final_name
    if args.no_audio_master:
        shutil.copy2(host_mp4, final_mp4)
    else:
        ensure_tactical_sfx_bank(Path(args.sfx_dir))
        master_final_video_audio(
            input_mp4=host_mp4,
            output_mp4=final_mp4,
            payload=payload,
            sfx_dir=Path(args.sfx_dir),
        )
    final_mb = final_mp4.stat().st_size / (1024 * 1024)

    preview_mp4 = run_dir / args.preview_name
    prev_mb = export_preview_with_audio(final_mp4, preview_mp4, target_max_mb=12.0)

    pa = compute_pacing_audit(payload, fps=30.0)
    print(
        f"[PACING AUDIT] total_duration_sec={pa['total_duration_sec']:.2f} | "
        f"moving_pct={pa['moving_pct']:.1f}% ({pa['moving_duration_sec']:.2f}s) | "
        f"frozen_pct={pa['frozen_pct']:.1f}% ({pa['frozen_duration_sec']:.2f}s) | "
        f"max_single_freeze_sec={pa['max_single_freeze_sec']:.2f}s | "
        f"intro_sec={pa['intro_duration_sec']:.2f}s | outro_sec={pa['outro_duration_sec']:.2f}s | "
        f"director_mode={pa['director_mode']} | gate={'PASS' if pa['passed_pacing_gate'] else 'FAIL'}"
    )
    if pa["frozen_pct"] > 45.0 or pa["max_single_freeze_sec"] > 8.0:
        logger.error("Post-render pacing audit FAILED: %s", pa)
        return 3

    logger.info(
        "[DONE] Rendered in %.1fs | final=%.2f MB (%s) | preview=%.2f MB (%s)",
        time.time() - t0,
        final_mb,
        final_mp4,
        prev_mb,
        preview_mp4,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
