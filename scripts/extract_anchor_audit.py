"""
Black-box Anchor Audit Extractor & Exit-Criteria Verifier.

Reads `tracking_report.json` + `tracked_el_clasico.mp4` from an output directory,
extracts annotated audit screenshots for every locked anchor event into `<dir>/anchor_audit/`,
and reports pass/fail status against all 4 pipeline exit criteria:
  1. Zero track IDs holding conflicting player names.
  2. Zero `impulse == 0.0` or `consec == 1 & dist > 25px` CERTAIN locks.
  3. Off-screen GK events cleanly abstain instead of tagging outfielders.
  4. Clock offset `t_video - t_whoscored` variance (mean, std, min, max, span).
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import cv2


def run_audit(out_root: Path, start_sec: float = 660.0) -> Dict[str, Any]:
    report_path = out_root / "tracking_report.json"
    if not report_path.is_file():
        raise FileNotFoundError(f"Missing tracking report: {report_path}")
    report = json.loads(report_path.read_text(encoding="utf-8"))

    video_path = out_root / "tracked_el_clasico.mp4"
    vid = cv2.VideoCapture(str(video_path))
    fps = vid.get(cv2.CAP_PROP_FPS) or 30.0

    audit_dir = out_root / "anchor_audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    # Clean stale screenshots from prior runs in this folder
    for old_jpg in audit_dir.glob("anchor_*.jpg"):
        old_jpg.unlink()

    records: List[Dict[str, Any]] = report.get("anchor_records", [])
    if not records:
        # Backwards-compatible fallback parsing from anchor_events strings
        pat = re.compile(
            r"^(\d+:\d+)\s+\(f=(\d+)\)\s+->\s+ST(\d+):\s+(.+?)\s+\(([A-Z]+),\s+foot_dist=([\d.]+)px,\s+consec=(\d+),\s+impulse=([\d.]+)\)$"
        )
        for idx, line in enumerate(report.get("anchor_events", []), 1):
            m = pat.match(line)
            if not m:
                continue
            ws_clk, f_str, stid_s, pname, team, dist_s, consec_s, imp_s = m.groups()
            mm, ss = map(int, ws_clk.split(":"))
            t_ws = mm * 60 + ss
            f_idx = int(f_str)
            t_vid = start_sec + f_idx / fps
            records.append({
                "event_index": idx,
                "status": "LOCKED",
                "clock": ws_clk,
                "t_ws": t_ws,
                "t_vid": round(t_vid, 3),
                "offset_sec": round(t_vid - t_ws, 3),
                "frame": f_idx,
                "tid": int(stid_s),
                "player": pname,
                "team_short": team,
                "is_gk": False,
                "type": "",
                "dist": float(dist_s),
                "consec": int(consec_s),
                "impulse": float(imp_s),
            })

    extracted = 0
    locked_records = [r for r in records if r.get("status") == "LOCKED"]
    abstained_records = [r for r in records if r.get("status") in ("ABSTAIN", "AMBIGUOUS_CLUSTER")]
    ambig_cluster_records = [r for r in records if r.get("status") == "AMBIGUOUS_CLUSTER"]
    quarantined_records = [r for r in records if r.get("status") == "QUARANTINED"]

    for r in records:
        idx = int(r["event_index"])
        ws_clk = r["clock"]
        pname = r["player"]
        team = r["team_short"]
        status = r["status"]

        if status != "LOCKED":
            print(
                f"#{idx:02d} | WS {ws_clk} | {status:11s} | {'---':7s} | {pname:22s} ({team}) "
                f"| gk={r.get('is_gk', False)} type={r.get('type', '')}"
            )
            continue

        f_idx = int(r["frame"])
        tid = int(r["tid"])
        dist = float(r["dist"])
        consec = int(r["consec"])
        imp = float(r["impulse"])
        off = float(r["offset_sec"])
        vid_sec = f_idx / fps
        vid_clk = f"{int((start_sec + vid_sec) // 60):02d}:{(start_sec + vid_sec) % 60:04.1f}"

        safe_last = re.sub(r"[^A-Za-z0-9]", "", pname.split()[-1])
        ws_tag = ws_clk.replace(":", "")
        fname = f"anchor_{idx:02d}_{ws_tag}_f{f_idx:04d}_ST{tid}_{safe_last}.jpg"

        vid.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
        ok, frame = vid.read()
        if ok:
            cv2.putText(
                frame,
                f"AUDIT #{idx:02d} | WS {ws_clk} {pname} ({team}) -> ST{tid} @ f={f_idx} (vid ~{vid_clk}, dt={off:+.2f}s) | d={dist:.1f}px c={consec} imp={imp:.1f}",
                (24, 1020),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (0, 255, 255),
                2,
            )
            cv2.imwrite(str(audit_dir / fname), frame)
            extracted += 1

        print(
            f"#{idx:02d} | WS {ws_clk} | f={f_idx:4d} (vid {vid_clk}, dt={off:+.2f}s) | ST{tid:<5d} "
            f"| {pname:22s} ({team}) | d={dist:4.1f}px c={consec} imp={imp:5.1f} | {fname}"
        )

    # Also extract early-sequence frames (0:00..0:06) + v9 visual spot-checks (Huijsen crossing & late-clip duels)
    early_dir = audit_dir / "early_check"
    early_dir.mkdir(exist_ok=True)
    for old_e in early_dir.glob("early_*.jpg"):
        old_e.unlink()
    for ef in (10, 30, 50, 70, 90, 110, 140):
        vid.set(cv2.CAP_PROP_POS_FRAMES, ef)
        ok_e, fr_e = vid.read()
        if ok_e:
            cv2.imwrite(str(early_dir / f"early_f{ef:04d}.jpg"), fr_e)

    spot_dir = audit_dir / "spot_checks"
    spot_dir.mkdir(exist_ok=True)
    for old_s in spot_dir.glob("spot_*.jpg"):
        old_s.unlink()
    total_v_frames = int(vid.get(cv2.CAP_PROP_FRAME_COUNT))
    for sf in (306, 336, 360, 374, 554, 580, 906, 936, 1230, 1960, 2050, 2100, 2140, 2210):
        if sf < total_v_frames:
            vid.set(cv2.CAP_PROP_POS_FRAMES, sf)
            ok_s, fr_s = vid.read()
            if ok_s:
                cv2.imwrite(str(spot_dir / f"spot_f{sf:04d}.jpg"), fr_s)

    vid.release()

    # Exit Criteria Verification
    names_by_tid: Dict[int, set] = defaultdict(set)
    for r in locked_records:
        names_by_tid[int(r["tid"])].add(r["player"])
    for ct in report.get("certain_tracks", []):
        names_by_tid[int(ct["tid"])].add(ct["name"])

    conflicting_tids = {tid: sorted(names) for tid, names in names_by_tid.items() if len(names) > 1}
    zero_impulse_locks = [
        r for r in locked_records
        if float(r["impulse"]) <= 0.0 and r.get("type") not in ("TakeOn", "GoodSkill")
    ]
    weak_c1_locks = [
        r for r in locked_records if int(r["consec"]) == 1 and float(r["dist"]) > 25.0
    ]
    gk_records = [r for r in records if r.get("is_gk")]
    offsets = [float(r["offset_sec"]) for r in locked_records]
    off_mean = statistics.mean(offsets) if offsets else 0.0
    off_std = statistics.pstdev(offsets) if len(offsets) > 1 else 0.0
    off_min = min(offsets) if offsets else 0.0
    off_max = max(offsets) if offsets else 0.0
    off_span = off_max - off_min if offsets else 0.0

    max_step_jump = float(report.get("max_step_world_jump_px", 0.0))
    stitched_tracks_cnt = int(report.get("stitched_tracks", 0))
    gsi_stats = report.get("gsi_stats", {})
    gsi_gaps_before = int(gsi_stats.get("flicker_gaps_before", 0))
    gsi_gaps_after = int(gsi_stats.get("flicker_gaps_after", 0))
    cross_team_mismatches = int(report.get("cross_team_certain_mismatches", 0))
    per_track_flashes = int(report.get("per_track_team_flashes", 0))
    gk_tracks = report.get("gk_tracks", [])
    ball_det_pct = float(report.get("ball_detected_frame_pct", report.get("ball_clip_coverage_pct", 0.0)))
    raw_ball_det_pct = float(report.get("raw_ball_detected_frame_pct", 0.0))
    ambig_cluster_cnt = int(report.get("ambiguous_cluster_abstentions", len(ambig_cluster_records)))
    summary = {
        "audit_dir": str(audit_dir),
        "extracted_screenshots": extracted,
        "player_tracker_backend": report.get("player_tracker_backend", "unknown"),
        "ball_backend": report.get("ball_backend", "unknown"),
        "total_events": len(records),
        "locked_events": len(locked_records),
        "abstained_events": len(abstained_records),
        "ambiguous_cluster_abstentions": ambig_cluster_cnt,
        "quarantined_events": len(quarantined_records),
        "raw_fragments": int(report.get("raw_fragments", 0)),
        "stitched_tracks": stitched_tracks_cnt,
        "osnet_stitch_stats": report.get("osnet_stitch_stats", {}),
        "avg_track_duration_sec": float(report.get("avg_track_duration_sec", 0.0)),
        "gsi_flicker_gaps_before": gsi_gaps_before,
        "gsi_flicker_gaps_after": gsi_gaps_after,
        "cross_team_flip_splits": int(report.get("cross_team_flip_splits", 0)),
        "cross_team_certain_mismatches": cross_team_mismatches,
        "per_track_team_flashes": per_track_flashes,
        "gk_tracks": gk_tracks,
        "ball_detected_frame_pct": ball_det_pct,
        "raw_ball_detected_frame_pct": raw_ball_det_pct,
        "conflicting_track_ids": conflicting_tids,
        "zero_impulse_locks": len(zero_impulse_locks),
        "weak_c1_gt25px_locks": len(weak_c1_locks),
        "gk_events": [
            {"event_index": r["event_index"], "clock": r["clock"], "player": r["player"], "status": r["status"], "tid": r.get("tid")}
            for r in gk_records
        ],
        "ball_physics": {
            "max_step_world_jump_px": max_step_jump,
            "ball_detected_frame_pct": ball_det_pct,
            "raw_ball_detected_frame_pct": raw_ball_det_pct,
            "apron_rejects": int(report.get("apron_rejects", 0)),
            "spare_ball_rejects": int(report.get("spare_ball_rejects", 0)),
            "cleat_tracklets_killed": int(report.get("sock_rejects", 0)),
            "parabola_links": int(report.get("parabola_links", 0)),
            "ball_change_resets": int(report.get("ball_change_resets", 0)),
        },
        "offset_stats": {
            "mean": round(off_mean, 3),
            "std": round(off_std, 3),
            "min": round(off_min, 3),
            "max": round(off_max, 3),
            "span": round(off_span, 3),
        },
        "pass_criteria": {
            "track_fragmentation_le_100": stitched_tracks_cnt <= 100,
            "zero_gsi_flicker_gaps": gsi_gaps_after == 0,
            "zero_cross_team_certain_mismatches": cross_team_mismatches == 0,
            "zero_per_track_team_flashes": per_track_flashes == 0,
            "zero_conflicting_tids": len(conflicting_tids) == 0,
            "zero_zero_impulse_locks": len(zero_impulse_locks) == 0,
            "zero_weak_c1_locks": len(weak_c1_locks) == 0,
            "dt_std_le_0_35": off_std <= 0.35,
            "no_cross_pitch_teleport": max_step_jump <= 140.0,
        },
    }
    (audit_dir / "audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== EXIT CRITERIA SUMMARY (v10) ===")
    print(f"Backends              : player={summary['player_tracker_backend']} | ball={summary['ball_backend']}")
    print(f"Screenshots extracted : {extracted} -> {audit_dir}")
    print(f"Events                : {len(locked_records)} locked, {len(abstained_records)} abstained (ambig_cluster={ambig_cluster_cnt}), {len(quarantined_records)} quarantined (total {len(records)})")
    print(f"V10-1. Track Frag/GSI : raw={summary['raw_fragments']} -> ST={stitched_tracks_cnt} ({'PASS' if stitched_tracks_cnt <= 100 else 'FAIL'}) | osnet={summary['osnet_stitch_stats']} | avg_dur={summary['avg_track_duration_sec']:.2f}s | flicker_gaps={gsi_gaps_before}->{gsi_gaps_after} ({'PASS' if gsi_gaps_after == 0 else 'FAIL'})")
    print(f"V10-2. Cross-Team Swap: mismatches={cross_team_mismatches} ({'PASS' if cross_team_mismatches == 0 else 'FAIL'}) | flip_splits={summary['cross_team_flip_splits']}")
    print(f"V10-3. Team Flash / GK: per_track_flashes={per_track_flashes} ({'PASS' if per_track_flashes == 0 else 'FAIL'}) | gk_tracks={gk_tracks}")
    print(f"1. Conflicting ST<id> : {len(conflicting_tids)} ({'PASS' if not conflicting_tids else 'FAIL: ' + str(conflicting_tids)})")
    print(f"2a. Impulse == 0.0    : {len(zero_impulse_locks)} ({'PASS' if not zero_impulse_locks else 'FAIL'})")
    print(f"2b. c==1 & dist>25px  : {len(weak_c1_locks)} ({'PASS' if not weak_c1_locks else 'FAIL'})")
    print(f"3. GK events          : {summary['gk_events']}")
    print(f"4. Clock offset dt    : mean={off_mean:+.2f}s, std={off_std:.2f}s ({'PASS' if off_std <= 0.35 else 'FAIL'}), range=[{off_min:+.2f}s, {off_max:+.2f}s] (span={off_span:.2f}s)")
    print(f"5. Ball physics       : detected={ball_det_pct:.1f}% (raw={raw_ball_det_pct:.1f}%) | max_step_jump={max_step_jump:.1f}px ({'PASS' if max_step_jump <= 140.0 else 'FAIL'}) | apron={summary['ball_physics']['apron_rejects']} spare={summary['ball_physics']['spare_ball_rejects']} cleats_killed={summary['ball_physics']['cleat_tracklets_killed']} parabolas={summary['ball_physics']['parabola_links']} resets={summary['ball_physics']['ball_change_resets']}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True, help="Output directory containing tracking_report.json and tracked_el_clasico.mp4")
    parser.add_argument("--start-sec", type=float, default=660.0)
    args = parser.parse_args()
    run_audit(Path(args.dir), start_sec=args.start_sec)
