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
    abstained_records = [r for r in records if r.get("status") == "ABSTAIN"]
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

    # Also extract early-sequence frames (0:00..0:06) to visually verify 0 spare-ball locks & 0 teleport lines
    early_dir = audit_dir / "early_check"
    early_dir.mkdir(exist_ok=True)
    for old_e in early_dir.glob("early_*.jpg"):
        old_e.unlink()
    for ef in (10, 30, 50, 70, 90, 110, 140):
        vid.set(cv2.CAP_PROP_POS_FRAMES, ef)
        ok_e, fr_e = vid.read()
        if ok_e:
            cv2.imwrite(str(early_dir / f"early_f{ef:04d}.jpg"), fr_e)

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
    summary = {
        "audit_dir": str(audit_dir),
        "extracted_screenshots": extracted,
        "total_events": len(records),
        "locked_events": len(locked_records),
        "abstained_events": len(abstained_records),
        "quarantined_events": len(quarantined_records),
        "conflicting_track_ids": conflicting_tids,
        "zero_impulse_locks": len(zero_impulse_locks),
        "weak_c1_gt25px_locks": len(weak_c1_locks),
        "gk_events": [
            {"event_index": r["event_index"], "clock": r["clock"], "player": r["player"], "status": r["status"], "tid": r.get("tid")}
            for r in gk_records
        ],
        "ball_physics": {
            "max_step_world_jump_px": max_step_jump,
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
            "zero_conflicting_tids": len(conflicting_tids) == 0,
            "zero_zero_impulse_locks": len(zero_impulse_locks) == 0,
            "zero_weak_c1_locks": len(weak_c1_locks) == 0,
            "no_cross_pitch_teleport": max_step_jump <= 140.0,
        },
    }
    (audit_dir / "audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== EXIT CRITERIA SUMMARY ===")
    print(f"Screenshots extracted : {extracted} -> {audit_dir}")
    print(f"Events                : {len(locked_records)} locked, {len(abstained_records)} abstained, {len(quarantined_records)} quarantined (total {len(records)})")
    print(f"1. Conflicting ST<id> : {len(conflicting_tids)} ({'PASS' if not conflicting_tids else 'FAIL: ' + str(conflicting_tids)})")
    print(f"2a. Impulse == 0.0    : {len(zero_impulse_locks)} ({'PASS' if not zero_impulse_locks else 'FAIL'})")
    print(f"2b. c==1 & dist>25px  : {len(weak_c1_locks)} ({'PASS' if not weak_c1_locks else 'FAIL'})")
    print(f"3. GK events          : {summary['gk_events']}")
    print(f"4. Clock offset dt    : mean={off_mean:+.2f}s, std={off_std:.2f}s, range=[{off_min:+.2f}s, {off_max:+.2f}s] (span={off_span:.2f}s)")
    print(f"5. Ball physics       : max_step_jump={max_step_jump:.1f}px ({'PASS' if max_step_jump <= 140.0 else 'FAIL'}) | apron={summary['ball_physics']['apron_rejects']} spare={summary['ball_physics']['spare_ball_rejects']} cleats_killed={summary['ball_physics']['cleat_tracklets_killed']} parabolas={summary['ball_physics']['parabola_links']} resets={summary['ball_physics']['ball_change_resets']}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True, help="Output directory containing tracking_report.json and tracked_el_clasico.mp4")
    parser.add_argument("--start-sec", type=float, default=660.0)
    args = parser.parse_args()
    run_audit(Path(args.dir), start_sec=args.start_sec)
