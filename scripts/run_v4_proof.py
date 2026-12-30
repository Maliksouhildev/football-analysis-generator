from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
import urllib.request

import cv2
import numpy as np

from vision_pipeline.audio_mastering import (
    ensure_tactical_sfx_bank,
    master_final_video_audio,
    probe_audio_stream,
)
from vision_pipeline.fullmatch_documentary_builder import build_golden_plate_proof_payload
from vision_pipeline.tactical_archetypes import build_golden_plate_from_timeline
from vision_pipeline.tactical_director import (
    find_because_spam_violations,
    find_repetitive_freeze_dilemma_violations,
    generate_golden_plate_director_script,
    synthesize_storyboard_audio,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
RUN_DIR = REPO_ROOT / "output" / "golden_plate_mbappe88"
VID_P = RUN_DIR / "anchored_mbappe_88.mp4"
TL_P = RUN_DIR / "track" / "tactical_timeline.json"
ANCHOR_P = RUN_DIR / "action_anchor.json"
WS_P = REPO_ROOT / "output" / "el_clasico_1993934" / "whoscored_raw_1993934.json"
GP_P = RUN_DIR / "golden_plate.json"
SCRIPT_P = RUN_DIR / "golden_plate_director_script.json"
AUDIO_DIR = RUN_DIR / "proof_audio_v4"
DOCKER_RENDERS = Path(os.environ.get("DOCKER_RENDERS_DIR", "F:/DockerRenders"))
REMOTION_URL = os.environ.get("REMOTION_URL", "http://127.0.0.1:3008")
OUT_MP4 = REPO_ROOT / "output" / "proof_ch_mbappe_88_v4.mp4"
OUT_PREVIEW = RUN_DIR / "proof_ch_mbappe_88_v4_preview.mp4"
AUDIT_GRID = RUN_DIR / "v4_12frame_audit_grid.jpg"
AUDIT_FRAMES_DIR = RUN_DIR / "v4_audit_frames"
AUDIT_FRAMES_DIR.mkdir(parents=True, exist_ok=True)
ASSET_PREFIX = "gpv4_"


def purge_old_prefix_assets(prefix: str) -> int:
    removed = 0
    for sub in ("clips", "frames", "audio/director_v2"):
        d = DOCKER_RENDERS / sub
        if d.is_dir():
            for p in d.glob(f"{prefix}*"):
                try:
                    p.unlink()
                    removed += 1
                except Exception:
                    pass
    return removed


def measure_lufs(mp4_path: Path) -> dict:
    cmd = [
        "ffmpeg", "-hide_banner", "-i", str(mp4_path),
        "-af", "loudnorm=I=-14:TP=-1.5:LRA=11:print_format=json",
        "-f", "null", "-",
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", res.stderr, re.S)
    return json.loads(m.group(0)) if m else {}


def main() -> int:
    ensure_tactical_sfx_bank(force_regenerate=True)
    purged = purge_old_prefix_assets(ASSET_PREFIX)
    print(f"[Clean] Purged {purged} old '{ASSET_PREFIX}*' files + refreshed SFX bank")

    anchor_meta = json.loads(ANCHOR_P.read_text(encoding="utf-8")) if ANCHOR_P.is_file() else None
    plate = build_golden_plate_from_timeline(
        timeline_path=TL_P,
        out_path=GP_P,
        video_path=VID_P,
        anchor_meta=anchor_meta,
        events_json_path=WS_P if WS_P.is_file() else None,
    )
    print("=== STEP 1: GOLDEN PLATE ===")
    print("rest_defense_ratio:", json.dumps((plate.get("match_context") or {}).get("rest_defense_ratio") or {}))

    print("\n=== STEP 2: LIVE GEMINI 2.5 FLASH V4 DIRECTOR ===")
    sc = generate_golden_plate_director_script(
        golden_plate_path=GP_P,
        timeline_path=TL_P,
        video_path=VID_P,
        out_path=SCRIPT_P,
        allow_offline_fallback=False,
        max_retries=5,
        whoscored_path=WS_P if WS_P.is_file() else None,
    )
    assert sc["director_mode"] == "gemini_2.5_flash"
    all_texts = [b.get("narration_text", "") for b in sc["beats"]] + [sc.get("intro_narration_text", ""), sc.get("outro_narration_text", "")]
    bec_count = sum(len(re.findall(r"\bbecause\b", t, re.I)) for t in all_texts)
    rep_fz = find_repetitive_freeze_dilemma_violations(sc["beats"])
    print(f"director_mode={sc['director_mode']} | count('because')={bec_count} | repetitive_freezes={rep_fz}")
    assert bec_count <= 1 and not rep_fz

    print("\n=== STEP 3: KOKORO V4 SUB-BEAT TTS ===")
    if AUDIO_DIR.exists():
        shutil.rmtree(AUDIO_DIR, ignore_errors=True)
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    synthesize_storyboard_audio(SCRIPT_P, AUDIO_DIR, voice="bm_george")
    sc_after = json.loads(SCRIPT_P.read_text(encoding="utf-8"))
    b1 = sc_after["beats"][0]
    ev_sub = (b1.get("sub_segments") or [])[-1]
    print(f"  gp_01_live_buildup: wav={b1.get('audio_duration_sec')}s | max_silence={b1.get('max_internal_silence_s')}s | event_delta={ev_sub.get('event_sync_err_s')}s")
    print(f"  intro_dur={sc_after.get('intro_audio_duration_sec')}s | outro_dur={sc_after.get('outro_audio_duration_sec')}s")

    print("\n=== STEP 4: V4 DK FALCON PAYLOAD & CUTOUTS ===")
    payload = build_golden_plate_proof_payload(
        director_script_path=SCRIPT_P,
        golden_plate_path=GP_P,
        slice_video_path=VID_P,
        run_dir=RUN_DIR,
        docker_renders_dir=DOCKER_RENDERS,
        include_intro_sec=2.5,
        include_outro_sec=2.8,
        extract_media=True,
        public_mode=True,
        timeline_path=TL_P,
        asset_prefix=ASSET_PREFIX,
    )
    pa = payload["metadata"]["pacing_audit"]
    print(f"Gate PASSED! total={payload['durationInSeconds']}s | moving={pa['moving_pct']:.1f}% | frozen={pa['frozen_pct']:.1f}% | max_freeze={pa['max_single_freeze_sec']:.2f}s | subtitles={len(payload['subtitles'])}")

    print("\n=== STEP 5: RENDERING V4 VIA REMOTION ===")
    req = urllib.request.Request(
        f"{REMOTION_URL}/render",
        data=json.dumps({
            "compositionId": "TacticalMasterclass",
            "title": payload["title"],
            "homeTeam": payload["homeTeam"],
            "awayTeam": payload["awayTeam"],
            "score": payload["score"],
            "segments": payload["segments"],
            "subtitles": payload["subtitles"],
            "durationInSeconds": payload["durationInSeconds"],
            "outputFile": "proof_ch_mbappe_88_v4.mp4",
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        job = json.loads(resp.read().decode("utf-8"))
    job_id = job.get("jobId") or job.get("id")
    print(f"Submitted jobId={job_id}")
    t0 = time.time()
    raw_rendered: Path | None = None
    while True:
        time.sleep(5)
        with urllib.request.urlopen(f"{REMOTION_URL}/status/{job_id}", timeout=15) as r:
            st = json.loads(r.read().decode("utf-8"))
        status = st.get("status")
        prog = st.get("progress")
        if int(time.time() - t0) % 30 < 6 or status in ("done", "failed", "error"):
            print(f"  [{time.time() - t0:.0f}s] status={status} progress={prog}")
        if status == "done":
            out_name = Path(str(st.get("outputPath") or f"{job_id}.mp4")).name
            raw_rendered = DOCKER_RENDERS / out_name
            if not raw_rendered.is_file():
                raw_rendered = DOCKER_RENDERS / "out" / out_name
            break
        if status in ("failed", "error"):
            raise RuntimeError(f"Remotion render failed: {st}")

    assert raw_rendered and raw_rendered.is_file()

    print("\n=== STEP 6: -14 LUFS MASTERING, PREVIEW & 12-FRAME AUDIT GRID ===")
    OUT_MP4.parent.mkdir(parents=True, exist_ok=True)
    master_final_video_audio(
        input_mp4=raw_rendered,
        output_mp4=OUT_MP4,
        payload={"segments": []},
        target_lufs=-14.0,
        true_peak_db=-1.5,
    )
    lufs = measure_lufs(OUT_MP4)
    pr_final = probe_audio_stream(OUT_MP4)
    print(f"[Mastered] {OUT_MP4} ({OUT_MP4.stat().st_size / (1024*1024):.2f} MB) | lufs={lufs.get('input_i')} LUFS | tp={lufs.get('input_tp')} dBTP | stream={pr_final}")

    subprocess.run([
        "ffmpeg", "-y", "-i", str(OUT_MP4),
        "-vf", "scale=1280:-2", "-c:v", "libx264", "-preset", "fast", "-crf", "26",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        "-c:a", "aac", "-b:a", "128k", "-ar", "48000", "-ac", "2",
        str(OUT_PREVIEW),
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"[Preview] {OUT_PREVIEW} ({OUT_PREVIEW.stat().st_size / (1024*1024):.2f} MB)")

    cap = cv2.VideoCapture(str(OUT_MP4))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    dur_s = total_f / max(1.0, fps)
    by_id = {s["id"]: s for s in payload["segments"]}

    def _mid(sid: str, frac: float) -> float:
        s = by_id[sid]
        return float(s["startTime"]) + float(s["duration"]) * frac

    picks = [
        ("01 INTRO", _mid("gp_00_intro", 0.50)),
        ("02 LIVE SUB1", _mid("gp_01_live_buildup", 0.35)),
        ("03 TURNOVER SYNC", _mid("gp_01_live_buildup", 0.80)),
        ("04 CUT GP01->02", float(by_id["gp_02_freeze_cause1"]["startTime"]) + 0.12),
        ("05 FREEZE1 ENTER", _mid("gp_02_freeze_cause1", 0.30)),
        ("06 FREEZE1 FULL", _mid("gp_02_freeze_cause1", 0.68)),
        ("07 LIVE TRANS", _mid("gp_03_live_transition", 0.55)),
        ("08 FREEZE2 ENTER", _mid("gp_04_freeze_cause2", 0.28)),
        ("09 FREEZE2 FULL", _mid("gp_04_freeze_cause2", 0.68)),
        ("10 CLIMAX RUN", _mid("gp_05_live_climax", 0.35)),
        ("11 CLIMAX GOAL", min(dur_s - 0.5, float(payload["metadata"].get("goal_rendered_video_ts_s") or _mid("gp_05_live_climax", 0.65)))),
        ("12 SLOWMO OUTRO", _mid("gp_99_outro", 0.50)),
    ]

    tw, th = 640, 360
    tiles = []
    for lbl, ts in picks:
        fi = max(0, min(total_f - 1, int(round(ts * fps))))
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, fr = cap.read()
        if not ok or fr is None:
            fr = np.zeros((th, tw, 3), dtype=np.uint8)
        else:
            if lbl in ("01 INTRO", "06 FREEZE1 FULL", "09 FREEZE2 FULL", "11 CLIMAX GOAL", "12 SLOWMO OUTRO"):
                cv2.imwrite(str(AUDIT_FRAMES_DIR / f"{lbl.replace(' ', '_').lower()}.jpg"), fr, [cv2.IMWRITE_JPEG_QUALITY, 94])
            fr = cv2.resize(fr, (tw, th), interpolation=cv2.INTER_AREA)
        cv2.rectangle(fr, (8, 8), (295, 36), (10, 14, 22), -1)
        cv2.putText(fr, f"{lbl} ({ts:.2f}s)", (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (65, 255, 238), 2, cv2.LINE_AA)
        tiles.append(fr)
    cap.release()

    rows = [np.hstack(tiles[r * 4 : (r + 1) * 4]) for r in range(3)]
    grid = np.vstack(rows)
    cv2.imwrite(str(AUDIT_GRID), grid, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"[AuditGrid] {AUDIT_GRID} ({grid.shape[1]}x{grid.shape[0]}, {AUDIT_GRID.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
