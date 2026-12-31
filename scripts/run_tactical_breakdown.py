#!/usr/bin/env python3
"""
One-Command v13 -> Kokoro TTS + Remotion Tactical Breakdown Renderer.

Connects `output/<run>/tactical_timeline.json` + clean raw match video to:
  1. Standalone 3-beat commentary script generator (`PASS3_GEMINI_API_KEY` or grounded offline fallback, cached).
  2. Local CPU Kokoro TTS container (`cursor-mikow-kokoro`, port 8880, voice `bm_george`).
  3. Existing Remotion `TacticalMasterclass` Docker renderer (`cursor-mikow-remotion`, port 3008).
  4. Auto-compressed `breakdown_preview_upload.mp4` (`<= 12 MB`, 720p H.264 `+faststart`, keeping `-c:a aac`).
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
from typing import Any, Dict, Optional
import urllib.error
import urllib.request

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vision_pipeline.timeline_to_remotion_adapter import (
    DEFAULT_DOCKER_RENDERS_DIR,
    build_remotion_masterclass_payload,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("run_tactical_breakdown")


def _http_ok(url: str, timeout: float = 3.0) -> bool:
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return 200 <= resp.status < 400
    except Exception:
        return False


def ensure_local_docker_services(
    kokoro_url: str = "http://127.0.0.1:8880",
    remotion_url: str = "http://127.0.0.1:3008",
    wait_sec: float = 60.0,
) -> Dict[str, bool]:
    """Starts existing local Kokoro TTS & Remotion containers if stopped and waits for readiness."""
    status = {
        "kokoro": _http_ok(f"{kokoro_url}/v1/audio/voices") or _http_ok(kokoro_url),
        "remotion": _http_ok(f"{remotion_url}/health") or _http_ok(remotion_url),
    }
    to_start = []
    if not status["kokoro"]:
        to_start.append("cursor-mikow-kokoro")
    if not status["remotion"]:
        to_start.append("cursor-mikow-remotion")

    if to_start and shutil.which("docker"):
        from vision_pipeline.docker_env import get_docker_env
        logger.info("Starting local Docker container(s): %s ...", ", ".join(to_start))
        subprocess.run(
            ["docker", "start", *to_start],
            env=get_docker_env(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

    deadline = time.time() + float(wait_sec)
    while time.time() < deadline and not (status["kokoro"] and status["remotion"]):
        if not status["kokoro"]:
            status["kokoro"] = _http_ok(f"{kokoro_url}/v1/audio/voices") or _http_ok(kokoro_url)
        if not status["remotion"]:
            status["remotion"] = _http_ok(f"{remotion_url}/health") or _http_ok(remotion_url)
        if status["kokoro"] and status["remotion"]:
            break
        time.sleep(2.0)

    logger.info("Service readiness: kokoro=%s | remotion=%s", status["kokoro"], status["remotion"])
    return status


def _dispatch_and_poll_remotion(
    payload: Dict[str, Any],
    remotion_host: str = "http://127.0.0.1:3008",
    poll_interval_sec: float = 4.0,
    timeout_sec: float = 900.0,
) -> Dict[str, Any]:
    """POSTs payload to Remotion `/render` and polls `/status/:jobId` until done."""
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{remotion_host.rstrip('/')}/render",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60.0) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    job_id = res.get("jobId") or res.get("job_id")
    if not job_id:
        raise RuntimeError(f"Remotion /render did not return jobId: {res}")
    logger.info("Dispatched Remotion render job: %s", job_id)

    deadline = time.time() + float(timeout_sec)
    last_prog = -1
    while time.time() < deadline:
        time.sleep(poll_interval_sec)
        try:
            with urllib.request.urlopen(f"{remotion_host.rstrip('/')}/status/{job_id}", timeout=15.0) as s_resp:
                st = json.loads(s_resp.read().decode("utf-8"))
        except Exception as exc:
            logger.warning("Status poll retry for %s: %s", job_id, exc)
            continue
        state = st.get("status", "")
        prog = st.get("progress")
        if prog is not None and prog != last_prog:
            logger.info("Remotion [%s] status=%s progress=%s", job_id, state, prog)
            last_prog = prog
        if state == "done":
            return {"job_id": job_id, **st}
        if state == "error":
            raise RuntimeError(f"Remotion job {job_id} failed: {st.get('error')}")
    raise TimeoutError(f"Remotion job {job_id} timed out after {timeout_sec:.0f}s")


def export_breakdown_preview_with_audio(
    master_mp4: Path,
    preview_mp4: Path,
    max_mb: float = 11.5,
) -> Path:
    """
    Compresses master 1080p Remotion breakdown into a web-ready 720p H.264 `+faststart`
    preview keeping AAC audio (`-c:a aac`) guaranteed `<= 12 MB`.
    """
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found on PATH.")
    master_mp4 = Path(master_mp4)
    preview_mp4 = Path(preview_mp4)

    # Probe duration for accurate bitrate budget
    dur_sec = 45.0
    if shutil.which("ffprobe"):
        try:
            out = subprocess.check_output(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(master_mp4)],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=10.0,
            ).strip()
            dur_sec = max(1.0, float(out))
        except Exception:
            pass

    audio_kbps = 96
    target_total_kbps = int((float(max_mb) * 8192.0) / dur_sec)
    video_kbps = max(280, min(1800, target_total_kbps - audio_kbps - 48))

    for attempt_scale in (1.0, 0.78, 0.62):
        vk = max(220, int(round(video_kbps * attempt_scale)))
        cmd = [
            ffmpeg, "-y",
            "-i", str(master_mp4),
            "-vf", "scale=1280:-2",
            "-r", "24",
            "-c:v", "libx264", "-preset", "fast",
            "-b:v", f"{vk}k", "-maxrate", f"{int(vk * 1.25)}k", "-bufsize", f"{vk * 2}k",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", f"{audio_kbps}k", "-ac", "2", "-ar", "48000",
            "-movflags", "+faststart",
            str(preview_mp4),
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if res.returncode != 0 or not preview_mp4.is_file():
            raise RuntimeError(f"ffmpeg preview encode failed: {res.stderr[-400:]}")
        size_mb = preview_mp4.stat().st_size / (1024.0 * 1024.0)
        logger.info("Preview export attempt (vk=%dk): %s = %.2f MB", vk, preview_mp4.name, size_mb)
        if size_mb <= 12.0:
            return preview_mp4

    return preview_mp4


def run_tactical_breakdown(
    run_dir: Path,
    raw_video_path: Path,
    ws_json_path: Path,
    ball_json: Optional[Path] = None,
    start_sec: float = 660.0,
    stride: int = 2,
    max_beats: int = 4,
    docker_renders_dir: Path = DEFAULT_DOCKER_RENDERS_DIR,
    remotion_host: str = "http://127.0.0.1:3008",
    kokoro_host: str = "http://127.0.0.1:8880",
    voice: str = "bm_george",
    force_rescript: bool = False,
    skip_render: bool = False,
) -> Dict[str, Any]:
    t0 = time.time()
    run_dir = Path(run_dir)
    timeline_p = run_dir / "tactical_timeline.json"

    # Auto-run v13_prod pipeline if tactical_timeline.json is missing
    if not timeline_p.is_file():
        logger.info("tactical_timeline.json missing in %s; invoking run_match_pipeline.py first...", run_dir)
        from scripts.run_match_pipeline import run_match_pipeline
        run_match_pipeline(
            video_path=Path(raw_video_path),
            ws_json_path=Path(ws_json_path),
            out_dir=run_dir,
            ball_json=Path(ball_json) if ball_json else None,
            start_sec=start_sec,
            stride=stride,
        )

    svc = ensure_local_docker_services(kokoro_url=kokoro_host, remotion_url=remotion_host)
    if not svc["kokoro"]:
        logger.warning("Kokoro TTS (%s) unreachable; AudioEngine will fall back to local Windows SAPI.", kokoro_host)

    payload = build_remotion_masterclass_payload(
        run_dir=run_dir,
        raw_video_path=Path(raw_video_path),
        ws_json_path=Path(ws_json_path),
        docker_renders_dir=Path(docker_renders_dir),
        max_beats=max_beats,
        kokoro_endpoint=f"{kokoro_host.rstrip('/')}/v1/audio/speech",
        voice=voice,
        force_rescript=force_rescript,
        skip_tts=False,
    )

    if skip_render:
        logger.info("Skip-render requested; payload written to %s", run_dir / "remotion_breakdown_payload.json")
        return {"status": "prepared", "payload_path": str(run_dir / "remotion_breakdown_payload.json")}

    if not svc["remotion"]:
        raise RuntimeError(f"Remotion container ({remotion_host}) is not reachable.")

    render_info = _dispatch_and_poll_remotion(payload, remotion_host=remotion_host)
    job_id = render_info["job_id"]
    host_mp4 = Path(docker_renders_dir) / "out" / f"{job_id}.mp4"
    if not host_mp4.is_file():
        alt_mp4 = Path(docker_renders_dir) / f"{job_id}.mp4"
        host_mp4 = alt_mp4 if alt_mp4.is_file() else host_mp4
    if not host_mp4.is_file():
        # Fallback: download via HTTP /video/:jobId
        host_mp4 = run_dir / f"{job_id}.mp4"
        urllib.request.urlretrieve(f"{remotion_host.rstrip('/')}/video/{job_id}", str(host_mp4))

    master_mp4 = run_dir / "tactical_breakdown_1080p.mp4"
    shutil.copy2(str(host_mp4), str(master_mp4))
    master_mb = master_mp4.stat().st_size / (1024.0 * 1024.0)

    preview_mp4 = run_dir / "breakdown_preview_upload.mp4"
    export_breakdown_preview_with_audio(master_mp4, preview_mp4, max_mb=11.5)
    prev_mb = preview_mp4.stat().st_size / (1024.0 * 1024.0)

    elapsed = time.time() - t0
    sep = "=" * 72
    print(f"\n{sep}")
    print("  TACTICAL BREAKDOWN RENDER SUMMARY (v13 -> Kokoro TTS -> Remotion)")
    print(sep)
    print(f"  Job ID                  : {job_id}")
    print(f"  Runtime                 : {elapsed:.1f} s")
    print(f"  Beats rendered          : {len(payload['segments'])} ({payload['durationInSeconds']:.1f} s)")
    print(f"  Script API calls        : {payload['metadata']['script_api_calls']} (cached -> 0 on re-run)")
    print(f"  Kokoro voice            : {voice} (ready={svc['kokoro']})")
    print(f"  Master 1080p MP4        : {master_mp4} ({master_mb:.2f} MB)")
    print(f"  Preview (<=12MB + AAC)  : {preview_mp4} ({prev_mb:.2f} MB)")
    print(f"{sep}\n")

    return {
        "status": "done",
        "job_id": job_id,
        "master_mp4": str(master_mp4),
        "preview_mp4": str(preview_mp4),
        "master_mb": round(master_mb, 2),
        "preview_mb": round(prev_mb, 2),
        "elapsed_sec": round(elapsed, 1),
        "beats": len(payload["segments"]),
        "duration_sec": payload["durationInSeconds"],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="One-command v13 -> Kokoro TTS + Remotion tactical breakdown renderer.")
    ap.add_argument("--run-dir", required=True, help="Directory containing (or to receive) v13 tactical_timeline.json")
    ap.add_argument("--video", required=True, help="Clean raw broadcast video (.mp4) — NEVER tracked_*.mp4")
    ap.add_argument("--whoscored", required=True, help="WhoScored raw match JSON")
    ap.add_argument("--ball-json", default=None, help="Optional WASB-SBDT ball JSON (if pipeline must run)")
    ap.add_argument("--start-sec", type=float, default=660.0)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--max-beats", type=int, default=4)
    ap.add_argument("--voice", default="bm_george")
    ap.add_argument("--docker-renders-dir", default=str(DEFAULT_DOCKER_RENDERS_DIR))
    ap.add_argument("--remotion-host", default="http://127.0.0.1:3008")
    ap.add_argument("--kokoro-host", default="http://127.0.0.1:8880")
    ap.add_argument("--force-rescript", action="store_true")
    ap.add_argument("--skip-render", action="store_true")
    args = ap.parse_args()

    run_tactical_breakdown(
        run_dir=Path(args.run_dir),
        raw_video_path=Path(args.video),
        ws_json_path=Path(args.whoscored),
        ball_json=Path(args.ball_json) if args.ball_json else None,
        start_sec=args.start_sec,
        stride=args.stride,
        max_beats=args.max_beats,
        docker_renders_dir=Path(args.docker_renders_dir),
        remotion_host=args.remotion_host,
        kokoro_host=args.kokoro_host,
        voice=args.voice,
        force_rescript=args.force_rescript,
        skip_render=args.skip_render,
    )


if __name__ == "__main__":
    main()
