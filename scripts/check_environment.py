#!/usr/bin/env python3
"""
Mandatory Preflight Environment Doctor for the Football Tactical Analysis Pipeline.
Run before executing tracking or rendering on any machine (especially after a fresh
git clone) to guarantee the exact v13_prod models, WASB ball detector, .env key,
match event JSON, and Docker services are present — preventing silent degraded runs.

Usage:
    python scripts/check_environment.py
    python scripts/check_environment.py --events-json output/el_clasico_1993934/whoscored_raw_1993934.json
    python scripts/check_environment.py --skip-docker
"""
from __future__ import annotations

import argparse
import shutil
import urllib.error
import urllib.request
from pathlib import Path
from typing import List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent


def _check_any_path(candidates: List[Path]) -> Tuple[bool, str]:
    for p in candidates:
        if p.exists():
            return True, str(p.relative_to(REPO_ROOT))
    rel = ", ".join(str(p.relative_to(REPO_ROOT)) for p in candidates)
    return False, f"MISSING (expected one of: {rel})"


def _check_env_key(env_path: Path) -> Tuple[bool, str]:
    if not env_path.is_file():
        return False, "MISSING .env in repo root (needs PASS3_GEMINI_API_KEY=...)"
    raw = env_path.read_bytes()
    has_bom = raw.startswith(b"\xef\xbb\xbf")
    text = raw.decode("utf-8-sig", errors="replace")
    found_val = ""
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        if k.strip() == "PASS3_GEMINI_API_KEY":
            found_val = v.strip().strip('"').strip("'")
            break
    if not found_val:
        return False, ".env exists but PASS3_GEMINI_API_KEY is empty/missing"
    if has_bom:
        return False, "PASS3_GEMINI_API_KEY found, but .env has UTF-8 BOM (save as UTF-8 without BOM)"
    return True, f"PASS3_GEMINI_API_KEY loaded ({found_val[:6]}...)"


def _check_http(url: str, timeout: float = 2.5) -> Tuple[bool, str]:
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return True, f"HTTP {resp.status} ({url})"
    except urllib.error.HTTPError as e:
        if e.code in (400, 404, 405):
            return True, f"Reachable HTTP {e.code} ({url})"
        return False, f"HTTP {e.code} ({url})"
    except Exception as e:
        return False, f"UNREACHABLE ({url}: {type(e).__name__})"


def main() -> int:
    parser = argparse.ArgumentParser(description="Preflight environment doctor for football-analysis-generator.")
    parser.add_argument(
        "--events-json",
        type=str,
        default="output/el_clasico_1993934/whoscored_raw_1993934.json",
        help="Expected WhoScored/match events JSON path.",
    )
    parser.add_argument("--skip-docker", action="store_true", help="Skip Remotion & Kokoro HTTP reachability checks.")
    args = parser.parse_args()

    checks: List[Tuple[str, bool, bool, str]] = []

    ok, detail = _check_any_path([
        REPO_ROOT / "models" / "yolov8n_openvino_model",
        REPO_ROOT / "models" / "yolov8n.pt",
        REPO_ROOT / "yolov8n.pt",
        REPO_ROOT / "yolov8x.pt",
    ])
    checks.append(("YOLO Player Detector", True, ok, detail))

    ok, detail = _check_any_path([
        REPO_ROOT / "models" / "osnet_x0_25_msmt17_openvino_model",
        REPO_ROOT / "models" / "osnet_x0_25_msmt17.onnx",
        REPO_ROOT / "models" / "osnet_x0_25_msmt17.pt",
    ])
    checks.append(("BoxMOT OSNet ReID", True, ok, detail))

    ok, detail = _check_any_path([
        REPO_ROOT / "models" / "wasb_soccer_openvino_model",
        REPO_ROOT / "models" / "wasb_soccer_best.pth.tar",
    ])
    checks.append(("WASB-SBDT Ball Model", True, ok, detail))

    ok, detail = _check_env_key(REPO_ROOT / ".env")
    checks.append((".env PASS3_GEMINI_API_KEY", True, ok, detail))

    ev_path = Path(args.events_json)
    if not ev_path.is_absolute():
        ev_path = REPO_ROOT / ev_path
    ev_ok = ev_path.is_file()
    ev_detail = (
        str(ev_path)
        if ev_ok
        else f"MISSING {ev_path} (DO NOT fall back to 2024 test_data/canonical_el_clasico_roster.json!)"
    )
    checks.append(("Match Events JSON", True, ev_ok, ev_detail))

    ff_ok = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
    checks.append(("FFmpeg / FFprobe", True, ff_ok, "Found on PATH" if ff_ok else "MISSING ffmpeg or ffprobe on PATH"))

    if not args.skip_docker:
        ok, detail = _check_http("http://127.0.0.1:3008/health")
        checks.append(("Remotion Server (:3008)", False, ok, detail))
        ok, detail = _check_http("http://127.0.0.1:8880/health")
        checks.append(("Kokoro TTS (:8880)", False, ok, detail))

    print("\n" + "=" * 84)
    print(" FOOTBALL ANALYSIS GENERATOR — ENVIRONMENT PREFLIGHT DOCTOR")
    print("=" * 84)
    required_failures = 0
    for name, req, passed, detail in checks:
        tag = "PASS" if passed else ("FAIL" if req else "WARN")
        if req and not passed:
            required_failures += 1
        print(f" [{tag:4s}] {name:<26s} | {detail}")
    print("=" * 84)
    if required_failures:
        print(f" RESULT: FAILED ({required_failures} required checks missing). See HANDOFF.md Section 3.")
        return 1
    print(" RESULT: ALL REQUIRED CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
