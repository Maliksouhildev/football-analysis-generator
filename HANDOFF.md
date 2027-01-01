# Developer Handoff — Football Tactical Analysis Generator (V4 DK FALCON Snapshot)

This guide covers everything needed to clone, configure, test, and run the **DK FALCON Pitch-Grounded Neon Editorial** tactical breakdown pipeline on a new machine.

---

## 1. Environment Prerequisites

- **Python:** `3.14.3` (or `3.11+` 64-bit). Install dependencies:
  ```powershell
  pip install -r requirements.txt
  pip install --no-deps boxmot==12.0.2
  ```
- **FFmpeg (`ffmpeg` + `ffprobe`):** Must be on system `PATH` (verified with `ffmpeg 2026-01-26` / `7.x+` supporting `loudnorm`, `alimiter`, `atempo`, `libx264`, `aac`).
- **Node.js & Docker Services:**
  - **Node.js / TypeScript:** `package.json` (`typescript ^7.0.2`, run `npm install` if running `tsc` locally).
  - **Remotion Render Server (`cursor-mikow-remotion`):** Running on port `3008` (`http://127.0.0.1:3008`), with host bind mounts:
    - `<DOCKER_RENDERS_DIR>/assets` -> `/tmp/assets`
    - `<DOCKER_RENDERS_DIR>` -> `/tmp/renders`
    - `<DOCKER_RENDERS_DIR>/out` -> `/app/out`
    - Default `DOCKER_RENDERS_DIR` is `F:/DockerRenders` (override via `DOCKER_RENDERS_DIR` env var).
    - **Syncing TSX edits into container:** `/app/src` is baked inside `cursor-mikow-remotion`. After pulling TSX changes from `src/rendering/remotion/`, copy `TacticalMasterclass.tsx` to `/app/src/compositions/` and `components/*.tsx` to `/app/src/compositions/components/`, then run `npx remotion bundle src/Root.tsx --out-dir=/app/build` inside the container.
  - **Kokoro TTS (`cursor-mikow-kokoro`):** `ghcr.io/remsky/kokoro-fastapi-cpu:latest` listening on port `8880` (`http://127.0.0.1:8880`).

---

## 2. Required `.env` Variables

Create a `.env` file in the repository root (UTF-8 **without** BOM — never use PowerShell 5.1 `Set-Content -Encoding UTF8`):

```ini
PASS3_GEMINI_API_KEY=<your_google_ai_studio_key>
PORT=5055
HOST=0.0.0.0
```

> **Important:** Keep `PASS3_GEMINI_API_KEY` separate from any machine-level `GEMINI_API_KEY`. Live `gemini-2.5-flash` mode is enforced by default (`allow_offline_fallback=False`).

---

## 3. Gitignored Large Input Files (Copy Manually via USB / Drive)

Because `.gitignore` excludes heavy binaries, models, and `.mp4`/`.pkl` artifacts, copy these folders/files manually to run `scripts/run_v4_proof.py` or full-match tracking on the new machine:

| Artifact | Local Path | Purpose |
| :--- | :--- | :--- |
| **OpenVINO & Ball Models** | `models/yolov8n_openvino_model/`, `models/osnet_x0_25_msmt17_openvino_model/`, `models/wasb_soccer_openvino_model/` | Local CPU player detection, ReID & freeze-frame rotoscoping |
| **Anchored 24s Slice Video** | `output/golden_plate_mbappe88/anchored_mbappe_88.mp4` (`~25.3 MB`) | Clean broadcast clip for `run_v4_proof.py` |
| **Tracked Timeline** | `output/golden_plate_mbappe88/track/tactical_timeline.json` & `tracking_report.json` | Dense `>=15Hz` player/ball tracks for `golden_plate.json` |
| **Anchor Metadata** | `output/golden_plate_mbappe88/action_anchor.json` | Exact climax timestamp (`20.0s`) & finish type |
| **WhoScored Match Events** | `output/el_clasico_1993934/whoscored_raw_1993934.json` | Dynamic rosters, subs, scoreline & event chain |
| **Full Match Raw MP4** *(optional)* | `<path_to_full_match.mp4>` | Only needed for full 90-min `run_daily_match_factory.py` runs |

---

## 4. Verification & Proof Commands

Run the **Preflight Environment Doctor** first on any newly cloned machine (verifies `models/`, `.env`, WhoScored JSON, FFmpeg, and Docker — prevents silent degraded tracking or 2024 roster fallbacks):
```powershell
python scripts/check_environment.py
```
*(Never use `test_data/canonical_el_clasico_roster.json` for live 2026/27 runs — it is an October 2024 unit-test fixture only.)*

Run all **10 active pytest suites** (`56` tests + `7` subtests):
```powershell
python -m pytest tests/test_dk_falcon_design_system.py tests/test_sync_cadence_and_logic_v3.py tests/test_causal_why_and_sync_v2.py tests/test_audit_gates_g1_g7.py tests/test_golden_plate_director.py tests/test_golden_plate_overlays_gate.py tests/test_tactical_archetypes.py tests/test_fullmatch_documentary_builder.py tests/test_pacing_overhaul.py tests/test_audio_mastering.py -q
```

Run the end-to-end **V4 DK FALCON Proof Render** (`output/proof_ch_mbappe_88_v4.mp4` + `-14 LUFS` mastering + 12-frame audit grid):
```powershell
$env:PYTHONPATH='.'; python scripts/run_v4_proof.py
```
