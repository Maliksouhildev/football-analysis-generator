---
name: football-cv-iteration
description: >-
  Use this skill when running, tuning, debugging, auditing, or offloading the
  football player tracking, ball trajectory DAG, and WhoScored DP sync pipeline
  (`vision_pipeline/full_clip_tracker_sync.py`, `ball_physics_engine.py`,
  `player_tracker_boxmot.py`, `scripts/extract_anchor_audit.py`).
---

# Football CV Pipeline — Iteration & Audit Runbook

## 1. Gate With Unit Tests First
Always verify unit tests and syntax before running multi-minute video passes:
```powershell
$env:PYTHONPATH="."; python -m unittest tests/test_tracker_upgrades.py tests/test_pass3_identity.py tests/test_tactical_timeline.py tests/test_production_hardening.py tests/test_remotion_adapter.py -v
```

## 2. Choose the Fastest Execution Mode
- **One-command universal production runner (supports `--chunk-sec 180` for long matches):**
  ```powershell
  $env:PYTHONPATH="."; python scripts/run_match_pipeline.py `
    --video "<raw_clip.mp4>" --whoscored "<whoscored_raw.json>" `
    --ball-json "output/wasb_ball.json" --out "output/<run_name>" `
    --start-sec 660 --stride 2
  ```
  Auto-reuses `pass12_cache.pkl` and `pass3_vision_cache.json` (pass `--force-recompute` to bypass), runs Wave-2 `OSNet` Appearance Bank Rescue (`0` tokens), exports `tracked_preview_upload.mp4` + `tactical_timeline.json`, and saves `match_appearance_bank.json`.
- **Fast physics/stitching/DP tuning (`< 3s`, no video encode):**
  ```powershell
  $env:PYTHONPATH="."; python vision_pipeline/full_clip_tracker_sync.py `
    --video "<raw_clip.mp4>" --whoscored "<whoscored_raw.json>" `
    --out "output/<run_name>" --start-sec 660 --stride 2 `
    --reuse-cache "output/<prev_run>/pass12_cache.pkl" --skip-video
  ```
- **External 3-frame `WASB-SBDT` JSON from Colab/Kaggle T4 (`scripts/colab_extract_wasb.py`):**
  ```powershell
  $env:PYTHONPATH="."; python vision_pipeline/full_clip_tracker_sync.py `
    --video "<raw_clip.mp4>" --whoscored "<whoscored_raw.json>" `
    --out "output/<run_name>" --start-sec 660 --stride 2 `
    --reuse-cache "output/<prev_run>/pass12_cache.pkl" `
    --ball-json "<wasb_ball.json>"
  ```
  Canonical schema: `{"video_fps": 30.0, "frames": {"0": [{"x": 912.4, "y": 410.2, "conf": 0.91}]}}`.
- **Full fresh extraction (Pass 1 + Pass 2A + Pass 4):**
  ```powershell
  $env:PYTHONPATH="."; python vision_pipeline/full_clip_tracker_sync.py `
    --video "<raw_clip.mp4>" --whoscored "<whoscored_raw.json>" `
    --out "output/<run_name>" --start-sec 660 --stride 2 `
    --player-tracker boxmot --ball-backend hybrid
  ```
  Re-running with `--reuse-ball-cache` + `--fuse-ball-cache` avoids recomputing ball inference when only changing Pass 1 tracking.

## 3. Run Black-Box Exit-Criteria Audit
```powershell
python scripts/extract_anchor_audit.py --dir "output/<run_name>" --start-sec 660
```
Inspect `output/<run_name>/anchor_audit/audit_summary.json` — verify:
- `stitched_tracks <= 100` and `gsi_flicker_gaps_after == 0`
- `cross_team_certain_mismatches == 0`, `per_track_team_flashes == 0`, `conflicting_track_ids == {}`
- `zero_impulse_locks == 0`, `weak_c1_gt25px_locks == 0`, `dt_std_le_0_35 == true`
- `max_step_world_jump_px <= 140.0`, `ball_detected_frame_pct` logged/improved
- Off-screen GK event (`#08` Lunin) is `ABSTAIN`; crowded same-team touch (`#10` `00:18.5`) is `AMBIGUOUS_CLUSTER`

## 4. Visual Spot-Check Before Declaring Done
Inspect rendered JPEGs in `output/<run_name>/anchor_audit/spot_checks/` with `read_file`:
- **No double-boxes:** `spot_f0360.jpg` (`00:12`), `spot_f1230.jpg` (`00:41`), `spot_f2100.jpg` (`01:10`)
- **Cluster abstention:** `spot_f0554.jpg` (`00:18.5` — no false `Bellingham #5` on `Mbappé`)
- **Pan continuity & ball recall:** `spot_f0906.jpg` -> `spot_f0936.jpg` (`00:30–00:31`), `spot_f2100.jpg` -> `spot_f2140.jpg` (`01:10–01:11.3` — ball on foot, `GK_BAR` & sideline `REF` clean)

## 5. Benchmark Before Changing Tracker CMC / Association
Never assume a third-party CMC option improves tracking on broadcast grass pans. Always run a 15s controlled comparison on a fast-pan window (`f=280..380`, `f=2020..2260`) comparing unique IDs and `>=20`-hit tracks before running the full clip.

## 6. Pass 3 Identity & Tactical Timeline Export
1. **Pass 3A deterministic prep (zero API cost):**
   ```powershell
   $env:PYTHONPATH="."; python -m vision_pipeline.pass3_identity_solver `
     --run-dir "output/<run_name>" --video "<raw_clip.mp4>" `
     --whoscored "<whoscored_raw.json>" --start-sec 660 --min-hits 15 --top-k 5
   ```
2. **Pass 3B + Pass 4 3-tier render (`tracked_preview_upload.mp4` auto-exported via `ffmpeg`):**
   ```powershell
   $env:PYTHONPATH="."; python vision_pipeline/full_clip_tracker_sync.py `
     --video "<raw_clip.mp4>" --whoscored "<whoscored_raw.json>" `
     --start-sec 660 --stride 2 --reuse-cache "output/<prev_run>/pass12_cache.pkl" `
     --ball-json "output/wasb_ball.json" `
     --pass3-vision-cache "output/<run_name>/pass3_vision_cache.json" `
     --pass3-strips-dir "output/<prev_run>/pass3_strips" --out "output/<run_name>"
   ```
   Verify `same_frame_duplicate_names == 0`, `GK_BAR` locked (`0.98`), and `CERTAIN + PROBABLE >= 15`.
3. **Remotion + Kokoro TTS timeline export:**
   ```powershell
   $env:PYTHONPATH="."; python -m vision_pipeline.export_tactical_timeline `
     --run-dir "output/<run_name>" --whoscored "<whoscored_raw.json>" --start-sec 660
   ```
4. **Full narrated Remotion tactical breakdown render (`<= 12 MB` AAC preview):**
   ```powershell
   $env:PYTHONPATH="."; python scripts/run_tactical_breakdown.py `
     --run-dir "output/<run_name>" --video "<raw_clip.mp4>" `
     --whoscored "<whoscored_raw.json>" --max-beats 4
   ```

## 7. Wrap Up
Update `PROGRESS.md` with before/after metrics, then commit source/test/doc changes cleanly (no `models/` or `output/`).
