---
description: Core invariants and known runtime guardrails for the football tracking and WhoScored sync pipeline.
---

# Football Automation — Workspace Rules

## Architecture & Data Integrity
- **Zero hardcoded match data:** Always ingest active rosters, shirt numbers, positions, qualifiers, and touch timestamps dynamically via `load_whoscored_context()`.
- **Raw-frame input only:** Pass 1 and Pass 2A must read from clean raw broadcast video (`--video`), never annotated `tracked_*.mp4` renders inside `output/`.
- **Sequential video decoding:** Never use `cap.set(cv2.CAP_PROP_POS_FRAMES, ...)` backward seeks inside 3-frame `WASB-SBDT` ring-buffer extraction (`collections.deque(maxlen=3)`).
- **Zero leakage / clean git:** Never commit `models/`, `output/`, `.env`, tokens, or local SQLite DBs.

## Math & Physics Invariants
- **Standardize units to `video_frame`:** Express `vx`, `vy` (`px/video_frame`), `g` (`px/video_frame²`), frame gaps `df`, and GSI `tau` strictly in `video_frame` units; scale tracker `max_age`/`track_buffer` inversely with `stride`.
- **Camera-pan sign convention:** `cv2.phaseCorrelate(prev, curr)` returns image shift `(-cam_dx, -cam_dy)`. Negate it (`-shift * scale`) when accumulating `cum_pan` so `world = screen + cum_pan` is pan-invariant.
- **Ball DAG safety:** Keep `segment_id` broken on `BALL_CHANGE` / `> 45f` off-camera punts (zero teleport interpolation lines). Ensure mid-gap re-acquisition cost (`58.0 + 0.15 * min(df, 60)`) always exceeds 1-frame open-turf noise rewards (`<= 38.0`) while recovering multi-frame tracklets.

## Identity & Tracking Guardrails
- **BoxMOT 12.0.2 on Python 3.14 / NumPy 2.x:** Install with `pip install --no-deps boxmot` + pure-Python deps (`setuptools<81`). Keep `_patch_boxmot_runtime()` active: `RequirementsChecker` bypass, `KalmanFilterXYSR.unfreeze` `.ravel()` fix, and identity `SOF.apply` stub (BoxMOT 12.0.2's `SOF` has a `prevKeyPoints` typo + fits spurious `0.97–0.98` shrink scales, and `STrack.multi_gmc` shifts `mean[:2]` without adjusting velocity `mean[4:6]`, double-counting camera pan). Run exact pure-translation `phaseCorrelate` CMC offline in `stitch_tracklets_osnet()`.
- **No ghost boxes over `> 6`-frame gaps:** Keep stitched IDs linked across `13..75`-frame occlusions/pan breaks, but restrict GSI and stitch-gap box filling strictly to `<= 6` video frames (`max_fill_gap_frames=6`, `apply_gsi_interpolation(..., max_gap_frames=6)`).
- **Same-team-only stitching unambiguity & ball-carrier boost:** In `stitch_tracklets_osnet()`, never let an opposing-team crossing defender (or `< 8`-hit ghost fragment) block stitching two same-team tracks; enable post-Pass-2A ball-carrier continuity boost (`<= 40px` of active ball across `<= 24f`, same role, `OSNet cos >= 0.70`) and `prop_max_gap_sec=2.5` for ReID-stitched tracks.
- **Immutable isolated roles:** Sample torso crops (`x: 25%..75%, y: 20%..55%`, turf-masked) only on isolated frames (`max_peer_iou < 0.10`). Classify sideline officials hugging `pitch_top_profile` as `REF`, separate `GK_<TEAM>` from outfield teams, and enforce hard cross-team vetoes on stitching and anchoring.
- **Abstain over mislocking:** Keep the same-team crowded-cluster gate (`d2 <= 45px` and `d2 - d1 < 18px` -> `AMBIGUOUS_CLUSTER`), zero `impulse == 0.0` non-dribble locks, zero `c == 1 & dist > 25px` locks, and off-screen GK abstention.
- **WASB vs YOLO physics mode (`--ball-json`):** Always let `--ball-json` override cached YOLO detections (preserving Pass 1 cache) with fallback-only `±1f` alignment and `512×288` auto-rescale guard. Use `source="wasb"` to disable YOLO `cleat_tracklet_killer`/`foot_ratio > 0.5` blocks and the blunt `12%` top crop (using `pitch_top_profile` on top), while keeping the bottom `12%` UI bar mask, static spare-ball suppression, 1-frame `> 120px` stray-outlier filter, and `filter_boomerang_segments` active.
- **Pass 3 & TTS honesty guard:** Auto-lock `GK_<TEAM>` tracks 1-of-1 (`conf=0.98`) and exclude both GKs from outfield pools. Run `PASS3_GEMINI_API_KEY` solely from env/`.env` (never machine-level `GEMINI_API_KEY`) with `gemini-2.5-flash`, 3-attempt backoff, strict schema validation, and `pass3_vision_cache.json`. Run zero-token Wave-2 `PlayerAppearanceBank` rescue (`same_team`, Active-XI window, hard same-frame mutual exclusion, `cos >= 0.80` `PROBABLE` / `>= 0.88` + margin `>= 0.08` `CERTAIN`) before Vision API. Use dummy-augmented Hungarian assignment (`0.50*P_num + 0.30*P_vis + 0.20*P_pos` when legible; `0.60*P_vis + 0.40*P_pos` when `null`) with `0` duplicate names per frame and locked-shirt skip protection. In `tactical_timeline.json`, `UNKNOWN` entities MUST keep `name: null` and emit a safe role fallback `tts_label` (e.g., `"a Real Madrid midfielder"`).
- **Long-minute broadcast safety:** Run `SceneCutGuard` in Pass 1 (HSV chi-square / MAD spike cuts reset `phaseCorrelate`, reset active tracker, and split ball `segment_id`; skip `NON_TACTICAL` shots where green turf `< 0.25` or players `< 5` for `>= 10` frames) and execute multi-minute matches via `scripts/run_match_pipeline.py` (`--chunk-sec 180`).
- **Remotion + Kokoro breakdown bridge:** Feed `scripts/run_tactical_breakdown.py` strictly clean raw `--video` (never `tracked_*.mp4`), map `[x1, y1, x2, y2]` via `objectFit: 'cover'` affine transform into `[ymin, xmin, ymax, xmax]` (`1920×1080`), pass `active_roster={"authoritative": True}` to bypass legacy 2024 `PHANTOM_REPLACEMENTS` in `TacticalNarrator`, penalize `primary_track_id=None` cues, strip non-roster `visual_cue_tags` (e.g., `collapse`/`trap`), and keep `-c:a aac` in `breakdown_preview_upload.mp4` (`<= 12 MB`).

## Local Hardware & Shell
- **CPU-only Windows (`i5-10400F`, GT 610, no CUDA):** Use OpenVINO IR CPU models locally (`yolov8n_openvino_model`, `osnet_x0_25_msmt17`, `wasb_soccer`) or offload 3-frame `WASB-SBDT` inference to free Colab/Kaggle T4 via `scripts/colab_extract_wasb.py` + `--ball-json`.
- **PowerShell 5.1:** Chain with `;` and check `$LASTEXITCODE` (never `&&`/`||`). Put multi-line Python snippets in scratch `.py` files instead of complex quoted `python -c` strings.
