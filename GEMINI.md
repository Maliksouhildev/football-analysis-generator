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
- **Immutable isolated roles:** Sample torso crops (`x: 25%..75%, y: 20%..55%`, turf-masked) only on isolated frames (`max_peer_iou < 0.10`). Classify sideline officials hugging `pitch_top_profile` as `REF`, separate `GK_<TEAM>` from outfield teams, and enforce hard cross-team vetoes on stitching and anchoring.
- **Abstain over mislocking:** Keep the same-team crowded-cluster gate (`d2 <= 45px` and `d2 - d1 < 18px` -> `AMBIGUOUS_CLUSTER`), zero `impulse == 0.0` non-dribble locks, zero `c == 1 & dist > 25px` locks, and off-screen GK abstention.

## Local Hardware & Shell
- **CPU-only Windows (`i5-10400F`, GT 610, no CUDA):** Use OpenVINO IR CPU models locally (`yolov8n_openvino_model`, `osnet_x0_25_msmt17`, `wasb_soccer`) or offload 3-frame `WASB-SBDT` inference to free Colab/Kaggle T4 via `scripts/colab_extract_wasb.py` + `--ball-json`.
- **PowerShell 5.1:** Chain with `;` and check `$LASTEXITCODE` (never `&&`/`||`). Put multi-line Python snippets in scratch `.py` files instead of complex quoted `python -c` strings.
