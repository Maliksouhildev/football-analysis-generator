# Football Tracking & Sync Pipeline — Engineering Progress

## 2026-12-26 — Pass 1/2 Ball Glitch, Kick Kinematics & Monotonic DP Sync Overhaul

### Root Causes Audited (Baseline: `output/screen_rec_171709_full_openvino/`)
1. **Camera-Pan Sign Inversion (`estimate_camera_pan`)**: `cv2.phaseCorrelate(prev, curr)` returns image shift `(-cam_dx, -cam_dy)`, while `stitch_tracklets`, `StatefulBallTracker`, ROI prediction, and world-velocity calculations assumed `cum_pan` stored camera motion `(+cam_dx, +cam_dy)`. During fast pans this doubled pan error and flipped outgoing pass directions.
2. **Passer-vs-Receiver Swaps & Sync Jitter (`-1.7s` to `+1.5s`, span `3.2s`)**: Independent greedy per-event matching with unsigned `|Δv|` impulse let slow receiver traps beat fast kicks (`#02`, `#13`, `#14`, `#15`).
3. **Multi-Player Track Collisions & Blind 30–50s Propagation**: Wide `stitch_tracklets` (`3.0s` / `435 px`) fused unrelated players (`ST383`, `ST331`, `ST81`, `ST1`, `ST3`), and unconstrained backward/forward labeling painted `CERTAIN` across stitch seams and crossings.
4. **Weak Anchors & Off-Screen GK Fallbacks**: `10/30` locks had `c=1` (`<= 41.9px`), `#21`/`#23` locked with `impulse=0.0`, and `#08` (11:15 Andrii Lunin) fell back to outfield `ST59`.

### Implemented Fixes
- **`vision_pipeline/ball_carrier_detector.py`**:
  - Added single-frame pan-compensated world-space glitch-spike filter (`spike_rejects`) before bidirectional interpolation.
  - Added post-interpolation pan-compensated world velocity recomputation (`vx, vy`) across all tracked ball frames and tuned `max_jump_per_frame=65.0`.
- **`vision_pipeline/full_clip_tracker_sync.py`**:
  - Fixed `estimate_camera_pan` sign convention (`-shift * 4.0`) so `world = screen + cum_pan` is pan-invariant across Pass 1, Pass 2A, and Pass 2B.
  - Extended `load_whoscored_context` dynamically with `endX`, `endY`, and `is_gk` (`position == "GK"`).
  - Added `GK` kit classification (green/neon/orange/pink) + normalized `16x8` HSV torso histogram extraction (`extract_torso_hsv_hist`).
  - Tightened `stitch_tracklets` to `gap <= 1.0s`, `max_dist <= min(80.0, 35 + 45*gap_sec)`, torso HSV cosine similarity `>= 0.75`, and returned `stitch_boundaries` seam frames.
  - Added signed directional radial kinematics (`classify_touch_kinematics`) requiring kick/release signature (`d(dist)/dt > 0` + outgoing acceleration or sharp redirect) for `Pass`/`Clearance`/`Shot` events and rejecting receiver traps.
  - Added joint 2-way dynamic attack-direction selection (`+1` vs `-1`) + global monotonic DP alignment (`align_events_monotonic_dp`) with explicit `ABSTAIN` state, `|Δt_i - Δt_{prev}| <= 0.6s`, and `|Δt_i - Δt_global| <= 0.85s`.
  - Added strict anchor quality gates (no `impulse == 0.0` except sustained `TakeOn`/`GoodSkill`, tightened `c == 1` gate) and off-screen GK edge/kit gate.
  - Upgraded `split_conflicting_tracks` with hard conflict quarantine (zero multi-player track IDs) and `compute_bounded_span` halting `CERTAIN` propagation at stitch seams, gaps `> 0.5s`, and same-team crossings (`IoU > 0.25`).
- **`scripts/extract_anchor_audit.py`**: Promoted black-box audit screenshot extractor and exit-criteria verifier.
- **`tests/test_tracker_upgrades.py`**: Expanded to `8/8` passing unit tests covering camera-pan sign, spike filtering, appearance-gated stitching, signed kick vs. trap kinematics, monotonic DP + abstain, conflict quarantine, and bounded propagation.

### Black-Box Verification (`output/screen_rec_171709_v7_dp/`, 83.5s El Clasico clip)
| Exit Criterion | Baseline (`full_openvino`) | Upgraded (`v7_dp`) | Status |
| :--- | :--- | :--- | :--- |
| Conflicting track IDs (`ST383`/`ST331` class) | 3+ | **0** | PASS |
| `impulse == 0.0` non-dribble `CERTAIN` locks | 2 (`#21`, `#23`) | **0** | PASS |
| `c == 1 & dist > 25px` `CERTAIN` locks | 10 | **0** (all 18 locks have `c >= 2`) | PASS |
| `#08` (11:15 Andrii Lunin, off-screen GK) | Tagged outfield `ST59` | **ABSTAIN** | PASS |
| Clock offset `t_video - t_whoscored` | `[-1.7s, +1.5s]` (span `3.20s`) | `mean=-0.90s, std=0.26s, [-1.47s, -0.47s]` (span `1.00s`) | PASS |
| Attack direction (`HomeAttackDir`) | N/A | **`+1`** (dynamic 2-way DP) | PASS |
| Kit mapping confidence | `62.4%` | **`71.5%`** (`471` votes) | PASS |
| Visual spot-check (`#06`, `#07`, `#12`, `#13`, `#14`, `#27`, `#28`) | Receiver traps / mislocks | **Passer locked at exact kick frame** (e.g., `#12` Güler @ `11:26.1`, `#28` Cucurella `#17` @ `12:09.0`) | PASS |

---

## 2026-12-26 (v8) — Physics-First Offline Ball Trajectory DAG Solver & Raw-Candidate Cache

### Root Causes Fixed (from Visual Audit of `v7_dp`)
1. **Sideline Spare Ball on Cone Lock (`0:00–0:03`)**: Greedy Frame-0 Kalman seeding + single-ROI tunnel vision locked onto a motionless spare football on a white cone in the outer touchline apron instead of Cancelo's throw-in.
2. **700px Boot Teleport & Laser Interpolation Line (`ST14` Pedri -> `ST12` White Cleat)**: `reinit_miss_frames = 6` (`0.20s`) discarded Kalman state during brief player occlusions and linearly interpolated up to `780px` onto a distant white cleat.
3. **Missing Body-Part Qualifiers & Off-Camera Ballistics**: `ThrowIn`, `Head`, `HeadPass`, `Longball`, `Chipped`, and dead-ball `BALL_CHANGE` boundaries were not modeled.

### Implemented Architecture (All 5 Amendments Applied)
- **`vision_pipeline/ball_physics_engine.py` [NEW]**:
  - Strict `video_frame` physics units (`px/video_frame`, `px/video_frame^2`, `df` in video frames).
  - `compute_pitch_top_profile` + `suppress_static_world_objects`: hard-rejects detections above the saturated green playable pitch mask (unless inside a touchline thrower's upper-body crop `y1 <= top_y - 12px`) and kills persistent world-stationary objects via consecutive frame-to-frame world speed `< 1.5 px/video_frame` (pan-drift immune).
  - `build_physics_tracklets`: Newton's 1st Law open-turf continuity + `foot_locked` cleat tagging (only isolated `foot_locked` tracklets pruned; connected dribbles kept with negative DAG prior).
  - `fit_ballistic_parabola`: 2D gravity parabola `g in [0.12, 0.70] px/video_frame^2`, strictly capped at `df <= 45` video frames (`1.5s`); longer off-camera punts break `segment_id` cleanly and render visual cyan dashed arcs (`predicted_only=True`).
  - `solve_global_ball_dag`: offline Viterbi/DAG solver with 4 legal transitions (`GROUND_ROLL`, `AERIAL_PARABOLA`, `PLAYER_MEDIATED` with `< 35°` launch-angle gate, and `BALL_CHANGE` dead-ball resets that never land on `foot_locked` cleats) + throw-in backward hand-origin reconstruction.
- **`vision_pipeline/ball_carrier_detector.py`**: Periodic full-frame 1280 sweeps every 8 strided frames + top-2 non-static `320x320` ROI guides + touchline `224x224` throw-in hand crops.
- **`vision_pipeline/full_clip_tracker_sync.py`**: Verified WhoScored qualifier ingestion (`ThrowIn`, `Head`, `HeadPass`, `Longball`, `Chipped`, restarts), `--reuse-cache` (`pass12_cache.pkl` enables `~1.5s` physics/DP iterations), body-part contact matching (`hands`/`head`/`foot`), segment-safe renderer (zero cross-pitch teleport lines), and raised GK green threshold (`V > 155, G > 155`) above pitch grass brightness.

### Black-Box Verification (`output/screen_rec_171709_v8_final/`, 83.5s El Clasico clip)
- **Unit tests**: `14/14` passing (`0.034s`) in `tests/test_tracker_upgrades.py`.
- **Cached physics/DP re-run time**: **`1.5s`** (`--reuse-cache pass12_cache.pkl --skip-video`); full MP4 render + audit: `49.3s`.
- **Exit Criteria**:
  - Conflicting track IDs: **0** (PASS)
  - `impulse == 0.0` (non-dribble) locks: **0** (PASS)
  - `c == 1 & dist > 25px` locks: **0** (PASS)
  - `#08` (11:15 Andrii Lunin, off-screen GK): **ABSTAIN** (PASS)
  - Clock offset `dt`: **`mean = -0.76s, std = 0.22s, [-1.27s, -0.33s]`** (span **`0.93s`**) (PASS)
  - Ball physics: **`max_step_world_jump = 92.9px`** (`<= 140px` PASS), `142` apron rejects, `142` spare-ball rejects, `28` isolated cleats killed, `11` dead-ball resets, kit confidence **`86.7%`** (`472` votes).
  - Visual confirmation: `#01` João Cancelo (`ST13` hands @ `f=4`, zero cone spare-ball lock!), `#02` Pedri (`ST14` @ `f=40`, zero 700px boot teleport!), `#07` Huijsen (`ST184`), `#12` Arda Güler (`ST367` @ `11:26.1`), `#28` Marc Cucurella (`ST793` @ `12:09.1`).
