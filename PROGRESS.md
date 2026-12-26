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
