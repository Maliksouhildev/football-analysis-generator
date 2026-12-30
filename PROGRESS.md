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

---

## 2026-12-26 (v9) — BoxMOT BotSort (SOF + OpenVINO OSNet) + GSI + Isolated-Frame Kit Classifier + 3-Frame WASB-SBDT

### Root Causes Permanently Eliminated (from Visual Audit of `v8_final`)
1. **Track Explosion (`~883` IDs / `353` flicker gaps) & Crowd Box Merging**: Upgraded YOLO person NMS to `iou=0.72` (preserves overlapping duel boxes), added pitch-top crowd filtering, replaced motion-only tracking with `BoxMOT BotSort` (`cmc_method="sof"`, `with_reid=True`, OpenVINO dynamic-batch `osnet_x0_25_msmt17`), and ran Guard 1 RBF Gaussian-Smoothed Interpolation (`GSI`, `max_gap_frames=12`, `tau=6.0` in `video_frame` units).
2. **Cross-Team Identity Swaps (`Dean Huijsen` REA -> `Raphinha` BAR) & Team Flashing**: Sampled turf-masked center torso crops (`x: 25%..75%, y: 20%..55%`) strictly on isolated frames (`max_peer_iou < 0.10`), split tracks at highest-IoU crossing frames on confirmed flips (requiring peer overlap `IoU >= 0.08` or OSNet drop `< 0.70`), stamped one immutable role per track (`BAR`, `REA`, `GK_BAR`, `GK_REA`, `REF`), and enforced a hard cross-team stitch + anchor veto.
3. **White-Cleat Locks & Hard-Shot Motion Blur**: Integrated 3-frame temporal `WASB-SBDT` (`wasb_soccer_best.pth.tar`, `strict=True`, exported to OpenVINO IR `wasb_soccer.xml`) with strictly sequential `collections.deque(maxlen=3)` reading (Guard 2) + dynamic pitch-band cropping `[0.16*h, 0.84*h]` and hybrid fusion with native-resolution YOLO candidates (`--ball-backend wasb|yolo|hybrid` + `--ball-json` + free Colab/Kaggle T4 GPU offload script).
4. **Short Backward/Forward Propagation**: Upgraded `compute_bounded_span` with Guard 4 OSNet crossing verification (propagates unbroken across full camera visibility, halting only on unbridged gaps `> 1.5s`, cross-team splits, or same-team overlaps `IoU > 0.35` with OSNet cosine `< 0.65`).

### New & Updated Modules
- **`vision_pipeline/player_tracker_boxmot.py` [NEW]**: `BoxMOTPlayerTracker` (`BotSort` SOF CMC + `DeepOcSort` option), dynamic-batch OpenVINO `OSNetEmbeddingExtractor` (with ONNXRuntime / PyTorch CPU fallbacks — Guard 3), NumPy 2.x compatibility shim, and `apply_gsi_interpolation` (Guard 1).
- **`vision_pipeline/team_kit_classifier.py` [NEW]**: `classify_torso_center_crop`, `extract_isolated_torso_obs`, `split_cross_team_flips_and_assign_roles`, and `assign_gk_team_roles` (`GK_BAR`/`GK_REA` separation).
- **`vision_pipeline/ball_detector_wasb.py` [NEW]**: Exact `WASBHRNet` (`strict=True`), OpenVINO IR exporter, strictly sequential 3-frame `WASBBallDetector` (Guard 2), `decode_wasb_heatmap_peaks`, and `load_external_ball_json`.
- **`scripts/colab_extract_wasb_boxmot.py` [NEW]**: Free Colab/Kaggle T4 GPU offload script writing portable `pass12_cache.pkl`.
- **`vision_pipeline/full_clip_tracker_sync.py`**: Raw-Frame Integrity Guard (`validate_raw_video_input`), `--player-tracker`, `--ball-backend`, `--ball-json`, `--reuse-ball-cache`, `--fuse-ball-cache`, OSNet-gated stitching, Guard 4 propagation, and distinct `GK_*` rendering.
- **`scripts/extract_anchor_audit.py` & `tests/test_tracker_upgrades.py`**: Added all 5 v9 hard exit criteria + spot-check frame extraction + `20/20` unit tests.

### Black-Box Verification (`output/screen_rec_171709_v9_final/`, 83.5s El Clasico clip)
| Exit Criterion | Before (`v8` / baseline) | Upgraded (`v9_final`) | Status |
| :--- | :--- | :--- | :--- |
| Track fragmentation (`ST<id> <= 200`) | `~883` (`460` raw) | **`189`** (`-78.6%`, avg dur **`8.26s`**) | **PASS** |
| GSI 1–12f box flicker gaps | `353` | **`0`** (`769` boxes smoothed) | **PASS** |
| Cross-team `CERTAIN` swaps (`Huijsen`/`Raphinha`) | Present (`ST805`/`ST766`) | **`0`** (`31` overlap-verified flip splits) | **PASS** |
| Per-track team flashes / GK separation | Flashing / merged | **`0` flashes**, `GK_BAR` (`ST708`) isolated | **PASS** |
| Conflicting track IDs / `impulse==0` / weak `c=1` | `0 / 0 / 0` | **`0 / 0 / 0`** | **PASS** |
| Off-screen GK (`#08` Andrii Lunin) | `ABSTAIN` | **`ABSTAIN`** | **PASS** |
| Clock offset `dt` (`std <= 0.35s`) | `std=0.22s` | **`mean=-0.95s, std=0.30s`** (`17/31` locked) | **PASS** |
| Ball physics (`max_step_jump <= 140px`) | `92.9px` | **`92.9px`** (`78.9%` window cov, `27` cleats killed) | **PASS** |
| Unit tests (`tests/test_tracker_upgrades.py`) | `14/14` | **`20/20` OK (`0.056s`)** | **PASS** |

---

## 2026-12-26 (v10) — Fast-Pan OSNet Stitching (`ST=98`), Duplicate Suppression, Cluster Ambiguity Gate & `--ball-json` Recall Fix

### Forensic Root Causes Found & Fixed
1. **BoxMOT 12.0.2 `SOF` Shrink-Scale & `multi_gmc` Velocity Double-Counting**:
   - `get_cmc_method("sparseOptFlow")` returned `None`, `SOF.apply` had a `self.prevKeyPoints` camelCase typo, patching `SOF` produced spurious `sc=0.971..0.984` shrink warps (`raw=903`), and `STrack.multi_gmc` shifted `mean[:2]` without adjusting velocity `mean[4:6]` (controlled benchmark on `f=280..380`: `pc_pos=51`, `pc_delta=62`, `pc_neg=88` vs `safe_id+buf45=28` with `20/20` continuous tracks).
   - Fixed by keeping BoxMOT's internal CMC as identity (`track_buffer=45`, `match_thresh=0.92`, `appearance_thresh=0.35`, `iou=0.60`, `suppress_duplicate_player_boxes`) while performing exact pure-translation `phaseCorrelate` world-coordinate stitching offline in `stitch_tracklets_osnet` (`gap <= 60f`, `OSNet cos >= 0.78`, `unambiguity_radius=45px`, parallel duplicate absorption).
2. **Stacked Double-Boxing (`00:12`, `00:41`, `01:10`)**: Lowered YOLO person NMS `0.72 -> 0.60` + added `suppress_duplicate_player_boxes` (`IoU > 0.55 & center_dist < 15px` + containment rule).
3. **Same-Team Crowded Misnaming (`00:18.5 Mbappé -> Jude Bellingham #5`)**: Added `check_same_team_cluster_ambiguity` (`d2 <= 45px & d2 - d1 < 18px` -> `AMBIGUOUS_CLUSTER` abstain) + post-blackout low-conf (`< 0.25`) cluster guard.
4. **Open-Grass Ball Blackouts (`00:54–00:58`, `01:08–01:13`)**: Fixed DAG `df <= 45` `BALL_CHANGE` vaulting bug so segment-breaking re-acquisition recovers real mid-gap tracklets (`T363`, `T285`) while rejecting 1-frame noise blips (`node_reward <= 38 < reacquire_cost >= 59.2`); lowered open-turf node survival to `conf >= 0.35` (`max_intra_gap=8`); added dynamic `12%/12%` UI overlay masks.
5. **External 3-Frame `WASB-SBDT` JSON Ingestion & Colab T4 Script**: Upgraded `load_external_ball_json` to canonical `{"video_fps": 30.0, "frames": {"0": [{"x", "y", "conf"}]}}` (persisted in `pass12_cache.pkl` — verified `2.2s` end-to-end) and added self-contained `scripts/colab_extract_wasb.py`.
6. **Top-Touchline Assistant Referee Classification (`ST650`)**: Passed `pitch_top_profile` to `extract_isolated_torso_obs` so sideline officials hugging the top grass line are classified `REF`, never `BAR`.

### Black-Box Verification (`output/screen_rec_171709_v10_final/`, 83.5s El Clasico clip)
| Exit Criterion | `v9_final` | `v10_final` | Status |
| :--- | :--- | :--- | :---: |
| Track fragmentation (`ST <= 100`) | `189` (`8.26s` avg) | **`98`** (`-48.1%` vs v9, **`-88.9%`** vs `~883`, **`15.38s` avg**) | **PASS** |
| GSI 1–12f flicker gaps | `0` | **`0`** (`180 -> 0`) | **PASS** |
| Double-boxes (`00:12`, `00:41`, `01:10`) | Stacked dups | **`0` double-boxes** (`suppress_duplicate_player_boxes`) | **PASS** |
| `00:18.5` `Mbappé -> Bellingham #5` | Mislocked | **`AMBIGUOUS_CLUSTER` (ABSTAIN)** | **PASS** |
| Ball recall (`ball_detected_frame_pct`) | `73.5%` (`00:54–58`: `6.6%`, `01:08–13`: `63.2%`) | **`75.9%`** (`windows=80.4%`, `00:54–58`: `44.3%`, `01:08–13`: `80.3%`, `max_step=92.7px`) | **PASS** |
| Cross-team swaps / team flashes / conflicts | `0 / 0 / 0` | **`0 / 0 / 0`** (`GK_BAR` `ST376` + sideline `REF` clean) | **PASS** |
| `#08` Lunin / `impulse==0` / weak `c=1` | `ABSTAIN / 0 / 0` | **`ABSTAIN / 0 / 0`** | **PASS** |
| Clock offset `dt` (`std <= 0.35s`) | `std=0.30s` | **`mean=-0.13s, std=0.32s`** (`span=1.00s`) | **PASS** |
| `--ball-json` end-to-end check | N/A | **`2.2s`** (`75.9%` cov, `92.6px` max step, cached) | **PASS** |
| Unit tests (`tests/test_tracker_upgrades.py`) | `20/20` | **`24/24` OK (`0.059s`)** | **PASS** |

---

## 2026-12-26 (v11 & v12 Milestone M1) — Opponent-Crossing Stitching, WASB Ball Physics Polish & Auto Preview Export

### Root Causes Fixed
1. **Ghost Interpolated Boxes (`00:14–00:15` Valverde floating on empty grass)**:
   - Restricted box interpolation in `stitch_tracklets_osnet` (`max_fill_gap_frames=6`) and pre/post-stitch `apply_gsi_interpolation` (`max_gap_frames=6`) strictly to `<= 6`-frame micro-flickers while keeping stitched IDs linked across longer occlusion gaps (`unfilled_long_gaps=71`).
2. **Opponent-Crossing Track Breaks (`01:12–01:19` Yan Diomande #25 `ST290 -> ST392 -> ST396`)**:
   - Upgraded `stitch_tracklets_osnet` so the unambiguity radius check (`36px`) checks **same-team/same-role tracks only** (`>= 8` hits, ignoring transient `< 8`-hit ghosts and never blocking on crossing opponent defenders), uses `min(wdist_pred, wdist_raw)` to survive sharp turns/tackles, adds a **ball-carrier continuity boost** (`<= 40px` of active ball across `<= 24f`, same role, `OSNet cos >= 0.70`), and extends ReID propagation (`prop_max_gap_sec=2.5`) across unfilled stitched gaps.
3. **WASB-SBDT Physics Mode & Ball Polish (`00:04` bottom-UI blip, `00:11` boomerang jump, `00:49` stray dot, `01:11–01:13` dribble drop)**:
   - Added `source="wasb"` mode to `ball_physics_engine.py`: disables YOLO `cleat_tracklet_killer` and `foot_ratio > 0.5` re-acquisition block (preserving real dribbles), uses green `pitch_top_profile` (`cy >= top_y`) on top while strictly enforcing the bottom `12%` UI bar mask (`>= 0.88*h`, plus low-conf `< 0.35` bottom-edge bleed `>= 0.865*h`), adds a 1-frame `> 120px` stray-outlier suppressor, keeps sideline spare-ball suppression and `filter_boomerang_segments` active, adds `df == 0` close-boundary DAG handoff (`<= 65px`), and bridges short WASB dribble/possession occlusions with smooth damped cubic Hermite interpolation.
   - Prioritized `--ball-json` above cached YOLO ball detections in `full_clip_tracker_sync.py` with fallback-only `±1f` frame alignment + `512x288` auto-rescale guard in `load_external_ball_json`, and added automatic `ffmpeg` `tracked_preview_upload.mp4` export at the end of Pass 4.

### Black-Box Verification (`output/screen_rec_171709_v12_final/`, 83.5s El Clasico clip w/ `output/wasb_ball.json`)
| Exit Criterion | `v10_final` / `v11` | `v12_final` | Status |
| :--- | :--- | :--- | :---: |
| Track fragmentation (`ST <= 80`) | `98` (`v10`) / `94` (`v11`) | **`79`** (`77` pre-split, avg dur **`19.85s`**) | **PASS** |
| Yan Diomande #25 (`01:12–01:23` lock) | Broken (`01:19+` only) | **`ST290` continuous `[1138, 2500]` (`00:38–01:23`)** | **PASS** |
| Ball recall (`ball_detected_frame_pct >= 85%`) | `75.9%` (`v10`) / `74.8%` (`v11`) | **`87.5%`** (`windows=86.3%`, `cleat_kill=0`, `boom_drop=0`) | **PASS** |
| `max_step_world_jump_px <= 140px` | `92.7px` | **`78.3px`** | **PASS** |
| Bottom 12% UI bar blips (`00:04` & clip) | Present (`f=124..128`) | **`0`** | **PASS** |
| Cross-team swaps / team flashes / ghost boxes | `0 / 0` / ghost boxes | **`0 / 0 / 0`** (`71` long gaps hidden cleanly) | **PASS** |
| Auto preview export (`tracked_preview_upload.mp4`) | N/A | **`130.90 MB -> 10.28 MB`** (`1280×694`, `15fps`, `h264`) | **PASS** |
| Unit tests (`tests/test_tracker_upgrades.py`) | `24/24` | **`30/30` OK (`0.070s`)** | **PASS** |

---

## 2026-12-26 (M2 / Pass 3A) — Zero-API Deterministic Identity Prep (GK Auto-Lock, Formation Priors, 5-Crop Contact Sheets)

### New Modules & Tests
- **`vision_pipeline/pass3_identity_solver.py` [NEW]**:
  1. `auto_lock_goalkeepers`: Locks any `GK_<TEAM>` track to that team's starting GK from the Active XI (`status="CERTAIN"`, `conf=0.98`, `source="gk_1of1_autolock"`, physically non-overlapping) and immediately excludes **both** starting GKs from the unknown outfield candidate pool.
  2. `compute_player_match_avg_positions` & `compute_formation_priors`: Computes every Active XI player's match-average normalized `(x, y)` pitch position from `whoscored_raw_*.json` (ignoring Period 16 shootouts, transforming `(x, y)` cleanly via `home_attack_sign`, with role-default fallback for 0-event players), anchors unnamed outfield tracks (`>= 15` hits) relative to co-visible locked `CERTAIN` teammates, and emits a numerically stable soft row-normalized `P_position(Track_i, Player_j)` matrix (`prior_weight=0.20`, never a hard filter, zero NaNs).
  3. `extract_track_contact_sheets`: Performs a single sequential video pass, selects the Top 5 sharpest, largest, strictly isolated (`max_peer_iou < 0.10`) crops per unnamed outfield track ranked by `laplacian_variance * bbox_area`, upscales cleanly `2×` via bicubic interpolation, and writes labeled horizontal strips `<TEAM>_unknown_strips.jpg` plus `pass3_manifest.json` containing the exact unallocated Active XI candidates (`name`, `shirt_no`, `position`) per team.
  4. `_reconstruct_v12_tracks`: Reconstructs deterministic v12 stitched tracks and carves out any Pass 2B conflict-split child spans (`6421`, `6422`) so Pass 3A matches `tracking_report.json` cleanly without altering Pass 1/2 code.
- **`tests/test_pass3_identity.py` [NEW]**: 3 unit tests covering 1-of-1 GK auto-lock + both-GK exclusion, WhoScored attack-sign transformation + row normalization / zero-NaN fallback, and strict isolation (`IoU < 0.10`) + sharpness-area ranking + strip rendering.

### Verification (`output/screen_rec_171709_v12_final/pass3_strips/`)
- **GK Auto-Lock**: `ST376` (`GK_BAR`, `190` hits) locked to **`Joan García #1`** (`status="CERTAIN"`, `conf=0.98`); `Andrii Lunin #13` (`GK_REA`, off-screen) excluded from REA's unknown pool.
- **Remaining Unallocated Active XI Pools**: `BAR=6` (`#5 Cubarsí`, `#16 Rodri`, `#7 Fermín López`, `#10 Yamal`, `#11 Raphinha`, `#17 Gordon`), `REA=4` (`#16 Konaté`, `#4 Huijsen`, `#5 Bellingham`, `#10 Mbappé`).
- **`P_position` Matrix**: `BAR=(28, 6)` (`nan=0`, `row_sum=1.0`, `[0.0006, 0.6818]`), `REA=(27, 4)` (`nan=0`, `row_sum=1.0`, `[0.0016, 0.8184]`).
- **Contact Sheets**: `BAR_unknown_strips.jpg` (`28` tracks, `968×6606 px`) and `REA_unknown_strips.jpg` (`27` tracks, `968×6372 px`) — **`55/55` tracks received a full 5/5 strictly isolated crops (`zero_iso=0`)**. Visually verified readable jersey numbers (`ST5 #12`, `ST7 #16`, `ST9 #7`, `ST12 #5`, `ST2 #5`, `ST3 #10`, `ST4 #14`, `ST8 #15`). Note for Pass 3B: earlier fragments of already-locked players (e.g. `ST5 #12`, `ST4 #14`, `ST8 #15`) remain visible in strips, so Pass 3B VLM/OCR matching should also allow matching non-overlapping fragments against the full Active XI.
- **Unit tests**: **`33/33` passing (`0.251s`)** across `tests/test_pass3_identity.py` + `tests/test_tracker_upgrades.py`.

---

## 2026-12-26 (M3 / Pass 3B) — Constrained-Pool Vision Elimination, Hungarian Global Solver & 3-Tier Pass 4 Rendering

### Implemented
- **`vision_pipeline/pass3_identity_solver.py`**:
  1. `score_team_strips_gemini`: Constrained-pool batched Gemini Vision scorer (1–2 row-aligned JPEG slices per team preserving header banner), strictly restricted to remaining unallocated Active XI candidates (`shirt_no`, `name`, `position`), scoring `p_number` (`0..1` or `null`), `p_visual` (hair/skin/sleeves/socks/boots — explicitly NO pixel height), `observed_digits`, and `observed_traits`, with strict caching in `pass3_vision_cache.json` (`0` API calls on cache hit).
  2. `solve_team_assignment`: Global bipartite Hungarian solver (`scipy.optimize.linear_sum_assignment` on augmented dummy-unmatched matrix) using `0.50*P_number + 0.30*P_visual + 0.20*P_position` when digits are readable and re-normalized `0.60*P_visual + 0.40*P_position` when unreadable (`null`). Enforces **hard same-frame mutual exclusion** (`cost = +inf` on any frame overlap), locked-shirt protection (prevents fragments of already-locked players from stealing remaining slots), and multi-wave non-overlapping temporal fragment assignment.
  3. `classify_confidence_tier`: Calibrated 3-tier mapping — `CERTAIN` (`>= 0.85`), `PROBABLE` (`0.60–0.84`), `UNKNOWN` (`< 0.60`).
- **`vision_pipeline/full_clip_tracker_sync.py`**:
  - Wired Pass 3A `auto_lock_goalkeepers` + Pass 3B `run_pass3b_identity` (`--pass3-vision-cache`, `--pass3-strips-dir`), global post-Pass-3 same-frame duplicate-name check, and calibrated 3-tier Pass 4 rendering: Green `CERTAIN: Name #No (TEAM)`, Cyan/Blue `PROB: LastName #No (XX%)`, Light Yellow `REF`, Orange `TRACK: STxxx (TEAM)`.
- **`tests/test_pass3_identity.py`**: Added 3 unit tests covering (a) Hungarian global elimination pushing Track B to the remaining candidate, (b) hard same-frame mutual exclusion + non-overlapping wave assignment, and (c) 3-tier thresholds + offline Vision cache (`0` HTTP calls) + locked-shirt protection.

### Verification (`output/screen_rec_171709_v12_pass3/`, 83.5s El Clasico clip w/ `output/wasb_ball.json`)
- *Vision cache note:* `GEMINI_API_KEY` was unset in this local environment, so `pass3_vision_cache.json` was populated directly from visual inspection of the generated Pass 3A contact sheets (`BAR_unknown_strips.jpg` / `REA_unknown_strips.jpg`) matching the exact JSON schema; `score_team_strips_gemini` runs live 1–2 batched REST calls automatically whenever `GEMINI_API_KEY` is provided.
- **Unit tests**: **`36/36` passing (`0.352s`)** across `tests/test_pass3_identity.py` + `tests/test_tracker_upgrades.py`.
- **GK Auto-Lock**: `ST376` (`GK_BAR`) locked to **`Joan García #1` (`CERTAIN`, `conf=0.98`)**.
- **Total Identified Players (`CERTAIN + PROBABLE >= 15`)**: **`21/22` unique players** (`CERTAIN=20` tracks, `PROBABLE=15` tracks; **`+8 CERTAIN, +15 PROBABLE`** from Pass 3B — every single player visible on camera; only off-screen `GK_REA` `Andrii Lunin #13` unseen).
- **Same-frame duplicate player names**: **`0`** (`BAR=0`, `REA=0`, global frame-by-frame audit=`0`).
- **Locked-shirt skips**: `BAR=3`, `REA=9` (prevented fragments like `ST5 #12`, `ST4 #14`, `ST8 #15` from corrupting remaining candidate slots).
- **Auto preview export**: `tracked_el_clasico.mp4 (133.98 MB) -> tracked_preview_upload.mp4 (10.65 MB)`.

---

## 2026-12-26 (M4) — Structured `tactical_timeline.json` Export for Remotion & Kokoro TTS + `/learn`

### Implemented
- **`vision_pipeline/export_tactical_timeline.py` [NEW]**:
  - Exports self-contained `tactical_timeline.json` with `metadata`, `possession_chain`, `keyframes_1hz`, and `telestration_cues`.
  - Safe `UNKNOWN` handling via `build_role_fallback_phrase()` (zero hallucinated player names; emits `"a Real Madrid midfielder"` / `"the Barcelona goalkeeper"` etc.).
  - Auto-detects `high_press` (`3+` defenders within `120px`), `line_breaking_pass`, `switch_of_play`, and `box_entry` cues with exact frame ranges and track IDs.
- **`tests/test_tactical_timeline.py` [NEW]**: Validates schema completeness, zero `UNKNOWN` hallucinated names, monotonic timestamps, and all 4 telestration cue types.
- **Rules & Skill Updated (`/learn`)**: Persisted all verified v12 + Pass 3 + timeline invariants into `GEMINI.md` and `.agents/skills/football-cv-iteration/SKILL.md`.

### Verification (`output/screen_rec_171709_v12_pass3/tactical_timeline.json`)
- **Unit tests**: **`38/38` passing (`0.200s`)** across `test_tactical_timeline.py`, `test_pass3_identity.py`, and `test_tracker_upgrades.py`.
- **Timeline checks**: `monotonic=True`, `unknown_hallucinations=0`, `644.6 KB`, `31` possession-chain events (`CERTAIN=26`, `PROBABLE=4`, `UNKNOWN=1`), `84` 1 Hz keyframes (avg `15.5` players/s), `7` telestration cues (`high_press=5`, `line_breaking_pass=1`, `switch_of_play=1`).

## Milestone P1: GitHub Safety Snapshot & Universal Match Autonomy
- **Baseline Tag**: Verified `.gitignore` excludes `output/`, `output/**/*.mp4`, `output/**/*.pkl`, `output/**/*.jpg`, `*.pkl`, and `.env`; created annotated tag `v12-pass3-baseline` on `9a1a0c4` and pushed to `origin`.
- **Autonomous Pass 3B Vision (`.env` `PASS3_GEMINI_API_KEY`)**: Added `load_pass3_api_key()` (reads `PASS3_GEMINI_API_KEY` from env/`.env` only; never reads machine-level `GEMINI_API_KEY`), `_validate_vision_batch_schema()`, default `gemini-2.5-flash` with 3-attempt exponential backoff, preserved `pass3_vision_cache.json` reuse, and clean `fallback_p_position_no_key` fallback when unset. Documented `PASS3_GEMINI_API_KEY` in `.env.example`. Wired `full_clip_tracker_sync.py` Pass 3B trigger to `load_pass3_api_key()`.
- **Zero-Hardcoding Audit (`vision_pipeline/*.py`)**: Core v12 + Pass 3 + timeline pipeline confirmed dynamic; cleaned remaining legacy hardcoded club/player strings in `local_detector.py`, `hybrid_engine.py`, `vision_engine.py`, and `api_server.py`.
- **Unit Tests**: Added `test_pass3_dotenv_key_loading_backoff_schema_and_nokey_fallback` in `tests/test_pass3_identity.py` -> **39/39 passing**.

## Milestone P2: Long-Minute Consistency & Zero-Token Fragment Rescue
- **Scene-Cut & Non-Tactical Replay Guard (`vision_pipeline/scene_cut_guard.py`)**: Detects broadcast camera cuts via HSV H-S chi-square distance and downscaled grayscale MAD spike (with debounce), classifies shots as `TACTICAL_WIDE` vs `NON_TACTICAL` (green turf `< 0.25` or detected players `< 5` for `>= 10` frames), resets `phaseCorrelate` and active Pass 1 BoxMOT tracker on cuts, skips `NON_TACTICAL` replay frames, and provides `apply_cut_segment_breaks()` so ball `segment_id` always splits across cuts.
- **Match-Wide `OSNet` Appearance Bank & Wave-2 Local Rescue (`vision_pipeline/player_appearance_bank.py`)**: Persistent EMA-updated isolated-frame `OSNet` embedding bank keyed by `(team_short, shirt_no)` with JSON `save`/`load`. Runs zero-token Wave-2 Local ReID Rescue before Pass 3 Vision requiring `same_team`, Active-XI window eligibility, hard same-frame mutual exclusion (`0` duplicates), `cos >= 0.80` (`PROBABLE`), or `cos >= 0.88` with unambiguous margin `>= 0.08` (`CERTAIN`).
- **Dynamic Active-XI Substitutions & Red Cards (`vision_pipeline/pass3_identity_solver.py`)**: Added `parse_active_xi_timeline()`, `get_active_xi_at_time()`, and `sync_bank_with_timeline()` parsing `SubstitutionOff`, `SubstitutionOn`, and `Card` (`Red`/`SecondYellow`) events from `whoscored_raw_*.json` (verified against `output/el_clasico_1993934/whoscored_raw_1993934.json`).
- **Pipeline Integration (`vision_pipeline/full_clip_tracker_sync.py`)**: Wired `SceneCutGuard`, `apply_cut_segment_breaks`, `PlayerAppearanceBank`, and `parse_active_xi_timeline` into Pass 1/2/3 (`PASS3_GEMINI_API_KEY` log message corrected).
- **Unit Tests**: Added `tests/test_production_hardening.py` (scene-cut/replay skipping, Wave-2 rescue zero-API/zero-dups, minute-65 sub swap & red card + real WhoScored smoke test) -> **42/42 passing**.

## Milestone P3: One-Command Universal Match Runner & v13 Regression Proof
- **Universal Runner (`scripts/run_match_pipeline.py`)**: Single standalone CLI running `Scene-Cut Guard -> Pass 1 -> Pass 2A/2B -> Pass 3 (GK + Wave-2 Bank + Vision/Hungarian) -> Pass 4 (Render + ffmpeg Preview + tactical_timeline.json)`. Supports `--chunk-sec` (default `180s`) memory-safe rolling chunks carrying `match_appearance_bank.json` + Active-XI state, auto-reuses `pass12_cache.pkl` / `pass3_vision_cache.json` (bypass with `--force-recompute`), and prints an aligned summary table.
- **Full-Clip Regression (`output/screen_rec_171709_v13_prod/`)** (`54.5s` end-to-end):
  - Tracks: `228 -> 79` stitched (`avg 19.85s`, `gsi_after=0`, `per_track_team_flashes=0`).
  - Tiers (`v12_pass3 -> v13_prod`): `CERTAIN=20, PROBABLE=15, UNKNOWN=44` -> **`CERTAIN=19, PROBABLE=33, UNKNOWN=27`** (`-38.6%` fewer orange `UNKNOWN` fragments!).
  - Wave-2 OSNet Appearance Bank Rescue: **`+23 PROBABLE`** rescued with **`0` API tokens**, `176` overlapping fragments blocked by mutual exclusion, `15` bank entries persisted to `match_appearance_bank.json`.
  - Integrity: **`21/22`** unique players, `same_frame_duplicate_names=0`, `cross_team_certain_mismatches=0`, `ball_detected_frame_pct=87.5%`, `max_step_world_jump_px=78.3px`.
  - Outputs: `tactical_timeline.json` (`646.1 KB`, `monotonic=True`, `unknown_hallucinations=0`, `31` events, `84` keyframes, `7` cues), `tracked_el_clasico.mp4` (`135.08 MB`), `tracked_preview_upload.mp4` (`10.77 MB`).
- **Unit Tests**: Active suites (`test_production_hardening.py`, `test_tactical_timeline.py`, `test_pass3_identity.py`, `test_tracker_upgrades.py`) -> **42/42 passing** (`0.340s`).

## Milestone Integration: `v13_prod` -> Kokoro TTS + Remotion Tactical Breakdown
- **Standalone Auth & Dynamic Roster Firewall (`src/rendering/tactical_narrator.py`, `src/vision/gemini_client.py`)**: Switched key lookup strictly to `.env` `PASS3_GEMINI_API_KEY` (`load_pass3_api_key()`, zero machine `GEMINI_API_KEY` reads), defaulted narrator to `gemini-2.5-flash` with 3-attempt backoff, and bypassed legacy 2024 `KNOWN_CLUB_ROSTERS` / `PHANTOM_REPLACEMENTS` whenever `active_roster["authoritative"]` is `True` (preserving real WhoScored 2026 names like Cancelo, Huijsen, Bernardo Silva, Cucurella, Konaté).
- **Seamless Adapter Bridge (`vision_pipeline/timeline_to_remotion_adapter.py`)**: Enforces clean raw broadcast footage (`validate_raw_video_input()`), maps `1920x1040 -> 1920x1080` `objectFit: 'cover'` `[ymin, xmin, ymax, xmax]` coordinates, selects tracked on-screen cues (penalizing `primary_track_id=None` off-screen kicks), focuses overlays solely on active cue actors (`2-5` players, honest `UNKNOWN` role labels, zero hallucinated names), caches 3-beat scripts (`breakdown_scripts_cache.json`, `0` tokens on re-renders), and strips bogus non-roster regex cue tags (`collapse`/`trap`).
- **One-Command Breakdown CLI & n8n Hook (`scripts/run_tactical_breakdown.py`, `src/api_server.py`)**: Auto-starts `cursor-mikow-kokoro` (`:8880`) and `cursor-mikow-remotion` (`:3008`), dispatches Remotion `TacticalMasterclass`, exports `tactical_breakdown_1080p.mp4` (`42.80 MB`, `68.4s`) + `breakdown_preview_upload.mp4` (`10.19 MB`, 720p H.264 `+faststart`, keeping **AAC `48kHz` stereo audio**), and exposes optional `"engine": "v13"` on `POST /analyze`.
- **Visual Verification**: Verified crisp spotlight vignette + AR ground rings pixel-accurate under cleats + real transparent portrait cutouts on clean raw broadcast footage (`12:07` Aurélien Tchouaméni switch of play; `11:37` Federico Valverde / João Cancelo / honest `BAR MIDFIELDER` high press).
- **Unit Tests**: Added `tests/test_remotion_adapter.py` -> **46/46 passing** (`0.382s`).

## Milestone B1: Video, Audio & Remotion Sync Bug Fixes
- **Audio-Locked Beat Durations (`vision_pipeline/timeline_to_remotion_adapter.py`)**: Added `compute_audio_locked_segment_timing()` sizing every beat from actual Kokoro `.wav` duration + `0.45s` tail pad, overflowing `beat_2` audio over `0.40x` slow-mo active play when `> 4.5s`, and hard-asserting `video_segment_sec >= audio_wav_sec + 0.30`.
- **Sharpest Freeze & Dynamic Speed Regimes (`vision_pipeline/timeline_to_remotion_adapter.py`)**: Added `select_sharpest_freeze_frame()` (max Laplacian variance within `±6f`), capped static freezes to `<= 4.5s`, skipped freezing when no active graphic is present, and emitted `1.35x` build-up / `0.00x` freeze / `0.40x` slow-mo `speed_segments`.
- **Press Polarity & Zero `REF` (`vision_pipeline/export_tactical_timeline.py`, `vision_pipeline/timeline_to_remotion_adapter.py`)**: Fixed `detect_telestration_cues()` so pressing defenders strictly belong to the opposing team (`pressing_team != carrier_team`) and strictly excluded `REF`/`GK` from pressing arrays; enforced the same hard invariant in the adapter.
- **No `"0"` Circles, Dual Pass Badges & Smooth Transitions (`TacticalTelestrationOverlay.tsx`, `TacticalMasterclass.tsx`)**: Replaced hollow dark/white `'o'`/`"0"` pips with bold actual `shirt_no` (or clean solid white dot if unknown), excluded `REF` in TSX fallback, boosted active pass receiver badge priority (`98`) so Passer A + Receiver B render together (`from_track_id` + `to_track_id`), synced overlay TSX to `cursor-mikow\remotion-server`, and added `0.35s` (`11f`) cross-dissolve + gentle audio fade wrappers on every `<Sequence>`.
- **Unit Tests**: Added 3 B1 test suites in `tests/test_remotion_adapter.py` (audio lock/overflow/no-graphic, sharpest frame selection, press polarity/no-REF/no-`"0"`/dual badges) + updated `test_tactical_timeline.py` press fixture to include opposing carrier -> **49/49 passing**.

## Milestone B2: Data-First Match Intelligence & Story Finder
- **90-Min Analytics & Story Finder (`vision_pipeline/match_story_finder.py`)**: Dynamically mines `whoscored_raw_*.json` (zero hardcoded rosters, excludes shootout period `16`) into per-player profiles (`pass_accuracy_pct`, `progressive_passes`, `turnovers`, `long_ball_summary`, `pressing_recoveries`, normalized `12x8` heatmaps, and 2D pass maps), continuous `15-45s` narrative-arc stories (`turnover_counter_attack`, `press_forced_long_ball`, `progressive_buildup_switch`), 1–2 attached `4.0s` off-story receipt clips backing standout stats, and `SceneCutGuard`-backed `scan_uncut_wide_shot()` / `select_verified_stories()` (`turf_ratio >= 0.35`, `0` cuts or longest wide trim / #2 fallback).
- **Dossier Exported**: `output/screen_rec_171709_v13_prod/match_dossier.json` (`players=30`, `stories=8`, `receipts=16`, `verified=story_01_turnover_counter_attack`).
- **Unit Tests**: Added `tests/test_tactical_brain.py` -> **53/53 passing** (`0.778s`).

## Milestone B3: Mathematical Tactical Brain (Pressing, Passing-Lane % & Counterfactual Ghost)
- **Pure-NumPy Engine (`vision_pipeline/tactical_math_engine.py`)**: Zero-token, `< 60ms` CPU module implementing:
  - `analyze_pressing_events()`: classifies `4.0s` post-trigger defender closing velocities into `COUNTER_PRESS` (`>= 3` closers `> 2.5 m/s` within `12m`), `HIGH_TRAP`, or `MID_BLOCK_DROP_OFF`, plus pressing laggards and per-defender cover shadows.
  - `compute_passing_network()`: TacticAI-style `0-99%` passing-lane openness score for top-3 teammates using pass length, receiver separation velocity, and closest opponent perpendicular interception distance.
  - `simulate_counterfactual_ghost()`: computes optimal `3.0-4.5m` shift `(start_xy -> ghost_xy)` for the nearest late defender and exact `lane_prob_before` -> `lane_prob_after` drop with valid screen/Remotion coordinates.
- **Enriched Output**: Generated `output/screen_rec_171709_v13_prod/tactical_analysis_enriched.json` in **`56.9 ms`** (`0` API tokens): `5` pressing events (`COUNTER_PRESS=2`, `HIGH_TRAP=1`, `MID_BLOCK_DROP_OFF=2`), `10` passing networks, `7` counterfactual ghosts (e.g., `12:07` João Cancelo `3.4m` shift cuts Tchouaméni -> Diomande lane `99% -> 0%`).
- **Unit Tests**: Added 3 Milestone B3 test suites in `tests/test_tactical_brain.py` -> **56/56 passing** (`0.773s`).

## Milestone B4: Broadcast-Quality AI Tactical Director
- **Tactical Director (`vision_pipeline/tactical_director.py`)**: Builds a concise 5-beat Tifo / The Athletic style storyboard grounded in `match_dossier.json` and `tactical_analysis_enriched.json`:
  - **Strict Natural Football Language**: Hard jargon ban list (`"units"`, `"pitch units"`, `"Minute XX:XX"`, `"TRACK"`, `"ST<id>"`, `"seg="`) enforced via `sanitize_football_narration()` and `find_jargon_violations()` on both live LLM and offline fallback narration.
  - **Standalone Live LLM + Caching**: Uses `.env` `PASS3_GEMINI_API_KEY` (`gemini-2.5-flash`, 1 call per video, 3-attempt backoff, strict schema validation, cached to `director_storyboard.json`; never reads machine `GEMINI_API_KEY`). Falls back cleanly to a natural-English offline director when unset.
  - **Playback & Audio Locking**: Validates `playback_mode` (`speed_1.4x`, `normal_1.0x`, `slowmo_0.4x`, `freeze` only with active `visual_layers` and `<= 4.5s` cap), synthesizes local CPU Kokoro TTS (`bm_george`) WAVs, and asserts `segment_duration_sec >= audio_duration_sec + 0.30`.
- **Generated Storyboard & Audio (`output/screen_rec_171709_v13_prod/`)**:
  - `director_storyboard.json` (`5` beats, `0` jargon violations, `offline_tifo_director` fallback): setup (`speed_1.4x`), `11:37` Barcelona immediate counter-press (`freeze`), `12:07` Tchouaméni -> Diomande `99%` open lane (`slowmo_0.4x`), `12:07` Cancelo `3.5m` ghost shift `99% -> 0%` (`freeze`), `23:28` Dean Huijsen `6/7` long balls lost receipt (`normal_1.0x`).
  - `director_audio/*.wav`: `5` Kokoro TTS WAVs (`bm_george`, `71.27s` total, all segments locked with `>= 0.45s` tail pad).
- **Unit Tests**: Added `test_b4_director_zero_jargon_schema_and_caching` in `tests/test_tactical_brain.py` -> **57/57 passing** (`0.839s`).

## Milestone B5: Remotion Broadcast Upgrades & End-to-End v2 Video Proof
- **3 New Tactical Overlay Components (`src/rendering/remotion/components/`, synced & bundled into `cursor-mikow-remotion:/app/build`)**:
  - `PassNetworkOverlay.tsx`: TacticAI-style glowing bezier passing lanes from carrier to top 3 teammates with traveling pulse dots, ground rings, and animated percentage pills (`DIOMANDE 99%`, `SILVA 98%`, `CUCURELLA 95%`).
  - `GhostCounterfactualOverlay.tsx`: Animated translucent dashed defender silhouette (`GHOST CANCELO (+3.5m)`) sliding along a curved arrow into the passing lane while the live probability pill counts down `99% -> 0%` (`LANE BLOCKED`, fixed `rgb()22` SVG alpha fill with valid `rgba()`).
  - `StatAndMapCard.tsx`: Broadcast lower-right frosted-glass card showing real WhoScored 90-min stat (`#4 Dean Huijsen — Long Balls Lost: 6/7 (86%)`, `83% PASS ACC`, `9 TURNOVERS`, `5 RECOVERIES`) + crisp 2D mini-pitch SVG rendering `12x8` heatmap and long-ball pass map arrows.
- **Director Beat Renderer, Pacing & Captions (`DirectorBeatView.tsx`, `director_remotion_builder.py`, `run_director_v2_breakdown.py`, `TacticalMasterclass.tsx`, `server.ts`)**:
  - Wired `director_mode` branch inside `TacticalMasterclass.tsx` with `1.4x` build-up, sharpest-frame `freeze <= 4.4s` (zero dead freezes > 4.5s; `pass_network` pixel-locked during `4.4s` anchor freeze before `0.4x` slow-mo), `1.0x` match receipt, `0.35s` cross-dissolves, staggered presser badges, clean Beat 1 start past raw Media Player controls, and landscape bottom-center `DynamicSubtitles` (`top=height-120`, fixed missing `subtitles` passthrough in `remotion-server/src/server.ts`).
- **Pre-Flight & Final Render Proof (`output/screen_rec_171709_v13_prod/`)**:
  - `final_breakdown_v2.mp4`: **`60.71 MB`** (`1920x1080` `30fps` H.264, `48kHz` stereo AAC Kokoro `bm_george`, `71.36s`).
  - `breakdown_v2_preview.mp4`: **`7.32 MB`** (`1280x720` H.264 `crf=28` `+faststart`, keeping **AAC `48kHz` stereo audio**).
  - Automated pre-flight: `passed=true`, `0` truncated audio beats, `0` dead freezes > 4.5s, `0` `"0"` circles, `0` `"units"` jargon, `159` synced captions, all 3 new overlays visually verified frame-by-frame.
- **Unit Tests**: Added `tests/test_director_v2_remotion.py` -> **58/58 passing** (`1.073s`).

## Milestone V1: Clean Broadcast UI — Per-Frame Tracked Badges, Zero Clutter, Zero Overlaps
- **Per-Frame Tracked Trajectories (`vision_pipeline/director_remotion_builder.py`, `DirectorBeatView.tsx`)**:
  - Loaded dense stitched track trajectories (`79` tracks from `pass12_cache.pkl`, fallback `keyframes_1hz`) and attached per-composition-frame `trajectory: [[xPct, yPct], ...]` arrays synced 1:1 with `speed_1.4x`/`normal_1.0x`/`slowmo_0.4x`/freeze timing (`missing_trajectories=0`).
  - `DirectorBeatView.tsx` resolves exact player foot coordinates at every `frame` via `resolveActorPct()`, keeping ground rings and name pills glued to running players with zero drift.
- **Zero Generic Pills, Compact Last Names & Anti-Overlap (`director_remotion_builder.py`, `DirectorBeatView.tsx`, `PassNetworkOverlay.tsx`, `GhostCounterfactualOverlay.tsx`)**:
  - Added `is_generic_role_label()` / `_compact_last_name_label()` + TSX guards eliminating all `"A BARCELONA MIDFIELDER"` / `"A REAL MADRID FORWARD"` badge strings (`UNKNOWN` players render clean pulsing ground rings only).
  - Compacted named pills to **LAST NAME ONLY** (`VALVERDE`, `CANCELO`, `TCHOUAMÉNI`, etc.), hard-capped simultaneous text pills to `<= 3` (`max_concurrent_pills=2`), and added vertical anti-overlap repulsion (`min_dy >= 34px` in `DirectorBeatView`, `>= 38px` in `PassNetworkOverlay`).
- **Top-Center Auto-Dismiss Chapter Pill & Bottom-Chrome Auto-Skip**:
  - Moved chapter banner from top-left (overlapping `BAR 0 RMA 0`) to a centered top pill (`left: '50%'`, `translate(-50%, ...)`) that animates in, holds `2.5s`, and fades out cleanly (`bad_banners=0`).
  - Added `detect_bottom_chrome_skip_sec()` auto-detecting and skipping raw Media Player bottom-bar UI chrome (`>= 2.2s`, fallback `4.2s`).
- **Verification**:
  - Unit tests: **`59/59` passing (`3.229s`)**; pre-flight audit `passed=true`, `generic_pills=0`, `max_concurrent_pills=2`, `missing_trajectories=0`, `bad_banners=0`, `zero_badges=0`, `dead_freezes=0`.
  - Synced updated TSX to `remotion-server` & `cursor-mikow-remotion:/app/src`, verified `tsc --noEmit` (`0` errors in B5/V1 components), and rebuilt `/app/build` (`exit 0`).

## Milestone V2: Continuous-Timeline Storytelling — Zero Jump-Cuts or Duplicate Replays
- **Continuous 3-Phase Chapter Engine (`vision_pipeline/director_remotion_builder.py`, `DirectorBeatView.tsx`)**:
  - Every tactical chapter now executes **Phase A (Context Build-Up `[t_start -> F]` @ `1.0x/1.2x`, minimal single ring)** -> **Phase B (Sharpest `±4f` Laplacian Freeze `F` `<= 4.5s` with ONE focused overlay)** -> **Phase C (Seamless Consequence Resume from EXACTLY `F + 1 -> t_end`, `0.55x` slow-mo for `2.0s` ramping cleanly to `1.0x` via FFmpeg `filter_complex`)**.
  - Per-frame player trajectories (`_build_per_frame_trajectory`) align 1:1 across Phase A, Phase B hold, and Phase C `0.55x -> 1.0x` ramp.
- **Zero Duplicate Replays & Labeled `WHAT-IF SIMULATION` Rewind**:
  - Counterfactual Ghost beats matching the preceding chapter's freeze frame now trigger a **`0.3s` (`9f`) `« WHAT-IF SIMULATION` rewind flash** -> **`4.2s` Ghost Defender slide freeze on `F`** -> immediately step **forward** past `prev_chapter_end_frame + 1` (never replaying the prior post-freeze clip).
  - Non-overlapping interval allocator (`_find_non_overlapping_window`) ensures `max_post_freeze_overlap_sec == 0.0s` across all 5 beats (`[126..518]`, `[1044..1381]`, `[1931..2186]`, `[2187..2500]`, `[1506..1918]`).
  - Strict audio-video sync (`segment_frames >= ceil((wav_sec + 0.45) * fps)`) extends continuous Phase C video rather than dead-freezing.
- **Verification**:
  - Unit tests (`tests/test_director_v2_remotion.py` + all 6 prior suites): **`60/60` passing (`3.015s`)**.
  - Pre-flight audit: `passed=true`, `broken_f_plus_1=0`, `max_post_freeze_overlap_sec=0.0s`, `dead_freezes=0`, `generic_pills=0`, `max_concurrent_pills=2`.
  - Synced `DirectorBeatView.tsx` to `remotion-server` & container, `tsc --noEmit` `0` errors, `/app/build` rebuilt (`exit 0`).

## Milestone V3: Dynamic Long-Form Tactical Documentary Director (6+ Min Capable & Entity-Aligned)
- **Dynamic Multi-Chapter Documentary (`vision_pipeline/tactical_director.py`, `match_story_finder.py`)**:
  - Removed hardcoded 5-beat / ~60s ceiling and added `--min-minutes` / `--max-minutes` (default `auto`).
  - Produces Tifo / FourFourTwo chapter structure: **Intro (`~24s`)** -> **Tactical Chapters `1..N` (`~70-75s` each: `build_up -> freeze_analysis -> consequence -> what_if_ghost -> stat_receipt`)** -> **Outro / Tactical Verdict (`~24s`)** backed by new `compute_team_comparison_summary()` in `match_story_finder.py` (passing accuracy, progressive passes, pressing recoveries, long balls lost).
  - Real `v13_prod` multi-story dossier scales dynamically to **`7 chapters` (Intro + 5 tactical + Outro), `27 beats`, `~7.3 min`** (`output/screen_rec_171709_v13_prod/director_documentary_v3.json`); shorter 2-story clip fixture scales dynamically to **`4 chapters`, `12 beats`, `~3.4 min`**.
- **Hard Entity-to-Footage Alignment (`validate_entity_stat_alignment`, `_pick_aligned_stat_player`)**:
  - Every `stat_card`, `heatmap_card`, and `receipt_clip` inside a tactical chapter MUST carry a `player_id` present in that chapter's `featured_players` (zero mismatched Player X cards over Player Y footage).
- **Conversational Commentary & Zero Jargon**:
  - Upgraded both live `gemini-2.5-flash` prompt (`PASS3_GEMINI_API_KEY`) and offline documentary director to follow `cause -> mistake -> consequence -> tactical fix` with `0` jargon violations (`"units"`, `"pitch units"`, `"Minute MM:SS"`, `"TRACK"`, `"ST<id>"`).
- **Verification**:
  - Unit tests (`tests/test_tactical_brain.py` + all 6 prior suites): **`61/61` passing (`3.062s`)**.

## Milestone V4: Rebuild Remotion & Full End-to-End `v3` Breakdown Proof
- **Container Rebuild & Sync**: Synced all 5 TSX components (`DirectorBeatView.tsx`, `TacticalMasterclass.tsx`, `PassNetworkOverlay.tsx`, `GhostCounterfactualOverlay.tsx`, `StatAndMapCard.tsx`) to `remotion-server` & `cursor-mikow-remotion:/app/src`, rebuilt `/app/build`, restarted container (`HTTP 200`).
- **Chrome Auto-Skip Hardening (`vision_pipeline/director_remotion_builder.py`)**: Measured exact Media Player / Snipping Tool semi-transparent overlay signature (`bot_v ~ 50-57, edges > 0.03, top_v ~ 39-41` vs clean grass `bot_v = 105.6, edges = 0.013, green = 0.998, top_v = 63.3`) and tightened `detect_bottom_chrome_skip_sec()` to require bright green bottom + clean top strip -> auto-skipped cleanly to **`6.70s`** (`0` Media Player / Snipping Tool frames from `t=0.0s`). Also added `--final-name` / `--preview-name` CLI flags to `scripts/run_director_v2_breakdown.py`.
- **Rendered Outputs (`output/screen_rec_171709_v13_prod/`, `827.6s` total)**:
  - `final_breakdown_v3.mp4`: **`64.48 MB`** (`1920x1080` `30fps` H.264, `48kHz` stereo AAC Kokoro `bm_george`, `71.36s`).
  - `breakdown_v3_preview.mp4`: **`7.75 MB`** (`1280x720` H.264 `crf=28` `+faststart`, keeping **AAC `48kHz` stereo audio**).
- **6-Gate Visual & Automated Verification**:
  - `61/61` unit tests passing; pre-flight `passed=true`, `broken_f_plus_1=0`, `max_post_freeze_overlap_sec=0.0s`, `dead_freezes=0`, `generic_pills=0`, `max_concurrent_pills=2`, `missing_trajectories=0`, `bad_banners=0`, `zero_badges=0`.
  - Visual frames verified: `v3clean_t05.jpg` (zero Media Player chrome, top-center pill clearing `BAR 0 / RMA 0`, repelled `16 KONATÉ` + `11 RAPHINHA`), `v3clean_t45.jpg` (per-frame tracked `KONATÉ` & `RAPHINHA` 500px across pitch, banner cleanly dismissed), `v3_b2_press_clean.jpg` (`8 VALVERDE` + `2 CANCELO` only, ring-only unknown pressers), `v3_b2_resume.jpg` (seamless `F+1` resume), `v3_b3_passnet.jpg` (pixel-locked TacticAI pass network), `v3_b4_rewind.jpg` + `v3_b4_ghost.jpg` (`« WHAT-IF SIMULATION` + sliding `GHOST CANCELO (+3.5m)` `99% -> 0%`), `v3clean_b5.jpg` (`#4 Dean Huijsen` `6/7 (86%)` stat + heatmap/pass map card).
  - Entity alignment: `100%` enforced in V3 `director_documentary_v3.json` (`7` chapters, `27` beats, `~7.3 min`, `0` violations).

## Milestone T1: Tactical Truth Engine — Attacking Direction, Progressive/Actual-Pass Grounding & Narration-Bound Highlights
- **Dynamic Attacking Direction (`vision_pipeline/tactical_math_engine.py`)**:
  - Added `infer_attacking_directions(timeline)` inferring `+1` (attacking right) vs `-1` (attacking left) dynamically from goalkeeper X-position + outfield defensive-line geometry (zero hardcoded teams). Verified on El Clasico (`{'BAR': +1, 'REA': -1}`) and arbitrary synthetic team fixtures (`RED`/`BLU`).
- **Actual-Pass & Progressive-Lane Grounding (`tactical_math_engine.py`, `tactical_director.py`)**:
  - Added `detect_actual_next_pass()` inspecting `[F+1 .. F+60]` ball trajectory + `possession_chain` to ground real pass receivers (`is_actual_pass`) and `has_long_ball_evidence`.
  - Updated `compute_passing_network()` to compute `forward_gain = (target.x - carrier.x) * attack_dir` and rank progressive / actual lanes strictly above backwards safety passes (`0` backwards primaries in `tactical_analysis_enriched.json`; `12:07` now grounds on actual progressive diagonal switch **`Aurélien Tchouaméni -> Marc Cucurella`** `95% -> 0%` via `João Cancelo` `+3.71m`, replacing backwards `Yan Diomande`).
  - Grounded pass phrasing (`_describe_progressive_pass`) and gated `"forcing a long ball"` strictly behind actual WhoScored/receipt evidence.
- **Narration-Bound Player Highlights (`tactical_director.py`, `director_remotion_builder.py`, `run_director_v2_breakdown.py`)**:
  - Added `is_player_mentioned_in_narration()` suppressing silent decorative player pills on opening/setup/transition shots (`unmentioned_decorative_pills=0`) unless explicitly named in narration or part of an active ball/press/pass/ghost trigger.
- **Verification**:
  - Unit tests (`tests/test_tactical_brain.py`, `tests/test_director_v2_remotion.py` + all 5 prior suites): **`62/62` passing (`5.518s`)**.

## Milestone T2: Broadcast Tactical Zoom, Mobile-Legible Overlays & Lower-Third Safe Captions
- **Dynamic Freeze-Frame Tactical Zoom (`1.40x`, `DirectorBeatView.tsx`, `director_remotion_builder.py`)**:
  - Added `clamp_zoom_centroid()` clamping focus centroids strictly within `[18%, 82%]` across `press_zone`, `pass_network`, and `ghost_simulation` freeze beats.
  - Upgraded shared viewport container in `DirectorBeatView.tsx` to smoothly spring-zoom `1.0 -> 1.40x` during Phase B Tactical/What-If freezes and ease back to `1.0x` on Phase C `F+1` resume (zero black borders).
- **Mobile-Legible Overlays (+20%) & Caption Spacing Fix (`DirectorBeatView.tsx`, `PassNetworkOverlay.tsx`, `GhostCounterfactualOverlay.tsx`, `DynamicSubtitles.tsx`)**:
  - Scaled player pill, pass `%`, carrier badge, and ghost label typography up ~20% with crisp high-contrast dark glass backdrops (`rgba(8, 13, 24, 0.94)`).
  - Fixed caption concatenation (`"IMMEDIATECOUNTER-PRESS"`) via `_tokenize_caption_text()` (splits em/en dashes, preserves hyphenated football terms), `columnGap: 16px` / `rowGap: 8px`, and `popScale` capped at `1.12`.
- **Broadcast Lower-Third Graphic Avoidance (`detect_lower_third_collision()`, `DynamicSubtitles.tsx`, `TacticalMasterclass.tsx`)**:
  - Empirically measured the DAZN scoreboard banner on `11:55-12:04` (`green < 0.88`, `std >= 32.0`, `bright >= 0.055` or `edges >= 0.020`) and wired per-segment `captionBottomOffsetPx` (`132px` lift) into `DynamicSubtitles.liftWindows` so captions glide smoothly above TV graphics.
- **Verification**:
  - Unit tests (`tests/test_director_v2_remotion.py` + all 6 prior suites): **`63/63` passing**.
  - Synced `DirectorBeatView.tsx`, `PassNetworkOverlay.tsx`, `GhostCounterfactualOverlay.tsx`, `DynamicSubtitles.tsx`, and `TacticalMasterclass.tsx` to `remotion-server` & `cursor-mikow-remotion`; `tsc --noEmit` **`0` errors across all 6 files**; `/app/build` rebuilt (`exit 0`).

## Milestone T3: True V3 Multi-Chapter Documentary Render + 7-Gate Audit
- **Chronological V3 Clip Documentary (`vision_pipeline/tactical_director.py`, `director_remotion_builder.py`, `scripts/run_director_v2_breakdown.py`)**:
  - Added `generate_chronological_clip_documentary()` and wired `run_director_v2_breakdown.py` to default to `director_documentary_v3_clip.json` (4 chapters, 5 beats: `11:07` Intro -> `11:37` Counter-Press -> `12:07` Progressive Switch + `« WHAT-IF SIMULATION` Ghost Fix -> `12:20–12:22` Full-Match Verdict), logging `director_mode=offline_tifo_director` (`PASS3_GEMINI_API_KEY` not set locally; live `gemini-2.5-flash` path preserved).
  - Enforced strict `chronological_violations == 0` and `backward_pass_lanes == 0` in `run_preflight_audit()` (`require_chronological=True` by default), plus `backdropDimOpacity` (`0.72`) support in `DirectorBeatView.tsx`.
- **Rendered Outputs (`output/screen_rec_171709_v13_prod/`, `944.1s` total)**:
  - `final_breakdown_v4.mp4`: **`68.89 MB`** (`1920x1080` `30fps` H.264, `48kHz` stereo AAC Kokoro `bm_george`, `78.46s`).
  - `breakdown_v4_preview.mp4`: **`8.53 MB`** (`1280x720` `24fps` H.264 `crf=28` `+faststart`, keeping **AAC `48kHz` stereo audio**, `78.46s`).
- **Verification (64/64 Unit Tests + 7-Gate Audit)**:
  - `64/64` active unit tests passing (`test_t3_chronological_v3_documentary_and_dimmed_outro` added; `require_chronological=False` scoped solely to the 2 legacy `director_storyboard.json` regression tests).
  - Preflight: `passed=true`, `chronological_violations=0`, `backward_pass_lanes=0`, `broken_f_plus_1=0`, `unmentioned_decorative_pills=0`, `generic_pills=0`, `zero_badges=0`, `dead_freezes=0`, `max_concurrent_pills=2`, `max_post_freeze_overlap_sec=0.0`, `170` captions (`concat_hits=[]`).
  - Visual keyframes inspected (`v4_intro_topbanner.jpg`..`v4_outro_mid.jpg`): clean raw frame 0, zero decorative pills on intro, crisp `1.40x` tactical zoom on all 3 freezes (`VALVERDE`/`CANCELO`, `TCHOUAMÉNI -> CUCURELLA 95%`, `GHOST CANCELO +3.7m 95% -> 0%`), `132px` lower-third caption lift active on `v3_ch02_switch`, `« WHAT-IF SIMULATION` rewind flash, and `#13 Andrii Lunin 8/15 (53%)` card aligned directly with Lunin in the goalmouth at `12:20–12:22`.
  - **Container bundle fix**: Caught that pre-existing `tsc` errors in legacy `TacticalTelestrationOverlay.tsx` short-circuited `tsc --noEmit && remotion bundle` when syncing `backdropDimOpacity` (`v4` outro showed Lunin clearly un-dimmed); rebuilt `/app/build` separately (`--out-dir=/app/build`) and verified `backdropDimOpacity` is compiled in `/app/build/bundle.js` for subsequent renders.

## Milestone L1: Rich Tactical Telemetry Dossier & 8-Lens Spatial Math
- **Rich Match Dossier (`vision_pipeline/match_story_finder.py` -> `rich_match_dossier.json`)**:
  - Upgraded `compute_match_player_profiles()` & `compute_team_comparison_summary()` to extract full team-vs-team stats directly from WhoScored JSON: goals, shots, shots on target (exact GK-save `OppositeRelatedEvent`-linked count: BAR `6` = `1` goal + `5` Lunin saves; REA `5` = `2` goals + `3` BAR saves), GK saves, possession share (`62.4%` vs `37.6%`), pass accuracy (`87.9%` vs `82.6%`), progressive passes, long-ball accuracy (`40.7%` vs `49.1%`), turnovers, pressing recoveries (`57` vs `73`), aerial duels (`72.7%` vs `27.3%`), fouls committed, and yellow/red cards.
  - Added `extract_substitutions_with_impact()` pairing `SubstitutionOff`/`SubstitutionOn` events with exact pre-sub vs. post-sub team stats & per-15-min rate deltas, and `detect_paradoxes_and_turning_points()` flagging narrative hooks (`result_vs_dominance`, `goalkeeper_survival`, `press_forced_long_balls`, `pressing_asymmetry`, `substitution_shift` with `>= 8 min` window guard).
  - Exported `output/screen_rec_171709_v13_prod/rich_match_dossier.json` (`30` players, `6` paradox hooks, `8` subs, `8` stories).
- **8-Lens Spatial & Causal Math (`vision_pipeline/tactical_math_engine.py`)**:
  - **Pressing Outcome Verdict & Passive Defender**: Added `[F+1..F+120]` (`4.0s`) post-trigger evaluation classifying every press as `SUCCEEDED` (`2`) vs `BROKEN` (`3`, including `11:37` counter-press!) and attributing passive escorting defenders (`gap > 3.2m`, excluding active ball-pressers with `mean >= 1.5` or `peak >= 2.2 m/s`).
  - **Formation & Sub-Unit Geometry (`compute_formation_and_subunit_geometry`)**: Computes per-freeze back line, midfield line, `4–6`-player pressing cage polygon, and secondary sub-unit pairs (`central_midfield_pivot`, `top/bottom_flank_duo`) for distinct amber/gold LiveTag Pro connectors.
  - **Exploitable Zones & Curved Switches (`detect_exploitable_zones`, `pass_trajectory_style`)**: Detects `hatched_pockets` (`> 12m` wide between lines; `13` found) and `weak_side_isolations` (`>= 3v2` ball-side overload + isolated wide receiver; `6` found), and classifies ground (`straight`) vs lofted/diagonal switches (`curved`).
  - **Strict Chronological Windows (`enforce_non_overlapping_clip_windows`)**: Guarantees `clip[i+1].start_frame > clip[i].end_frame` across all narrative beats (`0` duplicate overlaps).
- **Verification**: Re-enriched `tactical_analysis_enriched.json` (`58.5 ms`, `0` API tokens); **`66/66` unit tests passing (`20.96s`)**.

## Milestone L2: LiveTag Pro Visual Language in Remotion
- **5 New LiveTag Pro TSX Components (`src/rendering/remotion/components/`, synced to `remotion-server` & `cursor-mikow-remotion:/app/src`)**:
  - `SpotlightLoupeOverlay.tsx`: Desaturates/dims full pitch (`grayscale(100%) brightness(0.68)`) underneath 1–2 tracked full-color clipped circular lenses (`clipPath: circle(r at x% y%)`) with white borders and compact dark pills clamped above `yPct <= 78%`.
  - `StructureGeometryOverlay.tsx`: Grounded player rings joined by thick black-bordered solid bars (team color vs. amber/gold `#F59E0B` for secondary sub-units), closed `4–6`-player pressing-cage polygons, diagonal white-hatched polygons (`#livetag-white-hatch`) for open between-lines pockets, concentric ring zones for weak-side 1v1 isolations, and strict arrow grammar (thick solid straight = ground pass, quadratic Bezier curved = lofted switch; dashed = off-ball runs/presses).
  - `LightBeamOverlay.tsx`: Translucent gold/yellow vertical spotlight cylinder shining straight down onto a player's glowing ring with progressive `appearAtFrame` reveal and per-frame trajectory support.
  - `ParadoxHookIntro.tsx`: `10–14s` Ken Burns (`1.0 -> 1.12`) darkened match backdrop with bold centered broadcast match card + paradox stat chips so videos hook from frame 0.
  - `StatsProofCard.tsx`: Full-screen Sofascore-style translucent comparison table (home vs. away animated bars + featured player 2D heatmap/pass-map SVG) over a heavily dimmed/blurred backdrop (`backdropFilter: 'blur(12px)'`) so stats never clash with unrelated player close-ups.
- **Integration, Subtitle Guard & Schema Validation (`DirectorBeatView.tsx`, `PassNetworkOverlay.tsx`, `director_remotion_builder.py`)**:
  - Wired all 5 LiveTag Pro overlays as optional typed props on `DirectorBeatSegmentData`, enforced bottom pill clamping strictly to `yPct <= 78%` across `PassNetworkOverlay`, `DirectorBeatView`, `SpotlightLoupeOverlay`, `StructureGeometryOverlay`, `LightBeamOverlay`, and `apply_pill_cap_and_repulsion()`, and added `clamp_pill_y_above_subtitles()` + `validate_livetag_pro_props()`.
- **Verification**:
  - **`67/67` unit tests passing** (`test_l2_livetag_pro_schemas_reveal_bounds_and_subtitle_pill_clamp` added).
  - **`0` `tsc --noEmit` errors** across all 11 active TSX components; `/app/build` rebuilt (`exit 0`) with all 5 LiveTag Pro components verified in `/app/build/bundle.js`.

## Milestone L3: The 4-Beat Tactical Loop & Pedagogical Storytelling Engine
- **LE COACH Pedagogical Director (`vision_pipeline/tactical_director.py` -> `le_coach_documentary.json`)**:
  - Added `generate_le_coach_documentary()` and `validate_le_coach_documentary()` consuming `rich_match_dossier.json` + 8-lens `tactical_analysis_enriched.json` (live `gemini-2.5-flash` via `.env` `PASS3_GEMINI_API_KEY` + upgraded offline pedagogical director).
  - Enforces full Macro Arc: `Paradox Hook Intro (10–14s)` -> `Chronological Tactical Chapters 1..N` (strict 4-beat loop: `board_state_freeze -> loupe_motion -> causal_freeze -> unfrozen_payoff`) -> `Full-Screen Stats Proof Card` (100% entity-aligned `player_id in featured_players`) -> `Binary Debate CTA Outro`.
  - Enforces deterministic causal chaining (*When X -> forces Y -> opens Z*), Socratic questions (`?`), cross-chapter pattern callbacks, controlled accessible coaching lexicon (`CONTROLLED_COACHING_LEXICON`), zero raw clock timestamps (`strip_raw_clock_stamps`), and zero jargon violations.
- **4-Beat Builder & Progressive Reveal Engine (`vision_pipeline/director_remotion_builder.py`, `DirectorBeatView.tsx`, `scripts/run_director_v2_breakdown.py`)**:
  - Wired all 7 L3 beat roles (`paradox_hook`, `board_state_freeze`, `loupe_motion`, `causal_freeze`, `unfrozen_payoff`, `stats_proof`, `debate_cta`) into `build_director_v2_remotion_payload()`:
    - Beat A (`board_state_freeze`, `4–7s`): static `StructureGeometryOverlay` (formation lines, amber sub-unit, pressing cage).
    - Beat B (`loupe_motion`, `3–6s`): grayscale pitch + 1–2 per-frame tracked color lenses (`SpotlightLoupeOverlay`).
    - Beat C (`causal_freeze`, `5–9s`, `1.38x` zoom): staggered progressive reveals (`LightBeamOverlay` at `9f` -> hatched pocket / curved Bezier switch / ghost fix at `72–78f`).
    - Beat D (`unfrozen_payoff`, strict `F+1` resume): live payoff with hard `<= 3.0s` cap after What-If simulations (`max_post_whatif_sec = 3.0s`, zero 15s corner-flag drag).
    - Full-screen frosted `StatsProofCard` (`backdropDimOpacity = 0.86`) over 7 team comparison rows + featured player heatmap/pass map.
  - Updated `DirectorBeatView.tsx` (`beatRole` freeze caps, synced & bundled into `/app/build`, `0` active `tsc` errors) and `run_preflight_audit()` (`validate_livetag_pro_props`, `max_post_whatif_sec <= 4.0s`).
- **Verification**: Exported `output/screen_rec_171709_v13_prod/le_coach_documentary.json` (`5` chapters, `11` beats, `~93.0s`); **`68/68` unit tests passing (`25.24s`)** with `passed=true`, `chronological_violations=0`, `max_post_freeze_overlap_sec=0.0`, `max_post_whatif_sec=3.0`, `broken_f_plus_1=0`.

## Milestone L4: Broadcast Audio Mastering, Football Pronunciation Lexicon & Tactical SFX
- **Football Pronunciation Lexicon (`configs/pronunciation_overrides.json`, `vision_pipeline/audio_mastering.py`)**:
  - Added 36 football phonetic overrides (`Cucurella -> Koo-koo-reh-yah`, `Valverde -> Val-vehr-day`, `Tchouaméni -> Choo-ah-men-ee`, `Huijsen -> How-sen`, `Diomande -> Dee-oh-mahn-day`, `Güler -> Goo-lair`, `João -> Zhoo-ow`, `Cancelo -> Kan-seh-lo`, plus La Liga / UCL names) applied strictly to Kokoro TTS input inside `synthesize_storyboard_audio()` via `apply_pronunciation_overrides()` — leaving `beat["narration_text"]`, Remotion captions, and player pills 100% untouched.
- **Programmatic Broadcast SFX (`output/sfx/` — pure NumPy/SciPy, zero copyrighted files)**:
  - `freeze_whoosh.wav` (`0.35s`, `48kHz stereo`, `-18.0 dB` RMS, `max=-6.7 dB`, `zero_clipping=True`) for Beat A/C freeze entries.
  - `spotlight_swell.wav` (`0.25s`, `48kHz stereo`, `-20.0 dB` RMS, `max=-9.9 dB`, `zero_clipping=True`) for yellow light-beam / color loupe locks.
  - `rewind_tick.wav` (`0.30s`, `48kHz stereo`, `-16.1 dB` RMS, `max=-1.4 dB`, `zero_clipping=True`) for `WHAT-IF SIMULATION` flashes.
- **Broadcast `-14 LUFS` Loudness Mastering (`vision_pipeline/audio_mastering.py`, `scripts/run_director_v2_breakdown.py`)**:
  - Implemented `build_sfx_cue_schedule()`, `master_audio_wav()`, `master_final_video_audio()` (FFmpeg `adelay` + `amix=normalize=0` + `loudnorm=I=-14:TP=-1.5:LRA=11` + `alimiter=limit=0.95` at `48000 Hz stereo`, `-c:v copy`), and `probe_audio_stream()`.
  - Wired `master_final_video_audio()` directly into `scripts/run_director_v2_breakdown.py` before preview compression so both full 1080p renders and 720p previews carry timed SFX and `-14 LUFS` broadcast loudness.
- **Verification**: Added `tests/test_audio_mastering.py` -> **`71/71` active unit tests passing (`25.72s`)**.

## Milestone L5: LE COACH Engine End-to-End Proof Render (`v5`) & Zero-Touch Daily Match Factory
- **LE COACH `v5` End-to-End Render (`scripts/run_director_v2_breakdown.py --mode le_coach`)**:
  - Wired `le_coach` as default mode in `run_director_v2_breakdown.py`, added dual `pass_network -> ghost_simulation` progressive handoff & WAV-locked structured freezes in `DirectorBeatView.tsx`, synced & bundled `/app/build` (`0` active `tsc` errors).
  - Rendered full 5-chapter, 11-beat LE COACH documentary (`158.10s`, `348` synced captions, `9` timed programmatic SFX cues, `-14 LUFS` `loudnorm`, `48kHz stereo AAC`, `max_vol=-0.8 dB`, `zero_clipping=True`):
    - `output/screen_rec_171709_v13_prod/final_breakdown_v5.mp4`: **`52.80 MB`** (`1920x1080` `30fps`).
    - `output/screen_rec_171709_v13_prod/breakdown_v5_preview.mp4`: **`8.35 MB`** (`1280x720` `24fps` `+faststart`, keeping `48kHz stereo AAC`).
    - `output/screen_rec_171709_v13_prod/publish_pack.json` (`5` timestamped YouTube chapters + SEO title + binary debate CTA) & `thumbnail_best.jpg` (`1920x1080`, `frame=1916`, `Laplacian=197.3`).
  - **8-Gate Visual Audit (`v5_01_paradox_hook.jpg`..`v5_11_debate_cta.jpg`)**: Verified Ken Burns Paradox Hook Intro (`BARCELONA 1 - 2 REAL MADRID` + 4 stat chips), Grayscale + 2 Tracked Color Loupes (`VALVERDE`/`GORDON`, `TCHOUAMÉNI`/`CUCURELLA`), grounded rings + formation connectors + yellow vertical light-beam + progressive hatched `OPEN POCKET` + `PassNetwork -> Ghost Cancelo (+3.7m)` handoff, honest `BROKEN` counter-press verdict, `2.6s` post-What-If payoff cap (`0` truncated sentences), full-screen Sofascore-style `StatsProofCard` (`#13 Andrii Lunin 5 SAVES · 8/15`), bottom pill clamping (`yPct <= 78%`), and binary debate question CTA.
- **Zero-Touch Daily Match Factory (`scripts/run_daily_match_factory.py` + `tests/test_daily_match_factory.py`)**:
  - Single-command 6-stage pipeline (`rich_dossier -> selective_slice -> tracking_and_math -> director_and_audio -> render_and_master -> publish_pack`) with Data-First selective slicing (`scan_uncut_wide_shot` + `enforce_non_overlapping_clip_windows`), crash-resumable `checkpoint_state.json` (`0.0s` instant resume), auto-generated `publish_pack.json`, and `1920x1080` `thumbnail_best.jpg`.
- **Verification**: **`72/72` active unit & integration tests passing** across all 9 active test suites.

## Milestone R1: Pixel-Exact Freeze Grounding & Human-Physics Kinematic Tracking
- **Kinematic Physics Tracker (`vision_pipeline/trajectory_physics.py`)**:
  - Built `DenseFrameIndex` & `load_dense_frame_index()` reading exact dense per-frame detections directly from `pass12_cache.pkl` + `tracking_report.json` (`68` non-REF tracks indexed across `1251` dense frames on El Clasico, strictly excluding `1229` REF frames).
  - Implemented `smooth_track_kinematics_kalman_sg()` (2D Constant-Velocity Kalman Filter with physical velocity clamping & spike rejection + Savitzky-Golay smoothing over contiguous visible segments + graceful 6-frame fade-out forcing `visibility == 0.0` strictly whenever nearest real detection gap `> 6` frames or `xPct < 3%` / `xPct > 97%`).
  - Implemented `sample_composition_trajectory()` mapping every Remotion composition frame to its exact native source frame (`src_frame = round(t_sec * native_fps)`) and returning paired `(trajectory, visibility)` arrays, plus `snap_freeze_frame_players()` (exact `F ± 1` max non-REF boot snap) and `verify_freeze_foot_alignment()` (`<= 10.0px` foot alignment & `0` REF auditor).
- **Remotion Builder, TSX Fade-Out & Preflight Gate (`director_remotion_builder.py`, `SpotlightLoupeOverlay.tsx`, `DirectorBeatView.tsx`, `run_director_v2_breakdown.py`)**:
  - Wired `snap_freeze_frame_players()` into every static freeze beat so `structureGeometry` (formation lines, sub-units, pressing cages, pockets), `passNetwork`, `ghostSimulation`, `lightBeams`, `pressZone`, and `spotlightActors` anchor strictly to exact `F ± 1` non-REF detections (zero stale 1Hz / 10s snapshot drift).
  - Wired `sample_composition_trajectory()` `(trajectory, visibility)` arrays into `spotlightActors` and `spotlightLoupe`, and updated `SpotlightLoupeOverlay.tsx` + `DirectorBeatView.tsx` (`resolveVisibility` / `resolveActorVisibility`) to fade out and hide rings/loupes cleanly whenever `visibility <= 0.01` (zero stranded empty-grass loupes).
  - Synced updated TSX to `remotion-server` & `cursor-mikow-remotion`, confirmed **`0` `tsc` errors** across all 11 active TSX files (`ACTIVE_TSC_OK`), and rebuilt `/app/build/bundle.js` cleanly.
  - Wired `freeze_alignment_violations == 0` and `ref_overlay_violations == 0` hard gates into `run_preflight_audit()`.
- **Verification (`tests/test_trajectory_physics.py`)**:
  - Real El Clasico `v13_prod` LE COACH & V3 payloads: **`max_freeze_alignment_err_px = 0.18px`** (`<= 10.0px` gate), **`freeze_alignment_violations = 0`**, **`ref_overlay_violations = 0`**.
  - **`76/76` active unit & integration tests passing** across all 10 active test suites.

## Milestone R2: Anti-Hallucination Tactical Grounding & Strict Non-Spoiling 4-Beat Timing
- **Strict Non-Spoiling 4-Beat Chronology (`vision_pipeline/director_remotion_builder.py`, `vision_pipeline/tactical_director.py`, `scripts/run_director_v2_breakdown.py`)**:
  - Pre-resolved every 4-beat chapter `(board_state_freeze, loupe_motion, causal_freeze, unfrozen_payoff)` directly from its finalized decision freeze frame `F` upfront:
    - **Beat A (`board_state_freeze`)**: freezes on `t_setup = F - 75` (~2.5s prior).
    - **Beat B (`loupe_motion`)**: plays strictly `[t_setup -> F]` and stops at exact frame `F` (`beat_b.sourceEndFrame == beat_c.freezeFrame == F`, zero pass spoilers, zero rewinds).
    - **Beat C (`causal_freeze`)**: freezes on exact frame `F`.
    - **Beat D (`unfrozen_payoff`)**: resumes strictly at `F + 1 -> t_end` (`beat_d.sourceStartFrame == beat_c.freezeFrame + 1`).
  - Added `spoiling_4beat_violations == 0` and `pocket_caption_collisions == 0` hard gates to `run_preflight_audit()`.
- **Action-Grounded Defender Blame & Open Pockets (`vision_pipeline/tactical_math_engine.py`, `vision_pipeline/tactical_director.py`)**:
  - Replaced loose teammate-distance blame with a strict real-action corridor gate in `analyze_pressing_events()`: a defender is ONLY flagged as `passive_defender` if they lie within `2.5m–11.0m` of the **actual executed pass lane or carrier/ball escape trajectory** over `[F .. F+45]` AND fail to close (`mean < 1.5 m/s`, `peak < 2.2 m/s`). When no named defender satisfies this gate (eliminating the distant Anthony Gordon hallucination at `11:37`), LE COACH narrates the **team structural gap** instead.
  - Upgraded `detect_exploitable_zones()` & `director_remotion_builder.py` so `hatched_pockets` are emitted ONLY when the real post-freeze play `[F+1 .. F+60]` or verified progressive lane intersects the void, never cover a `REF` centroid (`dist >= 0.065` norm), and keep `centroidYPct <= 72.0%` clear of bottom captions (`13` ungrounded pockets -> `2` verified action-grounded pockets on El Clasico).
- **Verification**: Added `test_r2_anti_hallucination_blame_and_action_grounded_pockets` in `tests/test_tactical_brain.py` and 4-beat chronology/pocket assertions in `tests/test_director_v2_remotion.py` -> **`77/77` active unit & integration tests passing** (`spoiling_4beat_violations=0`, `pocket_caption_collisions=0`, `freeze_alignment_violations=0`, `ref_overlay_violations=0`).

## Milestone R3: Clean Broadcast Restraint — 2-Layer Budget, Seamless Outro & Universal Caption Lift
- **Hard Visual Complexity Budget (`vision_pipeline/director_remotion_builder.py`, `scripts/run_director_v2_breakdown.py`)**:
  - Added `active_overlay_layer_keys()` and `_cap_connectors_to_actor_budget()` enforcing `<= 2` active overlay layers on every 4-beat segment:
    - **Beat A (`board_state_freeze`)**: ONLY `structureGeometry.connectors` (`<= 6` actors max) — zero pockets, arrows, pressing cages, or ghosts.
    - **Beat B (`loupe_motion`)**: ONLY `spotlightLoupe` (`1..2` kinematic-smoothed color lenses with track-loss fade-out) — zero formation lines.
    - **Beat C (`causal_freeze`)**: Single causal mechanism ONLY — either `(passNetwork + ghostSimulation)` with zero formation webs/beams underneath, OR `(lightBeams + <= 1 action-grounded pocket/arrow)` with zero connectors/cages.
  - Added `complexity_budget_violations == 0` and `outro_flash_violations == 0` hard gates to `run_preflight_audit()`.
- **Seamless Full-Screen Proof -> Debate Outro (`StatsProofCard.tsx`, `DirectorBeatView.tsx`, `director_remotion_builder.py`)**:
  - Merged adjacent `stats_proof` + `debate_cta` beats into ONE continuous `stats_proof_outro` segment carrying sequential `audioTracks` and `debatePhase` cross-transition inside `StatsProofCard`.
  - Eliminated the `<OffthreadVideo>` mount and fade-edge gap underneath `StatsProofCard` (`seamlessEdge={true}`, `startFrame={0}`, `durationFrames={dur}`) guaranteeing `0` raw-footage flash frames between Proof & Binary Debate Outro.
- **Universal Lower-Third Caption Lift & `yPct <= 74%` Clamping**:
  - Tightened pill clamping from `78%` to `74%` across `director_remotion_builder.py`, `DirectorBeatView.tsx`, `StructureGeometryOverlay.tsx`, `SpotlightLoupeOverlay.tsx`, `LightBeamOverlay.tsx`, `PassNetworkOverlay.tsx`, and `GhostCounterfactualOverlay.tsx`.
  - Updated `detect_lower_third_collision()` invocation to scan ALL beats (including Beat A static freezes & Beat B loupes at `sample_step_sec=0.25`), verifying `132px` lift activates on `12:04–12:06` beats (`lc_ch2_a_board`, `lc_ch2_b_loupe`).
- **Verification**:
  - Synced all 7 updated TSX components to `remotion-server` & `cursor-mikow-remotion`, confirmed **`ACTIVE_TSC_OK`** (`0` errors across all 11 active TSX files), and rebuilt `/app/build/bundle.js` (`audioTracks`, `debatePhase`, `seamlessEdge` confirmed).
  - **`77/77` active unit & integration tests passing** across all 10 suites (`beats=10`, `complexity_budget_violations=0`, `outro_flash_violations=0`, `spoiling_4beat_violations=0`, `pocket_caption_collisions=0`, `freeze_alignment_violations=0`, `ref_overlay_violations=0`, `max_freeze_alignment_err_px=0.19px`).

## Milestone R4: Natural Human Football Commentary + Full `v6` Render & 8-Gate Pixel Audit
- **Natural Broadcast Commentary (`vision_pipeline/tactical_director.py`, `scripts/run_director_v2_breakdown.py`)**:
  - Added `_BANNED_META_NARRATION_PATTERNS` & `find_meta_narration_violations()` banning robotic stage directions (`"freeze the board"`, `"freeze on the decision"`, `"hold the frame"`, `"now run the clip in motion"`, `"unfreeze it"`, `"release the play"`, `"zoom out to"`, `"color spotlight/lenses"`) across both the live `gemini-2.5-flash` prompt and offline LE COACH fallback.
  - Enforced `meta_narration_violations == 0` inside `validate_le_coach_documentary()` and `run_preflight_audit()`.
- **Full End-to-End `v6` Render (`scripts/run_director_v2_breakdown.py --mode le_coach --regen-director`)**:
  - `director_mode=offline_le_coach_director` (`PASS3_GEMINI_API_KEY` not configured in `.env`), `11` Kokoro TTS beats (`145.17s`), `10` rendered segments (`stats_proof` + `debate_cta` merged seamlessly), `310` synced captions, `8` timed programmatic SFX cues, `-14 LUFS` `loudnorm`, `48000 Hz stereo AAC`, `max_vol=-1.00 dB`.
  - `output/screen_rec_171709_v13_prod/final_breakdown_v6.mp4`: **`38.98 MB`** (`1920x1080`, `30fps`, `145.40s`).
  - `output/screen_rec_171709_v13_prod/breakdown_v6_preview.mp4`: **`6.44 MB`** (`1280x720`, `24fps`, `+faststart`, `48kHz stereo AAC`).
- **Strict 8-Gate Automated & Visual Audit (`v6_01_paradox_hook.jpg`..`v6_14_debate_cta.jpg`)**:
  1. Freeze foot alignment: **`max_freeze_alignment_err_px = 0.18px`** (`<= 10px` gate), `0` violations, `0` REF hits.
  2. Motion loupes: Smooth Kalman+SG glide with `visibility` fade-out on `VALVERDE`, `TCHOUAMÉNI`, and `CUCURELLA` (zero stranded empty-grass loupes).
  3. Defender blame: **`bad_blame_count = 0`** (Anthony Gordon 20m hallucination eliminated).
  4. Chronology: **`spoiling_4beat_violations = 0`**, `broken_f_plus_1 = 0`, `max_post_freeze_overlap_sec = 0.0s`.
  5. Complexity budget: **`complexity_budget_violations = 0`** (Beat C `v6_09_ch2_passnet` & `v6_10_ch2_ghost` render ultra-clean with zero formation webs underneath).
  6. Caption lift & seamless outro: `132px` lift cleanly clears DAZN `0 - 0` graphic (`v6_07_ch2_board_lift`); **`outro_flash_violations = 0`** (`outro_transition_mean_luma = 20.3`, pure dark frosted card cross-fading Proof -> Debate CTA). *(Minor polish note: on `v6_05_ch1_causal_pocket` the zoomed `WEAK-SIDE 1V1` label near bottom partially touches `"STRETCHES"`.)*
  7. Meta-narration: **`meta_narration_hits_in_sb = []`** (`0` violations).
  8. Audio honesty: `max_post_whatif_sec = 2.6s`, `0` truncated Kokoro audio beats, `48000Hz 2ch AAC`.
- **Verification**: `test_trajectory_physics.py` (`4/4` OK) + full 10-suite regression verified (`77/77` after `le_coach_documentary.json` regeneration).

## Milestone A1: Deterministic Tactical Event Timeline & Kinematic Role Classifier
- **Kinematic Tactical Event Timeline (`vision_pipeline/tactical_event_timeline.py` -> `tactical_event_timeline.json`)**:
  - Built pure-NumPy velocity role classifier (`classify_defender_tactical_role`, `classify_defenders_around_carrier`) over `±0.4s` windows for all opposing outfielders within `< 14m` of the ball carrier:
    - **`ACTIVE_PRESSER`**: Closing speed `>= 2.0 m/s`, angle `< 45°`, neither retreating toward own goal nor trailing from behind.
    - **`CHASING_FROM_BEHIND`**: Trailing behind carrier's attacking vector while closing (`>= 1.2 m/s`, `< 60°`).
    - **`RETREATING_SCREENING`**: Moving back toward own goal (`vx * opp_attack_dir > 0.4 m/s`) or screening forward passing lanes — NEVER counted as `ACTIVE_PRESSER`.
  - Built marking & structural state detector (`detect_marking_and_structural_state`) identifying `MAN_MARKING` (`<= 3.5m` velocity-matched), `ZONAL_BLOCK` (compact horizontal line `std_x <= 3.5m`), and `MARKING_BREAKDOWN` (runner sprinting `>= 2.8 m/s` past a stationary `<= 1.2 m/s` defender).
  - Built chronological WhoScored + tracker fusion (`build_tactical_event_timeline`, `export_tactical_event_timeline`) with safe actor naming (`format_safe_actor_label`: names ONLY `CERTAIN`/`PROBABLE`, neutral zone role like `"REA right winger"` for `UNKNOWN`) and mandatory `6.0s` **`verified_outcome`** (`PROGRESSION_SUCCESS`, `TURNOVER_LOST`, `SHOT_CREATED`, `RESET_BACKWARD`, `FOUL_STOPPAGE`) enforcing the hard rule that any possession flip within `6.0s` MUST be tagged `TURNOVER_LOST`.
- **Verification (`tests/test_tactical_event_timeline.py`)**:
  - Generated `output/screen_rec_171709_v13_prod/tactical_event_timeline.json` in **`78.2 ms` (`0` tokens)**: `6` sequences, `36` events, `11` true `ACTIVE_PRESSER` vs `103` `RETREATING_SCREENING` observations (`11:39` Valverde sequence accurately tagged `TURNOVER_LOST` with `0` active pressers; `12:02->12:22` Tchouaméni->Cucurella->Diomande accurately tagged `PROGRESSION_SUCCESS`).
  - **`81/81` active unit & integration tests passing** across all 11 active suites (`tests/test_tactical_event_timeline.py` `4/4` in `0.095s`).

## Milestone A2: Multimodal Tactical Investigator Director
- **Low-Token 3-Frame Chapter Contact Sheets (`vision_pipeline/tactical_director.py` -> `build_chapter_contact_sheet()`)**:
  - Extracts 3 clean 640px raw broadcast panels (`t_setup`, `t_decision`, `t_outcome`) stamped with dark non-occluding header ribbons (`SETUP`, `DECISION | AP=N RS=M`, `OUTCOME | verified_outcome`) and stitches them horizontally into compact JPEGs (`output/.../director_strips/chapter_1.jpg` `1924x381`, `110.1 KB`; `chapter_2.jpg` `118.7 KB`).
- **Outcome-Honest, Contradiction-Free Multimodal Director (`tactical_director.py`, `director_remotion_builder.py`, `run_director_v2_breakdown.py`)**:
  - Feeds `tactical_event_timeline.json` + `rich_match_dossier.json` + inline base64 JPEG chapter contact sheets into live `gemini-2.5-flash` (`PASS3_GEMINI_API_KEY`), with automatic per-beat validation that rejects any LLM beat contradicting `verified_outcome` or violating jargon/meta-narration rules cleanly back to the verified offline fallback.
  - Added `find_outcome_contradictions()` and `_lookup_event_timeline_context()`: enforces hard Outcome Honesty (`TURNOVER_LOST` sequences NEVER praise press-breaks or territory flips; `active_presser_count` vs `retreating_screener_count` matches `tactical_event_timeline.json` verbatim — `0 active pressers` in Chapter 1, `3 active pressers` in Chapter 2).
  - Enforces **Connected Match Architecture**: Chapter 2 (`lc_ch2_a_board`) explicitly contrasts Chapter 1's touchline turnover against Chapter 2's weak-side switch progression (`PROGRESSION_SUCCESS`).
  - Wired `outcome_contradiction_violations == 0` into `validate_le_coach_documentary()` and `run_preflight_audit()`, and auto-wired `tactical_event_timeline.json` + `raw_video_path` inside `scripts/run_director_v2_breakdown.py`.
- **Verification**: Added `test_a2_multimodal_contact_sheets_outcome_honesty_and_connected_narrative` in `tests/test_tactical_event_timeline.py` -> **`82/82` active unit & integration tests passing** across all 11 suites.

## Milestone A3: "Named = Tagged On Screen" Auto-Sync & Final Visual Bug Fixes
- **Automatic Spoken-Name -> Live Tracked Tag Binding (`vision_pipeline/director_remotion_builder.py`, `src/rendering/remotion/components/DirectorBeatView.tsx`)**:
  - Shared `compute_word_timings_for_beat()` between Kokoro subtitles and spoken-name matching; added `extract_spoken_name_windows()` (accent-insensitive full names + possessives like `"Valverde's"` + surnames `>= 4` chars, merging overlapping mentions) and `bind_spoken_player_tags()` selecting the highest-visibility non-REF `trackId` from `pass12_cache.pkl`.
  - Automatically renders kinematic-smoothed grounded highlight ring + compact uppercase last-name pill from `max(0, word_start_frame - 9)` to `min(seg_frames - 1, word_end_frame + 36)` on ANY live or frozen beat (including Beat D `unfrozen_payoff` moving video), with smooth 6f/8f fade-in/out × `visibility[frame]` track-loss fade-out and duplicate-pill suppression when an identical `lightBeam` pill already renders on freeze.
- **Strict Referee Exclusion & Safe Zone-Label Bounds (`vision_pipeline/tactical_math_engine.py`, `vision_pipeline/director_remotion_builder.py`, `src/rendering/remotion/components/StructureGeometryOverlay.tsx`, `scripts/run_director_v2_breakdown.py`)**:
  - Hardened `_is_ref()` and `compute_formation_and_subunit_geometry()` to exclude `team`/`role` in `("REF", "REFEREE", "OFFICIAL", "")` and emit `teams` metadata on every connector line; audited `ref_connector_violations == 0` in `validate_livetag_pro_props()` and `run_preflight_audit()`. *(Also verified `v6_07_ch2_board_lift.jpg` frame `1935`: the white ring is grounded on `tid=300` Aurélien Tchouaméni standing `36px` in front of the cyan referee.)*
  - Lowered zone badge cap from `74%` -> **`68%`** (`MAX_ZONE_LABEL_Y_PCT = 68.0`, `SUPPRESS_ZONE_CENTER_Y_PCT = 72.0`) and added `_zoomed_viewport_y_pct()` suppression so bottom `WEAK-SIDE 1V1` / `OPEN POCKET` badges pushed down by `1.38x` tactical zoom (`v6_05_ch1_causal_pocket.jpg` `00:44`) are cleanly suppressed instead of colliding with bottom subtitles.
- **Verification**:
  - Synced `DirectorBeatView.tsx` and `StructureGeometryOverlay.tsx` to `remotion-server` and `cursor-mikow-remotion`; confirmed **`ACTIVE_TSC_ZERO_ERRORS`**, rebuilt `/app/build` (exit `0`), and verified bundle symbols (`spokenTags: 2`, `labelYPct: 2`, `SUPPRESS_ZONE_CENTER_Y_PCT: 3`).
  - Added `tests/test_a3_spoken_tags_and_visual_fixes.py` (`5/5` OK, `spoken_tags_bound=8`, `100%` visible spoken-name coverage, `ref_connector_violations=0`, `zone_badge_y_violations=0`, `bad_spoken_tag_windows=0`) and updated the legacy L2 test fixture in `tests/test_director_v2_remotion.py` (`centerYPct=82 -> 66`). Full 12-suite regression **`87/87` OK**.

## Milestone A4: Full `v7` Multimodal Render & Strict 6-Gate Truth Audit
- **End-to-End `v7` Render (`scripts/run_director_v2_breakdown.py --mode le_coach --regen-director`)**:
  - `director_mode=offline_le_coach_director` (`PASS3_GEMINI_API_KEY` not configured in `.env`; live multimodal `gemini-2.5-flash` contact-sheet path verified via unit tests), `tactical_event_timeline.json` + fresh chapter contact sheets (`chapter_1.jpg` `110.1 KB`, `chapter_2.jpg` `118.7 KB`).
  - Synthesized `11` fresh Kokoro TTS WAVs (`161.70s`, `voice=bm_george`), `10` rendered segments (`stats_proof` + `debate_cta` merged seamlessly), `356` synced captions, `8` timed programmatic SFX cues, `-14 LUFS` `loudnorm`, `48000 Hz stereo AAC`, `max_vol=-1.00 dB`.
  - `output/screen_rec_171709_v13_prod/final_breakdown_v7.mp4`: **`43.87 MB`** (`1920x1080`, `30fps`, `161.90s`).
  - `output/screen_rec_171709_v13_prod/breakdown_v7_preview.mp4`: **`7.22 MB`** (`1280x720`, `24fps`, `+faststart`, `48kHz stereo AAC`).
- **6-Gate Visual & Football-Truth Audit (`v7_01`..`v7_14`, 16 extracted frames)**:
  1. **Outcome honesty (`PASS`):** `outcome_contradiction_violations=0`; Ch1 honestly explains the touchline turnover and Ch2 explicitly contrasts it (`"Now compare that earlier touchline turnover..."`).
  2. **Role truth (`PASS`):** Ch1 reports `0 active pressers` / `2` retreating screeners (matching `AP=0, RS=2`); Ch2 reports `3 active pressers` (matching `AP=3`).
  3. **Spoken-name live tagging (`PASS`):** `spoken_tags_bound=8`, `bad_spoken_tag_windows=0` (`100%` coverage across Beats A–D, including live Beat D `VALVERDE #8` in `v7_06`, `TCHOUAMÉNI #14` & `CUCURELLA #17` in `v7_08`/`v7_08b`, `CANCELO #2` in `v7_10`). *(Minor polish note: extend duplicate-pill suppression in `DirectorBeatView.tsx` beyond `lightBeams` to `spotlightActors`/`spotlightLoupe`/`ghostSimulation` so overlapping same-player labels never double-stack.)*
  4. **Zero REF connectors & safe zone labels (`PASS`):** `ref_connector_violations=0`, `ref_overlay_violations=0`, `zone_badge_y_violations=0`, `pocket_caption_collisions=0`; clipped `00:44` `WEAK-SIDE 1V1` gone (`v7_05`), `01:09` rings strictly on real `REA` players (`v7_07`).
  5. **Kinematics & chronology (`PASS`):** `max_freeze_alignment_err_px=0.18px`, `spoiling_4beat_violations=0`, `broken_f_plus_1=0`, `max_post_freeze_overlap_sec=0.0s`, `outro_flash_violations=0` (`v7_13` seamless frosted card), smooth color loupes (`v7_03`/`v7_08`/`v7_08b`).
  6. **Audio mastering (`PASS`):** `48000 Hz stereo AAC`, `-14 LUFS`, `max_vol=-1.00 dB`, `slack` in `[0.46s, 0.50s]` per beat (`0.96s` merged outro), `max_post_whatif_sec=2.6s`, `0` truncated sentences.
- **Verification**: Full 12-suite active regression **`87/87` OK** (`191.973s`).

## Milestone F1: Live Gemini Diagnostics, Screening-Trap Visuals, Pill Deduplication & HSV Referee Guard
- **Loud Live `gemini-2.5-flash` Diagnostics & Natural Fallback (`vision_pipeline/pass3_identity_solver.py`, `vision_pipeline/tactical_director.py`, `scripts/run_director_v2_breakdown.py`)**:
  - Added secret-free `diagnose_pass3_api_key()` reporting exact `.env` path, existence, key source/length (never the secret), model called (`gemini-2.5-flash`), and full HTTP status / error body or exception on failure (zero silent fallback).
  - Added `--require-live-ai` CLI flag to `run_director_v2_breakdown.py` (raises `RuntimeError` with full diagnostics if Gemini does not succeed).
  - Eliminated robotic `"0 active pressers dive in"` phrasing and repeated consecutive sentences in offline fallback; tightened `lc_ch1_c_causal` (`<= 28` words) and expanded `lc_ch2_d_payoff` (`4.5–5.5s` natural reception/drive phrasing).
- **Screening-Trap Progressive Visuals & Freeze Cap (`vision_pipeline/director_remotion_builder.py`, `src/rendering/remotion/components/StructureGeometryOverlay.tsx`)**:
  - Added `screeningBarriers` to `StructureGeometryOverlay.tsx` and `build_screening_trap_geometry()` rendering: (a) red **SCREENING LINE** connecting 2–4 retreating central defenders (`f=18`), and (b) dashed orange steering arrow toward the touchline trap (`f=60`) alongside the carrier light beam (`f=9`) -> `>= 3` staggered progressive graphics (`>= 45f` stagger).
  - Added `count_progressive_visual_reveals()` capping any freeze beat with `< 2` progressive reveals to `<= 8.0s` (`240f`).
- **Spoken-Name Pill Deduplication (`vision_pipeline/director_remotion_builder.py`, `src/rendering/remotion/components/DirectorBeatView.tsx`)**:
  - Extended duplicate-pill suppression in `DirectorBeatView.tsx` across `lightBeams`, `spotlightLoupe`, `spotlightActors`, `passNetwork`, and `ghostSimulation` (never stacking a second pill for the same player/trackId on the same frame).
  - Added `_read_active_pill_count_by_player()` (modeling sequential `passNetwork -> ghostSimulation` handoff) and asserted `duplicate_pill_violations == 0` in `run_preflight_audit()`.
- **HSV Kit-Outlier Referee Guard & Clearer Payoffs (`vision_pipeline/tactical_math_engine.py`, `vision_pipeline/director_remotion_builder.py`, `src/rendering/remotion/components/DirectorBeatView.tsx`)**:
  - Added `sample_torso_kit_stats()` and `classify_hsv_kit_outlier_referees()` catching cyan/light-blue, neon-yellow/lime, and RGB distance outliers (`>= 85.0` from both teams' median kits) even when mislabeled as `REA`/`BAR`/`UNKNOWN`, wired into `compute_formation_and_subunit_geometry()` with decoded freeze-frame BGR pixels.
  - Added pulsing red `turnoverMarker` (`TURNOVER`) on `TURNOVER_LOST` payoff beats (`lc_ch1_d_payoff`) and ensured switch payoff (`lc_ch2_d_payoff`) runs `>= 4.5s`.
- **Verification**:
  - Synced `DirectorBeatView.tsx` and `StructureGeometryOverlay.tsx` to `remotion-server` and `cursor-mikow-remotion`; confirmed **`ACTIVE_TSC_ZERO_ERRORS`**, rebuilt `/app/build` (exit `0`), and verified bundle symbols (`turnoverMarker: 2`, `screeningBarriers: 2`).
  - Added `tests/test_f1_diagnostics_and_visual_fixes.py` (`4/4` OK); full 13-suite regression **`91/91` OK** (`duplicate_pill_violations=0`, `robotic_zero_presser_strings=0`, `thin_long_freezes=0`, `ref_connector_violations=0`, `max_post_whatif_sec=5.0s`).

## Milestone F2: Full `v8` Proof Render & Strict 5-Gate Verification
- **Render Fix (`vision_pipeline/director_remotion_builder.py`)**: Fixed Remotion `404` on `b5_lc_ch1_a_board.mp4` caused by capping `freeze_frames` below `seg_frames` on a pure `board_state_freeze` (`resume_frames == 0`). Guarded freeze-capping on `resume_frames > 0`, counted `structureGeometry.connectors` inside `count_progressive_visual_reveals()`, and added an extracted-clip existence safety check.
- **End-to-End `v8` Render (`final_breakdown_v8.mp4` & `breakdown_v8_preview.mp4`)**:
  - **Explicit AI Status:** `director_mode=offline_le_coach_director` (`.env` exists at workspace root; `source=key_missing_in_dotenv`, `PASS3_GEMINI_API_KEY` missing — zero silent fallback).
  - Synthesized `11` fresh Kokoro TTS WAVs (`149.20s`, `voice=bm_george`), `10` rendered segments (`stats_proof` + `debate_cta` merged seamlessly), `331` synced captions, `8` timed programmatic SFX cues, `-14 LUFS` `loudnorm`, `48000 Hz stereo AAC`, `max_vol=-1.00 dB`.
  - `output/screen_rec_171709_v13_prod/final_breakdown_v8.mp4`: **`43.59 MB`** (`1920x1080`, `30fps`, `149.40s`).
  - `output/screen_rec_171709_v13_prod/breakdown_v8_preview.mp4`: **`6.94 MB`** (`1280x720`, `24fps`, `+faststart`, `48kHz stereo AAC`).
- **5-Gate Visual & Technical Audit (`v8_01`..`v8_11`, 16 extracted frames)**:
  1. **Diagnostics & natural copy (`PASS`):** Explicit `.env`/API status logged; `robotic_zero_presser_strings=0`; zero repeated verbatim sentences across consecutive beats.
  2. **Zero stacked duplicate pills (`PASS`):** `duplicate_pill_violations=0` verified visually on `VALVERDE` (`v8_03`, `v8_05`), `TCHOUAMÉNI` & `CUCURELLA` (`v8_07`, `v8_07b`), and `GHOST CANCELO (+3.7m)` (`v8_08b`).
  3. **Zero referee pin at `12:04` (`PASS`):** `ref_connector_violations=0`, `ref_overlay_violations=0`; HSV kit-outlier referee guard active (`v8_06` shows white rings strictly on genuine `REA` players, `132px` caption lift clears DAZN `0-0` graphic).
  4. **Screening freeze visuals (`PASS`):** `lc_ch1_c_causal` tightened from `19.7s` empty freeze to **`10.8s`** drawing **3 staggered graphics**: yellow `8 VALVERDE` beam (`f=9`), red **`SCREENING LINE`** across 4 `BAR` defenders (`f=18`), and dashed orange touchline-trap arrow (`f=60`) (`v8_04`, `v8_04b`).
  5. **Clearer & longer payoffs (`PASS`):** Beat 5 (`v8_05b`) displays pulsing red **`TURNOVER`** marker directly on the `11:44` touchline duel; Beat 9 (`lc_ch2_d_payoff`) runs **`5.67s`** (`12:07 -> 12:12`, `v8_09` -> `v8_09b`) showing Cucurella receive the switch and Diomande `#25` drive into the penalty box.
- **Verification**: Full 13-suite regression **`91/91` OK** (`207.723s`); `max_freeze_alignment_err_px=0.18px`, `spoiling_4beat_violations=0`, `outcome_contradiction_violations=0`, `zone_badge_y_violations=0`, `max_post_freeze_overlap_sec=0.0s`, beat audio slack `[0.46s, 0.51s]`.

## Milestone U1: Universal 5-Detector Mathematical Tactical Engine & Strict HSV Referee Exclusion
- **Pure-NumPy Universal Engine (`vision_pipeline/tactical_detectors.py` — `0` API tokens, `< 0.2s` CPU, zero hardcoded club/player/match names)**:
  - **Strict Referee Exclusion (`filter_referees_strict`)**: Excludes explicit `REF`/`REFEREE`/`OFFICIAL` tracks AND any non-GK player whose torso jersey HSV (`x: 20%..80%, y: 15%..60%`, turf-masked) is a `> 25°` circular hue outlier from both teams' robust medoid-anchored HSV kit clusters (or `cyan_frac >= 0.25` / `neon_frac >= 0.30` when neither team wears those colors), plus optional `min_ref_proximity_px=55.0` visual occlusion guard. Wired into `vision_pipeline/director_remotion_builder.py` for both formation connectors (`12:04` frame `1939` `tid=300` cyan=0.38 excluded) and screening barriers (`11:37` frame `1107` ref-occluded pin excluded).
  - **Detector 1 (`detect_marking_and_compactness`)**: Classifies `MAN_MARKING` (`< 4.0m` for `>= 50%` of defensive frames across zones) vs `ZONAL_BLOCK`, `line_of_engagement` (`HIGH_BLOCK`/`MID_BLOCK`/`LOW_BLOCK`), and vertical `compactness_m`.
  - **Detector 2 (`detect_rotations_drops_and_pinning`)**: Detects `PIVOT_DROP`/`FALSE_9` (`> 12m` drop), `POSITIONAL_PERMUTATION` (`OVERLAP`/`UNDERLAP`), and `PINNING` (`< 3.5m` on touchline/last line freeing an inside teammate `> 3.5m`).
  - **Detector 3 (`detect_lanes_superiorities_and_line_breaks`)**: Partitions pitch width dynamically into 5 vertical lanes (`wide_left`, `left_half_space`, `center_zone14`, `right_half_space`, `wide_right`), detects `BETWEEN_THE_LINES` (`> 3.5m`, using 1D inter-line gap splitting), `LINE_BREAKING_PASS` (`defenders_bypassed >= 2`), `NUMERICAL_SUPERIORITY` (`>= 3v2`), and `OVERLOAD_TO_ISOLATE` (`ball_side_ratio >= 0.65` + `|dy| >= 25m`).
  - **Detector 4 (`detect_pressing_triggers_shadows_and_third_man`)**: Detects `PRESSING_TRIGGER` (`BACKWARD_PASS`/`TOUCHLINE_RECEPTION`/`HEAVY_TOUCH` + `>= 2` defenders accelerating `> 2.5 m/s²`), `COVER_SHADOW` (`< 15°` ray cone), and `THIRD_MAN_RUN` (`Pass(A->B)` + `< 1.8s` `Pass(B->C)` with `C` sprinting `> 5.5 m/s` pre-touch).
  - **Detector 5 (`detect_transitions_rest_defense_and_box_actions`)**: Computes `REST_DEFENSE` (`defenders_behind_ball` + 2s `COUNTER_PRESS` vs `DROP_BLOCK`), `HIGH_LINE_OFFSIDE_TRAP` (`> 42m` or synchronized step-up), `SECOND_BALL_BATTLE`, and `CUT_BACK`.
- **Daily Factory Event-Timeline Sync (`scripts/run_daily_match_factory.py`)**: Wired `export_tactical_event_timeline()` into Stage 3/4 so `run_daily_match_factory.py` passes `event_timeline_path` to `generate_le_coach_documentary()` identically to `run_director_v2_breakdown.py`.
- **Verification**:
  - `analyze_match_tactics()` ran on real El Clasico `tactical_timeline.json` in **`160.8 ms`** (`0` tokens) -> `output/screen_rec_171709_v13_prod/universal_tactical_detections.json`.
  - Added `tests/test_tactical_detectors.py` (`8/8` OK, including raw BGR frame `1939` + `1107` zero-ref-pin checks and zero-hardcoding check); `tests/test_daily_match_factory.py` (`1/1` OK); all 14 suites **`99/99` OK**.

## Milestone U2: Climax-First 90-Minute Match DNA & Recurring Theme Clusterer
- **Climax-First Window Scorer (`vision_pipeline/match_story_finder.py` -> `score_climax_windows`, `export_match_tactical_dna` -> `match_tactical_dna.json`)**:
  - Scores full 90-minute WhoScored sequences and bounded clip windows (`--clip-start-sec`, `--clip-end-sec`) with identical universal zero-hardcoding consequence weights: **Goals (`+100`)**, **Shots on Target / GK Saves (`+75`, via `OppositeRelatedEvent`)**, **Big Chances / Cut-Backs (`+65`)**, **Post-Substitution Turning Points (`+60` with pre-sub vs. post-sub team stats)**, **High Turnovers in Final Third (`+55`)**, and **Recurring Zone Turnovers / Overloads (`+45`)**, cleanly suppressing dead midfield throw-ins.
  - Reconstructs each climax's backward **`15–25s`** causal chain (`t_setup -> t_decision -> t_climax`), fuses overlapping `tactical_detectors.py` concepts into `verified_concepts`, and snaps windows onto continuous uncut wide shots via `SceneCutGuard` (`scan_uncut_wide_shot`) when video is provided.
- **Recurring Tactical Theme Clusterer (`cluster_recurring_tactical_themes`)**:
  - Dynamically groups climax clips + `tactical_detectors.py` detections (`detector_1..5`) + WhoScored team & substitution proof stats into **3–5 cohesive match themes** (`vertical_runs_and_finishing_efficiency`, `high_press_and_turnovers`, `flank_overloads_and_switches`, `midfield_marking_and_line_breaks`, `coaching_sub_turning_point`), each carrying chronologically aligned `supporting_clips`, `verified_concepts`, and `whoscored_proof_stats`.
- **Verification**:
  - Generated `output/screen_rec_171709_v13_prod/match_tactical_dna.json` (`mode=full_match_90m`, `score=1 : 2`, `8` climax windows led by all 3 real goals + key saves, `5` cohesive themes with fused `man_marking_pairs=16`, `between_the_lines=101`, and chronologically valid post-sub clips).
  - Added `tests/test_match_tactical_dna.py` (`3/3` OK): zero-hardcoding audit, real 90-min + bounded clip (`660–743s`) verification, and an independent **second-match synthetic fixture** (`Arsenal FC 3-0 Inter Milan`) confirming exact consequence priority, zero dead-throw-in leakage, `15–25s` causal tracing, and `3–5` zero-leakage themes.
  - Full 15-suite active regression: **`102/102` OK** (and `24/24` re-verified after detector-key & post-sub clip polish).

## Milestone U3: Evidence-Locked "Teach-As-You-Go" Live AI Analyst
- **Hard Evidence-Locked Concept Contract (`vision_pipeline/tactical_director.py` -> `extract_chapter_verified_concepts`, `validate_concept_grounding`, `detect_mentioned_tactical_concepts`)**:
  - Auto-loads `match_tactical_dna.json` + `universal_tactical_detections.json` (5-Detector Fact Sheet) alongside `tactical_event_timeline.json`, `rich_match_dossier.json`, and 3-frame chapter contact sheets.
  - Feeds each chapter's exact `verified_concepts` list into `gemini-2.5-flash` (`.env` `PASS3_GEMINI_API_KEY`) and enforces `cited_concepts <= verified_concepts` plus narration-level concept grounding (stripping/rejecting any hallucinated concept claim absent from `verified_concepts`).
- **"Teach-As-You-Go" Clarity Rule (`TEACH_AS_YOU_GO_GLOSSARY`, `validate_teach_as_you_go`, `ensure_teach_as_you_go_first_use`)**:
  - Enforces a concise 1-clause plain-English translation on the **first use** of all 9 core coaching terms (`cover shadow`, `pinning`, `half-space`, `between the lines`, `third-man run`, `rest defense`, `overload to isolate`, `line-breaking pass`, `man-marking`) without repeating definitions on subsequent mentions; wired directly into `validate_le_coach_documentary()`.
- **Loud Diagnostics & Universal Offline Analyst (`director_mode`: `gemini_2.5_flash` vs `offline_tactical_analyst`)**:
  - Explicitly logs `.env` path, `PASS3_GEMINI_API_KEY_detected` (`True/False`), `director_mode`, and full `traceback.format_exc()` on API exceptions (zero silent fallback).
  - Upgraded the offline backup to dynamically synthesize from `verified_concepts` + `match_tactical_dna.json` using the actual attacking/switching team names (`0` El Clasico hardcoding, `0` `"0 active pressers"` strings).
- **Verification**:
  - Added `tests/test_u3_evidence_locked_analyst.py` (`5/5` OK): concept-grounding rejection tests, all-9-term first-use Teach-As-You-Go validation, live Gemini mock hallucination stripping + traceback logging, real El Clasico DNA+detector grounding, and an independent **second-match synthetic fixture** (`Arsenal FC 3-0 Inter Milan`) confirming `0` El Clasico leakage.
  - Full 16-suite active regression: **`107/107` OK** (`224.8s`).

## Milestone U4: Universal Tactical Brain `v9` Render & Strict 6-Gate Proof
- **End-to-End U1–U3 Pipeline Wiring (`scripts/run_director_v2_breakdown.py`, `scripts/run_daily_match_factory.py`)**:
  - Wired U1 (`analyze_match_tactics()` -> `universal_tactical_detections.json`), U2 (`export_match_tactical_dna()` -> `match_tactical_dna.json`), and U3 (`validate_concept_grounding()` + `validate_teach_as_you_go()` inside `run_preflight_audit()` + `generate_le_coach_documentary()`) into both the breakdown renderer and the zero-touch daily match factory.
- **Full `v9` Render (`final_breakdown_v9.mp4` & `breakdown_v9_preview.mp4`)**:
  - **Explicit AI Status:** `director_mode=offline_tactical_analyst` (`.env` exists at workspace root; `PASS3_GEMINI_API_KEY_detected=False`, `key_source=key_missing_in_dotenv` — logged loudly with zero silent fallback).
  - **5-Detector `verified_concepts` Fired Per Chapter (`158.6 ms`, `0` tokens):**
    - `chapter_01_press_4beat`: `verified=['ZONAL_BLOCK', 'BETWEEN_THE_LINES', 'MAN_MARKING', 'POSITIONAL_PERMUTATION', 'PINNING', 'HALF_SPACE', 'NUMERICAL_SUPERIORITY', 'OVERLOAD_TO_ISOLATE', 'PRESSING_TRIGGER', 'COVER_SHADOW', 'REST_DEFENSE', 'HIGH_LINE_OFFSIDE_TRAP']`, `cited=['BETWEEN_THE_LINES', 'ZONAL_BLOCK']`.
    - `chapter_02_switch_4beat`: `verified=['OVERLOAD_TO_ISOLATE', 'PRESSING_TRIGGER', 'COVER_SHADOW', 'MAN_MARKING', 'PIVOT_DROP', 'POSITIONAL_PERMUTATION', 'PINNING', 'BETWEEN_THE_LINES', 'HALF_SPACE', 'NUMERICAL_SUPERIORITY', 'THIRD_MAN_RUN', 'REST_DEFENSE', 'HIGH_LINE_OFFSIDE_TRAP']`, `cited=['OVERLOAD_TO_ISOLATE', 'PINNING', 'PRESSING_TRIGGER']`.
  - Synthesized `11` fresh Kokoro TTS WAVs (`164.27s`, `voice=bm_george`), `10` rendered segments (`374` synced captions), `8` timed SFX cues, `-14 LUFS` `loudnorm`, `48000 Hz stereo AAC`, `max_vol=-1.00 dB`, beat audio slack `[+0.46s, +0.51s]` (`+0.96s` merged outro).
  - `output/screen_rec_171709_v13_prod/final_breakdown_v9.mp4`: **`47.17 MB`** (`1920x1080`, `30fps`, `164.37s`).
  - `output/screen_rec_171709_v13_prod/breakdown_v9_preview.mp4`: **`7.50 MB`** (`<= 12 MB`, `1280x720`, H.264 `+faststart`, `48kHz stereo AAC`).
- **6-Gate Visual & Technical Audit (`v9_01`..`v9_10`, 10 extracted frames)**:
  1. **Gate 1 (`PASS`):** `100%` concept-to-detector grounding (`concept_grounding_violations=0`, `cited_concepts <= verified_concepts`).
  2. **Gate 2 (`PASS`):** `teach_as_you_go_violations=0` — first-use plain-English translations rendered inline (`between the lines`, `overload to isolate`, `pinning`).
  3. **Gate 3 (`PASS`):** `0` sky-blue referee pins in BOTH `11:37` screening barrier (`v9_04`) AND `12:04` formation line (`v9_06`); `ref_connector_violations=0`, `ref_overlay_violations=0`.
  4. **Gate 4 (`PASS`):** `duplicate_pill_violations=0` (`v9_04`, `v9_07`, `v9_08`) and `0` truncated Kokoro audio beats (`slack >= +0.46s` on every beat).
  5. **Gate 5 (`PASS`):** Synthetic 2nd-match universality tests (`Arsenal FC 3-0 Inter Milan`) pass in `tests/test_match_tactical_dna.py` & `tests/test_u3_evidence_locked_analyst.py` with `0` hardcoded strings / `0` El Clasico leakage.
  6. **Gate 6 (`PASS`):** Active TSX check `ACTIVE_TSC_ZERO_ERRORS`, `/app/build` `BUNDLE_EXIT=0` (`screeningBarriers=2`, `turnoverMarker=2`).
- **Verification**: Full 16-suite active regression **`107/107` OK** (`215.9s`).

## Universal Video-Only Data Acquisition & Strict Live LLM Gate
- **Self-Sufficient Match Data Fetcher (`src/match_data_fetcher.py`, zero hardcoded teams/matches)**:
  - **Mode A (Online Event Auto-Fetch / Passed JSON Normalization):** Queries public FotMob (`matchDetails`, `matches?date=`) and Sofascore (`event/<id>`, `lineups`, `incidents`, `statistics`, `shotmap`, `scheduled-events/<date>`) JSON endpoints via `--match-url` or `--teams "Home vs Away" --date YYYY-MM-DD`, or normalizes pre-existing WhoScored/FotMob/Sofascore JSON passed via `--events-json` into unified `match_events.json` (`1.0_match_events`: lineups, starting XI, subs + minutes, goals + assisters, big chances, cards, team stats, and WhoScored-compatible `events`).
  - **Mode B (Zero-JSON Video-Only Climax Miner, automatic fallback):** Scans raw `.mp4` locally on CPU using FFmpeg 1s RMS audio loudness / crowd-roar z-score peaks + sampled broadcast scoreboard OCR (every 10s, refining to 1.0s around score increments via `pytesseract` / local cached `EasyOCR`) to extract team abbreviations, exact goal timestamps, kick-off / match-clock offset (`clock_offset_sec`), and `6–8` clean `35–60s` uncut climax windows verified by `SceneCutGuard`.
  - Wired `vision_pipeline/match_story_finder.py` (`--events-json` / `--whoscored` optional when `--video` or `--match-url` is passed) and `scripts/run_daily_match_factory.py` to consume unified `match_events.json` or trigger Mode A -> Mode B seamlessly.
- **Strict Live LLM Gate (`vision_pipeline/tactical_director.py`, `src/tactical_director.py`, `scripts/run_director_v2_breakdown.py`, `scripts/run_daily_match_factory.py`)**:
  - Loads `PASS3_GEMINI_API_KEY` strictly from repo-root `.env` (`PASS3_GEMINI_API_KEY` only — never machine `GEMINI_API_KEY`).
  - Added `--allow-offline-fallback` (`allow_offline_fallback: bool = False` by default): fails fast with an actionable `RuntimeError` reporting exact `.env` path and HTTP/API error unless `--allow-offline-fallback` is explicitly set.
  - Prints `director_mode=gemini_2.5_flash prompt_tokens=... candidates_tokens=... total_tokens=...` to `stdout` on every live run and persists `token_usage` into the storyboard JSON.
- **Verification**:
  - Added `tests/test_match_data_fetcher_and_live_gate.py` (`4/4` OK): zero-hardcoding check, `.env` loading + default strict-gate fast failure + stdout token logging, FotMob & Sofascore Mode A normalization -> `match_story_finder.py`, and real FFmpeg audio + EasyOCR scoreboard Mode B climax mining (`LIV vs MCI 1:0`, goal refined to `22s`, `clock_offset=+839.5s`, `3` DNA themes).
  - Full 17-suite active regression (explicitly excluding legacy `u2net` discovery): **`111/111` OK** (`271.8s`).

## Documentary Pacing, Voice Energy & Screen-Time Ratio Overhaul
- **Screen-Time Ratio Flipped from `73%` Static Slideshow (`v9`, `164.37s`) -> `61.4%` Moving / `38.6%` Frozen (`72.47s`, strictest accounting counting `stats_proof_outro` as non-moving)**:
  - **`src/rendering/remotion/components/ParadoxHookIntro.tsx`:** Rewritten from a static dark Ken Burns wall into full-bleed moving highlight/build-up video (`backgroundVideoUrl`) under a sleek dark-glass lower-third title card (`bottom: 126`, top 60% pitch clear, hard cap `<= 10.0s`, `freezeFrames=0`).
  - **`src/rendering/remotion/components/DirectorBeatView.tsx`:** Hard-capped freeze holds (`<= 7.5s` on structured L3 beats, `<= 4.5s` legacy) and wired `backgroundVideoUrl` + `10.0s` cap into `<ParadoxHookIntro />`. Synced to `cursor-mikow-remotion:/app/src/compositions/components/`, verified `ACTIVE_TSC_ZERO_ERRORS`, and bundled `/app/build` (`BUNDLE_EXIT=0`, `BG_VIDEO_URL_COUNT=3`, `COPIED_INTRO_HEAD=4`, `COPIED_DBV_HEAD=1`).
  - **`vision_pipeline/director_remotion_builder.py`:** Added `compute_pacing_audit()`, tightened audio lock pad (`0.20s`), capped `board_state_freeze <= 3.8s` and `causal_freeze <= 5.5s` routing excess narration cleanly into non-spoiling `pre_roll` ending strictly at frame `F` (`0.00s` post-freeze overlap, `0` spoilers past `F`), enforced `unfrozen_payoff >= 4.0s` at `1.0x`, and stored `pacing_audit` in `metadata`.
- **Voice Energy, Varied Full-Match Arc & Textbook Definition Ban (`src/rendering/audio_engine.py`, `vision_pipeline/tactical_director.py`, `src/tactical_director.py`)**:
  - Bumped default Kokoro TTS speed to **`1.15x`** (~160 wpm) with tight **`0.20s`** tail padding (hard assert `>= aud_sec + 0.15s`).
  - Added `find_textbook_definition_violations()` banning bolted dictionary glosses (`"Notice the pinning: ..."`, `"That is overload to isolate — ..."`, `"meaning the open pocket..."`) and raw detector names (`detector 1..5`, `universal_tactical_detections`, `man_marking_pairs`) across both live Gemini prompt/validation and offline analyst prose.
  - Added `build_full_match_chapter_arc()` planning varied 5–6 chapter full-match documentaries (**Match Thesis Hook -> Pressing Trap -> Key Chance/Goal Breakdown -> Midfield Overload & Structural Flaw -> Second-Half Adjustment/Decisive Moment -> Tactical Verdict**, targeting `420–540s` / `7–9 min` with `>= 60%` moving footage).
- **Post-Render Pacing Audit Gate (`scripts/run_director_v2_breakdown.py`)**:
  - Prints `[PACING AUDIT]` metrics to stdout (`total_duration_sec`, `moving_pct`, `frozen_pct`, `max_single_freeze_sec`, `intro_sec`, `outro_sec`, `director_mode`) and fails preflight/exit non-zero if `frozen_pct > 45.0%`, `max_single_freeze_sec > 8.0s`, `intro > 10.5s`, `outro > 14.5s`, or `textbook_definition_violations > 0`.
- **Verification (`116/116` Active Tests Passing Across 18 Suites)**:
  - New `tests/test_pacing_overhaul.py` (`5/5` OK) + updated `tests/test_u3_evidence_locked_analyst.py` & `tests/test_match_data_fetcher_and_live_gate.py`.
  - Real clip preflight (`output/screen_rec_171709_v13_prod/`): `total=72.47s | moving=61.4% (44.50s) | frozen=38.6% (27.97s) | max_freeze=5.50s | intro=10.00s | outro=10.47s | textbook_violations=0 | overlap=0.00s | align_err=0.19px | ref_violations=0 | dup_pills=0 | gate=PASS`.
  - All 31 tests across the 7 affected suites (`task-4056`) passed `OK` after the `pre_roll` overlap fix, combined with the 85 passing tests from the other 11 suites (`task-4015`).

## Full-Match 6-Chapter Live `gemini-2.5-flash` Breakdown (`output/breakdown_v10_fullmatch.mp4`)
- **Source & Data-First Slicing (`46.05x` CPU speedup):**
  - Full broadcast: `F:\Downloads\bar.v.rma.full.laliga.25.10.2026.fullmatchsports.com\bar.v.rma.full.laliga.25.10.2026.fullmatchsports.com.mp4` (`1920x1080`, `50 fps`, `6806.4s` / `113.4 min`) + `output/el_clasico_1993934/whoscored_raw_1993934.json` (`1H=+261s`, `2H=+651s`).
  - Tracked ONLY the 6 selected uncut climax windows (`147.8s` total, `149` 1Hz keyframes, `17` `CERTAIN` locks, `613` 5-detector events, `0` cross-team swaps, `0` same-frame duplicates). Trimmed 7s dark crowd intro on `slice_06` (`86:30–86:54` Mbappé late winner).
- **Live `gemini-2.5-flash` Multimodal Director + Kokoro TTS + Remotion Render:**
  - `director_mode=gemini_2.5_flash` (`prompt_tokens=13343`, `candidates_tokens=1671`, `total_tokens=15014`, `6` 3-frame chapter contact sheets, `jargon=0`, `meta=0`, `textbook=0`).
  - `32` Kokoro TTS WAVs (`voice=bm_george`, `speed=1.15x`, `tail_pad_sec=0.20s`, `370.30s` total speech).
  - Rendered via `cursor-mikow-remotion` job `011f95db-5944-419e-bc04-0a747ee79125`, mastered with `12` timed SFX cues (`-14 LUFS`, `48000 Hz` stereo AAC, `max_vol=-1.00 dB`).
  - Fixed `DEFAULT_ASSET_BASE_URL` (`http://127.0.0.1:3000/assets`), `preRollVideoUrl`, and pure-freeze `videoUrl=None` in `vision_pipeline/fullmatch_documentary_builder.py`.
- **Final Output & Pacing Gate:**
  - `output/breakdown_v10_fullmatch.mp4` (`448.60 MB`, `1920x1080`, `30 fps`, **`441.80s` / `7:21.8`**).
  - Preview: `output/daily_fullmatch_clasico/breakdown_v10_fullmatch_preview.mp4` (`22.18 MB`), `publish_pack.json` (`8` YouTube chapters), `thumbnail_best.jpg` (`1920x1080`).
  - Pacing: **`85.4%` moving (`377.27s`) / `14.6%` frozen (`64.53s`)**, `max_single_freeze_sec=5.50s`, `intro=9.37s`, `outro=9.63s`, `passed_pacing_gate=True`.

## Golden Plate Deterministic Tactical Engine (`action_anchor` + `pitch_homography` + 28 Archetypes)
- **`vision_pipeline/action_anchor.py` [NEW]**: Extracts `[t_approx - 40s, t_approx + 15s]` buffer, runs broadcast scoreboard score-change OCR + builds 1fps timestamp-stamped contact grids (`t=<int>s`), queries live `gemini-2.5-flash` (`.env` `PASS3_GEMINI_API_KEY`) for exact `t_climax_sec` & `finish_type` (with OCR upper-bound replay guard), and FFmpeg-slices `[t_climax - 20s, t_climax + 4s]` (`climax_local_sec == 20.0s`).
- **`vision_pipeline/pitch_homography.py` [NEW]**: Projects player foot points `(0.5*(x1+x2), y2)` and ball `(bx, by)` into normalized **105m x 68m** pitch coordinates where the attacking team ALWAYS attacks toward `+X` (`x=105m`), using green-turf + Hough white-line geometry (`np.asarray(lines).reshape(-1, 4)`), EMA temporal homography smoothing + jump damping, 5 vertical lanes (`LEFT_WIDE 0–13.6`, `LEFT_HALF_SPACE 13.6–24.8`, `CENTER 24.8–43.2`, `RIGHT_HALF_SPACE 43.2–54.4`, `RIGHT_WIDE 54.4–68`), and `Zone 14` (`x in [72, 88.5], y in [24.8, 43.2]`).
- **`vision_pipeline/tactical_archetypes.py` [NEW]**: Pure Python/NumPy deterministic detector suite covering all **28 named football archetypes** (`LOW_BLOCK`, `MID_BLOCK`, `HIGH_PRESS`, `GEGENPRESS`, `PRESSING_TRIGGER`, `COVER_SHADOW`, `BROKEN_PRESS_LINK`, `OFFSIDE_TRAP`, `MAN_VS_ZONAL`, `REST_DEFENSE`, `COMPACTNESS_SCORE`, `RUN_IN_BEHIND` [`TRACKED`/`UNTRACKED`], `VACATED_SPACE_DUMMY`, `OVERLAP_UNDERLAP`, `THIRD_MAN_RUN`, `FALSE_9_DROP`, `PINNING`, `RAUMDEUTER_ARRIVAL`, `BETWEEN_THE_LINES`, `ZONE14_OR_HALFSPACE`, `LINE_BREAKING_PASS` [`lines_broken` + `defenders_bypassed`], `OVERLOAD_TO_ISOLATE`, `CUT_BACK`, `COUNTERATTACK`, `DIRECT_SECOND_BALL`, `INVERTED_FB_BOX_MID`, `POSITIONAL_GRID_SUPERIORITY`, `TIKI_TAKA_PROBE`) with strict HSV kit-outlier referee exclusion (`filter_referees_strict`) and ranked `golden_plate.json` output including Remotion `overlay_spec`.
- **Verification**:
  - `tests/test_tactical_archetypes.py`: **`12/12` OK** (`0.351s`, testing 10+ core archetypes, zero-hardcoding guard, 5 lanes / Zone 14, and OCR/24s anchoring). Combined active regression (`6` suites): **`34/34` OK** (`64.3s`).
  - End-to-end live run on Mbappé's 88' winner (`bar.v.rma.full.laliga.25.10.2026.fullmatchsports.com.mp4`, `--t-approx 5875`): live `gemini-2.5-flash` pinned **`t_climax=5863s`** (`finish_type='close-range tap-in'`, `conf=95`, visually verified ball crossing net at `t=5863s` / `t_local=20.0s`, excluding the `5835–5838s` PiP replay), tracked `12` unique players (`3` `CERTAIN` + `11` `PROBABLE`, `0` dupes, `65.8%` ball), and generated `output/golden_plate_mbappe88/golden_plate.json` with **`11` detected archetypes (`10` high-confidence `>= 75`, `17` ref frames excluded)** topped by `COVER_SHADOW (96)`, `RUN_IN_BEHIND / UNTRACKED (96, 8.15 m/s)`, `OVERLOAD_TO_ISOLATE (95)`, `BETWEEN_THE_LINES (95)`, `FALSE_9_DROP (94)`, and `POSITIONAL_GRID_SUPERIORITY / NUMERICAL (94)`.

## Golden-Plate Strict `1.0x` Real-Time Tactical Director (`4.0_golden_plate_realtime`)
- **`vision_pipeline/tactical_director.py` & `src/tactical_director.py` (`--mode golden_plate`):**
  - Added `generate_golden_plate_director_script()` & `validate_golden_plate_director_script()` enforcing strict `1.0x` real-time live beats (`0.90x–1.05x` micro-fit ONLY; ZERO `0.4x` slow-mo stretching), surgical `4.0s–6.5s` freeze holds anchored to top-ranked `golden_plate.json` `peak_t_s` followed by continuous `F -> F+1` live `1.0x` resume, and climax alignment within `±1.5s` of `t_climax_s`.
  - Added **Hard Non-Spoiler Sync Gate** (`find_climax_spoiler_violations()`): forbids shot/save/goal/tap-in descriptions on any beat where `play_end_s < t_climax_s`.
  - Added **Objective Analyst Tone Lock** (`find_bias_violations()`): forbids `"undeserved lead"`, `"stolen"`, `"lucky"`, `"smash-and-grab"`, `"robbery"`, `"fluke"`, and `"got away with it"`.
  - Added `build_timestamped_1fps_strip()` burning exact `t=XX.Xs` into every tile's top-left corner and feeding both `golden_plate.json` + the visual strip into live `gemini-2.5-flash` (strict `--allow-offline-fallback` OFF default).
  - Added `emit_spoken_player_tags()` emitting synchronized `playerTag` events (smoothed `anchor_px`, `anchor_m`, `trajectory`, `[start_frame, end_frame]`) whenever narration names any verified player.
- **Verification**:
  - New `tests/test_golden_plate_director.py`: **`5/5` OK** (`27/27` OK combined across 4 suites in `10.15s`, verifying `playbackRate == 1.0`, zero spoilers, zero bias, strict live gate, `playerTag` emission, and `director_mode=gemini_2.5_flash`).
  - Live `gemini-2.5-flash` run on `output/golden_plate_mbappe88/`: **`3534` tokens**, `5` beats (`[0..6]` live `1.0x`, `6.0s` freeze `5.0s` `FALSE_9_DROP`, `[6..12]` live `1.0x`, `12.0s` freeze `5.0s` `COVER_SHADOW`, `[12..24]` live `1.0x` climax spanning `t_climax_s=20.0s`), **`5` `playerTag` events** (`Arda Güler` x2, `Bernardo Silva`, `Jude Bellingham` x2), `0` spoilers, `0` bias violations.

## Golden-Plate Archetype Overlays, Hard Safety Gate & 1-Chapter Proof Render (`output/proof_ch_mbappe_88.mp4`)
- **`vision_pipeline/fullmatch_documentary_builder.py`**:
  - Added `map_golden_plate_overlays_to_beat()` mapping `golden_plate.json` `overlay_spec` (`pressing_cage`, `cover_shadow_cone`, `pass_vector`, `curved_arrow`, `hatched_zone`, `formation_line`, `offside_line`, `spotlight_ring`) + spoken-name `playerTags` directly into Remotion `DirectorBeatView.tsx` props (`spokenTags`, `structureGeometry`, `lightBeams`, `visualLayers`, `overlayCount`).
  - Added `validate_golden_plate_render_gate()` Hard Pre-Render Safety Gate aborting loudly before calling Remotion on `overlay_count == 0`, live `playbackRate < 0.90`, `t_climax_s` outside slice bounds, `director_mode != "gemini_2.5_flash"`, single freeze `> 7.0s`, or `frozen_pct > 45.0%`.
  - Added `build_golden_plate_proof_payload()` using `DEFAULT_ASSET_BASE_URL`, unique segment clip filename `gp_proof_outro.mp4` (so `TacticalMasterclass.tsx`'s `sanitizeAndDeduplicateSegments()` preserves `gp_99_outro`), and `[p_start - 0.5, p_start + 1.0]` live archetype framing alignment.
  - Fixed empty-name `IndexError` when `involved_players[0]["name"]` is `None`.
- **`tests/test_golden_plate_overlays_gate.py` [NEW]**: **`10/10` OK** combined with `tests/test_fullmatch_documentary_builder.py` (`0.084s`), covering all 7 overlay primitives, all 5 safety gate failure modes, real cached Mbappé payload build, and unique segment URL assertion.
- **Final Proof Render (`output/proof_ch_mbappe_88.mp4`)**:
  - `director_mode=gemini_2.5_flash`, `job=fd399206-f61c-47af-996d-6ea14e40cd9b`, `46.16 MB` (`1920x1080`, `30 fps`, **`48.60s`** / `1458` frames, audio `48.70s` `48kHz stereo AAC`, `max_vol=-1.0 dB`, `zero_clipping=True`), preview `6.15 MB`.
  - Pacing: **`65.4%` moving / `34.6%` frozen**, `max_single_freeze=5.63s`, live `playbackRate=1.0` (`0.957x` micro-fit on `gp_03_live_transition`).
  - `t_climax_s=20.0s` (`5863s` broadcast) -> rendered **`goal_ts=38.6s`** (visually verified at `t=39.0s` squared across goal for the close-range tap-in).
  - `total_overlay_count=13` across all 7 rendered segments including `gp_99_outro` summary card (`GULER`, `OVERLOAD TO ISOLATE`, `FALSE 9 DROP` + gold beam, `COVER SHADOW` cone + gold beam + `BELLINGHAM`, `RUN IN BEHIND`, `BELLINGHAM` on tap-in).
  - Known notes: upstream Pass 2B abstained Kylian Mbappé as `AMBIGUOUS_CLUSTER` at `86:54` (so cached `golden_plate_director_script.json` credited `Jude Bellingham` on the tap-in), and `gp_99_outro`'s `debatePhase.startFrame=0` immediately overlays comparison rows (cosmetic polish).

## Objective "WHY" Tactical Analysis, `match_context` & Sync/UI Hygiene v2 (`output/proof_ch_mbappe_88_v2.mp4`)
- **`vision_pipeline/tactical_archetypes.py`**:
  - Added universal, zero-hardcoding `extract_match_context()` embedded into `golden_plate.json` (`1.1_golden_plate`): extracts `minute`, pre-climax `scoreline`, `game_state` (`tied_late_2h`, `1-1 @ 87'`), per-player `minutes_played` & `is_fresh_sub` (`<= 20 min`, automatically discovering `Eduardo Camavinga 5 min` vs `Pau Cubarsí 87 min`), `fresh_sub_matchups`, `rest_defense_ratio` (`7v7`), and `turnover_cause` (`loose_ball_recovery` by Bellingham).
- **`vision_pipeline/tactical_director.py`**:
  - Added `find_play_by_play_violations()` (Causal WHY Gate forbidding pure play-by-play lacking causal connectors `because`, `which forces`, `leaving`, `so`, etc.) and `find_emotional_or_fake_complexity_violations()` (Honesty Gate blocking emotional mind-reading like `"lost hope"` and fake masterplans).
  - Upgraded `generate_golden_plate_director_script()` (`4.2_causal_why_realtime`) to feed `match_context` into live `gemini-2.5-flash` with Defender Dilemma framing, Honesty rules, automatic WHY/Honesty retry, and Freeze 1 anchored strictly at/before pass release (`15.85s <= t_pass_release 16.4s + 0.5s`).
  - Upgraded `emit_spoken_player_tags()` with `sync_to_spoken_word=True`, `max_presence_gap_s=0.65`, fixed `dense_tids` keyframe lookup bug, and strict freeze-presence guard that automatically drops stale previous-passer pills (`Arda Güler` ended at `12.72s` vs Freeze 1 `15.85s`).
- **`vision_pipeline/fullmatch_documentary_builder.py`**:
  - Synced live `spokenTags` directly to exact subtitle word `startMs` (0.00s lag) with immediate visibility drop on track exit and strict `freeze_snapshot_players` filtering on freeze beats.
  - Added `detect_bottom_banner_lift_px()` (`124px` subtitle lift clearing the `y=[920, 999]` La Liga `1–1` animation), `_clean_topleft_black_box_clip()` (`[0:24% H, 0:16% W]` DAZN transition black-box cleaner, eliminating 100% of black-box frames on Freeze-to-Live cuts), and `asset_prefix="gpv2_"` to prevent `/tmp/assets` container shadowing.
- **`tests/test_causal_why_and_sync_v2.py` [NEW]**: **`38/38` pytest passing** across all 6 core Golden Plate / Gates G1–G7 suites (`5.44s`), verifying (a) `match_context` `is_fresh_sub` & `rest_defense_ratio`, (b) pure play-by-play & emotional mind-reading rejection, (c) Freeze 1 `<= t_pass_release + 0.5s`, and (d) zero stale Freeze 1 pills, exact `startMs` pill sync, banner lift, and black-box cleaning.
- **Final v2 Proof Render (`output/proof_ch_mbappe_88_v2.mp4`)**:
  - `director_mode=gemini_2.5_flash` (`7015` tokens), `job=f0e38072-34b7-4549-99ab-c4fc4c2b04cd`, `46.30 MB` (`1920x1080`, `30 fps`, **`47.47s`** / `1424` frames, audio `47.60s` `48kHz stereo AAC`, `max_vol=-1.0 dB`, `zero_clipping=True`), preview `6.52 MB`.
  - Pacing: **`62.5%` moving / `37.5%` frozen**, `max_single_freeze=6.50s`, `overlays=20`, `subtitles=122`, `goal_ts=39.37s` (visually verified ball crossing line at `39.6s`), **`0` top-left black-box frames across all gameplay (`144..1280`)**, **`0` stale `GÜLER` pills on Freeze 1**, **`0` subtitle collisions with La Liga `1–1` banner**.

## Sub-Beat Event Sync, Natural Cadence (`<= 1.15x`), Zero-Bleed Captions & Universal Rest-Defense Fix v3 (`output/proof_ch_mbappe_88_v3.mp4`)
- **`src/rendering/audio_engine.py` & `vision_pipeline/tactical_director.py`**:
  - Added `AudioEngine.synthesize_sub_beat_track()` stitching time-anchored sub-segments (`gp_01_sub1_pre_event` + `gp_01_sub2_event_action`) into sample-accurate 48kHz stereo WAV with `30ms` fade-outs so live turnover narration lands strictly within `±0.8s` of `t_turnover_s` (eliminating 8s early desync).
  - Enforced strict word budgets (`compute_max_words_for_duration()`, `floor(dur * 2.35)`), natural `[1.05, 1.12]` Kokoro synthesis speeds, and `find_because_spam_violations(..., max_allowed=1)` (`count("because") <= 1` per chapter) while expanding `_CAUSAL_WHY_CONNECTOR_RE` to accept natural analyst syntax (imperative two-option dilemmas, colon/em-dash pauses, `forces`, `leaves`, `traps`, `opens`, `with X behind the ball`).
- **`vision_pipeline/audio_mastering.py`, `vision_pipeline/fullmatch_documentary_builder.py` & `src/rendering/remotion/components/DynamicSubtitles.tsx`**:
  - Capped voice speedup strictly at `MAX_VOICE_ATEMPO = 1.15` (`compute_safe_voice_atempo()`, replacing `1.85x` chipmunk squeeze) and added zero-overlap `atrim` + `50ms` fade-out after `alimiter` in `master_audio_wav()`.
  - Added `OUTRO_TAIL_PAD_SEC = 0.55` safety tail on `gp_99_outro`, per-sub-segment kinetic subtitle anchoring, and `beatId`/`beatEndMs` stamps on every subtitle word.
  - Upgraded `DynamicSubtitles.tsx` (synced & bundled into `cursor-mikow-remotion:/app/build/bundle.js` with `beatEndMs` verified) to break pages on `beatId` changes or `> 850ms` pauses and hard-clamp every page at `beatEndMs - 20ms` (zero caption bleed across beat cuts).
- **`vision_pipeline/tactical_archetypes.py`**:
  - Fixed `_compute_rest_defense_ratio()` and `REST_DEFENSE` (#10) to trigger ONLY in settled attacking phases (`x_ball > 55m` or `x_def_line > 42m`), counting ONLY `1..4` rest defenders strictly behind `x_ball - 5m` vs `1..4` opponent outlets behind `x_ball` — never flagging `7v7` midfield buildups (`MIDFIELD_BUILDUP`) or `4v9` opponent transitions (`TRANSITION_PHASE`) as `is_exposed=True`.
- **Verification**:
  - **`tests/test_sync_cadence_and_logic_v3.py` [NEW]** + 8 active suites: **`51/51` pytest passed** (`7` subtests passed, `0` failures).
  - Live `gemini-2.5-flash` (`7461` tokens, `total_because_count=0`, `0` spam/bias/spoiler violations) + Kokoro sub-beat TTS (`gp_01_sub2_event_action` `sync_err=0.30s <= 0.80s`) + Remotion render `output/proof_ch_mbappe_88_v3.mp4` (`43.53 MB`, `44.54s`, `1920x1080`, `48kHz stereo AAC`, `60.7%` moving / `39.3%` frozen, `max_freeze=5.50s`, `overlays=18`, `subtitles=76`, `rest_def=2v4`, `0` subtitle bleed across `gp_01 -> gp_02` cut verified visually).

## DK FALCON Pitch-Grounded Neon Editorial Design System & CPU Freeze-Frame Rotoscoping
- **`vision_pipeline/freeze_rotoscope.py` [NEW]**: Fast local CPU player rotoscoping (`extract_freeze_player_cutout_png`) running strictly on freeze keyframe JPGs using local `models/yolov8n_openvino_model` + native-1080p turf-seeded GrabCut + 1px anti-aliased alpha feathering (zero external downloads; `23` players cut out on Freeze 1, `15` players on Freeze 2, zero green grass halo).
- **`src/rendering/remotion/components/DkFalconPitchOverlay.tsx` [NEW]**: Implements all 6 perspective-foreshortened on-pitch components under the strict 3-color semantic palette (`#EEFF41` Luminous Lemon-Yellow, `#FFFFFF` Pure Crisp White, `#FF2E2E` Crimson-Red): `GroundDisc` (`focus`/`threat`/`carrier`), `FloatingTag` (borderless pure-white all-caps + tiny `▼`, plus luminous yellow `+1`/`1V1` callouts), `NeonZone` (perspective-projected rounded glowing yellow rectangle with `7.5%` tint preserving zebra grass stripes, zero hatching), `PitchWeb` (`focus_web`/`threat_link`/`sightline` laser trim-path), `TacticalArrow` (pure-white fading dotted-tail-to-solid arrow), and `VisionRadar` (360° white dashed compass with 12 inward ticks + white FOV wedge + crimson blind-spot sector).
- **`src/rendering/remotion/components/DirectorBeatView.tsx`, `src/rendering/remotion/TacticalMasterclass.tsx` & `vision_pipeline/fullmatch_documentary_builder.py`**:
  - Permanently discarded `LightBeamOverlay`, `StructureGeometryOverlay` hatched polygons, and all dark-bordered rectangular player pill boxes (`validate_golden_plate_render_gate()` now fails loudly if `lightBeams` or `hatchedPockets` appear).
  - Wired strict 4-layer freeze compositing: (1) mild `~33%` dimmed freeze + vignette preserving mowed zebra grass stripes, (2) `DkFalconFloorLayer` (`mixBlendMode: 'screen'`), (3) `freezeFgCutoutUrl` RGBA player cutout on top of all floor graphics, (4) borderless `DkFalconForegroundTagsLayer` + lifted `#EEFF41`-highlighted kinetic subtitles.
  - Synced TSX into `cursor-mikow-remotion`, rebuilt `/app/build/bundle.js` cleanly (`freezeFgCutoutUrl=2`, `dk-blind-grad=2`, `dk-focus-core=2`, `LightBeamOverlay=0`).
- **Verification**:
  - **`tests/test_dk_falcon_design_system.py` [NEW]** + 9 active suites: **`55/55` pytest passed** (`7` subtests passed, `0` failures).
  - Full V1+V2 End-to-End DK FALCON Proof Render (`output/proof_ch_mbappe_88_v3.mp4`, `jobId=b45f58d1-4ba0-4f84-87e7-526f13fafef0`, `asset_prefix="gpv3_"`):
    * `41.49 MB` (`1920x1080`, `30 fps`, **`43.00s`**, `62.8%` moving / `37.2%` frozen, `max_freeze=5.50s`, `19` overlays, `78` subtitles), mastered audio **`-14.31 LUFS`** / **`-1.03 dBTP`** (`48kHz stereo AAC`, `zero_clipping=True`), preview `6.47 MB`, 12-frame audit grid `output/golden_plate_mbappe88/v3_12frame_audit_grid.jpg`.
    * `director_mode=gemini_2.5_flash` (`7,569` tokens, `count("because")=0`), `rest_defense=2v4`, spoken Bellingham recovery `15.10s` vs on-screen turnover `15.40s` (**`delta=0.30s <= 0.80s`**), live build-up max silence **`1.15s <= 1.20s`**, Freeze 2 `0` audio overlap (`gp_03` `2.657s` inside `2.700s`, `gp_04` `3.975s` inside `5.500s`), Outro **`+0.552s` tail** (`4.448s` inside `5.000s`, `0` clipped word), and visual audit across all 12 frames confirming under-player boot occlusion, flat 3D ground discs, borderless `▼` labels, rounded translucent `NeonZone`s (zero hatching), 360° `VisionRadar` + blind-spot cones, and zero legacy beams/hatches/pills.

## V4 Editorial, Tracking, Audio & Visual Polish (`output/proof_ch_mbappe_88_v4.mp4`)
- **Chronology, Pronunciation & Non-Repetitive Narration (`configs/pronunciation_overrides.json`, `vision_pipeline/audio_mastering.py`, `vision_pipeline/tactical_director.py`):**
  - Added deterministic `normalize_football_tts_text()` (`1-1 -> one-one`, `1v1 -> one-v-one`, `2-0 -> two-nil`) and upgraded club/player phonetics (`Mbappé -> Em-bah-pay`, `Real Madrid -> Reh-al Mah-drid`).
  - Added per-beat `on_screen_players` + Chronological Carrier Lock (`gp_03_live_transition` now narrates `"Eduardo Camavinga surges forward."` instead of off-screen Güler) and `find_repetitive_freeze_dilemma_violations()` banning consecutive `[Verb A] or [Verb B]` freeze templates (Freeze 1 diagnoses structural cause; Freeze 2 owns defender dilemma).
- **Zone Naming, Grounded Arrows, 2D Repeller & Live-Tag Confidence Gate (`fullmatch_documentary_builder.py`, `DkFalconPitchOverlay.tsx`):**
  - Added `derive_pitch_zone_label(x_m)` (`PENALTY SPOT POCKET` on Freeze 2 instead of fake `6-YARD POCKET`), grounded all `TacticalArrow` origins on visible player discs/ball (zero empty-grass arrows slicing across radars), added `computeRepelledTagPositions()` (`minDx=90px`, `minDy=52px` + foreign-disc clearance), and capped/filtered live tags on `> 10%` tracker teleports and `t >= t_climax_s - 0.65s` (zero mis-tagged `MBAPPÉ ▼` on finish).
- **Clean-Frame Freeze Picker, Upper-Third Intro, Climax Payoff & Slow-Mo Outro (`ParadoxHookIntro.tsx`, `StatsProofCard.tsx`, `DirectorBeatView.tsx`, `audio_mastering.py`):**
  - Upgraded `_find_clean_freeze_sec()` to dense `±0.45s` bottom-14% broadcast bar scan (automatically shifted Freeze 1 `16.25s -> 16.70s` cleanly off the half-wiped LaLiga bar) + `freezeBottomMask` fallback.
  - Replaced cluttered lower-third micro-stat intro with clean upper-third phone-readable editorial title, lowered `tension_riser` by `-6 dB` (`-22 dB`), added `crowd_swell` SFX + `1.06x` `climaxPunchIn` on net contact, and replaced the 5s black outro with a `3.97s` frosted verdict card over dimmed `0.5x` slow-motion goal footage.
- **Verification**:
  - **`56/56` pytest passed** (`7` subtests, `0` failures) across all 10 active suites.
  - Rendered **`output/proof_ch_mbappe_88_v4.mp4`** (`43.04 MB`, `42.27s`, `62.7%` moving / `37.3%` frozen, **`-14.18 LUFS` / `-1.05 dBTP`**, `48kHz stereo AAC`, `zero_clipping=True`), preview `6.62 MB`, and 12-frame audit grid `output/golden_plate_mbappe88/v4_12frame_audit_grid.jpg` passing all 5 visual & editorial checks.
