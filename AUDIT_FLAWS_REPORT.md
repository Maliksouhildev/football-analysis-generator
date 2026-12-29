# Root-Cause Audit Report — `output/proof_ch_mbappe_88.mp4`

> **Audit Scope:** Strictly read-only forensic audit of the full pipeline (`full_clip_tracker_sync.py`, `team_kit_classifier.py`, `tactical_archetypes.py`, `tactical_director.py`, `fullmatch_documentary_builder.py`, `audio_mastering.py`, `pronunciation_overrides.json`, Remotion `TacticalMasterclass.tsx` / `DirectorBeatView.tsx` / `StructureGeometryOverlay.tsx` / `LightBeamOverlay.tsx` / `SpotlightLoupeOverlay.tsx` / `DynamicSubtitles.tsx` / `ParadoxHookIntro.tsx` / `StatsProofCard.tsx`, and test suites). **Zero production code has been modified.**

---

## Executive Summary — Why `proof_ch_mbappe_88.mp4` Failed Human Review

The render passed `pytest` (`23 passed`), `validate_golden_plate_render_gate()`, and transition luma checks while shipping **six compounding, show-stopping defects**:

1. **1-Character Plural Typo Broke Match Substitutions:** `full_clip_tracker_sync.py` reads `subbedInExpandedMinutes` (plural) instead of WhoScored's `subbedInExpandedMinute` (singular), so Pass 3 ran with the **Minute-0 Starting XI** at minute 87 — leaking subbed-off players (`Bernardo Silva`, `Xavi Espart`) and hiding actual subs (`Eduardo Camavinga`, the goal's assister!).
2. **Severe Multi-Track Identity Corruption & GK Inversion:** Barcelona's green-kit goalkeeper (`Joan García`) is labeled as Real Madrid GK `Andrii Lunin` (`T51`) at `t=18s` and as Real Madrid outfielder `Eduardo Camavinga` (`T56`) at `t=19–22s`. Meanwhile `T13` ID-swaps from Bellingham onto Camavinga (`#6`), actual `#5` Bellingham (`T32`) goes unlabeled, and the `MBAPPE` ring floats off-target near `#5` Bellingham at `86:50` due to **three simultaneous bugs** (3–4s early spoken-word timing + 1Hz keyframe lag during whip-pan + `yp <= 72.0%` vertical clamp).
3. **The Decisive Assist Chain Was Completely Skipped:** WhoScored ground truth records an iconic 5-step counter-attack (`86:49` Güler 30m `Throughball` → `86:51` Camavinga 1v1 `TakeOn` past Cubarsí → `86:53` Camavinga `IntentionalAssist` cut-back → `86:54` Mbappé tap-in). None of it is fed to Gemini, neither `LINE_BREAKING_PASS` nor `CUT_BACK` fired, and the two freezes stop at `86:37` (while Barcelona had possession!) and `86:44` (the turnover), forcing Gemini to write vague 11-word filler.
4. **Broadcast Telestrator Capabilities Exist in Remotion — And Are Disabled by the Python Builder:** `DirectorBeatView.tsx`, `StructureGeometryOverlay.tsx`, and `SpotlightLoupeOverlay.tsx` already support `1.4x` focal zoom, 45% pitch spotlight dimming, back-4 defensive chains, and hatched open-space gaps. `build_golden_plate_proof_payload()` explicitly hardcodes `backdropDimOpacity: 0.0`, omits `zoomTarget` and `spotlightActors`, and emits only **one** mutually exclusive primitive per freeze (falling back to a tiny hardcoded `dx=-9, dy=4` synthetic arrow into empty grass on `gp_02`).
5. **ZERO Kinetic Subtitles Rendered (Silent Schema Mismatch):** `fullmatch_documentary_builder.py` writes `{"text", "start", "end"}` (seconds), while `DynamicSubtitles.tsx` reads `{"word", "startMs", "endMs"}` (milliseconds). Every caption renders as `undefined`, leaving the entire video subtitle-less.
6. **Inaudible Music, Mispronounced Names, and Leaked Debug Chrome:** `bg_music.mp3` (`-22.2 dB` mean) multiplied by `volume={0.11}` lands at **`-41 dB`**, Kokoro pronounces `"Kylian Mbappé"` as `"Kylie-an Em-bar-pay"`, and internal engineering strings (`GOLDEN PLATE · DETERMINISTIC PROOF`, `1.0× MATCH RECEIPT`, `GEMINI 2.5 FLASH`, `CLIMAX PIN: t=20.0s`) appear across the intro, live beats, and outro.

---

## 1. Player Identity & Track Binding Flaws

### 1.1 Root Cause of Subbed-Off Player Leakage (`Bernardo Silva`, `Xavi Espart`)

- **Location:** `vision_pipeline/full_clip_tracker_sync.py:L109-L114`
- **Code:**
  ```python
  is_starter = bool(p.get("isFirstEleven"))
  sub_in = p.get("subbedInExpandedMinutes")   # BUG: WhoScored key is singular "subbedInExpandedMinute"
  sub_out = p.get("subbedOutExpandedMinutes") # BUG: WhoScored key is singular "subbedOutExpandedMinute"
  ```
- **Cause → Effect:**
  - Actual keys in `output/el_clasico_1993934/whoscored_raw_1993934.json` are `subbedInExpandedMinute` and `subbedOutExpandedMinute` (singular).
  - Both `.get()` calls **always return `None`**. For an `86:32–86:56` clip, `load_whoscored_context()` returned the **Minute-0 Starting XI** instead of the actual players on the pitch:
    - **Leaked subbed-off players (kept in Pass 3 roster):** Bernardo Silva (`#20`, off `82'`), Federico Valverde (`#8`, off `64'`), Xavi Espart (`#12`, off `29'`), Fermín López (`#7`, off `76'`).
    - **Hidden active subs (missing from Pass 3 roster):** **Eduardo Camavinga (`#6`, on `82'`)**, Denzel Dumfries (`#24`, on `64'`), Alejandro Balde (`#3`, on `29'`), Frenkie de Jong (`#21`, on `76'`), Karim Adeyemi (`#14`, on `87'`), Gabriel Jesus (`#9`, on `88'`).
  - Pass 3 (`pass3_vision_cache.json`) misread `#10` on `T2` as `"20"` and matched it to subbed-off **`Bernardo Silva`**, and mapped `T26` to subbed-off **`Xavi Espart`**.
  - `load_out_of_roster_players()` in `vision_pipeline/tactical_director.py:L3645-L3683` only patched the symptom downstream in the Director — it never fixed Pass 3's roster ingestion, so Pass 3 still could not recognize Camavinga (`#6`) or Balde (`#3`) at all.

### 1.2 Multi-Track Identity Corruption & GK Team Inversion (Forensically Verified on Source Frames)

Visual inspection of every Real Madrid track ID rendered directly onto raw frames `t=18s..22s` (`86:50–86:54`) proves severe upstream track corruption inside `output/golden_plate_mbappe88/track/tracking_report.json`:

| Track ID | Real Player on Frame (`t=18s–22s`) | Pipeline Assigned Identity | Exact Root Cause |
| :--- | :--- | :--- | :--- |
| **`T51`** | **Joan García** (BAR green GK, right goal) | `Andrii Lunin` (**REA GK**) | `vision_pipeline/team_kit_classifier.py:L317-L349` `assign_gk_team_roles()` assumes `home_attack_sign=+1` means Home defends Left. In the 2nd half, BAR (`HOM`) defends the **RIGHT** goal, inverting both GK labels! |
| **`T56`** | **Joan García** (BAR green GK, same person!) | `Eduardo Camavinga` (**REA outfield**, `foot_dist=2.0px`) | Tracker fragmented the green GK into a new ID `T56` at `t=19s`, kit classifier failed to mark `T56` as `GK` and labeled him outfield `REA`, then Pass 2B locked `86:51` Camavinga's `TakeOn` directly onto Barcelona's goalkeeper! |
| **`T13`** | **Jude Bellingham (`#5`)** at `86:44–86:46` → **Eduardo Camavinga (`#6`)** at `86:50–86:52` | `Jude Bellingham` (entire clip) | BoT-SORT / BoxMOT ID-swap when Bellingham and Camavinga crossed during the `86:46–86:48` layoff; `T13` visually wears `#6` with braids driving into the right box at `t=19s`, yet retains `Bellingham`'s Pass 2B lock. |
| **`T32`** | **Actual Jude Bellingham (`#5`)** celebrating arms wide at `t=21s` | `UNLABELED` | Post-swap track spawned at `t=11s` after `T13` jumped onto Camavinga; never received a Pass 2B lock or Pass 3 jersey read. |
| **`T2`** | **Actual Kylian Mbappé (`#10`)** running central → tapping in at `t=21s` (`x=1337, y=522`) | `Bernardo Silva` (Pass 3) → overridden to `Kylian Mbappé` | Pass 3 misread `#10` as `"20"` against the stale Starting XI; Pass 2B abstained (`AMBIGUOUS_CLUSTER`) at `86:54`. |

### 1.3 Why `MBAPPE` Ring Missed & Locked Near `#5` Bellingham at `86:50` (`t=30.2s`)

`T2` actually **is** Kylian Mbappé (`#10`), arriving at the penalty spot at `t=20s` and tapping in at `t=21s` (`86:53–86:54`). The ring appeared floating near `#5` Bellingham at `86:50` due to **four compounding bugs**:

1. **Spoken-Word Timing Offset (3–4s Too Early):**
   - `vision_pipeline/tactical_director.py:L345-L354` places a live `playerTag` at `play_start_s + (match_pos / len(words)) * dur_s`.
   - On the 12-second climax beat (`12.0s–24.0s`), Gemini mentioned `"Kylian Mbappé"` mid-sentence, mapping `start_sec = 16.73s, end_sec = 18.40s` (`86:48–86:50`) — **3 to 4 seconds BEFORE Mbappé reaches the box or touches the ball (`86:53–86:54`)!**
2. **1Hz Keyframe Linear Interpolation Lag During Camera Whip-Pan:**
   - `tactical_timeline.json` exports **only `keyframes_1hz`** (1 sample per second = every 50 raw frames), NOT 30fps trajectories.
   - `vision_pipeline/fullmatch_documentary_builder.py:L764-L796` linearly interpolates screen `(x, y)` between 1-second-apart keyframes. During `86:49–86:50` (`t=17s → 18s`), the broadcast camera whip-pans sharply right to follow Güler's 30m through-ball; linear screen interpolation lags **70–120px behind Mbappé**, drifting straight over/beside `#5` Bellingham (`T32`).
3. **Silent `yp <= 72.0%` Vertical Screen Clamp:**
   - `vision_pipeline/fullmatch_documentary_builder.py:L696-L699`:
     ```python
     def _px_to_pct(px: Sequence[float], src_w: int = 1920, src_h: int = 1080) -> List[float]:
         xp = max(4.0, min(96.0, (float(px[0]) / max(1.0, float(src_w))) * 100.0))
         yp = max(8.0, min(72.0, (float(px[1]) / max(1.0, float(src_h))) * 100.0))  # BUG!
     ```
   - Every `spokenTag` anchor and trajectory point passes through `_px_to_pct()` (lines 760, 772). Any player standing in the lower 28% of the 1080p broadcast frame (`y > 778px`, which includes foreground runners and near-side wingers like Güler) has their ring **forcibly pushed upward to `y=72%`**, detaching it from their feet onto grass or onto whoever stands higher up the pitch.
4. **Fragile Box-Track Climax Heuristic:**
   - `vision_pipeline/tactical_director.py:L3705-L3739` assigns the fallback scorer via `score = cx - abs(t_kf - t_climax_s) * 120.0` with no ball-proximity check, no jersey/appearance check, and `t_climax_s = 20.0s` (`86:52`, 2 seconds before the actual `86:54` finish). It only avoided picking `T56` (Barcelona's green GK!) by accident because `T56` was already in `verified_players_map` as Camavinga.

### 1.4 Why Live Player Tags Flash for ~1.5 Seconds and Vanish

- **Location:** `vision_pipeline/tactical_director.py:L352-L353`
- **Code:**
  ```python
  w_start = max(play_start_s, play_start_s + frac * dur_s - 0.25)
  w_end = min(play_end_s, max(w_start + 1.2, play_start_s + frac * dur_s + 1.4))
  ```
- **Cause → Effect:** Every live tag is mathematically hard-capped to **`1.65 seconds`** (~45 frames, including fade-in/out) and keyed strictly to a regex string match of the narration rather than ball possession or off-ball run duration. Consequently, `GULER`, `BELLINGHAM`, and `MBAPPE` blink onto screen for ~1s and disappear instead of persistently tracking the ball carrier and decisive runner through the action.

---

## 2. Narrative & Causal-Chain Script Flaws

### 2.1 Ground Truth vs. What the Video Actually Narrated

Comparing `output/el_clasico_1993934/whoscored_raw_1993934.json` against `output/golden_plate_mbappe88/golden_plate_director_script.json` exposes a complete disconnect from the real football play:

| Match Clock (`clip t`) | WhoScored Ground-Truth Event | What Our Pipeline Did Instead |
| :--- | :--- | :--- |
| `86:37` (`t=5.5s`) | **Barcelona** still holds possession in their own half (Cubarsí → Balde → Koundé). | **Freeze #1 (`gp_02_freeze_cause1`)** stops here on `FALSE_9_DROP` with `involved_players = [track 11, name: null]`. Narrator: *"The attack pulls markers away as movement creates space."* |
| `86:42` (`t=10s`) | Gabriel Jesus (BAR) loses possession (`Pass Unsuccessful`). | Glossed over during live transition. |
| `86:44–86:46` (`t=12–14s`) | **Jude Bellingham (`#5`)** recovers & takes on defender, lays off to **Camavinga (`#6`)**. | **Freeze #2 (`gp_04_freeze_cause2`)** stops here on `COVER_SHADOW`. Narrator: *"A disciplined defensive block forms, cutting off passing lanes centrally."* (Wrong framing — this is the counter-attack launch!) |
| `86:47–86:49` (`t=15–17s`) | **Camavinga** switches wide right to **Arda Güler (`#15`)**, who threads a **30m `Throughball`** `(61.5, 4.0) → (81.9, 29.4)` slicing behind Barcelona's high line. | **COMPLETELY SKIPPED.** No freeze, no telestration, no mention of the through-ball. |
| `86:51–86:53` (`t=19–21s`) | **Eduardo Camavinga (`#6`)** beats **Pau Cubarsí (`#5`)** 1v1 (`TakeOn Successful`) inside the box and squares a **`FastBreak IntentionalAssist` cut-back** `(94.9, 33.6) → (91.9, 46.2)`. | **COMPLETELY SKIPPED.** Camavinga is never even named in the script! |
| `86:54` (`t=22s`) | **Kylian Mbappé (`#10`)** converts the close-range right-foot tap-in (`BoxCentre`). | Narrated generically: *"Kylian Mbappé finishes the close-range tap-in as REA surges into the box."* |

### 2.2 Three Root Causes of Vague Commentary & Missing Assist Chain

1. **WhoScored Event Sequence Is Never Passed to the Director Prompt:**
   - `vision_pipeline/tactical_director.py:L3866-L3930` passes ONLY `golden_plate_archetypes` + a `1600×900` contact sheet of **24 tiny 266×225px thumbnails** (1fps, unreadable jersey numbers and invisible ball).
   - It **never** passes the WhoScored possession chain (`Throughball`, `TakeOn`, `IntentionalAssist`, exact passer → receiver → beaten defender, start/end pitch coordinates).
2. **Decisive Archetypes (`LINE_BREAKING_PASS`, `CUT_BACK`) Failed to Trigger:**
   - In `vision_pipeline/tactical_archetypes.py:L1016-L1060`, both `LINE_BREAKING_PASS` and `CUT_BACK` depend solely on optical-tracker pass segmentation (`for ev in passes:`). Because ball recall dropped during the whip-pan and inside the box — and `T13`/`T56` were ID-swapped — **0 out of 11** detected archetypes in `output/golden_plate_mbappe88/golden_plate.json` are `LINE_BREAKING_PASS` or `CUT_BACK`.
   - Freeze selection (`vision_pipeline/tactical_director.py:L3755-L3780`) picks the top 2 highest-confidence archetypes with `peak_t_s <= t_climax_s - 2.0`, locking onto `FALSE_9_DROP` (`t=5.5s`, BAR possession!) and `COVER_SHADOW` (`t=12.0s`), missing `t=16.5–21.0s` (`86:48–86:53`) completely.
3. **Starved Actor Metadata + Over-Constrained Word Budget Forces Filler:**
   - `involved_names` on `FALSE_9_DROP` is `[]` (only unlabeled `track 11`), and `COVER_SHADOW` names only `Jude Bellingham` (other 2 tracks have `name: null`). Gemini literally has **no ball carrier, no pulled defender, and no pass target** to name.
   - `max_words` (`vision_pipeline/tactical_director.py:L3900`) restricts 5.0s beats to `13 words` (`5.0 * 2.55`), and Rules 2 & 5 (`L3912-L3927`) prohibit unverified specifics without enforcing a structured **Ball Carrier → Pulled Defender → Vacated Corridor → Decisive Pass** causal template.

---

## 3. Visual Storytelling & Telestrator Flaws

### 3.1 Remotion Already Built Broadcast Tools — Python Builder Never Wires Them Up

A side-by-side audit of the Remotion renderer vs. `vision_pipeline/fullmatch_documentary_builder.py:L819-L895, L1130-L1200` shows that almost every high-retention Le Coach / Football Meta visual primitive **already exists in TSX** and is simply left disabled (`0.0` / `undefined`):

| Visual Storytelling Technique | Remotion TSX Capability (Already Implemented) | What `fullmatch_documentary_builder.py` Actually Emits |
| :--- | :--- | :--- |
| **Focal Zoom-In (`1.0x → 1.4x`)** | `DirectorBeatView.tsx:L266-L290` reads `data.zoomTarget: { xPct, yPct, maxScale }` with spring zoom. | **NEVER SET.** `dd` dict (`L1165-L1198`) omits `zoomTarget` completely → flat `1.0x` wide-angle TV on every freeze. |
| **40–50% Pitch Spotlight Dimming / Vignette** | `DirectorBeatView.tsx:L416-L423, L830-L838` dims pitch via `backdropDimOpacity` + radial spotlight mask (`spotlightActors`); `SpotlightLoupeOverlay.tsx:L100-L175` renders grayscale + `brightness(0.68)` with full-color circular lenses! | **EXPLICITLY DISABLED.** Hardcodes `"backdropDimOpacity": 0.0` (`L1196`) and never emits `spotlightActors` or `spotlightLoupe`. |
| **Multi-Player Spotlighting** | `LightBeamOverlay.tsx:L122-L185` supports multiple spotlight beams + pulsing foot rings (`beams[]`). | **Capped at 1 actor.** `L878-L891` emits `beams` ONLY for `pts[0]` — never simultaneously spotlighting ball carrier + pulled defender + off-ball runner. |
| **Connected Back-4 Defensive Line Chains** | `StructureGeometryOverlay.tsx:L234-L289` renders `connectors` (dashed/solid chains linking defenders) and `screeningBarriers`. | **NEVER EMITTED on `gp_02` or `gp_04`.** No defensive back-4 line is computed from defender `(x, y)` coordinates on freeze frames. |
| **Shaded Open-Space Gap Polygons** | `StructureGeometryOverlay.tsx:L142-L201` renders `hatchedPockets` and `pressingCages`. | **Mutually Exclusive `if/elif/else`.** `L837-L868` can only output **ONE** primitive per freeze (either 1 arrow OR 1 triangle), never a layered composition (defensive line + shaded corridor + runner arrow + spotlights). |
| **Synthetic Empty-Grass Arrow Fallback** | — | On `gp_02` (`FALSE_9_DROP`), because `pts` had only 1 actor (`track 11`), `L848-L858` fabricated a synthetic arrow `dx = -9.0, dy = 4.0` (~170px long) pointing into empty grass. |
| **VO-Synced Staggered Draw-On** | Every primitive in `StructureGeometryOverlay.tsx` and `LightBeamOverlay.tsx` honors `appearAtFrame` and spring draw-on (`drawDurationFrames`). | **Hardcoded Simultaneous Pop-In.** `L839-L890` hardcodes `appearAtFrame = 4, 6, 8, 12` (`0.13s–0.40s` into a 5.0s freeze). Everything dumps onto screen immediately, leaving 4.5s of dead static frame with zero visual progression synced to the VO! |

---

## 4. Audio, Pacing & Caption Flaws

### 4.1 ZERO Kinetic Subtitles Rendered — Fatal Schema Mismatch

- **Producer:** `vision_pipeline/fullmatch_documentary_builder.py:L655, L1104, L1219, L1298`
  ```python
  subtitles.append({
      "text": tok,
      "start": round(cursor_sec + ti * step, 3),
      "end": round(cursor_sec + (ti + 1) * step, 3),
  })
  ```
- **Consumer:** `DynamicSubtitles.tsx:L4-L9, L74-L82`
  ```ts
  export interface SubtitleWord {
      word: string;
      startMs: number;
      endMs: number;
      highlight?: boolean;
  }
  ```
- **Cause → Effect:** Wrong keys (`text`/`start`/`end` vs `word`/`startMs`/`endMs`) **and** wrong units (seconds vs milliseconds). `DynamicSubtitles.tsx` sorts `undefined - undefined`, `activePage` evaluates to `undefined` on every single frame, and **zero subtitles render anywhere in the video.**

### 4.2 Kokoro TTS Pronunciation Defects

- **Locations:** `configs/pronunciation_overrides.json:L1-L44` and `vision_pipeline/tactical_director.py:L1877`
- **Defects:**
  1. `"Kylian"` has **no entry** in `pronunciation_overrides.json`, so British Kokoro voice `bm_george` reads it as `"Kylie-an"`.
  2. `"Mbappé": "Em-bah-pay"` — in non-rhotic British `bm_george`, `"bah"` is voiced with a broad R-colored vowel (`"Em-bar-pay"`). Needs `"Kill-ee-an Um-bap-pay"` (tested directly against `bm_george`).
  3. `"Arda"` (missing; only `"Güler"` is listed), `"Camavinga"`, `"Cubarsí"`, and `"Real Madrid"` (missing `"Ray-ahl"` override) are unguarded.
  4. Intro/outro WAVs generated via direct HTTP POST in `build_golden_plate_proof_payload()` bypassed `apply_pronunciation_overrides()` completely.

### 4.3 Monotone Voice, Inaudible Music Bed & Weak SFX

1. **Flat Voice Pacing:** `vision_pipeline/tactical_director.py:L1869-L1878` synthesizes every beat at an identical fixed `speed=1.15` on `bm_george` — no deliberate slower cadence on analytical freezes (`~1.00x–1.05x`), no rising tempo on the counter-attack climax (`~1.12x–1.18x`), and no dramatic micro-pauses before punchlines.
2. **Effectively Muted Music Bed (`-41 dB`):**
   - `F:\DockerRenders\assets\audio\bg_music.mp3` already measures **`mean_volume: -22.2 dB`** (`max_volume: -9.8 dB`).
   - `TacticalMasterclass.tsx:L625` multiplies it by `volume={0.11}` (`-19.2 dB`), pushing the bed down to **`-41.4 dB`** underneath `-14 LUFS` voice — completely inaudible on normal speakers/headphones.
3. **Minimal SFX Design:** `vision_pipeline/audio_mastering.py:L100-L149` only layers subtle `-18..-20 dB` synthetic `freeze_whoosh` / `spotlight_swell` cues — **no tension riser into the through-ball, no crisp telestrator draw tick, and no sub-bass goal impact hit at `86:54`.**

### 4.4 Internal Pipeline / Debug Chrome Leaking Into Broadcast Video

Every single one of these internal engineering labels is visibly rendered on top of the final video:

| Exact File & Line | Leaked Engineering Text Rendered On-Screen |
| :--- | :--- |
| `DirectorBeatView.tsx:L130` | `1.0× MATCH RECEIPT` (persistent top-center pill on every live beat!) |
| `fullmatch_documentary_builder.py:L1062, L1070` | `GOLDEN PLATE PROOF`, `GOLDEN PLATE BREAKDOWN` |
| `fullmatch_documentary_builder.py:L1086-L1096` | `GOLDEN PLATE · DETERMINISTIC PROOF`, `11 DETECTED ARCHETYPES · CLOSE-RANGE TAP-IN`, chips `ARCHETYPES: 11`, `PLAYBACK: 1.0x REAL-TIME`, `CLIMAX PIN: t=20.0s` |
| `fullmatch_documentary_builder.py:L1255-L1289` | `GOLDEN PLATE SUMMARY`, `CAUSAL CHAIN VERIFIED`, `11 DETECTED`, `1.0x REAL-TIME · GEMINI 2.5 FLASH` |

---

## 5. Self-Audit Blind Spots & Required Acceptance Gates

### 5.1 Why Existing Tests (`23 passed`) & Audits Missed Every Flaw

1. **`validate_golden_plate_render_gate()` (`fullmatch_documentary_builder.py:L906-L954`)** and **`tests/test_golden_plate_overlays_gate.py`** only validate **mechanical presence counters** (`overlayCount > 0`, `playbackRate >= 0.90`, `frozen_pct <= 45%`, `director_mode == 'gemini_2.5_flash'`).
   - They NEVER check subtitle schema (`word`/`startMs`/`endMs`).
   - They NEVER check whether `zoomTarget`, `backdropDimOpacity`, `spotlightActors`, or multi-layer geometry exist on freeze beats.
   - They NEVER check whether internal jargon (`GOLDEN PLATE`, `GEMINI 2.5 FLASH`, `MATCH RECEIPT`, `CLIMAX PIN`) appears in viewer-facing UI text.
2. **`tests/test_golden_plate_director.py`** uses **mocked green rectangles** (`np.full((180,320,3), (45,130,50))`) and a **stubbed `_fake_llm`**, so it never tests real prompt quality, never catches missing WhoScored assist chains, and never validates that `load_whoscored_context()` parses WhoScored's real singular `subbedOutExpandedMinute` keys.
3. **Transition Luma Checks** only verified `mean_luma >= 20` (not pure black). They had zero visibility into player-to-ring spatial error, missing subtitles, GK-as-outfielder corruption, flat unzoomed freezes, or mispronounced TTS audio.

### 5.2 Concrete Automated & Visual Acceptance Gates (Must Pass Before Any Future Render Ships)

| # | Gate Name | Automated Assertion / Visual Check | Flaws It Would Have Caught |
| :--- | :--- | :--- | :--- |
| **G1** | **WhoScored Sub & Roster Parity Gate** | Unit test on real `whoscored_raw_1993934.json` at `86:32`: assert `Eduardo Camavinga` IN active roster, `Bernardo Silva` & `Xavi Espart` NOT IN active roster; assert zero subbed-off names anywhere in `tracking_report.json` or `remotion_payload.json`. | Singular/plural `subbedOutExpandedMinute` bug; `Bernardo Silva` leakage. |
| **G2** | **GK Role & Kit Sanity Gate** | Assert no `GK` track is ever assigned an outfield player's name (and vice versa), and verify `home_attack_sign` against actual goalkeeper `(x_m)` positions in the 2nd half (not blind `+1` assumption). | Green BAR GK labeled `Andrii Lunin` (`T51`) & `Eduardo Camavinga` (`T56`). |
| **G3** | **30fps Track & Spatial Ring Accuracy Gate** | Export dense per-frame bboxes (not 1Hz keyframes), remove the `yp <= 72%` clamp, and assert median Euclidean error between every rendered `spokenTag` foot-ring and the actual player bbox on that exact frame is **`<= 25px`** (and zero tags firing >1.5s before/after player involvement). | `MBAPPE` ring drifting 100px onto `#5` Bellingham at `86:50`. |
| **G4** | **Causal Chain & Assist Alignment Gate** | Require WhoScored `Throughball` / `IntentionalAssist` / `KeyPass` / `Goal` events inside the clip window to be injected into the Director prompt; fail if the final assist passer (e.g. Camavinga) or decisive through-ball (`86:49`) is omitted from the script or freeze beats, or if any freeze narration contains banned filler (`"creates space"`, `"disciplined defensive block"`) without naming `Actor + Pulled Defender / Corridor`. | Missing Güler through-ball & Camavinga assist; generic vague commentary. |
| **G5** | **Broadcast Visual Composition Gate** | On every freeze beat, assert: `zoomTarget` present (`maxScale >= 1.25`), `backdropDimOpacity >= 0.35` (or `spotlightLoupe` active), `>= 2` spotlighted actors (ball carrier + defender/runner), `>= 2` layered geometry types (e.g. defensive line chain + shaded gap polygon + pass/run arrow), and staggered `appearAtFrame` spanning `>= 40%` of the freeze duration. | Flat 1.0x broadcast freezes, single synthetic empty-grass arrow, simultaneous 0.4s pop-in. |
| **G6** | **Subtitle Schema + Pixel Render Gate** | Assert `payload.subtitles` is non-empty AND every entry has `{word: str, startMs: int, endMs: int}` with `endMs > startMs`; post-render OCR/crop check on lower-third caption band confirms visible rendered subtitle text during voiced beats. | Zero rendered subtitles (`text/start/end` vs `word/startMs/endMs` mismatch). |
| **G7** | **Broadcast Hygiene & Audio QA Gate** | Regex-block internal strings (`GOLDEN PLATE`, `DETERMINISTIC PROOF`, `MATCH RECEIPT`, `GEMINI 2.5`, `CLIMAX PIN`, `DETECTED ARCHETYPES`, `CAUSAL CHAIN VERIFIED`) across ALL payload UI fields and TSX strings; assert pronunciation overrides cover all spoken player/team names; assert music bed effective RMS sits at `-24 to -18 dB` under `-14 LUFS` voice (not `-41 dB`). | Leaked debug chrome, `"Kylie-an Em-bar-pay"`, inaudible `-41 dB` music bed. |

---

**Status:** Audit complete. **Zero production code has been modified.** Awaiting your go-ahead before editing code.
