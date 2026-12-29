# O2Jam 7K Level Predictor (v3 Guide)

Single technical reference for the **v3 event-based model** on branch `v3-overhaul`. Keep local paths, server directory names, and personal notes inside gitignored `private/` — never commit them to tracked files.

> **Current rollout state:** `extension/o2jam_level_predictor/`, root `model.onnx`, `data/o2jam_dataset.npz`, `data/dataset_metadata.json`, and `README.md` still hold the **Previous Release (20ms grid / legacy v5)** so the existing tosu overlay stays working until the overlay upgrade phase.

---

## 1. Repository Layout & Commands

```text
o2calc/
  parser.py        # Lossless exact-ms .ojn (Hard HX) & 7K .osu parser + dedup + song grouping
  events.py        # 1ms note/LN-release event features (82 dims) + ONNX-safe lane mirror
  baseline.py      # 59-feature tabular summary extractor for fast sanity benchmark
  model.py         # Two-stage event net + ChannelLayerNorm1d + ServerCalibrationAdapter
  train.py         # 5-fold training, monotonicity check, distillation, ONNX opset-16 export
scripts/
  build_dataset.py # Scans raw chart dirs -> data/v3_dataset.npz & data/v3_metadata.json
  baseline.py      # Verifies mirror symmetry & runs 5-fold HistGBR sanity baseline
  train.py         # Trains folds (--folds 0 1 2 3 4) & distills ONNX (--folds --distill)
  eval.py          # Full 5-fold OOF metrics (sources, tiers, duration, LN ratio, outliers)
  predict.py       # CLI prediction on any 7K .osu file (supports --rate)
docs/
  guide.md         # This file
private/           # Gitignored local setup notes & paths
```

### Common Commands
```bash
python scripts/build_dataset.py                  # Needs OSU_SONGS_DIR, NSJAM_DIR, PRIVATE_SERVER_DIR
python scripts/baseline.py                       # Symmetry check + 5-fold HistGBR sanity benchmark
python scripts/train.py --folds 0                # Train Fold 0 gate (with b=1 vs padded invariance check)
python scripts/train.py --folds 1 2 3 4          # Train remaining folds -> data/v3_oof.npz
python scripts/eval.py                           # Full 5-fold OOF report
python scripts/train.py --folds --distill        # Distill 5-fold ensemble -> data/model_v3.onnx
python scripts/predict.py "chart.osu" --rate 1.5 # Predict any 7K .osu at custom playback rate
```

---

## 2. Verified 7K O2Jam VSRG & Dataset Rules

These rules reflect community 7K O2Jam charting conventions confirmed directly from players:

- **Gold-standard target scale:** Private Server (`priority 0`) > NSJAM (`1`) > osu! DMJAM (`2`) > osu! O2EZ (`3`). All predictions are calibrated onto the Private Server scale.
- **`.ojn` track selection:** Read the **Hard (`HX`)** track only. On modern servers, Easy/Normal/Hard contain the same chart with only HP drain lowered for practice.
- **Filtering:**
  - Skip `level <= 3` (used as unrated/gimmick placeholders, not easy charts) and charts with `< 20` notes.
  - Skip Private Server **`[E]` Entertainment** showcase charts via raw title prefix regex `^\[E\]\s*\S` (removes 22 showcase charts while preserving legitimate song titles containing `[E]`, such as `jubeat copious - [E]` and `dj MAX STEROID - [E]`).
- **Deduplication (`are_charts_duplicate`):**
  - Exact temporary 20ms-grid MD5 match (used strictly for dedup, never stored as input), **or**
  - Near-duplicate converter copy: `|Δln| / max(n1, n2) <= 0.02`, `|Δn| / max(n1, n2) <= 0.01`, `|Δdur| <= 1000 ms`, and shared cleaned title tokens, **or**
  - Fallback: exact `note_count`, identical `level`, `|Δln| / n <= 0.02`, and `|Δdur| <= 500 ms`.
  - Candidate lookup checks both `note_count` and normalized `song_key` buckets. The `ln_count` guard keeps LN-converted variants (e.g., `NSM04_LN`) separate from their non-LN originals while merging minor `.ojn`/`.osu` conversion drift (e.g., `POSSESSION`: 2,604 vs 2,595 notes).
- **CV splitting:** 5-fold `StratifiedGroupKFold` grouped by `song_key` (0 song overlap across folds) and stratified by 10-level bins.
- **SV / gimmicks:** Explicitly out of scope. Focus is pure mechanical and reading difficulty.
- **Known human noise (`anmitsu` / `manip`):** Extremely fast sweep/grace patterns (e.g., `Chronos no Mori` with 1,071 sub-20ms LNs, formerly Lv. 139 before being cheesed down to Lv. 85) are accepted as irreducible label variance rather than hacked away.
- **Current v3 dataset (`data/v3_dataset.npz`, 44.04 MB, gitignored):** **4,191** unique charts (`Private: 2,349`, `NSJAM: 1,274`, `DMJAM: 166`, `O2EZ: 402`), **13.86M** notes, **7.39M** LNs, **2.15M** short LNs (`<80 ms`).

---

## 3. Model v3 Architecture & Critical Invariants

- **Lossless event input (`o2calc/events.py`):**
  - Scales exact floating-point timestamps by `1 / rate` and groups into unique **1 ms** events (`avg 1,809`, `max 10,290` events/chart; zero 20ms snapping, zero 500s truncation).
  - **82 features per event:** 7 lanes × 10 features (`tap`, `ln_head`, `ln_tail`, `holding`, `log1p(ln_dur/100)`, `exp(-ln_dur/70)` short-LN indicator, unbounded `100/(dt_prev_press+25)`, unbounded `100/(dt_prev_rel+25)` for shields/inverse gaps, unbounded `100/(dt_next_act+25)`, pinned-finger tension) + 12 mirror-invariant globals (`dt_prev`/`dt_next` log & inverse, `n_press`, `n_release`, `n_holding`, staggered-release flag, and ±250 ms press/release/event/hold clutter).
  - Center lane 4 stays neutral (no hardcoded left/right thumb split).
- **Two-stage network (`o2calc/model.py`, `1,595,077` params):**
  1. **Stage 1 (Event Pattern Reader):** stem + 5 masked dilated 1D ResBlocks (`kernel=5`, dilations `1, 2, 4, 8, 16`) over events.
  2. **Bridge:** Exact `scatter_add` into real-time **0.5-second** bins (`log1p(sum softplus work)`, mean pattern embedding, `log1p(event count)` → 129 dims).
  3. **Stage 2 (Timeline Judge):** stem + 3 masked dilated 1D ResBlocks (`kernel=5`, dilations `1, 2, 4`) → active mean pool, 3-head masked attention pool, mask-normalized 5s/15s windowed max pools, and 5 smooth strain/duration scalars (softmax-weighted `s_top30`/`s_top10` for ONNX safety).
  4. **Head:** 3-layer MLP (`LayerNorm`, `GELU`, `Dropout`) → linear-core Double-Softplus bounded in `[1.0, 200.0]`.
- **Train-only calibration & loss (`o2calc/train.py`):**
  - 6-knot piecewise-linear `ServerCalibrationAdapter` (`[25, 55, 80, 105, 135, 165]`, `priority 0` strictly pinned to `0.0`), discarded at validation and export.
  - Loss: `0.65 * SmoothL1(abs) + 0.35 * SmoothL1(50*log(y+20))` + `0.20` pairwise slope loss + `0.10` masked strain calibration + `0.15` rate-monotonicity hinge (`rate in [1.08, 1.25]`) + `1e-3` adapter L2.
- **Distillation & symmetry export:** One student trained on 100% of charts (`0.5` ground truth + `0.5` 5-fold ensemble average), wrapped in `O2JamEventNetSymmetric` (averages chart and lane-mirrored chart inside one ONNX opset-16 graph). Inputs: `ev_feat`, `ev_bin_idx`, `n_bins`; outputs: `predicted_level`, `strain_curve` (1-second downsampled).

### Critical Invariants (Never Break These)
1. **Never normalize across padded sequence length.** Earlier `GroupNorm` caused a **~4.85 level average shift** (up to 60 levels) between batched `b=16` validation and unpadded `b=1` live inference. Always use `ChannelLayerNorm1d` (per-timestep channel axis only) and multiply by `mask` after every norm/activation.
2. **Full-window masking (`den >= 0.99`) in `_masked_window_max`.** Partial boundary windows produce tail mismatches between padded and unpadded lengths. With `ChannelLayerNorm1d` + `den >= 0.99`, exact fp32 padding difference is **`0.000e+00`** (tested `7.63e-06` on real Fold 0 charts).
3. **ONNX opset-16 compatibility.** Use constant `torch.index_select` (not `.flip`) for lane mirroring and softmax weighting (not dynamic `TopK`) so `model_v3.onnx` stays compatible with bundled `ort.min.js 1.21.0`.

---

## 4. Verified Benchmarks

### Overall 5-Fold Song-Grouped OOF (`n=4,191`, unpadded `b=1` fp32)

| Subset | N | MAE | RMSE | Pearson $R$ | P50 | P90 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Canonical (`Private + NSJAM + DMJAM`)** | 3,789 | **4.75** | **6.95** | **0.9838** | **3.23** | **10.46** |
| **Private Only (`priority 0`)** | 2,349 | **4.78** | **7.10** | **0.9822** | **3.17** | **10.72** |
| **All Charts (incl. O2EZ)** | 4,191 | **4.81** | **7.03** | **0.9823** | **3.29** | **10.58** |

*Comparison context:* Previous Release (20ms grid / legacy v5) scored **5.19** Canonical MAE / **7.70** RMSE / `R=0.9785` / P50 **3.57** / P90 **11.17** on its single 15% split (`n=613`, ~5% title overlap). `b=1` fp32 vs `b=16` AMP OOF difference across all 4,191 charts: mean **`0.015`**, P90 **`0.032`**, max **`0.111`** levels.

### Apples-to-Apples on Exact Same Held-Out Previous Release Val Charts
| Subset | Model | MAE | RMSE | P50 | P90 | $R$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Canonical (`n=236`) | Previous Release (20ms grid / legacy v5) | 4.99 | **7.03** | 3.43 | 11.24 | **0.9828** |
| Canonical (`n=236`) | **v3 (`b=1` OOF)** | **4.86** | 7.31 | **3.21** | **10.21** | 0.9812 |
| Private (`n=119`) | Previous Release (20ms grid / legacy v5) | 4.79 | **6.51** | 3.54 | 10.89 | **0.9846** |
| Private (`n=119`) | **v3 (`b=1` OOF)** | **4.60** | 6.53 | **2.98** | **10.29** | 0.9842 |

*(v3 wins strictly on 126/236 = 53.4% of matched charts; the +0.28 RMSE gap on `n=236` comes from a single `prio=2` chart, `[Azer]Grieg - Piano Concerto` Lv. 151, `Δsq = +1430`.)*

### Canonical 5-Fold OOF Breakdowns
- **By tier (`MAE` / `Bias`):** Lv. 1–20 **`2.28`** (`+1.73`), Lv. 20–45 **`3.55`** (`+1.23`), Lv. 45–70 **`3.86`** (`+0.51`), Lv. 70–95 **`3.63`** (`+0.34`), Lv. 95–120 **`7.72`** (`+0.50`), Lv. 120–150 **`9.40`** (`-2.83`), Lv. 150–185 **`6.11`** (`-3.03`).
- **By LN ratio (`MAE` / `Bias`):** Pure Rice `<5%` **`3.21`** (`+0.29`), Low `5–25%` **`3.37`** (`+0.07`), Mid `25–60%` **`4.80`** (`-0.18`), Heavy `60–85%` **`5.30`** (`+0.26`), Full `≥85%` **`5.19`** (`-0.09`).
- **By duration (`MAE` / `Bias`):** Short `<90s` **`5.25`** (`+2.95`), Medium `90–150s` **`5.05`** (`+0.83`), Long `150–240s` **`4.30`** (`-0.83`), Marathon `≥240s` **`4.67`** (`-2.13`).
- **Notable charts (unpadded `b=1` OOF):** `POSSESSION` (Lv. 137) → **`117.7`** (`-19.3`); `Oshama Scramble! (Cranky Remix)` (Lv. 148) → **`138.5`** (`-9.5`); `Chronos no Mori` (Lv. 85 manip, old Lv. 139) → **`127.5`**.

### Distilled ONNX Artifact (`data/model_v3.onnx`, gitignored)
- **Size:** `6.19 MB` (symmetric dual-pass opset 16)
- **Student vs. 5-fold ensemble (`n=4,191`):** MAE diff `0.882`, **`R = 0.99946`**, P90 diff `1.858`
- **PyTorch-vs-ONNX parity:** `max_diff = 3.05e-05`
- **Mirror symmetry (100 random charts):** `max_diff = 7.63e-06`
- **CPU latency (100 random charts, avg `N_ev=1,738`):** median **`44.9 ms`**, P90 **`83.4 ms`** *(single-threaded browser WASM latency still to be benchmarked in the overlay phase)*
- **Student rate monotonicity (`0.75x <= 1.0x <= 1.25x <= 1.5x`, `n=100`):** **`99.3%`** adjacent pairs, **`98.0%`** strictly monotonic charts

---

## 5. Known Limitations & Next Phases
- **Lv. 95–150 variance:** Still the hardest tier (MAE `7.7–9.4`), driven by denser subjective ratings, sparse consensus, and boss-ending charts (e.g., `POSSESSION`) where overall averaging pulls down short extreme walls.
- **Manipulation / `anmitsu`:** Cheeseable patterns like `Chronos no Mori` remain intentionally unmodeled.
- **Browser WASM speed:** Symmetric dual-pass CPU inference averages ~45 ms; benchmark inside `onnxruntime-web` before replacing the Previous Release in the tosu overlay.
- **Next:** Upgrade tosu overlay JS parser & runtime for v3, then build the local Tosu-backed user-rating tool (`data/user_ratings/` + per-rater calibration).
