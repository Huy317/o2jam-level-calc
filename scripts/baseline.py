"""
Phase 2: Verify event feature builder (symmetry & speed) and run 5-fold HistGBR sanity baseline.
"""

import os
import sys
import time
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

from o2calc.baseline import extract_summary_features
from o2calc.events import mirror_ev_feat_np, notes_to_events
from o2calc.parser import PRIORITY_DMJAM, PRIORITY_O2EZ, PRIORITY_PRIVATE

DATASET_PATH = os.path.join(REPO_ROOT, "data", "v2_dataset.npz")


def print_metrics(label, preds, targets):
    err = np.abs(preds - targets)
    mae = float(err.mean())
    rmse = float(np.sqrt(np.mean(err ** 2)))
    r = float(np.corrcoef(preds, targets)[0, 1]) if len(preds) > 1 else 0.0
    p50 = float(np.percentile(err, 50))
    p90 = float(np.percentile(err, 90))
    print(f"  {label:<24s}: MAE={mae:.2f} | RMSE={rmse:.2f} | R={r:.4f} | P50={p50:.2f} | P90={p90:.2f}")


def main():
    data = np.load(DATASET_PATH)
    note_starts = data["note_starts"]
    note_ends = data["note_ends"]
    note_cols = data["note_cols"]
    note_offsets = data["note_offsets"]
    levels = data["levels"]
    priorities = data["priorities"]
    folds = data["folds"]
    n_charts = len(levels)

    # 1. Exact mirror symmetry check on 20 sample charts
    max_sym_diff = 0.0
    for i in range(min(20, n_charts)):
        a, b = note_offsets[i], note_offsets[i + 1]
        s, e, c = note_starts[a:b], note_ends[a:b], note_cols[a:b]
        f1, _, _, _ = notes_to_events(s, e, c)
        f2, _, _, _ = notes_to_events(s, e, 6 - c)
        diff = float(np.max(np.abs(f1 - mirror_ev_feat_np(f2))))
        if diff > max_sym_diff:
            max_sym_diff = diff
    print(f"Mirror symmetry check (20 charts): max_diff = {max_sym_diff:.3e}")
    assert max_sym_diff < 1e-6, f"Mirror symmetry failed: {max_sym_diff}"

    # 2. Benchmark notes_to_events speed on 100 charts
    t0 = time.perf_counter()
    ev_counts = []
    for i in range(min(100, n_charts)):
        a, b = note_offsets[i], note_offsets[i + 1]
        ef, _, _, nb = notes_to_events(note_starts[a:b], note_ends[a:b], note_cols[a:b])
        ev_counts.append(ef.shape[0])
    dt100 = time.perf_counter() - t0
    print(f"Event builder speed: {dt100:.2f}s / 100 charts (~{dt100 * n_charts / 100:.1f}s est. full dataset), avg N_ev={np.mean(ev_counts):.0f}")

    # 3. Extract tabular features for all charts
    t1 = time.perf_counter()
    X_list = []
    for i in range(n_charts):
        a, b = note_offsets[i], note_offsets[i + 1]
        X_list.append(extract_summary_features(note_starts[a:b], note_ends[a:b], note_cols[a:b]))
    X = np.stack(X_list, axis=0)
    print(f"Extracted {X.shape[1]} summary features for {n_charts:,} charts in {time.perf_counter() - t1:.1f}s")
    assert np.isfinite(X).all(), "NaN/Inf in baseline features!"

    # 4. 5-fold OOF HistGradientBoostingRegressor (raw + train-only O2EZ median offset)
    oof_raw = np.zeros(n_charts, dtype=np.float32)
    oof_cal = np.zeros(n_charts, dtype=np.float32)

    for fold in range(5):
        va = folds == fold
        tr = ~va
        reg = HistGradientBoostingRegressor(
            max_iter=400,
            learning_rate=0.05,
            max_leaf_nodes=31,
            min_samples_leaf=20,
            l2_regularization=1.0,
            random_state=42,
        )
        reg.fit(X[tr], levels[tr])
        pred_va = reg.predict(X[va]).astype(np.float32)
        oof_raw[va] = pred_va

        # Simple train-only median offset calibration for non-Private sources
        pred_tr = reg.predict(X[tr]).astype(np.float32)
        tr_y = levels[tr]
        tr_p = priorities[tr]
        offsets = {}
        for src in (PRIORITY_O2EZ,):
            ms = tr_p == src
            if np.any(ms):
                offsets[src] = float(np.median(tr_y[ms] - pred_tr[ms]))
        y_tr_adj = tr_y.copy()
        for src, off in offsets.items():
            y_tr_adj[tr_p == src] -= off

        reg_cal = HistGradientBoostingRegressor(
            max_iter=400,
            learning_rate=0.05,
            max_leaf_nodes=31,
            min_samples_leaf=20,
            l2_regularization=1.0,
            random_state=42,
        )
        reg_cal.fit(X[tr], y_tr_adj)
        oof_cal[va] = reg_cal.predict(X[va]).astype(np.float32)

    m_canon = priorities <= PRIORITY_DMJAM
    m_priv = priorities == PRIORITY_PRIVATE

    print("\n=== Phase 2 Sanity Baseline (5-Fold OOF HistGBR) ===")
    print("Raw labels:")
    print_metrics("Canonical (0,1,2)", oof_raw[m_canon], levels[m_canon])
    print_metrics("Private Only (0)", oof_raw[m_priv], levels[m_priv])
    print_metrics("All Charts", oof_raw, levels)

    print("With train-only O2EZ median shift:")
    print_metrics("Canonical (0,1,2)", oof_cal[m_canon], levels[m_canon])
    print_metrics("Private Only (0)", oof_cal[m_priv], levels[m_priv])
    print_metrics("All Charts", oof_cal, levels)

    print("\nTier breakdown (Calibrated Canonical 5-Fold OOF):")
    print(f"  {'Tier':<12s} | {'N':>4s} | {'MAE':>6s} | {'RMSE':>6s} | {'Bias':>7s}")
    print("  " + "-" * 46)
    p_c = oof_cal[m_canon]
    y_c = levels[m_canon]
    for lo, hi in [(1, 20), (20, 45), (45, 70), (70, 95), (95, 120), (120, 150), (150, 185)]:
        m = (y_c >= lo) & (y_c < hi)
        if not np.any(m):
            continue
        e = p_c[m] - y_c[m]
        print(f"  Lv {lo:3d}-{hi:3d}  | {m.sum():4d} | {np.abs(e).mean():6.2f} | {np.sqrt((e**2).mean()):6.2f} | {e.mean():+7.2f}")


if __name__ == "__main__":
    main()
