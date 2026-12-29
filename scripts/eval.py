"""
Evaluate 5-fold OOF predictions (data/v2_oof.npz) across sources, tiers,
durations, LN ratios, top outliers, and rate monotonicity.
"""

import json
import os
import random
import sys
import numpy as np
import torch

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

from o2calc.model import O2JamEventNet
from o2calc.parser import PRIORITY_DMJAM, PRIORITY_LABELS, PRIORITY_PRIVATE
from o2calc.train import check_rate_monotonicity, compute_metrics, load_v2_dataset, print_tier_breakdown

DATASET_PATH = os.path.join(REPO_ROOT, "data", "v2_dataset.npz")
META_PATH = os.path.join(REPO_ROOT, "data", "v2_metadata.json")
OOF_PATH = os.path.join(REPO_ROOT, "data", "v2_oof.npz")
CKPT_DIR = os.path.join(REPO_ROOT, "data", "checkpoints")


def fmt_row(label, preds, targets):
    m = compute_metrics(preds, targets)
    print(f"  {label:<24s} (n={len(targets):4d}): MAE={m['mae']:.2f} | RMSE={m['rmse']:.2f} | R={m['r']:.4f} | P50={m['p50']:.2f} | P75={m['p75']:.2f} | P90={m['p90']:.2f}")


def main():
    ds = load_v2_dataset(DATASET_PATH)
    with open(META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
    oof_data = np.load(OOF_PATH)
    preds = oof_data["oof_preds"]
    done_folds = oof_data["completed_folds"].tolist()

    valid = np.isfinite(preds)
    targets = ds["levels"]
    prios = ds["priorities"]
    durs_s = ds["durations"] / 1000.0
    ln_ratio = np.array([m["ln_count"] / max(1, m["note_count"]) for m in meta], dtype=np.float32)

    print(f"=== v2 OOF Evaluation (completed folds: {done_folds}, charts: {valid.sum()}/{len(targets)}) ===")
    m_canon = valid & (prios <= PRIORITY_DMJAM)
    m_priv = valid & (prios == PRIORITY_PRIVATE)

    fmt_row("Canonical (0,1,2)", preds[m_canon], targets[m_canon])
    fmt_row("Private Only (0)", preds[m_priv], targets[m_priv])
    fmt_row("All Evaluated", preds[valid], targets[valid])

    print("\nBY SOURCE SERVER:")
    for p in (0, 1, 2, 3):
        ms = valid & (prios == p)
        if np.any(ms):
            e = preds[ms] - targets[ms]
            print(f"  {PRIORITY_LABELS[p]:<24s} (n={ms.sum():4d}): MAE={np.abs(e).mean():.2f} | RMSE={np.sqrt((e**2).mean()):.2f} | Bias={e.mean():+.2f}")

    print_tier_breakdown("BY LEVEL TIER (Canonical OOF):", preds[m_canon], targets[m_canon])

    print("\nBY DURATION (Canonical OOF):")
    for label, cond in [
        ("Short (<90s)", durs_s < 90),
        ("Medium (90-150s)", (durs_s >= 90) & (durs_s < 150)),
        ("Long (150-240s)", (durs_s >= 150) & (durs_s < 240)),
        ("Marathon (>=240s)", durs_s >= 240),
    ]:
        ms = m_canon & cond
        if np.any(ms):
            e = preds[ms] - targets[ms]
            print(f"  {label:<18s} (n={ms.sum():4d}): MAE={np.abs(e).mean():.2f} | Bias={e.mean():+.2f}")

    print("\nBY LN RATIO (Canonical OOF):")
    for label, cond in [
        ("Pure Rice (<5%)", ln_ratio < 0.05),
        ("Low LN (5-25%)", (ln_ratio >= 0.05) & (ln_ratio < 0.25)),
        ("Mid LN (25-60%)", (ln_ratio >= 0.25) & (ln_ratio < 0.60)),
        ("Heavy LN (60-85%)", (ln_ratio >= 0.60) & (ln_ratio < 0.85)),
        ("Full LN (>=85%)", ln_ratio >= 0.85),
    ]:
        ms = m_canon & cond
        if np.any(ms):
            e = preds[ms] - targets[ms]
            print(f"  {label:<18s} (n={ms.sum():4d}): MAE={np.abs(e).mean():.2f} | Bias={e.mean():+.2f} | medY={np.median(targets[ms]):.0f}")

    print("\nTOP 15 OOF OUTLIERS:")
    idxs = np.flatnonzero(valid)
    order = idxs[np.argsort(np.abs(preds[idxs] - targets[idxs]))[-15:][::-1]]
    for i in order:
        m = meta[i]
        ver = m["version"][:22].encode("ascii", "replace").decode()
        tit = m["title"][:32].encode("ascii", "replace").decode()
        err = preds[i] - targets[i]
        print(f"  Act={targets[i]:3.0f} Pred={preds[i]:5.1f} Err={err:+6.1f} LN={ln_ratio[i]*100:4.0f}% Dur={durs_s[i]:5.1f}s Prio={prios[i]} | {ver:<22s} | {tit}")

    # Rate monotonicity check across student or fold 0
    ckpt_path = os.path.join(CKPT_DIR, "student_v2.pt")
    if not os.path.exists(ckpt_path):
        ckpt_path = os.path.join(CKPT_DIR, "fold_0.pt")
    if os.path.exists(ckpt_path):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model = O2JamEventNet().to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        sample = random.Random(42).sample(np.flatnonzero(m_canon).tolist(), 100)
        pair_rate, strict_rate = check_rate_monotonicity(model, ds, sample, device)
        print(f"\nRate Monotonicity ({os.path.basename(ckpt_path)}, 0.75x<=1.0x<=1.25x<=1.5x, n=100):")
        print(f"  Adjacent pairs OK: {pair_rate*100:.1f}% | Strictly monotonic charts: {strict_rate*100:.1f}%")


if __name__ == "__main__":
    main()
