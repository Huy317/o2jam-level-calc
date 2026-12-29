"""
Phase 3: Train Two-Stage Event Neural Model (v3) with 5-fold song-grouped CV,
evaluate rate monotonicity, optionally distill the 5-fold ensemble, and export ONNX.
"""

import argparse
import os
import random
import shutil
import sys
import time
import numpy as np
import torch
from torch.utils.data import DataLoader

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

from o2calc.events import mirror_ev_feat_np, mirror_ev_feat_torch
from o2calc.model import O2JamEventNet
from o2calc.parser import PRIORITY_DMJAM, PRIORITY_PRIVATE
from o2calc.train import (
    BATCH_SIZE,
    NUM_EPOCHS,
    build_event_cache,
    check_rate_monotonicity,
    collate_events,
    compute_metrics,
    EventDataset,
    export_symmetric_onnx,
    LengthBucketSampler,
    load_dataset,
    pad_events,
    predict_loader,
    print_tier_breakdown,
    train_single_run,
)

DATASET_PATH = os.path.join(REPO_ROOT, "data", "v3_dataset.npz")
CKPT_DIR = os.path.join(REPO_ROOT, "data", "checkpoints")
OOF_PATH = os.path.join(REPO_ROOT, "data", "v3_oof.npz")
STUDENT_CKPT = os.path.join(CKPT_DIR, "student_v3.pt")
ONNX_OUT = os.path.join(REPO_ROOT, "data", "model_v3.onnx")
EXT_ONNX = os.path.join(REPO_ROOT, "extension", "o2jam_level_predictor", "model.onnx")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", nargs="*", type=int, default=[0], help="Fold indices to train (0..4)")
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    parser.add_argument("--distill", action="store_true", help="Distill 5-fold ensemble into data/model_v3.onnx")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Train O2Jam v3 Event Net on {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}) ===")

    ds = load_dataset(DATASET_PATH)
    cache, lengths = build_event_cache(ds)
    folds = ds["folds"]
    n_charts = len(ds["levels"])

    for fold in args.folds:
        va_idx = np.flatnonzero(folds == fold).tolist()
        tr_idx = np.flatnonzero(folds != fold).tolist()
        ckpt_path = os.path.join(CKPT_DIR, f"fold_{fold}.pt")
        print(f"\n--- Fold {fold}: train={len(tr_idx):,}, val={len(va_idx):,} ---")

        model, val_pack = train_single_run(
            ds,
            cache,
            lengths,
            tr_idx,
            va_idx,
            device,
            num_epochs=args.epochs,
            seed=42 + fold,
            save_path=ckpt_path,
            label=f"Fold {fold}",
        )

        v_cids, v_preds, v_y, v_prios = val_pack
        mc = v_prios <= PRIORITY_DMJAM
        mp = v_prios == PRIORITY_PRIVATE
        cm = compute_metrics(v_preds[mc], v_y[mc])
        pm = compute_metrics(v_preds[mp], v_y[mp])
        am = compute_metrics(v_preds, v_y)

        print(f"\n[Fold {fold} BEST SUMMARY]")
        print(f"  Canonical (0,1,2) n={mc.sum():4d}: MAE={cm['mae']:.3f} | RMSE={cm['rmse']:.3f} | R={cm['r']:.4f} | P50={cm['p50']:.2f} | P90={cm['p90']:.2f}")
        print(f"  Private   (0)     n={mp.sum():4d}: MAE={pm['mae']:.3f} | RMSE={pm['rmse']:.3f} | R={pm['r']:.4f} | P50={pm['p50']:.2f} | P90={pm['p90']:.2f}")
        print(f"  All Val           n={len(v_y):4d}: MAE={am['mae']:.3f} | RMSE={am['rmse']:.3f} | R={am['r']:.4f} | P50={am['p50']:.2f} | P90={am['p90']:.2f}")
        print_tier_breakdown(f"Fold {fold} Tier Breakdown (Canonical):", v_preds[mc], v_y[mc])

        sample_mono = random.Random(42 + fold).sample(va_idx, min(50, len(va_idx)))
        pair_rate, strict_rate = check_rate_monotonicity(model, ds, sample_mono, device)
        print(f"\nFold {fold} Rate Monotonicity (0.75x <= 1.0x <= 1.25x <= 1.5x, n={len(sample_mono)}):")
        print(f"  Adjacent pairs OK: {pair_rate*100:.1f}% | Strictly monotonic charts: {strict_rate*100:.1f}%")

        # Padding-invariance check: batch_size=1 (unpadded) vs padded batch (exact fp32, TF32 off)
        if fold == 0:
            model.eval()
            chk_ids = sample_mono[:10]
            pad_items = [cache[cid] for cid in chk_ids] + [cache[int(np.argmax(lengths))]]
            p_feat, p_bidx, p_em, p_bm = [t.to(device) for t in pad_events(pad_items)]
            prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
            prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            try:
                with torch.no_grad():
                    pb1, _, _ = model(p_feat, p_bidx, p_em, p_bm)
                    pb2, _, _ = model(mirror_ev_feat_torch(p_feat), p_bidx, p_em, p_bm)
                    p_batch = (0.5 * (pb1.float() + pb2.float()))[: len(chk_ids)].cpu().numpy()
                    p_single = []
                    for cid in chk_ids:
                        sf, sb, se, sm = [t.to(device) for t in pad_events([cache[cid]])]
                        s1, _, _ = model(sf, sb, se, sm)
                        s2, _, _ = model(mirror_ev_feat_torch(sf), sb, se, sm)
                        p_single.append(float(0.5 * (s1.float() + s2.float()).item()))
                    p_single = np.array(p_single, dtype=np.float32)
            finally:
                torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
                torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
            max_pad_diff = float(np.max(np.abs(p_single - p_batch)))
            print(f"Padding invariance check (10 val charts, b1 vs padded b11): max_diff = {max_pad_diff:.3e}")
            assert max_pad_diff < 1e-4, f"Padding invariance failed: {max_pad_diff}"

        # Refresh OOF archive across all completed fold checkpoints
        oof_preds = np.full(n_charts, np.nan, dtype=np.float32)
        completed = []
        for k in range(5):
            p = os.path.join(CKPT_DIR, f"fold_{k}.pt")
            if not os.path.exists(p):
                continue
            ckpt = torch.load(p, map_location=device, weights_only=False)
            m = O2JamEventNet().to(device)
            m.load_state_dict(ckpt["model_state_dict"])
            k_va = np.flatnonzero(folds == k).tolist()
            k_ds = EventDataset(ds, cache, k_va, augment=False)
            k_loader = DataLoader(k_ds, batch_sampler=LengthBucketSampler(k_va, lengths, BATCH_SIZE, False), collate_fn=collate_events)
            kc, kp, _, _ = predict_loader(m, k_loader, device, mirror_avg=True)
            oof_preds[kc] = kp
            completed.append(k)
        np.savez_compressed(OOF_PATH, oof_preds=oof_preds, completed_folds=np.array(completed, dtype=np.int32))
        print(f"Updated {OOF_PATH} (completed folds: {completed})")

    if args.distill:
        print("\n=== Distilling 5-Fold Ensemble into Single ONNX Model ===")
        fold_models = []
        for k in range(5):
            p = os.path.join(CKPT_DIR, f"fold_{k}.pt")
            if not os.path.exists(p):
                raise FileNotFoundError(f"Missing checkpoint {p}")
            ckpt = torch.load(p, map_location=device, weights_only=False)
            m = O2JamEventNet().to(device)
            m.load_state_dict(ckpt["model_state_dict"])
            fold_models.append(m)

        # Build 5-fold canonical ensemble targets for all charts
        all_idx = list(range(n_charts))
        all_ds = EventDataset(ds, cache, all_idx, augment=False)
        all_loader = DataLoader(all_ds, batch_sampler=LengthBucketSampler(all_idx, lengths, BATCH_SIZE, False), collate_fn=collate_events)
        ens_sum = np.zeros(n_charts, dtype=np.float64)
        for k, m in enumerate(fold_models):
            kc, kp, _, _ = predict_loader(m, all_loader, device, mirror_avg=True)
            ens_sum[kc] += kp
        ens_targets = (ens_sum / len(fold_models)).astype(np.float32)

        # Train student on 100% of charts
        student, _ = train_single_run(
            ds,
            cache,
            lengths,
            all_idx,
            None,
            device,
            num_epochs=args.epochs,
            seed=100,
            save_path=STUDENT_CKPT,
            label="Student",
            distill_targets=ens_targets,
            distill_alpha=0.5,
        )

        # Honest Student vs 5-Fold Ensemble parity across all charts
        sc, sp, _, _ = predict_loader(student, all_loader, device, mirror_avg=True)
        st_preds = np.zeros(n_charts, dtype=np.float32)
        st_preds[sc] = sp
        diff_ens = np.abs(st_preds - ens_targets)
        r_ens = float(np.corrcoef(st_preds, ens_targets)[0, 1])
        print(
            f"Student vs 5-Fold Ensemble parity (n={n_charts:,}): "
            f"MAE diff={diff_ens.mean():.3f} | R={r_ens:.5f} | P90 diff={np.percentile(diff_ens, 90):.3f}"
        )

        # Export symmetric ONNX and verify parity, mirror symmetry, size, and latency
        rand_ids = random.Random(42).sample(all_idx, min(100, n_charts))
        sess, max_diff = export_symmetric_onnx(student, cache[rand_ids[0]], ONNX_OUT)
        onnx_mb = os.path.getsize(ONNX_OUT) / 1048576.0
        print(f"Exported {ONNX_OUT} ({onnx_mb:.2f} MB) | PyTorch-vs-ONNX max_diff = {max_diff:.3e}")

        # Warmup + mirror symmetry & CPU latency on 100 random charts
        ef0, bi0, nb0 = cache[rand_ids[0]]
        sess.run(None, {"ev_feat": ef0.astype(np.float32)[None], "ev_bin_idx": bi0.astype(np.int64)[None], "n_bins": np.array([int(nb0)], dtype=np.int64)})
        max_sym = 0.0
        lat_ms = []
        ev_lens = []
        for cid in rand_ids:
            ef, bi, nb = cache[cid]
            ev_lens.append(ef.shape[0])
            ef_f = ef.astype(np.float32)[None, :, :]
            bi_i = bi.astype(np.int64)[None, :]
            nb_i = np.array([int(nb)], dtype=np.int64)
            t0 = time.perf_counter()
            o1 = sess.run(None, {"ev_feat": ef_f, "ev_bin_idx": bi_i, "n_bins": nb_i})[0][0]
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
            ef_m = mirror_ev_feat_np(ef_f)
            o2 = sess.run(None, {"ev_feat": ef_m, "ev_bin_idx": bi_i, "n_bins": nb_i})[0][0]
            d = abs(float(o1) - float(o2))
            if d > max_sym:
                max_sym = d
        print(
            f"ONNX mirror symmetry max_diff (100 random charts): {max_sym:.3e} | "
            f"CPU latency (avg N_ev={np.mean(ev_lens):.0f}): median={np.median(lat_ms):.1f}ms, p90={np.percentile(lat_ms, 90):.1f}ms"
        )

        # Student rate monotonicity check
        canon_ids = np.flatnonzero(ds["priorities"] <= PRIORITY_DMJAM).tolist()
        mono_ids = random.Random(42).sample(canon_ids, min(100, len(canon_ids)))
        pr, sr = check_rate_monotonicity(student, ds, mono_ids, device)
        print(f"Student Rate Monotonicity (0.75x<=1.0x<=1.25x<=1.5x, n={len(mono_ids)}): pairs={pr*100:.1f}%, strict={sr*100:.1f}%")

        assert max_diff < 1e-3, f"ONNX parity failed: {max_diff}"
        assert max_sym < 1e-4, f"ONNX mirror symmetry failed: {max_sym}"

        shutil.copyfile(ONNX_OUT, EXT_ONNX)
        print(f"Copied exported model to {EXT_ONNX}")


if __name__ == "__main__":
    main()
