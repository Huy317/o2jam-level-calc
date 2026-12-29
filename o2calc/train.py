"""Training, evaluation, monotonicity checking, and ONNX export helpers for v2."""

import os
import random
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

from .events import EV_FEAT_DIM, mirror_ev_feat_torch, notes_to_events
from .model import O2JamEventNet, O2JamEventNetSymmetric, ServerCalibrationAdapter
from .parser import PRIORITY_DMJAM, PRIORITY_PRIVATE

BATCH_SIZE = 16
NUM_EPOCHS = 45
LR = 1e-3
WEIGHT_DECAY = 1e-4
MONO_PAIRS_PER_BATCH = 4


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_v2_dataset(npz_path):
    data = np.load(npz_path)
    return {
        "note_starts": data["note_starts"],
        "note_ends": data["note_ends"],
        "note_cols": data["note_cols"],
        "note_offsets": data["note_offsets"],
        "levels": data["levels"].astype(np.float32),
        "durations": data["durations"].astype(np.float32),
        "priorities": data["priorities"].astype(np.int64),
        "folds": data["folds"].astype(np.int64),
    }


def build_event_cache(ds):
    """Pre-compute base 1.0x (ev_feat fp16, ev_bin_idx int32, n_bins) in RAM once."""
    t0 = time.perf_counter()
    n_charts = len(ds["levels"])
    offsets = ds["note_offsets"]
    starts = ds["note_starts"]
    ends = ds["note_ends"]
    cols = ds["note_cols"]

    cache = []
    lengths = np.empty(n_charts, dtype=np.int32)
    for i in range(n_charts):
        a, b = offsets[i], offsets[i + 1]
        ef, _et, bidx, nb = notes_to_events(starts[a:b], ends[a:b], cols[a:b], rate=1.0)
        cache.append((ef.astype(np.float16), bidx.astype(np.int32), int(nb)))
        lengths[i] = ef.shape[0]
    print(f"Built event cache for {n_charts:,} charts in {time.perf_counter() - t0:.1f}s (avg N_ev={lengths.mean():.0f}, max={lengths.max()})")
    return cache, lengths


class EventDataset(Dataset):
    def __init__(self, ds, cache, indices, augment=False):
        self.ds = ds
        self.cache = cache
        self.indices = list(indices)
        self.augment = augment

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        cid = self.indices[idx]
        ef, bidx, nb = self.cache[cid]
        return cid, ef, bidx, nb, float(self.ds["levels"][cid]), int(self.ds["priorities"][cid])


class LengthBucketSampler(Sampler):
    def __init__(self, indices, all_lengths, batch_size=BATCH_SIZE, shuffle=True):
        self.sorted_pos = sorted(range(len(indices)), key=lambda p: all_lengths[indices[p]])
        self.batch_size = batch_size
        self.shuffle = shuffle

    def __iter__(self):
        batches = [self.sorted_pos[i : i + self.batch_size] for i in range(0, len(self.sorted_pos), self.batch_size)]
        if self.shuffle:
            random.shuffle(batches)
        for b in batches:
            yield b

    def __len__(self):
        return (len(self.sorted_pos) + self.batch_size - 1) // self.batch_size


def pad_events(items):
    """items: list of (ev_feat_np, ev_bin_idx_np, n_bins)."""
    b = len(items)
    max_ev = max(x[0].shape[0] for x in items)
    max_bins = max(x[2] for x in items)
    feat = torch.zeros((b, max_ev, EV_FEAT_DIM), dtype=torch.float32)
    bidx = torch.zeros((b, max_ev), dtype=torch.long)
    ev_mask = torch.zeros((b, 1, max_ev), dtype=torch.float32)
    bin_mask = torch.zeros((b, 1, max_bins), dtype=torch.float32)
    for i, (ef, bi, nb) in enumerate(items):
        n_ev = ef.shape[0]
        feat[i, :n_ev, :] = torch.from_numpy(ef.astype(np.float32, copy=False))
        bidx[i, :n_ev] = torch.from_numpy(bi.astype(np.int64, copy=False))
        ev_mask[i, 0, :n_ev] = 1.0
        bin_mask[i, 0, :nb] = 1.0
    return feat, bidx, ev_mask, bin_mask


def collate_events(batch):
    cids = [x[0] for x in batch]
    items = [(x[1], x[2], x[3]) for x in batch]
    feat, bidx, ev_mask, bin_mask = pad_events(items)
    levels = torch.tensor([x[4] for x in batch], dtype=torch.float32)
    prios = torch.tensor([x[5] for x in batch], dtype=torch.long)
    return cids, feat, bidx, ev_mask, bin_mask, levels, prios


def make_fast_twins(ds, cids, k=MONO_PAIRS_PER_BATCH):
    if len(cids) == 0 or k <= 0:
        return None, None
    pos = random.sample(range(len(cids)), min(k, len(cids)))
    offsets = ds["note_offsets"]
    items = []
    for p in pos:
        cid = cids[p]
        a, b = offsets[cid], offsets[cid + 1]
        rate = random.uniform(1.08, 1.25)
        ef, _et, bi, nb = notes_to_events(ds["note_starts"][a:b], ds["note_ends"][a:b], ds["note_cols"][a:b], rate=rate)
        items.append((ef, bi, nb))
    pos_t = torch.tensor(pos, dtype=torch.long)
    return pos_t, pad_events(items)


def compute_strain_summary(s_bin, act_mask):
    s_f = s_bin.float()
    am = act_mask.float()
    am_sum = am.sum(dim=-1).clamp(min=1.0)
    s_mean = (s_f * am).sum(dim=-1) / am_sum
    w30 = F.softmax((s_f / 12.0) + (am - 1.0) * 1e4, dim=-1)
    s_top30 = (s_f * w30).sum(dim=-1)
    s_max = (s_f + (am - 1.0) * 1e4).amax(dim=-1)
    return 0.50 * s_mean + 0.35 * s_top30 + 0.15 * s_max


def compute_loss_v2(
    pred_canon,
    pred_srv,
    y,
    s_bin,
    act_mask,
    adapter=None,
    mono_base=None,
    mono_fast=None,
    distill_target=None,
    distill_alpha=0.0,
):
    pf = pred_srv.float()
    yf = y.float()

    loss_abs = F.smooth_l1_loss(pf, yf, beta=1.0)
    loss_rel = F.smooth_l1_loss(50.0 * torch.log(pf + 20.0), 50.0 * torch.log(yf + 20.0), beta=1.0)
    loss_point = 0.65 * loss_abs + 0.35 * loss_rel

    # Pairwise slope loss
    pred_diff = pf.unsqueeze(1) - pf.unsqueeze(0)
    y_diff = yf.unsqueeze(1) - yf.unsqueeze(0)
    valid = ((y_diff.abs() >= 5.0) & (y_diff.abs() <= 50.0)).float()
    loss_rank = (F.smooth_l1_loss(pred_diff, y_diff, beta=1.0, reduction="none") * valid).sum() / valid.sum().clamp(min=1.0)

    # Masked strain calibration loss
    eff_strain = compute_strain_summary(s_bin, act_mask)
    loss_strain = F.smooth_l1_loss(eff_strain, yf, beta=2.0)

    loss_true = loss_point + 0.20 * loss_rank + 0.10 * loss_strain

    if distill_target is not None and distill_alpha > 0.0:
        loss_distill = F.smooth_l1_loss(pred_canon.float(), distill_target.float(), beta=0.5)
        loss = (1.0 - distill_alpha) * loss_true + distill_alpha * loss_distill
    else:
        loss = loss_true

    if mono_base is not None and mono_fast is not None:
        loss_mono = F.relu(mono_base.float() - mono_fast.float() + 0.8).mean()
        loss = loss + 0.15 * loss_mono

    if adapter is not None:
        loss = loss + 1e-3 * adapter.server_offsets.pow(2).mean()

    return loss


@torch.no_grad()
def predict_loader(model, loader, device, mirror_avg=True):
    model.eval()
    all_cids = []
    all_preds = []
    all_targets = []
    all_prios = []

    for cids, feat, bidx, ev_mask, bin_mask, y, prios in loader:
        feat = feat.to(device, non_blocking=True)
        bidx = bidx.to(device, non_blocking=True)
        ev_mask = ev_mask.to(device, non_blocking=True)
        bin_mask = bin_mask.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            p1, _, _ = model(feat, bidx, ev_mask, bin_mask)
            if mirror_avg:
                p2, _, _ = model(mirror_ev_feat_torch(feat), bidx, ev_mask, bin_mask)
                p = 0.5 * (p1.float() + p2.float())
            else:
                p = p1.float()

        all_cids.extend(cids)
        all_preds.extend(p.cpu().numpy().tolist())
        all_targets.extend(y.numpy().tolist())
        all_prios.extend(prios.numpy().tolist())

    return np.array(all_cids), np.array(all_preds, dtype=np.float32), np.array(all_targets, dtype=np.float32), np.array(all_prios, dtype=np.int64)


def compute_metrics(preds, targets):
    err = np.abs(preds - targets)
    return {
        "mae": float(err.mean()),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "r": float(np.corrcoef(preds, targets)[0, 1]) if len(preds) > 1 else 0.0,
        "p50": float(np.percentile(err, 50)),
        "p75": float(np.percentile(err, 75)),
        "p90": float(np.percentile(err, 90)),
    }


@torch.no_grad()
def check_rate_monotonicity(model, ds, chart_indices, device, rates=(0.75, 1.0, 1.25, 1.5)):
    model.eval()
    offsets = ds["note_offsets"]
    ok_pairs = 0
    total_pairs = 0
    strict_charts = 0

    for cid in chart_indices:
        a, b = offsets[cid], offsets[cid + 1]
        s, e, c = ds["note_starts"][a:b], ds["note_ends"][a:b], ds["note_cols"][a:b]
        items = []
        for r in rates:
            ef, _et, bi, nb = notes_to_events(s, e, c, rate=r)
            items.append((ef, bi, nb))
        feat, bidx, ev_mask, bin_mask = pad_events(items)
        feat = feat.to(device)
        bidx = bidx.to(device)
        ev_mask = ev_mask.to(device)
        bin_mask = bin_mask.to(device)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            p1, _, _ = model(feat, bidx, ev_mask, bin_mask)
            p2, _, _ = model(mirror_ev_feat_torch(feat), bidx, ev_mask, bin_mask)
            preds = (0.5 * (p1.float() + p2.float())).cpu().numpy()
        chart_ok = True
        for i in range(len(rates) - 1):
            total_pairs += 1
            if preds[i + 1] >= preds[i] - 1e-4:
                ok_pairs += 1
            else:
                chart_ok = False
        if chart_ok:
            strict_charts += 1

    return ok_pairs / max(total_pairs, 1), strict_charts / max(len(chart_indices), 1)


def print_tier_breakdown(title, preds, targets):
    print(f"\n{title}")
    print(f"  {'Tier':<12s} | {'N':>4s} | {'MAE':>6s} | {'RMSE':>6s} | {'MedAE':>6s} | {'Bias':>7s}")
    print("  " + "-" * 55)
    for lo, hi in [(1, 20), (20, 45), (45, 70), (70, 95), (95, 120), (120, 150), (150, 185)]:
        m = (targets >= lo) & (targets < hi)
        if not np.any(m):
            continue
        e = preds[m] - targets[m]
        ae = np.abs(e)
        print(f"  Lv {lo:3d}-{hi:3d}  | {m.sum():4d} | {ae.mean():6.2f} | {np.sqrt((e**2).mean()):6.2f} | {np.median(ae):6.2f} | {e.mean():+7.2f}")


def train_single_run(
    ds,
    cache,
    lengths,
    train_indices,
    val_indices,
    device,
    *,
    num_epochs=NUM_EPOCHS,
    seed=42,
    save_path=None,
    label="Fold",
    distill_targets=None,
    distill_alpha=0.0,
):
    set_seed(seed)
    tr_ds = EventDataset(ds, cache, train_indices, augment=True)
    tr_sampler = LengthBucketSampler(train_indices, lengths, batch_size=BATCH_SIZE, shuffle=True)
    tr_loader = DataLoader(tr_ds, batch_sampler=tr_sampler, collate_fn=collate_events, num_workers=0, pin_memory=(device.type == "cuda"))

    va_loader = None
    if val_indices is not None and len(val_indices) > 0:
        va_ds = EventDataset(ds, cache, val_indices, augment=False)
        va_sampler = LengthBucketSampler(val_indices, lengths, batch_size=BATCH_SIZE, shuffle=False)
        va_loader = DataLoader(va_ds, batch_sampler=va_sampler, collate_fn=collate_events, num_workers=0, pin_memory=(device.type == "cuda"))

    model = O2JamEventNet().to(device)
    adapter = ServerCalibrationAdapter(num_sources=8).to(device)
    if seed == 42:
        print(f"Model parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(adapter.parameters()),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_canon_mae = float("inf")
    best_state = None
    best_val_pack = None
    t_start = time.time()

    for epoch in range(1, num_epochs + 1):
        model.train()
        adapter.train()
        loss_sum = 0.0
        n_batches = 0

        for cids, feat, bidx, ev_mask, bin_mask, y, prios in tr_loader:
            feat = feat.to(device, non_blocking=True)
            bidx = bidx.to(device, non_blocking=True)
            ev_mask = ev_mask.to(device, non_blocking=True)
            bin_mask = bin_mask.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            prios = prios.to(device, non_blocking=True)

            # 50% random horizontal mirror augmentation per chart
            flip_mask = (torch.rand(feat.shape[0], device=device) < 0.5).view(-1, 1, 1)
            feat = torch.where(flip_mask, mirror_ev_feat_torch(feat), feat)

            pos_t, fast_pack = make_fast_twins(ds, cids, k=MONO_PAIRS_PER_BATCH)
            d_tgt = None
            if distill_targets is not None and distill_alpha > 0.0:
                d_tgt = torch.tensor([distill_targets[c] for c in cids], dtype=torch.float32, device=device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                pred_canon, s_bin, act_mask = model(feat, bidx, ev_mask, bin_mask)
                pred_srv = adapter(pred_canon, prios)

                mono_base = None
                mono_fast = None
                if pos_t is not None:
                    f_feat, f_bidx, f_em, f_bm = [t.to(device, non_blocking=True) for t in fast_pack]
                    mono_base = pred_canon[pos_t.to(device)]
                    mono_fast, _, _ = model(f_feat, f_bidx, f_em, f_bm)

                loss = compute_loss_v2(
                    pred_canon,
                    pred_srv,
                    y,
                    s_bin,
                    act_mask,
                    adapter=adapter,
                    mono_base=mono_base,
                    mono_fast=mono_fast,
                    distill_target=d_tgt,
                    distill_alpha=distill_alpha,
                )

            if not torch.isfinite(loss):
                raise RuntimeError(f"{label} epoch {epoch}: non-finite loss ({loss.item()})")

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            loss_sum += float(loss.item())
            n_batches += 1

        scheduler.step()
        avg_loss = loss_sum / max(1, n_batches)

        if va_loader is not None:
            v_cids, v_preds, v_y, v_prios = predict_loader(model, va_loader, device, mirror_avg=True)
            mc = v_prios <= PRIORITY_DMJAM
            mp = v_prios == PRIORITY_PRIVATE
            c_met = compute_metrics(v_preds[mc], v_y[mc])
            p_mae = float(np.abs(v_preds[mp] - v_y[mp]).mean()) if np.any(mp) else 0.0
            a_mae = float(np.abs(v_preds - v_y).mean())

            marker = ""
            if c_met["mae"] < best_canon_mae:
                best_canon_mae = c_met["mae"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_adapter = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}
                best_val_pack = (v_cids, v_preds, v_y, v_prios)
                marker = " [BEST]"
                if save_path is not None:
                    os.makedirs(os.path.dirname(save_path), exist_ok=True)
                    torch.save({
                        "epoch": epoch,
                        "model_state_dict": best_state,
                        "adapter_state_dict": best_adapter,
                        "val_canon_mae": c_met["mae"],
                        "val_canon_rmse": c_met["rmse"],
                        "val_canon_r": c_met["r"],
                        "val_priv_mae": p_mae,
                        "val_all_mae": a_mae,
                        "val_indices": list(val_indices),
                    }, save_path)

            if epoch == 1 or epoch % 5 == 0 or marker:
                print(
                    f"[{label}] Ep {epoch:2d}/{num_epochs} | Loss {avg_loss:.3f} | "
                    f"Canon MAE {c_met['mae']:.2f} (R={c_met['r']:.4f}) | Priv {p_mae:.2f} | All {a_mae:.2f} | "
                    f"LR {scheduler.get_last_lr()[0]:.1e}{marker}"
                )
        else:
            if epoch == 1 or epoch % 5 == 0 or epoch == num_epochs:
                print(f"[{label}] Ep {epoch:2d}/{num_epochs} | Loss {avg_loss:.3f} | LR {scheduler.get_last_lr()[0]:.1e}")

    elapsed = time.time() - t_start
    if va_loader is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        best_adapter = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}
        if save_path is not None:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            torch.save({"epoch": num_epochs, "model_state_dict": best_state, "adapter_state_dict": best_adapter}, save_path)
    print(f"[{label}] Done in {elapsed:.1f}s ({elapsed/60:.1f} min)" + (f" | Best Canon MAE: {best_canon_mae:.3f}" if va_loader else ""))

    model.load_state_dict(best_state)
    return model, best_val_pack


def export_symmetric_onnx(model, sample_item, onnx_path):
    import onnxruntime as ort

    orig_device = next(model.parameters()).device
    sym = O2JamEventNetSymmetric(model.cpu().eval()).eval()
    ef, bi, nb = sample_item
    ef_t = torch.from_numpy(ef.astype(np.float32)).unsqueeze(0)
    bi_t = torch.from_numpy(bi.astype(np.int64)).unsqueeze(0)
    nb_t = torch.tensor([int(nb)], dtype=torch.int64)

    os.makedirs(os.path.dirname(onnx_path), exist_ok=True)
    torch.onnx.export(
        sym,
        (ef_t, bi_t, nb_t),
        onnx_path,
        export_params=True,
        opset_version=16,
        do_constant_folding=True,
        input_names=["ev_feat", "ev_bin_idx", "n_bins"],
        output_names=["predicted_level", "strain_curve"],
        dynamic_axes={
            "ev_feat": {0: "batch_size", 1: "num_events"},
            "ev_bin_idx": {0: "batch_size", 1: "num_events"},
            "predicted_level": {0: "batch_size"},
            "strain_curve": {0: "batch_size", 1: "timeline_steps"},
        },
    )

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    with torch.no_grad():
        pt_lv, pt_sc = sym(ef_t, bi_t, nb_t)
    ort_lv, ort_sc = sess.run(None, {
        "ev_feat": ef_t.numpy(),
        "ev_bin_idx": bi_t.numpy(),
        "n_bins": nb_t.numpy(),
    })
    max_diff = float(max(np.max(np.abs(pt_lv.numpy() - ort_lv)), np.max(np.abs(pt_sc.numpy() - ort_sc))))
    model.to(orig_device)
    return sess, max_diff
