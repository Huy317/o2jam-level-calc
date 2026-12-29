"""
Two-Stage Event-Based Neural Model for O2Jam 7K Difficulty Prediction (v2).

Stage 1: Masked dilated 1D ResNet over exact 1ms note/LN-release events.
Bridge:  Exact scatter_add projection into real-time 0.5-second bins.
Stage 2: Masked dilated 1D ResNet over 0.5s timeline with active-bin pooling
         (mean, 3-head attention, mask-normalized 5s/15s max, smooth strain quantiles).
Head:    Linear-core Double-Softplus bounded in [1.0, 200.0].
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .events import EV_FEAT_DIM, mirror_ev_feat_torch


class ChannelLayerNorm1d(nn.Module):
    """Per-timestep channel normalization (never mixes across time or padding)."""

    def __init__(self, channels, eps=1e-5):
        super().__init__()
        self.ln = nn.LayerNorm(channels, eps=eps)

    def forward(self, x):
        return self.ln(x.transpose(1, 2)).transpose(1, 2)


class MaskedResBlock1D(nn.Module):
    def __init__(self, channels, kernel_size=5, dilation=1, dropout=0.1):
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=padding, dilation=dilation, bias=False)
        self.norm1 = ChannelLayerNorm1d(channels)
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=padding, dilation=dilation, bias=False)
        self.norm2 = ChannelLayerNorm1d(channels)
        self.act = nn.GELU()

    def forward(self, x, mask):
        res = x * mask
        out = self.act(self.norm1(self.conv1(res))) * mask
        out = self.drop(out) * mask
        out = self.norm2(self.conv2(out)) * mask
        return self.act(out + res) * mask


class ServerCalibrationAdapter(nn.Module):
    """
    Train-only piecewise-linear per-source calibration adapter.
    Priority 0 (Private Server) is strictly fixed at 0.0 offset (identity).
    Discarded at validation and ONNX export so model outputs strictly on the canonical scale.
    """

    def __init__(self, num_sources=8):
        super().__init__()
        self.register_buffer("knots", torch.tensor([25.0, 55.0, 80.0, 105.0, 135.0, 165.0], dtype=torch.float32))
        init_offsets = torch.zeros((num_sources, 6), dtype=torch.float32)
        if num_sources > 3:
            init_offsets[3] = torch.tensor([-4.0, -1.5, -0.2, -2.0, -3.0, -3.0], dtype=torch.float32)
        self.server_offsets = nn.Parameter(init_offsets)

    def forward(self, pred, priorities):
        x = pred.float().unsqueeze(-1)
        k = self.knots
        basis_list = [((k[1] - x) / (k[1] - k[0])).clamp(0.0, 1.0)]
        for i in range(1, k.shape[0] - 1):
            left = ((x - k[i - 1]) / (k[i] - k[i - 1])).clamp(0.0, 1.0)
            right = ((k[i + 1] - x) / (k[i + 1] - k[i])).clamp(0.0, 1.0)
            basis_list.append(torch.minimum(left, right))
        basis_list.append(((x - k[-2]) / (k[-1] - k[-2])).clamp(0.0, 1.0))
        basis = torch.cat(basis_list, dim=-1)

        offsets_per_sample = self.server_offsets[priorities]
        is_non_private = (priorities > 0).float().unsqueeze(-1)
        return pred.float() + (basis * offsets_per_sample * is_non_private).sum(dim=-1)


class O2JamEventNet(nn.Module):
    def __init__(self, in_dim=EV_FEAT_DIM, c1=128, d_bin=64, c2=128):
        super().__init__()
        self.d_bin = d_bin
        self.c2 = c2

        # Stage 1: Note-by-note event pattern reader
        self.ev_stem = nn.Sequential(
            nn.Conv1d(in_dim, c1, kernel_size=1, bias=False),
            ChannelLayerNorm1d(c1),
            nn.GELU(),
        )
        self.ev_blocks = nn.ModuleList([
            MaskedResBlock1D(c1, kernel_size=5, dilation=d, dropout=0.1)
            for d in (1, 2, 4, 8, 16)
        ])
        self.work_proj = nn.Conv1d(c1, d_bin, kernel_size=1)
        self.pat_proj = nn.Conv1d(c1, d_bin, kernel_size=1)

        # Stage 2: Real-time 0.5s timeline stamina & rating judge
        self.bin_stem = nn.Sequential(
            nn.Conv1d(d_bin * 2 + 1, c2, kernel_size=1, bias=False),
            ChannelLayerNorm1d(c2),
            nn.GELU(),
        )
        self.bin_blocks = nn.ModuleList([
            MaskedResBlock1D(c2, kernel_size=5, dilation=d, dropout=0.1)
            for d in (1, 2, 4)
        ])

        self.strain_head = nn.Sequential(
            nn.Conv1d(c2, 32, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(32, 1, kernel_size=1),
        )
        nn.init.constant_(self.strain_head[2].bias, -1.5)

        self.attn_conv = nn.Conv1d(c2, 3, kernel_size=1)

        # Pooled vector: mean (c2) + 3 attn (3*c2) + w5 (c2) + w15 (c2) + 5 scalars
        self.head = nn.Sequential(
            nn.Linear(c2 * 6 + 5, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(128, 1),
        )

    def _masked_window_max(self, h2_f, bm3, kernel_size, stride, padding):
        num = F.avg_pool1d(h2_f * bm3, kernel_size=kernel_size, stride=stride, padding=padding)
        den = F.avg_pool1d(bm3, kernel_size=kernel_size, stride=stride, padding=padding)
        avg = num / den.clamp(min=1e-3)
        # Only full valid windows (den >= 0.99) so tail boundary windows match padded vs unpadded exactly.
        valid_full = (den >= 0.99).float()
        has_any = (valid_full.sum(dim=-1, keepdim=True) > 0.5).float()
        valid = valid_full * has_any + (den > 1e-3).float() * (1.0 - has_any)
        return (avg + (valid - 1.0) * 1e4).amax(dim=-1)

    def forward(self, ev_feat, ev_bin_idx, ev_mask, bin_mask):
        """
        ev_feat:    (B, N_ev, 82) float32
        ev_bin_idx: (B, N_ev) int64
        ev_mask:    (B, 1, N_ev) float32
        bin_mask:   (B, 1, T_bins) float32
        """
        b = ev_feat.shape[0]
        t_bins = bin_mask.shape[-1]

        # Stage 1
        h = self.ev_stem(ev_feat.transpose(1, 2)) * ev_mask
        for blk in self.ev_blocks:
            h = blk(h, ev_mask)

        ev_work = (F.softplus(self.work_proj(h)) * ev_mask).float().transpose(1, 2)  # (B, N_ev, d_bin)
        ev_pat = (self.pat_proj(h) * ev_mask).float().transpose(1, 2)               # (B, N_ev, d_bin)
        ev_mask_t = ev_mask.float().transpose(1, 2)                                 # (B, N_ev, 1)

        # Bridge: scatter_add into 0.5s bins (float32 for precision & ONNX stability)
        idx_d = ev_bin_idx.unsqueeze(-1).expand(-1, -1, self.d_bin)
        idx_1 = ev_bin_idx.unsqueeze(-1)
        z_work = torch.zeros((b, t_bins, self.d_bin), dtype=torch.float32, device=ev_feat.device)
        z_pat = torch.zeros((b, t_bins, self.d_bin), dtype=torch.float32, device=ev_feat.device)
        z_cnt = torch.zeros((b, t_bins, 1), dtype=torch.float32, device=ev_feat.device)

        bin_work = torch.log1p(z_work.scatter_add(1, idx_d, ev_work))
        bin_pat = z_pat.scatter_add(1, idx_d, ev_pat)
        bin_cnt = z_cnt.scatter_add(1, idx_1, ev_mask_t)
        bin_mean = bin_pat / bin_cnt.clamp(min=1.0)
        bin_cnt_log = torch.log1p(bin_cnt)

        bm_f = bin_mask.float()
        bin_in = torch.cat([bin_work, bin_mean, bin_cnt_log], dim=-1).transpose(1, 2) * bm_f

        # Stage 2
        h2 = self.bin_stem(bin_in.to(h.dtype)) * bin_mask
        for blk in self.bin_blocks:
            h2 = blk(h2, bin_mask)

        h2_f = h2.float() * bm_f
        s_bin = F.softplus(self.strain_head(h2).float()).squeeze(1) * bm_f.squeeze(1)  # (B, T_bins)

        bm_1d = bm_f.squeeze(1)
        act_raw = (bin_cnt.squeeze(-1) > 0.5).float() * bm_1d
        has_act = (act_raw.sum(dim=-1, keepdim=True) > 0.5).float()
        act_mask = act_raw * has_act + bm_1d * (1.0 - has_act)
        act_m3 = act_mask.unsqueeze(1)
        act_sum = act_mask.sum(dim=-1).clamp(min=1.0)

        # 1. Active mean pool
        pool_mean = (h2_f * act_m3).sum(dim=-1) / act_sum.unsqueeze(-1)

        # 2. 3-head masked attention pool
        attn_logits = self.attn_conv(h2).float() + (act_m3 - 1.0) * 1e4
        attn_w = F.softmax(attn_logits, dim=-1) * act_m3
        attn_pool = torch.bmm(attn_w, h2_f.transpose(1, 2)).reshape(b, 3 * self.c2)

        # 3. Mask-normalized 5s (10 bins) and 15s (30 bins) windowed max pools
        w5 = self._masked_window_max(h2_f, bm_f, kernel_size=10, stride=2, padding=5)
        w15 = self._masked_window_max(h2_f, bm_f, kernel_size=30, stride=4, padding=15)

        # 4. Smooth strain & duration scalars (ONNX-safe softmax weighting)
        s_mean = (s_bin * act_mask).sum(dim=-1) / act_sum
        s_w30 = F.softmax((s_bin / 12.0) + (act_mask - 1.0) * 1e4, dim=-1)
        s_top30 = (s_bin * s_w30).sum(dim=-1)
        s_w10 = F.softmax((s_bin / 4.0) + (act_mask - 1.0) * 1e4, dim=-1)
        s_top10 = (s_bin * s_w10).sum(dim=-1)
        s_max = (s_bin + (act_mask - 1.0) * 1e4).amax(dim=-1)
        dur_log = torch.log1p(act_sum * 0.5 / 60.0)

        scalars = torch.stack([s_mean * 0.01, s_top30 * 0.01, s_top10 * 0.01, s_max * 0.01, dur_log], dim=-1)
        pooled = torch.cat([pool_mean, attn_pool, w5, w15, scalars], dim=-1)

        raw = self.head(pooled).squeeze(-1)
        z = 80.0 + 30.0 * raw
        level = 1.0 + 3.0 * F.softplus((z - 1.0) / 3.0) - 15.0 * F.softplus((z - 200.0) / 15.0)
        return level, s_bin, act_mask


class O2JamEventNetSymmetric(nn.Module):
    """Exact left-right mirror-symmetric wrapper for evaluation and ONNX export."""

    def __init__(self, base: O2JamEventNet):
        super().__init__()
        self.base = base

    def forward(self, ev_feat, ev_bin_idx, n_bins):
        b = ev_feat.shape[0]
        n_ev = ev_feat.shape[1]
        t_bins = n_bins[0]

        ev_feat_m = mirror_ev_feat_torch(ev_feat)
        feat_cat = torch.cat([ev_feat, ev_feat_m], dim=0)
        bidx_cat = torch.cat([ev_bin_idx, ev_bin_idx], dim=0)
        ev_mask = torch.ones((2 * b, 1, n_ev), dtype=torch.float32, device=ev_feat.device)
        bin_mask = torch.ones((2 * b, 1, t_bins), dtype=torch.float32, device=ev_feat.device)

        level_cat, s_bin_cat, _ = self.base(feat_cat, bidx_cat, ev_mask, bin_mask)
        level = 0.5 * (level_cat[:b] + level_cat[b:])
        s_bin = 0.5 * (s_bin_cat[:b] + s_bin_cat[b:])
        strain_curve = F.avg_pool1d(s_bin.unsqueeze(1), kernel_size=2, stride=2, ceil_mode=True).squeeze(1)
        return level, strain_curve
