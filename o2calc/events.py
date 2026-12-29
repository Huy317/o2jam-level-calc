"""
Lossless 1ms event-based feature builder for 7K O2Jam / osu!mania charts.
No 20ms grid rounding, no 500s marathon truncation, exact rate scaling (t / rate).
"""

import numpy as np

N_LANES = 7
LANE_FEAT_DIM = 10
GLOBAL_FEAT_DIM = 12
EV_FEAT_DIM = N_LANES * LANE_FEAT_DIM + GLOBAL_FEAT_DIM  # 82
BIN_MS = 500


def notes_to_events(starts, ends, cols, rate=1.0):
    """
    Convert sorted/unsorted note arrays (ms relative to first note) into event tensors.

    Returns:
      ev_feat:     (N_ev, 82) float32
      ev_times_ms: (N_ev,) float32
      ev_bin_idx:  (N_ev,) int64   (0.5-second bin indices)
      n_bins:      int
    """
    r = float(rate)
    s_f = np.asarray(starts, dtype=np.float64) / r
    e_f = np.asarray(ends, dtype=np.float64) / r
    c_arr = np.asarray(cols, dtype=np.int64)

    if s_f.size == 0:
        return (
            np.zeros((1, EV_FEAT_DIM), dtype=np.float32),
            np.zeros((1,), dtype=np.float32),
            np.zeros((1,), dtype=np.int64),
            1,
        )

    is_ln = e_f > s_f
    s_ms = np.rint(s_f).astype(np.int64)
    e_ms = np.rint(e_f).astype(np.int64)
    if np.any(is_ln):
        e_ms[is_ln] = np.maximum(e_ms[is_ln], s_ms[is_ln] + 1)

    ev_times_int = np.unique(np.concatenate([s_ms, e_ms[is_ln]]) if np.any(is_ln) else s_ms)
    n_ev = ev_times_int.size
    ev_times_ms = ev_times_int.astype(np.float32)

    s_idx = np.searchsorted(ev_times_int, s_ms)
    lane = np.zeros((n_ev, N_LANES, LANE_FEAT_DIM), dtype=np.float32)

    is_tap = ~is_ln
    if np.any(is_tap):
        lane[s_idx[is_tap], c_arr[is_tap], 0] = 1.0

    if np.any(is_ln):
        ln_s = s_idx[is_ln]
        ln_e = np.searchsorted(ev_times_int, e_ms[is_ln])
        ln_c = c_arr[is_ln]
        ln_dur = np.maximum(e_f[is_ln] - s_f[is_ln], 1.0)
        ln_dur_log = np.log1p(ln_dur / 100.0).astype(np.float32)
        ln_short = np.exp(-ln_dur / 70.0).astype(np.float32)

        lane[ln_s, ln_c, 1] = 1.0
        lane[ln_e, ln_c, 2] = 1.0

        # Active holds strictly between head and tail events
        span = ln_e > (ln_s + 1)
        if np.any(span):
            hold_diff = np.zeros((n_ev + 1, N_LANES), dtype=np.int32)
            np.add.at(hold_diff, (ln_s[span] + 1, ln_c[span]), 1)
            np.add.at(hold_diff, (ln_e[span], ln_c[span]), -1)
            lane[:, :, 3] = (np.cumsum(hold_diff[:-1], axis=0) > 0).astype(np.float32)

        # Exact LN duration & short-LN precision indicator at both head and tail
        np.maximum.at(lane[:, :, 4], (ln_s, ln_c), ln_dur_log)
        np.maximum.at(lane[:, :, 4], (ln_e, ln_c), ln_dur_log)
        np.maximum.at(lane[:, :, 5], (ln_s, ln_c), ln_short)
        np.maximum.at(lane[:, :, 5], (ln_e, ln_c), ln_short)

    # Per-lane unbounded inter-event intervals (no 80ms cutoff)
    inv_far = np.float32(100.0 / (1e6 + 25.0))
    for c in range(N_LANES):
        press_idx = np.flatnonzero((lane[:, c, 0] > 0.0) | (lane[:, c, 1] > 0.0))
        rel_idx = np.flatnonzero(lane[:, c, 2] > 0.0)
        act_idx = np.flatnonzero((lane[:, c, 0] > 0.0) | (lane[:, c, 1] > 0.0) | (lane[:, c, 2] > 0.0))

        if act_idx.size > 0:
            # Time since previous press on this lane (at any lane action)
            lane[act_idx, c, 6] = inv_far
            if press_idx.size > 0:
                pos = np.searchsorted(press_idx, act_idx, side="left") - 1
                valid = pos >= 0
                if np.any(valid):
                    dt = ev_times_int[act_idx[valid]] - ev_times_int[press_idx[pos[valid]]]
                    lane[act_idx[valid], c, 6] = 100.0 / (dt.astype(np.float32) + 25.0)

            # Time until next action on this lane (at any lane action)
            if act_idx.size > 1:
                dt_next = ev_times_int[act_idx[1:]] - ev_times_int[act_idx[:-1]]
                lane[act_idx[:-1], c, 8] = 100.0 / (dt_next.astype(np.float32) + 25.0)
            lane[act_idx[-1], c, 8] = inv_far

        if press_idx.size > 0:
            # Time since previous LN release on this lane (at any lane press)
            lane[press_idx, c, 7] = inv_far
            if rel_idx.size > 0:
                pos = np.searchsorted(rel_idx, press_idx, side="left") - 1
                valid = pos >= 0
                if np.any(valid):
                    dt = ev_times_int[press_idx[valid]] - ev_times_int[rel_idx[pos[valid]]]
                    lane[press_idx[valid], c, 7] = 100.0 / (dt.astype(np.float32) + 25.0)

    # Pinned-finger tension: fraction of other lanes actively holding at lane action
    total_holding = lane[:, :, 3].sum(axis=1, keepdims=True)
    any_act = ((lane[:, :, 0] > 0.0) | (lane[:, :, 1] > 0.0) | (lane[:, :, 2] > 0.0)).astype(np.float32)
    lane[:, :, 9] = ((total_holding - lane[:, :, 3]) / 6.0) * any_act

    # 12 mirror-invariant global & local reading-clutter features
    glob = np.zeros((n_ev, GLOBAL_FEAT_DIM), dtype=np.float32)
    dt_prev = np.empty(n_ev, dtype=np.float32)
    dt_next = np.empty(n_ev, dtype=np.float32)
    dt_prev[0] = 5000.0
    dt_next[-1] = 5000.0
    if n_ev > 1:
        diffs = np.clip(ev_times_int[1:] - ev_times_int[:-1], 1.0, 5000.0).astype(np.float32)
        dt_prev[1:] = diffs
        dt_next[:-1] = diffs

    n_press = np.maximum(lane[:, :, 0], lane[:, :, 1]).sum(axis=1)
    n_release = lane[:, :, 2].sum(axis=1)
    n_holding = total_holding[:, 0]

    glob[:, 0] = np.log1p(dt_prev / 50.0)
    glob[:, 1] = 100.0 / (dt_prev + 20.0)
    glob[:, 2] = np.log1p(dt_next / 50.0)
    glob[:, 3] = 100.0 / (dt_next + 20.0)
    glob[:, 4] = n_press / 7.0
    glob[:, 5] = n_release / 7.0
    glob[:, 6] = n_holding / 7.0
    glob[:, 7] = ((n_release > 0.0) & ((n_press > 0.0) | (n_holding > 0.0))).astype(np.float32)

    # Sliding window [t - 250ms, t + 250ms] reading & release clutter
    left = np.searchsorted(ev_times_int, ev_times_int - 250, side="left")
    right = np.searchsorted(ev_times_int, ev_times_int + 250, side="right")
    cs_p = np.zeros(n_ev + 1, dtype=np.float32)
    cs_r = np.zeros(n_ev + 1, dtype=np.float32)
    cs_h = np.zeros(n_ev + 1, dtype=np.float32)
    np.cumsum(n_press, out=cs_p[1:])
    np.cumsum(n_release, out=cs_r[1:])
    np.cumsum(n_holding, out=cs_h[1:])

    win_cnt = np.maximum(right - left, 1).astype(np.float32)
    glob[:, 8] = (cs_p[right] - cs_p[left]) / 10.0
    glob[:, 9] = (cs_r[right] - cs_r[left]) / 10.0
    glob[:, 10] = win_cnt / 10.0
    glob[:, 11] = (cs_h[right] - cs_h[left]) / win_cnt / 7.0

    ev_feat = np.concatenate([lane.reshape(n_ev, N_LANES * LANE_FEAT_DIM), glob], axis=1)
    ev_bin_idx = ((ev_times_int - ev_times_int[0]) // BIN_MS).astype(np.int64)
    n_bins = int(ev_bin_idx[-1]) + 1
    return ev_feat, ev_times_ms, ev_bin_idx, n_bins


def mirror_ev_feat_np(ev_feat):
    """Mirror 7K lanes (0<->6, 1<->5, 2<->4, 3<->3) in (..., 82) NumPy event tensors."""
    prefix = ev_feat.shape[:-1]
    lanes = ev_feat[..., : N_LANES * LANE_FEAT_DIM].reshape(*prefix, N_LANES, LANE_FEAT_DIM)
    lanes_m = lanes[..., ::-1, :].reshape(*prefix, N_LANES * LANE_FEAT_DIM)
    return np.concatenate([lanes_m, ev_feat[..., N_LANES * LANE_FEAT_DIM :]], axis=-1)


def mirror_ev_feat_torch(ev_feat):
    """ONNX-safe lane mirror for (..., 82) PyTorch event tensors."""
    import torch

    prefix = ev_feat.shape[:-1]
    lanes = ev_feat[..., : N_LANES * LANE_FEAT_DIM].reshape(*prefix, N_LANES, LANE_FEAT_DIM)
    rev_idx = torch.tensor([6, 5, 4, 3, 2, 1, 0], device=ev_feat.device, dtype=torch.long)
    lanes_m = torch.index_select(lanes, dim=-2, index=rev_idx).reshape(*prefix, N_LANES * LANE_FEAT_DIM)
    return torch.cat([lanes_m, ev_feat[..., N_LANES * LANE_FEAT_DIM :]], dim=-1)
