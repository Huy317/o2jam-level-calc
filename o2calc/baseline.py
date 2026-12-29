"""Chart-level summary feature extraction for the fast Phase 2 tabular sanity baseline."""

import numpy as np

from .events import BIN_MS, LANE_FEAT_DIM, N_LANES, notes_to_events

PERCENTILES = (50, 75, 90, 95, 100)


def _bin_stats(vals, active_mask):
    act = vals[active_mask]
    if act.size == 0:
        return [0.0] * len(PERCENTILES)
    return [float(np.percentile(act, p)) for p in PERCENTILES]


def extract_summary_features(starts, ends, cols, rate=1.0):
    """Extract 59 clean, mirror-invariant chart-level features from lossless note arrays."""
    ev_feat, ev_times_ms, ev_bin_idx, n_bins = notes_to_events(starts, ends, cols, rate=rate)

    s_f = np.asarray(starts, dtype=np.float64) / float(rate)
    e_f = np.asarray(ends, dtype=np.float64) / float(rate)
    is_ln = e_f > s_f
    n_notes = float(s_f.size)
    dur_s = max(float(e_f.max() - s_f.min()) / 1000.0, 1.0) if s_f.size > 0 else 1.0

    n_ln = float(is_ln.sum())
    ln_ratio = n_ln / max(n_notes, 1.0)
    if np.any(is_ln):
        ln_durs = e_f[is_ln] - s_f[is_ln]
        short_ln_ratio = float((ln_durs < 80.0).sum()) / max(n_notes, 1.0)
        ln_p25, ln_p50, ln_p75 = [float(np.log1p(x / 100.0)) for x in np.percentile(ln_durs, [25, 50, 75])]
    else:
        short_ln_ratio = 0.0
        ln_p25 = ln_p50 = ln_p75 = 0.0

    lanes = ev_feat[:, : N_LANES * LANE_FEAT_DIM].reshape(-1, N_LANES, LANE_FEAT_DIM)
    glob = ev_feat[:, N_LANES * LANE_FEAT_DIM :]

    press_per_ev = glob[:, 4] * 7.0
    rel_per_ev = glob[:, 5] * 7.0
    act_per_ev = press_per_ev + rel_per_ev
    hold_per_ev = glob[:, 6] * 7.0
    stag_per_ev = glob[:, 7]

    max_jack_ev = lanes[:, :, 6].max(axis=1)
    max_rel_gap_ev = lanes[:, :, 7].max(axis=1)
    lane4_jack_ev = lanes[:, 3, 6]
    l_press_ev = np.maximum(lanes[:, 0:3, 0], lanes[:, 0:3, 1]).sum(axis=1)
    r_press_ev = np.maximum(lanes[:, 4:7, 0], lanes[:, 4:7, 1]).sum(axis=1)
    one_hand_ev = np.maximum(l_press_ev, r_press_ev)

    bin_sec = BIN_MS / 1000.0
    ev_cnt = np.bincount(ev_bin_idx, minlength=n_bins).astype(np.float32)
    act_mask = ev_cnt > 0

    b_press = np.bincount(ev_bin_idx, weights=press_per_ev, minlength=n_bins) / bin_sec
    b_rel = np.bincount(ev_bin_idx, weights=rel_per_ev, minlength=n_bins) / bin_sec
    b_act = np.bincount(ev_bin_idx, weights=act_per_ev, minlength=n_bins) / bin_sec
    b_ev = ev_cnt / bin_sec
    b_hold = np.bincount(ev_bin_idx, weights=hold_per_ev, minlength=n_bins) / np.maximum(ev_cnt, 1.0)
    b_stag = np.bincount(ev_bin_idx, weights=stag_per_ev, minlength=n_bins) / bin_sec

    b_jack = np.zeros(n_bins, dtype=np.float32)
    b_relgap = np.zeros(n_bins, dtype=np.float32)
    b_l4jack = np.zeros(n_bins, dtype=np.float32)
    b_onehand = np.zeros(n_bins, dtype=np.float32)
    np.maximum.at(b_jack, ev_bin_idx, max_jack_ev)
    np.maximum.at(b_relgap, ev_bin_idx, max_rel_gap_ev)
    np.maximum.at(b_l4jack, ev_bin_idx, lane4_jack_ev)
    np.maximum.at(b_onehand, ev_bin_idx, one_hand_ev)

    feats = [
        n_notes / dur_s,
        (n_notes + n_ln) / dur_s,
        ln_ratio,
        short_ln_ratio,
        ln_p25,
        ln_p50,
        ln_p75,
        float(np.log1p(dur_s)),
        float(act_mask.mean()),
    ]
    for arr in (b_press, b_rel, b_act, b_ev, b_hold, b_stag, b_jack, b_relgap, b_l4jack, b_onehand):
        feats.extend(_bin_stats(arr, act_mask))

    return np.asarray(feats, dtype=np.float32)
