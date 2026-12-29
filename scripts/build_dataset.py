"""
Build the lossless v2 O2Jam 7K event dataset from raw .ojn and .osu files.
Outputs (gitignored):
  - data/v2_dataset.npz
  - data/v2_metadata.json
"""

from collections import Counter
import json
import os
import sys
import time
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

from o2calc.parser import (
    PRIORITY_DMJAM,
    PRIORITY_LABELS,
    PRIORITY_NSJAM,
    PRIORITY_O2EZ,
    PRIORITY_PRIVATE,
    are_charts_duplicate,
    parse_ojn_file,
    parse_osu_file,
)

SONGS_DIR = os.environ.get("OSU_SONGS_DIR", r"D:\osu!\Songs")
NSJAM_BASE = os.environ.get("NSJAM_DIR", r"D:\Games\NSJAM")
NSJAM_DIRS = {
    "NSM01_Easy": os.path.join(NSJAM_BASE, "NSM01"),
    "NSM02_Normal": os.path.join(NSJAM_BASE, "NSM02"),
    "NSM03_Hard": os.path.join(NSJAM_BASE, "NSM03"),
    "NSM04_LN": os.path.join(NSJAM_BASE, "NSM04"),
}


def find_private_server_dir():
    env_dir = os.environ.get("PRIVATE_SERVER_DIR")
    if env_dir and os.path.exists(env_dir):
        return env_dir
    games_base = r"D:\Games"
    if os.path.exists(games_base):
        for entry in os.listdir(games_base):
            cand = os.path.join(games_base, entry)
            if os.path.isdir(cand) and os.path.exists(os.path.join(cand, "DSong")):
                return cand
    return ""


PRIVATE_SERVER_BASE = find_private_server_dir()
PRIVATE_SERVER_DIRS = {
    "DSong": os.path.join(PRIVATE_SERVER_BASE, "DSong"),
    "ESong": os.path.join(PRIVATE_SERVER_BASE, "ESong"),
    "HSong": os.path.join(PRIVATE_SERVER_BASE, "HSong"),
    "NSong": os.path.join(PRIVATE_SERVER_BASE, "NSong"),
}

OUTPUT_DIR = os.path.join(REPO_ROOT, "data")
OUTPUT_NPZ = os.path.join(OUTPUT_DIR, "v2_dataset.npz")
OUTPUT_META = os.path.join(OUTPUT_DIR, "v2_metadata.json")
N_FOLDS = 5
SEED = 42


def main():
    t0 = time.time()
    print("=== Build v2 Lossless Event Dataset ===")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    all_charts = []
    skip_counts = Counter()

    # 1. osu! converts
    if os.path.exists(SONGS_DIR):
        osu_dirs = [
            d for d in os.listdir(SONGS_DIR)
            if d.startswith("[_O2Jam_]") and os.path.isdir(os.path.join(SONGS_DIR, d))
        ]
        osu_files = []
        for d in osu_dirs:
            dp = os.path.join(SONGS_DIR, d)
            osu_files.extend(os.path.join(dp, f) for f in os.listdir(dp) if f.lower().endswith(".osu"))
        parsed = 0
        for fp in osu_files:
            c, reason = parse_osu_file(fp)
            if c is not None:
                all_charts.append(c)
                parsed += 1
            else:
                skip_counts[f"osu:{reason}"] += 1
        print(f"osu! converts: {parsed:,} parsed from {len(osu_files):,} files ({len(osu_dirs):,} folders)")
    else:
        print(f"WARNING: osu! Songs dir not found: {SONGS_DIR}")

    # 2. Private Server native .ojn
    if PRIVATE_SERVER_BASE:
        for folder_name, folder_path in PRIVATE_SERVER_DIRS.items():
            if not os.path.exists(folder_path):
                print(f"Skipping {folder_name}: not found")
                continue
            ojn_files = [f for f in os.listdir(folder_path) if f.startswith("o2ma") and f.lower().endswith(".ojn")]
            parsed = 0
            ent_skipped = 0
            for fn in ojn_files:
                c, reason = parse_ojn_file(
                    os.path.join(folder_path, fn),
                    folder_name,
                    source_type="private",
                    priority=PRIORITY_PRIVATE,
                )
                if c is not None:
                    all_charts.append(c)
                    parsed += 1
                else:
                    skip_counts[f"private:{reason}"] += 1
                    if reason == "entertainment":
                        ent_skipped += 1
            print(f"Private {folder_name}: {parsed:,} parsed / {len(ojn_files):,} files (entertainment skipped: {ent_skipped})")
    else:
        print("WARNING: Private server dir not found")

    # 3. NSJAM native .ojn
    for folder_name, folder_path in NSJAM_DIRS.items():
        if not os.path.exists(folder_path):
            print(f"Skipping {folder_name}: not found")
            continue
        ojn_files = [f for f in os.listdir(folder_path) if f.startswith("o2ma") and f.lower().endswith(".ojn")]
        parsed = 0
        for fn in ojn_files:
            c, reason = parse_ojn_file(
                os.path.join(folder_path, fn),
                folder_name,
                source_type="nsjam",
                priority=PRIORITY_NSJAM,
            )
            if c is not None:
                all_charts.append(c)
                parsed += 1
            else:
                skip_counts[f"nsjam:{reason}"] += 1
        print(f"NSJAM {folder_name}: {parsed:,} parsed / {len(ojn_files):,} files")

    print(f"\nTotal candidates parsed: {len(all_charts):,}")
    print(f"Total [E] Entertainment charts skipped: {skip_counts['private:entertainment']}")
    print("Skip summary:", dict(sorted(skip_counts.items())))

    # 4. Deduplicate strictly by priority (Private > NSJAM > DMJAM > O2EZ)
    all_charts.sort(key=lambda c: (c["priority"], -c["duration_ms"]))
    unique_charts = []
    by_notes = {}
    by_song_key = {}
    discarded = 0
    prio_counts = Counter()
    cross_diffs = {}

    for c in all_charts:
        seen_ids = set()
        cand_list = []
        for existing in by_notes.get(c["note_count"], ()):
            eid = id(existing)
            if eid not in seen_ids:
                seen_ids.add(eid)
                cand_list.append(existing)
        for existing in by_song_key.get(c["song_key"], ()):
            eid = id(existing)
            if eid not in seen_ids:
                seen_ids.add(eid)
                cand_list.append(existing)

        is_dup = False
        for existing in cand_list:
            if are_charts_duplicate(c, existing):
                is_dup = True
                discarded += 1
                if c["priority"] != existing["priority"]:
                    pair = f"{PRIORITY_LABELS[existing['priority']]} vs {PRIORITY_LABELS[c['priority']]}"
                    cross_diffs.setdefault(pair, []).append(c["level"] - existing["level"])
                break
        if not is_dup:
            by_notes.setdefault(c["note_count"], []).append(c)
            by_song_key.setdefault(c["song_key"], []).append(c)
            unique_charts.append(c)
            prio_counts[c["priority"]] += 1

    print(f"\nDeduplicated unique charts: {len(unique_charts):,} (discarded {discarded:,} duplicates)")
    for p in (PRIORITY_PRIVATE, PRIORITY_NSJAM, PRIORITY_DMJAM, PRIORITY_O2EZ):
        print(f"  {PRIORITY_LABELS[p]:<24s}: {prio_counts[p]:,}")

    # Sanity check legitimate [E] songs preserved
    kept_e = [c for c in unique_charts if "[E]" in c["raw_title"]]
    print(f"\nCharts containing '[E]' in raw_title retained ({len(kept_e)}):")
    for c in kept_e:
        t_safe = c["title"][:45].encode("ascii", "replace").decode()
        print(f"  src={c['source_type']:<7s} lv={c['level']:3d} | {t_safe}")

    # 5. Song-grouped stratified 5-fold splits
    n_charts = len(unique_charts)
    levels = np.array([c["level"] for c in unique_charts], dtype=np.float32)
    durations = np.array([c["duration_ms"] for c in unique_charts], dtype=np.float32)
    priorities = np.array([c["priority"] for c in unique_charts], dtype=np.int32)
    groups = np.array([c["song_key"] for c in unique_charts])
    tier_bins = np.clip((levels // 10.0).astype(int), 0, 17)

    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    folds = np.full(n_charts, -1, dtype=np.int32)
    for fold_idx, (_tr, va) in enumerate(sgkf.split(np.zeros(n_charts), tier_bins, groups)):
        folds[va] = fold_idx

    assert (folds >= 0).all(), "Unassigned fold detected!"
    # Verify zero song_key overlap across folds
    seen_keys = {}
    for i, k in enumerate(groups):
        if k in seen_keys and seen_keys[k] != folds[i]:
            raise RuntimeError(f"Song key overlap across folds: {k}")
        seen_keys[k] = int(folds[i])

    print("\nFold summary (StratifiedGroupKFold by song_key, 0 overlap verified):")
    for f in range(N_FOLDS):
        m = folds == f
        mc = m & (priorities <= PRIORITY_DMJAM)
        print(f"  Fold {f}: total={m.sum():4d} (canon={mc.sum():4d}, priv={(m & (priorities==0)).sum():3d}) | mean_lv={levels[m].mean():.2f}")

    # 6. Pack lossless note arrays
    total_notes = sum(c["note_count"] for c in unique_charts)
    total_lns = sum(c["ln_count"] for c in unique_charts)
    total_short_lns = sum(c["short_ln_count"] for c in unique_charts)
    note_starts = np.empty(total_notes, dtype=np.float32)
    note_ends = np.empty(total_notes, dtype=np.float32)
    note_cols = np.empty(total_notes, dtype=np.uint8)
    note_offsets = np.empty(n_charts + 1, dtype=np.int64)

    metadata = []
    cur = 0
    for i, c in enumerate(unique_charts):
        n = c["note_count"]
        note_starts[cur : cur + n] = c["starts"]
        note_ends[cur : cur + n] = c["ends"]
        note_cols[cur : cur + n] = c["cols"]
        note_offsets[i] = cur
        cur += n
        metadata.append({
            "id": i,
            "source_type": c["source_type"],
            "priority": int(c["priority"]),
            "fold": int(folds[i]),
            "level": int(c["level"]),
            "title": c["title"],
            "raw_title": c["raw_title"],
            "version": c["version"],
            "folder": c["folder"],
            "file_name": c["file_name"],
            "song_key": c["song_key"],
            "note_count": int(n),
            "ln_count": int(c["ln_count"]),
            "short_ln_count": int(c["short_ln_count"]),
            "duration_ms": float(c["duration_ms"]),
            "dedup_grid_hash": c["dedup_grid_hash"],
        })
    note_offsets[n_charts] = cur

    # Integrity checks
    assert np.isfinite(note_starts).all() and np.isfinite(note_ends).all(), "NaN/Inf in note arrays!"
    assert (note_ends >= note_starts).all(), "end < start detected!"
    assert (durations >= 0).all() and np.isfinite(durations).all(), "Invalid duration detected!"
    assert (note_cols < 7).all(), "Invalid column detected!"

    np.savez_compressed(
        OUTPUT_NPZ,
        note_starts=note_starts,
        note_ends=note_ends,
        note_cols=note_cols,
        note_offsets=note_offsets,
        levels=levels,
        durations=durations,
        priorities=priorities,
        folds=folds,
    )
    with open(OUTPUT_META, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(f"\nTotal notes: {total_notes:,} | LNs: {total_lns:,} | Short LNs (<80ms): {total_short_lns:,}")
    print(f"Saved {OUTPUT_NPZ} ({os.path.getsize(OUTPUT_NPZ)/1048576:.2f} MB)")
    print(f"Saved {OUTPUT_META} ({os.path.getsize(OUTPUT_META)/1048576:.2f} MB)")
    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
