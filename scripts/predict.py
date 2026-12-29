"""
CLI O2Jam 7K Level Predictor (v2 Event Model).
Predicts the O2Jam difficulty level of any 7K .osu file using data/model_v2.onnx.

Usage:
  python scripts/predict.py "path/to/chart.osu"
  python scripts/predict.py "path/to/chart.osu" --rate 1.5
"""

import argparse
import os
import sys
import time
import numpy as np
import onnxruntime as ort

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

from o2calc.events import notes_to_events
from o2calc.parser import parse_osu_file

DEFAULT_MODEL_PATH = os.path.join(REPO_ROOT, "data", "model_v2.onnx")


def main():
    parser = argparse.ArgumentParser(description="Predict O2Jam 7K difficulty level for a .osu beatmap.")
    parser.add_argument("osu_file", help="Path to a 7K osu!mania .osu file")
    parser.add_argument("--rate", type=float, default=1.0, help="Playback speed multiplier (e.g. 1.5 for DT, 0.75 for HT)")
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH, help="Path to v2 ONNX model")
    args = parser.parse_args()

    if args.rate <= 0.0:
        print(f"Error: --rate must be positive (got {args.rate})")
        sys.exit(1)
    if not os.path.exists(args.osu_file):
        print(f"Error: File not found: {args.osu_file}")
        sys.exit(1)
    if not os.path.exists(args.model):
        print(f"Error: Model not found: {args.model}")
        print("Build it with: python scripts/train.py --folds --distill")
        sys.exit(1)

    chart, reason = parse_osu_file(args.osu_file, require_level=False, min_notes=5)
    if chart is None:
        print(f"Error parsing beatmap: {reason} (expected 7K osu!mania Mode=3, CircleSize=7, >= 5 notes)")
        sys.exit(1)

    ev_feat, _ev_times_ms, ev_bin_idx, n_bins = notes_to_events(
        chart["starts"], chart["ends"], chart["cols"], rate=args.rate
    )

    session = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    t0 = time.perf_counter()
    outputs = session.run(None, {
        "ev_feat": ev_feat[None, :, :].astype(np.float32, copy=False),
        "ev_bin_idx": ev_bin_idx[None, :].astype(np.int64, copy=False),
        "n_bins": np.array([int(n_bins)], dtype=np.int64),
    })
    latency_ms = (time.perf_counter() - t0) * 1000.0
    predicted_level = float(outputs[0][0])
    dur_s = chart["duration_ms"] / 1000.0 / args.rate

    print("=" * 45)
    print(f"  Song Title : {chart['title']}")
    print(f"  Difficulty : {chart['version']}")
    print(f"  Notes / LN : {chart['note_count']:,} ({chart['ln_count']:,} LN, {chart['short_ln_count']:,} <80ms)")
    print(f"  Rate / Dur : {args.rate:g}x | {dur_s:.1f}s ({ev_feat.shape[0]:,} events)")
    print("-" * 45)
    print(f"  Predicted  : Lv. {predicted_level:.1f} (Round: Lv. {round(predicted_level)})")
    print(f"  Latency    : {latency_ms:.2f} ms (CPU ONNX)")
    print("=" * 45)


if __name__ == "__main__":
    main()
