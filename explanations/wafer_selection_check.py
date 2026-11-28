import numpy as np
import pandas as pd

import sys

BLOCK = 8
K = int(sys.argv[1]) if len(sys.argv) > 1 else 4      # e.g. python ... wafer_selection_check.py 6
SUFFIX = "" if K == 4 else f"_k{K}"
RAW = f"results/wafer_baselines{SUFFIX}_raw.npy"
RUNS = f"results/wafer_baselines{SUFFIX}_runs.csv"

reference = np.load(RAW, allow_pickle=True).item()["reference"]
runs = pd.read_csv(RUNS)
runs = runs[runs.method.str.startswith("adaptive_") & (runs.multiplier == 1)]

rows = []
oracle_by_k = {k: [] for k in range(2, 9)}
for i, ref in reference.items():
    per_block = np.abs(ref["timesteps"]).reshape(-1, BLOCK).sum(axis=1)
    share = per_block / per_block.sum()
    order = np.argsort(-share)
    for k in oracle_by_k:
        oracle_by_k[k].append(share[order[:k]].sum())
    top = set(order[:K].tolist())
    for _, r in runs[runs.sample_index == i].iterrows():
        selected = [int(b) for b in str(r.selected_blocks).split()]
        rows.append({
            "sample_index": i, "method": r.method, "seed": r.seed,
            "captured": share[selected].sum(),
            "oracle_topk": share[order[:K]].sum(),
            "overlap_with_oracle": len(top & set(selected)),
        })

df = pd.DataFrame(rows)
by_sample = df.groupby(["sample_index", "method"])[
    ["captured", "oracle_topk", "overlap_with_oracle"]].mean().round(3)
summary = df.groupby("method")[["captured", "oracle_topk", "overlap_with_oracle"]].mean().round(3)

with pd.option_context("display.width", 200, "display.max_rows", 100):
    print("Per sample (mean over seeds):")
    print(by_sample.to_string())
    print("\nMean over samples:")
    print(summary.to_string())
print("\nOracle share of reference mass in the top-k blocks (mean over samples):")
for k, v in oracle_by_k.items():
    print(f"  k={k}: {np.mean(v):.3f}")