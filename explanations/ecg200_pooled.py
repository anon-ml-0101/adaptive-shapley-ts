import sys
import numpy as np
import pandas as pd

K = int(sys.argv[1]) if len(sys.argv) > 1 else 3
MULT = int(sys.argv[2]) if len(sys.argv) > 2 else 4
PROBE = int(sys.argv[3]) if len(sys.argv) > 3 else 500
ADAPTIVE = sys.argv[4] if len(sys.argv) > 4 else "adaptive_probe_abs"
COARSE = int(sys.argv[5]) if len(sys.argv) > 5 else 500
BASELINES = ["partition_owen", "uniform_block8", "uniform_block4", "uniform_block2", "focusing", "dynamic_windowshap"]
METRICS = ["fidelity_spearman_res4", "fidelity_spearman_res8", "stability_res4"]
BOOTSTRAPS = 10000

suffix = ("" if K == 3 else f"_k{K}") + ("" if COARSE == 500 else f"_c{COARSE}") + ("" if PROBE == 500 else f"_p{PROBE}") + "_pa"
sets = {"design": pd.read_csv(f"results/ecg200_baselines{suffix}_scores.csv"),
        "held-out": pd.read_csv(f"results/ecg200_baselines{suffix}_held_scores.csv")}

per_sample = {}
for name, df in sets.items():
    df = df[df.multiplier == MULT]
    per_sample[name] = df.groupby(["sample_index", "method"])[METRICS].mean()
    n = df.sample_index.nunique()
    print(f"{name}: {n} samples, methods: {sorted(df.method.unique())}")
overlap = set(per_sample["design"].index.get_level_values(0)) & set(per_sample["held-out"].index.get_level_values(0))
assert not overlap, f"sample sets overlap: {overlap}"
per_sample["pooled"] = pd.concat([per_sample["design"], per_sample["held-out"]])

rng = np.random.default_rng(0)
print(f"\nk = {K}, multiplier x{MULT}, probe {PROBE}; difference = {ADAPTIVE} minus baseline "
      f"(mean [95% bootstrap CI], wins)\n")
rows = []
for metric in METRICS:
    for baseline in BASELINES:
        row = {"metric": metric, "baseline": baseline}
        for name, ps in per_sample.items():
            a = ps.xs(ADAPTIVE, level="method")[metric]
            b = ps.xs(baseline, level="method")[metric]
            diff = (a - b).dropna().values
            boot = rng.choice(diff, (BOOTSTRAPS, len(diff))).mean(axis=1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            row[name] = f"{diff.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] {int((diff > 0).sum())}/{len(diff)}"
        rows.append(row)
print(pd.DataFrame(rows).to_string(index=False))

print("\nMean metric per method (pooled 30 samples):")
means = per_sample["pooled"].groupby("method")[METRICS].mean().round(3)
print(means.sort_values("fidelity_spearman_res4", ascending=False).to_string())