import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

K = int(sys.argv[1]) if len(sys.argv) > 1 else 8
MULTIPLIER = int(sys.argv[2]) if len(sys.argv) > 2 else 4
COARSE = int(sys.argv[3]) if len(sys.argv) > 3 else 500      # coarse-pass coalitions
ADAPTIVE = sys.argv[4] if len(sys.argv) > 4 else "adaptive_importance"
HELD = len(sys.argv) > 5 and sys.argv[5] == "held"
PROBE = int(sys.argv[6]) if len(sys.argv) > 6 else 500      # probe-pass coalitions (args: K MULT COARSE METHOD held|- PROBE)
SUFFIX = (("" if K == 4 else f"_k{K}") + ("" if COARSE == 500 else f"_c{COARSE}") + ("" if PROBE == 500 else f"_p{PROBE}")
          + ("_pa" if ADAPTIVE == "adaptive_probe_abs" else "") + ("_held" if HELD else ""))
BLOCK = 8
BASELINES = ["partition_owen", "uniform_block8", "focusing"]
METRICS = ["fidelity_spearman_res4", "fidelity_spearman_res8", "stability_res4"]
BOOTSTRAPS = 5000

scores = pd.read_csv(f"results/wafer_baselines{SUFFIX}_scores.csv")
scores = scores[scores.multiplier == MULTIPLIER]
reference = np.load(f"results/wafer_baselines{SUFFIX}_raw.npy", allow_pickle=True).item()["reference"]

concentration = pd.Series({
    i: np.sort(np.abs(ref["timesteps"]).reshape(-1, BLOCK).sum(axis=1))[::-1][:K].sum()
       / np.abs(ref["timesteps"]).sum()
    for i, ref in reference.items()
}, name="concentration")

per_sample = scores.groupby(["sample_index", "method"])[METRICS].mean()
rng = np.random.default_rng(0)

print(f"k = {K}, multiplier x{MULTIPLIER}, {len(concentration)} samples; "
      f"concentration range {concentration.min():.2f}-{concentration.max():.2f}, "
      f"median {concentration.median():.2f}\n")

for metric in METRICS:
    print(f"=== {metric}: {ADAPTIVE} minus baseline ===")
    rows = []
    for baseline in BASELINES:
        diff = (per_sample.xs(ADAPTIVE, level="method")[metric]
                - per_sample.xs(baseline, level="method")[metric]).dropna()
        c = concentration.loc[diff.index]
        boot = [rng.choice(diff.values, len(diff)).mean() for _ in range(BOOTSTRAPS)]
        high = c >= c.median()
        rows.append({
            "baseline": baseline,
            "adaptive_wins": f"{int((diff > 0).sum())}/{len(diff)}",
            "mean_diff": diff.mean(),
            "ci95_low": np.percentile(boot, 2.5), "ci95_high": np.percentile(boot, 97.5),
            "spearman_with_concentration": spearmanr(c, diff)[0],
            "mean_diff_concentrated_half": diff[high].mean(),
            "mean_diff_diffuse_half": diff[~high].mean(),
        })
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print()

detail = per_sample.xs(ADAPTIVE, level="method")[["fidelity_spearman_res4"]].join(concentration)
detail = detail.rename(columns={"fidelity_spearman_res4": "adaptive_fid_res4"})
for baseline in BASELINES:
    detail[f"minus_{baseline}"] = (detail["adaptive_fid_res4"]
                                   - per_sample.xs(baseline, level="method")["fidelity_spearman_res4"])
print("Per sample, fidelity at 4-step resolution (sorted by concentration):")
print(detail.sort_values("concentration", ascending=False).round(3).to_string())