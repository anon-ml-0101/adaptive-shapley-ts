import pandas as pd
import numpy as np
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

METRICS = [
    "deletion_gap_10pct",
    "insertion_gap_10pct",
    "deletion_top_10pct",
    "insertion_top_10pct",
    "stability_res10",
]
scores = pd.read_csv("results/forda_resolvability_v3_10step_scores.csv")
per_sample = (
    scores.groupby(["sample_index", "method", "multiplier"])[METRICS]
    .mean()
    .reset_index()
)

method_a = "resolvability_v3_10step"
comparators = ["uniform_block10", "partition_owen"]
rows = []
for comparator in comparators:
    for multiplier in sorted(per_sample.multiplier.unique()):
        a = per_sample[(per_sample.method == method_a) & (per_sample.multiplier == multiplier)].set_index("sample_index")
        b = per_sample[(per_sample.method == comparator) & (per_sample.multiplier == multiplier)].set_index("sample_index")
        common = a.index.intersection(b.index)
        a2, b2 = a.loc[common], b.loc[common]
        for metric in METRICS:
            d = a2[metric] - b2[metric]
            rows.append({
                "vs": comparator, "multiplier": multiplier, "metric": metric,
                "mean_diff": d.mean() if len(d) else np.nan,
                "n": len(d),
                "wilcoxon_p": wilcoxon(d).pvalue if len(d) and (d != 0).any() else np.nan,
            })
df = pd.DataFrame(rows)
mask = df.wilcoxon_p.notna()
df["p_bh"] = np.nan
df.loc[mask, "p_bh"] = multipletests(df.loc[mask, "wilcoxon_p"], method="fdr_bh")[1]
df["significant_bh"] = df.p_bh < 0.05
df.to_csv("results/_mc_v3_core.csv", index=False)
print(df.round(4).to_string(index=False))
