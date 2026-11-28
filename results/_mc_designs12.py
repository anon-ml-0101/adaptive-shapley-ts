import pandas as pd
import numpy as np
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

PRIMARY_METRICS = [
    "fidelity_spearman_res10",
    "deletion_gap_seg10_10pct",
    "insertion_gap_seg10_10pct",
]

BASELINES_PATH = "results/forda_baselines_scores.csv"

def paired_analysis(scores_path, method_a, comparators, out_path):
    scores = pd.read_csv(scores_path)
    baselines = pd.read_csv(BASELINES_PATH)
    combined = pd.concat([scores, baselines], ignore_index=True, sort=False)

    per_sample = (
        combined.groupby(["sample_index", "method", "multiplier"])[PRIMARY_METRICS]
        .mean()
        .reset_index()
    )
    rows = []
    for comparator in comparators:
        for multiplier in sorted(per_sample.multiplier.unique()):
            a = per_sample[
                (per_sample.method == method_a) & (per_sample.multiplier == multiplier)
            ].set_index("sample_index")
            b = per_sample[
                (per_sample.method == comparator) & (per_sample.multiplier == multiplier)
            ].set_index("sample_index")
            common = a.index.intersection(b.index)
            a2, b2 = a.loc[common], b.loc[common]
            for metric in PRIMARY_METRICS:
                d = a2[metric] - b2[metric]
                rows.append({
                    "vs": comparator, "multiplier": multiplier, "metric": metric,
                    "mean_diff": d.mean() if len(d) else np.nan,
                    "wins": int((d > 0).sum()), "n": len(d),
                    "wilcoxon_p": wilcoxon(d).pvalue if len(d) and (d != 0).any() else np.nan,
                })
    df = pd.DataFrame(rows)
    df["p_bh"] = np.nan
    mask = df.wilcoxon_p.notna()
    if mask.any():
        df.loc[mask, "p_bh"] = multipletests(df.loc[mask, "wilcoxon_p"], method="fdr_bh")[1]
    df["significant_bh"] = df.p_bh < 0.05
    df.to_csv(out_path, index=False)
    print(f"\n=== {out_path} ===")
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    paired_analysis(
        "results/forda_resolvability_v1_scores.csv", "resolvability_adaptive",
        ["uniform_block25", "uniform_block5", "partition_owen"],
        "results/_mc_v1_primary.csv",
    )
    paired_analysis(
        "results/forda_resolvability_v2_scores.csv", "resolvability_adaptive_v2",
        ["uniform_block25", "uniform_block5", "partition_owen"],
        "results/_mc_v2_primary.csv",
    )
