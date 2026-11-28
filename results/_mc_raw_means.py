import pandas as pd

METRICS = [
    "fidelity_spearman_res10",
    "deletion_gap_seg10_10pct",
    "insertion_gap_seg10_10pct",
    "stability_res10",
]

def raw_means(scores_path, method_a, comparators, out_path):
    scores = pd.read_csv(scores_path)
    baselines = pd.read_csv("results/forda_baselines_scores.csv")
    combined = pd.concat([scores, baselines], ignore_index=True, sort=False)
    methods = [method_a] + comparators
    sub = combined[combined.method.isin(methods)]
    out = (
        sub.groupby(["method", "multiplier"])[METRICS]
        .mean()
        .reset_index()
        .sort_values(["method", "multiplier"])
    )
    out.to_csv(out_path, index=False)
    print(f"\n=== {out_path} ===")
    print(out.round(4).to_string(index=False))

if __name__ == "__main__":
    raw_means(
        "results/forda_resolvability_v1_scores.csv", "resolvability_adaptive",
        ["uniform_block25", "uniform_block5", "partition_owen"],
        "results/_mc_v1_rawmeans.csv",
    )
    raw_means(
        "results/forda_resolvability_v2_scores.csv", "resolvability_adaptive_v2",
        ["uniform_block25", "uniform_block5", "partition_owen"],
        "results/_mc_v2_rawmeans.csv",
    )
