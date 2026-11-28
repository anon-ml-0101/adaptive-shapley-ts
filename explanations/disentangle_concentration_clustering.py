import os
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, rankdata, spearmanr

from explanations.kernelshap_stability_multiseed import OUTPUT_DIR, SEEDS
from explanations.kernelshap_concentration_holdout import (
    TOP_K,
    RAW_OUTPUT_FILE as HOLDOUT_RAW_FILE,
)
from explanations.kernelshap_concentration_seedsplit import (
    ANALYSIS_OUTPUT_FILE as SEEDSPLIT_ANALYSIS_FILE,
    NEW_SEEDS,
    RAW_OUTPUT_FILE as SEEDSPLIT_RAW_FILE,
    SPLIT_NSAMPLES,
)
from explanations.kernelshap_stability_stratified import (
    RAW_OUTPUT_FILE as STRATIFIED_RAW_FILE,
)
from explanations.disentangle_concentration_magnitude import (
    DESIGNS,
    STABILITY,
    ols,
    partial_correlation,
    standardize,
)



GAP_TOLERANCE = 1
SENSITIVITY_TOLERANCES = [0, 1, 2]

REDUNDANT_R = 0.7               # |r| >= 0.7 <=> VIF >= ~2

CLUSTERING_METRICS = ["num_contiguous_runs", "mean_pairwise_distance"]

SAMPLES_OUTPUT_FILE = os.path.join(
    OUTPUT_DIR, "disentangle_concentration_clustering_ecg200_samples.csv"
)
RESULTS_OUTPUT_FILE = os.path.join(
    OUTPUT_DIR, "disentangle_concentration_clustering_ecg200_results.csv"
)



def top_k_indices(raw, sample_index, seeds, k=TOP_K):
    """
    Top-k timesteps of m = |mean over seeds of SHAP| and the
    top-k share, as in attribution_concentration().
    """

    matrix = np.vstack([
        raw[f"sample_{sample_index}_nsamples_{SPLIT_NSAMPLES}_seed_{seed}"]
        for seed in seeds
    ])
    magnitude = np.abs(matrix.mean(axis=0))
    top = np.argsort(-magnitude, kind="stable")[:k]
    return top, float(magnitude[top].sum() / magnitude.sum())


def num_contiguous_runs(indices, tolerance=GAP_TOLERANCE):
    """
    Runs among sorted indices; a gap of up to `tolerance` missing
    timesteps does not start a new run.
    """

    return int(1 + np.sum(np.diff(np.sort(indices)) > 1 + tolerance))


def mean_pairwise_distance(indices):
    indices = np.asarray(indices)
    upper = np.triu_indices(len(indices), k=1)
    return float(np.abs(indices[:, None] - indices[None, :])[upper].mean())


def load_samples():
    samples = pd.read_csv(SEEDSPLIT_ANALYSIS_FILE)

    raw_42_46 = {}
    for raw_file in [STRATIFIED_RAW_FILE, HOLDOUT_RAW_FILE]:
        raw_42_46.update(np.load(raw_file, allow_pickle=True).item())
    raw_47_51 = np.load(SEEDSPLIT_RAW_FILE, allow_pickle=True).item()

    for label, raw, seeds in [("42_46", raw_42_46, SEEDS), ("47_51", raw_47_51, NEW_SEEDS)]:
        tops, shares = zip(*[
            top_k_indices(raw, i, seeds) for i in samples["sample_index"]
        ])
        if not np.allclose(shares, samples[f"top10_share_seeds_{label}"]):
            raise ValueError(
                f"Recomputed top10_share (seeds {label}) does not match "
                "the seed-split analysis file."
            )
        samples[f"top10_indices_seeds_{label}"] = [
            " ".join(map(str, np.sort(t))) for t in tops
        ]
        for tolerance in SENSITIVITY_TOLERANCES:
            name = (
                "num_contiguous_runs" if tolerance == GAP_TOLERANCE
                else f"num_contiguous_runs_tol{tolerance}"
            )
            samples[f"{name}_seeds_{label}"] = [
                num_contiguous_runs(t, tolerance) for t in tops
            ]
        samples[f"mean_pairwise_distance_seeds_{label}"] = [
            mean_pairwise_distance(t) for t in tops
        ]
    return samples



def analyse(df, design, subset, metric):
    seeds = DESIGNS[design]
    concentration = df[f"top10_share_seeds_{seeds}"].to_numpy(float)
    clustering = df[f"{metric}_seeds_{seeds}"].to_numpy(float)
    stability = df[STABILITY].to_numpy(float)

    rows = []

    def add(analysis, term, statistic, value):
        rows.append({
            "design": design, "subset": subset, "n": len(df),
            "clustering_metric": metric, "analysis": analysis,
            "term": term, "statistic": statistic, "value": value,
        })

    print()
    print(f"--- {design} | {subset} (n={len(df)}) | {metric}")

    pr, pp = pearsonr(clustering, concentration)
    sr, sp = spearmanr(clustering, concentration)
    vif = 1 / (1 - pr ** 2)
    flag = "  <-- REDUNDANT" if abs(pr) >= REDUNDANT_R else ""
    print(
        f"a. {metric} vs top10_share: Pearson r={pr:+.3f} (p={pp:.3g})  "
        f"Spearman rho={sr:+.3f} (p={sp:.3g})  VIF={vif:.2f}{flag}"
    )
    for statistic, value in [("pearson_r", pr), ("pearson_p", pp),
                             ("spearman_rho", sr), ("spearman_p", sp), ("vif", vif)]:
        add("predictor_correlation", f"top10_share~{metric}", statistic, value)

    print("b. Simple correlation with stability")
    for name, values in [("top10_share", concentration), (metric, clustering)]:
        pr, pp = pearsonr(values, stability)
        sr, sp = spearmanr(values, stability)
        print(
            f"   {name:<24} Pearson r={pr:+.3f} (p={pp:.3g})  "
            f"Spearman rho={sr:+.3f} (p={sp:.3g})"
        )
        for statistic, value in [("pearson_r", pr), ("pearson_p", pp),
                                 ("spearman_rho", sr), ("spearman_p", sp)]:
            add("simple_vs_stability", name, statistic, value)

    terms, r2, adj_r2 = ols(stability, {
        "top10_share": standardize(concentration),
        metric: standardize(clustering),
    })
    print(f"c. OLS stability ~ z(top10_share) + z({metric})")
    for name in ["top10_share", metric]:
        term = terms[name]
        print(
            f"   {name:<24} coef={term['coef']:+.4f}  se={term['se']:.4f}  "
            f"t={term['t']:+.2f}  p={term['p']:.3g}"
        )
        for statistic in ["coef", "se", "t", "p"]:
            add("ols_standardized", name, statistic, term[statistic])
    print(f"   R^2={r2:.3f}  adjusted R^2={adj_r2:.3f}")
    add("ols_standardized", "model", "r2", r2)
    add("ols_standardized", "model", "adj_r2", adj_r2)

    print("d. Partial correlation with stability")
    for name, x, control, control_name in [
        ("top10_share", concentration, clustering, metric),
        (metric, clustering, concentration, "top10_share"),
    ]:
        pr, pp = partial_correlation(x, stability, control)
        sr, sp = partial_correlation(rankdata(x), rankdata(stability), rankdata(control))
        print(
            f"   {name:<24} | {control_name:<24} Pearson r={pr:+.3f} (p={pp:.3g})  "
            f"rank r={sr:+.3f} (p={sp:.3g})"
        )
        for statistic, value in [("pearson_r", pr), ("pearson_p", pp),
                                 ("rank_r", sr), ("rank_p", sp)]:
            add(f"partial_given_{control_name}", name, statistic, value)
    return rows


def sensitivity(subsets):
    """
    Key numbers for num_contiguous_runs at every gap tolerance.
    """

    rows = []
    for design, seeds in DESIGNS.items():
        for subset, df in subsets.items():
            concentration = df[f"top10_share_seeds_{seeds}"].to_numpy(float)
            stability = df[STABILITY].to_numpy(float)
            for tolerance in SENSITIVITY_TOLERANCES:
                name = (
                    "num_contiguous_runs" if tolerance == GAP_TOLERANCE
                    else f"num_contiguous_runs_tol{tolerance}"
                )
                runs = df[f"{name}_seeds_{seeds}"].to_numpy(float)
                rows.append({
                    "design": design, "subset": subset, "tolerance": tolerance,
                    "mean_runs": runs.mean(),
                    "r_runs_vs_top10_share": pearsonr(runs, concentration)[0],
                    "r_runs_vs_stability": pearsonr(runs, stability)[0],
                    "partial_runs_given_share": partial_correlation(
                        runs, stability, concentration)[0],
                    "partial_share_given_runs": partial_correlation(
                        concentration, stability, runs)[0],
                })
    return pd.DataFrame(rows)



def main():

    print("=" * 70)
    print("Disentangling attribution concentration and temporal clustering")
    print("=" * 70)
    print(f"Budget: nsamples={SPLIT_NSAMPLES}; stability: mean pairwise Spearman, seeds 42-46")
    print(
        f"Top-10 = largest |mean over seeds of SHAP| (defines top10_share); "
        f"num_contiguous_runs gap tolerance={GAP_TOLERANCE}"
    )

    samples = load_samples()
    samples.to_csv(SAMPLES_OUTPUT_FILE, index=False)

    print()
    print("Descriptives and reliability across seed sets (all 55):")
    for metric in CLUSTERING_METRICS:
        a = samples[f"{metric}_seeds_42_46"]
        b = samples[f"{metric}_seeds_47_51"]
        print(
            f"   {metric:<24} mean {a.mean():.2f} (range {a.min():g}-{a.max():g}); "
            f"42_46 vs 47_51 Spearman rho={spearmanr(a, b)[0]:+.3f}"
        )
    for label in ["42_46", "47_51"]:
        print(
            f"   runs vs mean_pairwise_distance (seeds {label}): Spearman rho="
            f"{spearmanr(samples[f'num_contiguous_runs_seeds_{label}'], samples[f'mean_pairwise_distance_seeds_{label}'])[0]:+.3f}"
        )

    subsets = {
        "all": samples,
        "original": samples[samples["sample_set"] == "original"],
        "holdout": samples[samples["sample_set"] == "holdout"],
    }

    rows = []
    for design in DESIGNS:
        print()
        print("=" * 70)
        print(f"DESIGN: {design}")
        print("=" * 70)
        for metric in CLUSTERING_METRICS:
            for subset, df in subsets.items():
                rows += analyse(df, design, subset, metric)

    results = pd.DataFrame(rows)
    sens = sensitivity(subsets)
    for row in sens.to_dict("records"):
        for statistic in ["mean_runs", "r_runs_vs_top10_share", "r_runs_vs_stability",
                          "partial_runs_given_share", "partial_share_given_runs"]:
            results.loc[len(results)] = {
                "design": row["design"], "subset": row["subset"],
                "n": len(subsets[row["subset"]]),
                "clustering_metric": f"num_contiguous_runs_tol{row['tolerance']}",
                "analysis": "gap_tolerance_sensitivity", "term": "",
                "statistic": statistic, "value": row[statistic],
            }
    results.to_csv(RESULTS_OUTPUT_FILE, index=False)

    print()
    print("=" * 70)
    print("Gap-tolerance sensitivity (num_contiguous_runs, Pearson)")
    print("=" * 70)
    with pd.option_context("display.width", 200):
        print(sens.round(3).to_string(index=False))

    print()
    print("Saved:")
    print(f"  {SAMPLES_OUTPUT_FILE}")
    print(f"  {RESULTS_OUTPUT_FILE}")


if __name__ == "__main__":
    main()
