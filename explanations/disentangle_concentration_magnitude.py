import os
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, rankdata, spearmanr, t as t_distribution

from explanations.kernelshap_stability_multiseed import OUTPUT_DIR, SEEDS
from explanations.kernelshap_concentration_holdout import (
    attribution_concentration,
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



SAMPLES_OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "disentangle_concentration_magnitude_ecg200_samples.csv"
)

RESULTS_OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "disentangle_concentration_magnitude_ecg200_results.csv"
)

DESIGNS = {
    "shared_seeds": "42_46",
    "seed_split": "47_51",
}

STABILITY = "stability_seeds_42_46"



def standardize(values):
    return (values - values.mean()) / values.std(ddof=1)


def residualize(y, control):
    """
    Residuals of y after least-squares regression on
    [1, control].
    """

    X = np.column_stack([np.ones_like(control), control])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return y - X @ beta


def partial_correlation(x, y, control):
    """
    Correlation of x and y after removing the linear effect of
    control from both. p-value uses n - 3 degrees of freedom.
    """

    r = pearsonr(residualize(x, control), residualize(y, control))[0]
    df = len(x) - 3
    t_stat = r * np.sqrt(df / (1 - r ** 2))
    p = 2 * t_distribution.sf(abs(t_stat), df)
    return r, p


def ols(y, predictors):
    """
    Ordinary least squares y ~ 1 + predictors.

    predictors: {name: values}. Returns per-term coefficient,
    standard error, t and p, plus R^2 and adjusted R^2.
    """

    names = list(predictors)
    X = np.column_stack(
        [np.ones(len(y))] + [predictors[n] for n in names]
    )
    n, k = X.shape

    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    residuals = y - X @ beta

    df = n - k
    sigma2 = residuals @ residuals / df
    se = np.sqrt(np.diag(sigma2 * np.linalg.inv(X.T @ X)))
    t_stat = beta / se
    p = 2 * t_distribution.sf(np.abs(t_stat), df)

    r2 = 1 - (residuals @ residuals) / np.sum((y - y.mean()) ** 2)
    adj_r2 = 1 - (1 - r2) * (n - 1) / df

    terms = {
        name: {"coef": beta[i], "se": se[i], "t": t_stat[i], "p": p[i]}
        for i, name in enumerate(["intercept"] + names)
    }
    return terms, r2, adj_r2



def load_samples():
    """
    Per-sample table for the 55 samples: stability from the
    seed-split analysis file, concentration and magnitude
    recomputed from the raw SHAP arrays for both seed sets.
    """

    samples = pd.read_csv(SEEDSPLIT_ANALYSIS_FILE)

    raw_42_46 = {}
    for raw_file in [STRATIFIED_RAW_FILE, HOLDOUT_RAW_FILE]:
        raw_42_46.update(np.load(raw_file, allow_pickle=True).item())

    raw_47_51 = np.load(SEEDSPLIT_RAW_FILE, allow_pickle=True).item()

    for label, raw, seeds in [
        ("42_46", raw_42_46, SEEDS),
        ("47_51", raw_47_51, NEW_SEEDS),
    ]:
        values = [
            attribution_concentration(raw, i, SPLIT_NSAMPLES, seeds=seeds)
            for i in samples["sample_index"]
        ]

        top10 = np.array([v["top_k_share"] for v in values])

        if not np.allclose(top10, samples[f"top10_share_seeds_{label}"]):
            raise ValueError(
                f"Recomputed top10_share (seeds {label}) does not "
                "match the seed-split analysis file."
            )

        samples[f"total_abs_attribution_seeds_{label}"] = [
            v["total_abs_attribution"] for v in values
        ]

    return samples[[
        "sample_set",
        "sample_index",
        "predicted_probability",
        "top10_share_seeds_42_46",
        "total_abs_attribution_seeds_42_46",
        "top10_share_seeds_47_51",
        "total_abs_attribution_seeds_47_51",
        "stability_seeds_42_46",
        "stability_seeds_47_51",
    ]]



def analyse(df, design, subset):
    """
    Run the disentangling analysis for one design and subset.
    Prints a report and returns long-format result rows.
    """

    seeds = DESIGNS[design]

    concentration = df[f"top10_share_seeds_{seeds}"].to_numpy()
    magnitude = df[f"total_abs_attribution_seeds_{seeds}"].to_numpy()
    stability = df[STABILITY].to_numpy()

    rows = []

    def add(analysis, term, statistic, value):
        rows.append({
            "design": design,
            "subset": subset,
            "n": len(df),
            "analysis": analysis,
            "term": term,
            "statistic": statistic,
            "value": value,
        })

    print()
    print("-" * 70)
    print(
        f"{design} (concentration/magnitude from seeds {seeds}, "
        f"stability from 42_46) | {subset} | n={len(df)}"
    )
    print("-" * 70)

    print("a. Simple correlation with stability")
    for name, values in [
        ("total_abs_attribution", magnitude),
        ("top10_share", concentration),
    ]:
        pr, pp = pearsonr(values, stability)
        sr, sp = spearmanr(values, stability)
        print(
            f"   {name:<22} Pearson r={pr:+.3f} (p={pp:.3g})  "
            f"Spearman rho={sr:+.3f} (p={sp:.3g})"
        )
        for statistic, value in [
            ("pearson_r", pr), ("pearson_p", pp),
            ("spearman_rho", sr), ("spearman_p", sp),
        ]:
            add("simple_vs_stability", name, statistic, value)

    pr, pp = pearsonr(concentration, magnitude)
    sr, sp = spearmanr(concentration, magnitude)
    vif = 1 / (1 - pr ** 2)
    print("b. top10_share vs total_abs_attribution")
    print(
        f"   Pearson r={pr:+.3f} (p={pp:.3g})  "
        f"Spearman rho={sr:+.3f} (p={sp:.3g})  VIF={vif:.2f}"
    )
    for statistic, value in [
        ("pearson_r", pr), ("pearson_p", pp),
        ("spearman_rho", sr), ("spearman_p", sp), ("vif", vif),
    ]:
        add("predictor_correlation", "top10_share~total_abs_attribution",
            statistic, value)

    terms, r2, adj_r2 = ols(stability, {
        "top10_share": standardize(concentration),
        "total_abs_attribution": standardize(magnitude),
    })
    print(
        "c. OLS stability ~ z(top10_share) + z(total_abs_attribution)"
    )
    for name in ["top10_share", "total_abs_attribution"]:
        term = terms[name]
        print(
            f"   {name:<22} coef={term['coef']:+.4f}  "
            f"se={term['se']:.4f}  t={term['t']:+.2f}  p={term['p']:.3g}"
        )
        for statistic in ["coef", "se", "t", "p"]:
            add("ols_standardized", name, statistic, term[statistic])
    print(f"   R^2={r2:.3f}  adjusted R^2={adj_r2:.3f}")
    add("ols_standardized", "model", "r2", r2)
    add("ols_standardized", "model", "adj_r2", adj_r2)

    print("d. Partial correlation with stability")
    for name, x, control, control_name in [
        ("top10_share", concentration, magnitude, "total_abs_attribution"),
        ("total_abs_attribution", magnitude, concentration, "top10_share"),
    ]:
        pr, pp = partial_correlation(x, stability, control)
        sr, sp = partial_correlation(
            rankdata(x), rankdata(stability), rankdata(control)
        )
        print(
            f"   {name:<22} | {control_name:<22} "
            f"Pearson r={pr:+.3f} (p={pp:.3g})  "
            f"rank r={sr:+.3f} (p={sp:.3g})"
        )
        for statistic, value in [
            ("pearson_r", pr), ("pearson_p", pp),
            ("rank_r", sr), ("rank_p", sp),
        ]:
            add(f"partial_given_{control_name}", name, statistic, value)

    return rows



def main():

    print("=" * 70)
    print("Disentangling attribution concentration and magnitude")
    print("=" * 70)
    print(f"Budget: nsamples={SPLIT_NSAMPLES}")
    print("Stability: mean_pairwise_spearman over seeds 42-46")
    print(
        "m = |mean over seeds of SHAP|; "
        "total_abs_attribution = sum(m); top10_share = top-10 sum(m) / sum(m)"
    )

    samples = load_samples()
    samples.to_csv(SAMPLES_OUTPUT_FILE, index=False)

    print()
    print("Magnitude reliability across seed sets:")
    pr, pp = pearsonr(
        samples["total_abs_attribution_seeds_42_46"],
        samples["total_abs_attribution_seeds_47_51"]
    )
    sr, sp = spearmanr(
        samples["total_abs_attribution_seeds_42_46"],
        samples["total_abs_attribution_seeds_47_51"]
    )
    print(
        f"   total_abs_attribution (42_46) vs (47_51): "
        f"Pearson r={pr:+.3f}  Spearman rho={sr:+.3f}"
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
        for subset, df in subsets.items():
            rows += analyse(df, design, subset)

    pd.DataFrame(rows).to_csv(RESULTS_OUTPUT_FILE, index=False)

    print()
    print("Saved:")
    print(f"  {SAMPLES_OUTPUT_FILE}")
    print(f"  {RESULTS_OUTPUT_FILE}")


if __name__ == "__main__":
    main()
