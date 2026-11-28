import argparse
import os
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from explanations.kernelshap_stability_multiseed import (
    BACKGROUND_SIZE,
    DATASET,
    NSAMPLES_LIST,
    OUTPUT_DIR,
    SEEDS,
    TOP_K,
    load_setup,
    run_sample_stability,
)
from explanations.kernelshap_stability_stratified import (
    OBSERVED_RUNTIME_PER_RUN,
    RAW_OUTPUT_FILE as STRATIFIED_RAW_FILE,
    SUMMARY_OUTPUT_FILE as STRATIFIED_SUMMARY_FILE,
    select_stratified_samples,
)



NUM_HOLDOUT_SAMPLES = 25
HOLDOUT_SEED = 0

RAW_OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "kernelshap_concentration_holdout_ecg200.npy"
)

RUNS_OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "kernelshap_concentration_holdout_ecg200_runs.csv"
)

SUMMARY_OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "kernelshap_concentration_holdout_ecg200_summary.csv"
)

ANALYSIS_OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "kernelshap_concentration_holdout_ecg200_analysis.csv"
)



def attribution_concentration(
    raw_results,
    sample_index,
    nsamples,
    k=TOP_K,
    seeds=SEEDS
):
    """
    Attribution concentration and magnitude for one sample at
    one budget.

    The SHAP vectors of all seeds are averaged first, then the
    absolute value is taken (|mean|, not mean of |.|):
        m = |mean_seeds(shap)|
        total_abs_attribution = sum(m)
        top_k_share = sum(top-k of m) / sum(m)

    Returns {"top_k_share": ..., "total_abs_attribution": ...}.
    """

    matrix = np.vstack([
        raw_results[
            f"sample_{sample_index}_nsamples_{nsamples}_seed_{seed}"
        ]
        for seed in seeds
    ])

    magnitude = np.abs(matrix.mean(axis=0))
    total = magnitude.sum()

    return {
        "top_k_share": float(np.sort(magnitude)[::-1][:k].sum() / total),
        "total_abs_attribution": float(total),
    }


def top_k_share(
    raw_results,
    sample_index,
    nsamples,
    k=TOP_K,
    seeds=SEEDS
):
    """
    Share of total attribution mass held by the k largest
    timesteps; see attribution_concentration().
    """

    return attribution_concentration(
        raw_results, sample_index, nsamples, k=k, seeds=seeds
    )["top_k_share"]


def correlation_line(label, df):
    """
    Format Pearson and Spearman correlation between
    top10_share and mean_pairwise_spearman.
    """

    x = df["top10_share"].to_numpy()
    y = df["mean_pairwise_spearman"].to_numpy()

    pearson_r, pearson_p = pearsonr(x, y)
    spearman_rho, spearman_p = spearmanr(x, y)

    return (
        f"  {label:<26} n={len(df):>2}  "
        f"Pearson r={pearson_r:+.3f} (p={pearson_p:.3g})  "
        f"Spearman rho={spearman_rho:+.3f} (p={spearman_p:.3g})"
    )



def main():

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Select held-out samples and print the cost "
             "estimate, then exit without running KernelSHAP."
    )
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 70)
    print("KernelSHAP Attribution-Concentration Held-Out Check")
    print("=" * 70)

    print(f"Dataset:          {DATASET}")
    print(f"Background size:  {BACKGROUND_SIZE}")
    print(f"SHAP budgets:     {NSAMPLES_LIST}")
    print(f"Seeds:            {SEEDS}")
    print(f"Top-k:            {TOP_K}")
    print(f"Held-out samples: {NUM_HOLDOUT_SAMPLES} (seed {HOLDOUT_SEED})")
    print()

    setup = load_setup()


    used = pd.DataFrame(select_stratified_samples(setup))
    used_indices = set(used["sample_index"])

    print(f"Samples used by stratified experiment: {len(used_indices)}")
    print()


    y_test = setup["y_test"]

    probabilities = setup["predict"](setup["X_test_shap"])
    setup["evaluation_counter"]["count"] = 0

    predicted_classes = np.argmax(probabilities, axis=1)
    predicted_probabilities = probabilities.max(axis=1)

    remaining = np.array(sorted(
        set(range(len(y_test))) - used_indices
    ))

    rng = np.random.default_rng(HOLDOUT_SEED)
    holdout_indices = sorted(
        int(i) for i in rng.choice(
            remaining,
            size=min(NUM_HOLDOUT_SAMPLES, len(remaining)),
            replace=False
        )
    )

    assert not used_indices.intersection(holdout_indices)

    holdout = pd.DataFrame({
        "sample_index": holdout_indices,
        "true_label": y_test[holdout_indices].astype(int),
        "predicted_class": predicted_classes[holdout_indices],
        "predicted_probability": predicted_probabilities[holdout_indices],
    })

    print(
        f"Held-out pool: {len(remaining)} unused test samples; "
        f"selected {len(holdout)}"
    )
    print(holdout.to_string(index=False))
    print()


    total_runs = len(holdout) * len(NSAMPLES_LIST) * len(SEEDS)

    estimated_seconds = len(holdout) * len(SEEDS) * sum(
        OBSERVED_RUNTIME_PER_RUN.get(nsamples, np.nan)
        for nsamples in NSAMPLES_LIST
    )

    print(
        f"Total KernelSHAP runs: {len(holdout)} samples x "
        f"{len(NSAMPLES_LIST)} budgets x {len(SEEDS)} seeds "
        f"= {total_runs}"
    )
    print(
        f"Estimated KernelSHAP time: ~{estimated_seconds:.0f} s "
        "(from single-sample runtimes; excludes setup)"
    )
    print()

    if args.dry_run:
        print("Dry run: exiting before KernelSHAP.")
        return


    all_results = {}
    run_rows = []
    summary_rows = []

    for position, sample in enumerate(
        holdout.to_dict("records"), start=1
    ):

        sample_index = int(sample["sample_index"])

        print()
        print("#" * 70)
        print(
            f"Held-out sample {position}/{len(holdout)}: "
            f"index={sample_index} | "
            f"p={sample['predicted_probability']:.4f}"
        )
        print("#" * 70)

        results_by_key, sample_runs, sample_summary = \
            run_sample_stability(setup, sample_index)

        for (nsamples, seed), values in results_by_key.items():
            key = (
                f"sample_{sample_index}_"
                f"nsamples_{nsamples}_seed_{seed}"
            )
            all_results[key] = values

        extra = {
            "predicted_probability": float(
                sample["predicted_probability"]
            ),
        }

        run_rows += [{**row, **extra} for row in sample_runs]
        summary_rows += [{**row, **extra} for row in sample_summary]


    def with_probability_after_sample_index(df):
        columns = list(df.columns)
        columns.remove("predicted_probability")
        position = columns.index("sample_index") + 1
        columns.insert(position, "predicted_probability")
        return df[columns]

    run_df = with_probability_after_sample_index(pd.DataFrame(run_rows))
    summary_df = with_probability_after_sample_index(
        pd.DataFrame(summary_rows)
    )

    np.save(RAW_OUTPUT_FILE, all_results, allow_pickle=True)

    run_df.to_csv(RUNS_OUTPUT_FILE, index=False)
    summary_df.to_csv(SUMMARY_OUTPUT_FILE, index=False)


    max_budget = max(NSAMPLES_LIST)

    stratified_raw = np.load(
        STRATIFIED_RAW_FILE,
        allow_pickle=True
    ).item()
    stratified_summary = pd.read_csv(STRATIFIED_SUMMARY_FILE)

    original_df = stratified_summary[
        stratified_summary["nsamples"] == max_budget
    ][["sample_index", "predicted_probability", "mean_pairwise_spearman"]]

    if set(original_df["sample_index"]) != used_indices:
        raise ValueError(
            f"{STRATIFIED_SUMMARY_FILE} does not contain the "
            "expected 30 stratified samples."
        )

    original_df = original_df.assign(
        sample_set="original",
        top10_share=[
            top_k_share(stratified_raw, i, max_budget)
            for i in original_df["sample_index"]
        ]
    )

    holdout_df = summary_df[
        summary_df["nsamples"] == max_budget
    ][["sample_index", "predicted_probability", "mean_pairwise_spearman"]]

    holdout_df = holdout_df.assign(
        sample_set="holdout",
        top10_share=[
            top_k_share(all_results, i, max_budget)
            for i in holdout_df["sample_index"]
        ]
    )

    analysis_df = pd.concat([original_df, holdout_df], ignore_index=True)
    analysis_df = analysis_df[[
        "sample_set",
        "sample_index",
        "predicted_probability",
        "top10_share",
        "mean_pairwise_spearman",
    ]]

    analysis_df.to_csv(ANALYSIS_OUTPUT_FILE, index=False)

    print()
    print("=" * 70)
    print(f"HELD-OUT SAMPLES (nsamples={max_budget}), by top10_share")
    print("=" * 70)
    print()

    print(
        holdout_df.sort_values("top10_share")[[
            "sample_index",
            "predicted_probability",
            "top10_share",
            "mean_pairwise_spearman",
        ]].to_string(index=False)
    )

    print()
    print("Correlation of top10_share with mean_pairwise_spearman:")
    print(correlation_line("original (look-then-test)", original_df))
    print(correlation_line("holdout (independent)", holdout_df))
    print(correlation_line("pooled", analysis_df))

    print()
    print("Saved:")
    print(f"  {RAW_OUTPUT_FILE}")
    print(f"  {RUNS_OUTPUT_FILE}")
    print(f"  {SUMMARY_OUTPUT_FILE}")
    print(f"  {ANALYSIS_OUTPUT_FILE}")

    print()
    print("Experiment completed successfully.")


if __name__ == "__main__":
    main()
