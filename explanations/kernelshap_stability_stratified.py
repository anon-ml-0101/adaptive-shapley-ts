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



NUM_HIGH_CONFIDENCE = 10
NUM_BORDERLINE = 10
MAX_MISCLASSIFIED = 10

BORDERLINE_MAX_DISTANCE = 0.01

SENSITIVITY_EXCLUDED_SAMPLES = [24]

OBSERVED_RUNTIME_PER_RUN = {
    500: 0.08,
    1000: 0.11,
    2000: 0.14,
    5000: 0.27,
}

RAW_OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "kernelshap_stability_stratified_ecg200.npy"
)

RUNS_OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "kernelshap_stability_stratified_ecg200_runs.csv"
)

SUMMARY_OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "kernelshap_stability_stratified_ecg200_summary.csv"
)



def select_stratified_samples(setup):
    """
    Select test samples stratified by prediction confidence.

    Groups are filled in order, and a sample is never placed
    in more than one group:
        high_confidence: correctly classified samples with the
                         highest predicted-class probability
        borderline:      samples whose predicted-class
                         probability is closest to 0.5,
                         within BORDERLINE_MAX_DISTANCE
        misclassified:   most confidently misclassified
                         samples (skipped if none exist)

    Returns a list of dicts, one per selected sample.
    """

    X_test_shap = setup["X_test_shap"]
    y_test = setup["y_test"]
    predict = setup["predict"]
    evaluation_counter = setup["evaluation_counter"]

    probabilities = predict(X_test_shap)

    evaluation_counter["count"] = 0

    predicted_classes = np.argmax(probabilities, axis=1)
    predicted_probabilities = probabilities[
        np.arange(len(predicted_classes)),
        predicted_classes
    ]

    correct = predicted_classes == y_test

    print(
        f"Test accuracy: {correct.mean():.4f} "
        f"({correct.sum()}/{len(correct)})"
    )
    print(
        f"Misclassified test samples: {(~correct).sum()}"
    )
    print()

    chosen = set()
    selected = []

    def take(candidates, order, count, group):
        for index in candidates[order]:
            if count == 0:
                break
            index = int(index)
            if index in chosen:
                continue
            chosen.add(index)
            selected.append({
                "sample_index": index,
                "confidence_group": group,
                "true_label": int(y_test[index]),
                "predicted_class": int(predicted_classes[index]),
                "predicted_probability": float(
                    predicted_probabilities[index]
                ),
            })
            count -= 1

    correct_indices = np.flatnonzero(correct)
    take(
        correct_indices,
        np.argsort(-predicted_probabilities[correct_indices]),
        NUM_HIGH_CONFIDENCE,
        "high_confidence"
    )

    distance_to_half = np.abs(predicted_probabilities - 0.5)
    borderline_indices = np.flatnonzero(
        distance_to_half <= BORDERLINE_MAX_DISTANCE
    )
    take(
        borderline_indices,
        np.argsort(distance_to_half[borderline_indices]),
        NUM_BORDERLINE,
        "borderline"
    )

    if len(borderline_indices) < NUM_BORDERLINE:
        print(
            f"Only {len(borderline_indices)} samples within "
            f"{BORDERLINE_MAX_DISTANCE} of p=0.5: borderline "
            "group capped."
        )
        print()

    wrong_indices = np.flatnonzero(~correct)
    if len(wrong_indices) > 0:
        take(
            wrong_indices,
            np.argsort(-predicted_probabilities[wrong_indices]),
            MAX_MISCLASSIFIED,
            "misclassified"
        )
    else:
        print("No misclassified samples: skipping that group.")
        print()

    return selected



def correlation_line(label, df):
    """
    Format Pearson and Spearman correlation between
    predicted_probability and mean_pairwise_spearman.
    """

    x = df["predicted_probability"].to_numpy()
    y = df["mean_pairwise_spearman"].to_numpy()

    if len(df) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return f"  {label:<22} n={len(df):>2}  (too few / constant values)"

    pearson_r, pearson_p = pearsonr(x, y)
    spearman_rho, spearman_p = spearmanr(x, y)

    return (
        f"  {label:<22} n={len(df):>2}  "
        f"Pearson r={pearson_r:+.3f} (p={pearson_p:.3g})  "
        f"Spearman rho={spearman_rho:+.3f} (p={spearman_p:.3g})"
    )


def print_confidence_correlation(top_budget_df, selection_df, budget):
    """
    Treat confidence as continuous: correlate predicted
    probability with explanation stability across all selected
    samples, ignoring group labels, then within correct and
    misclassified samples separately.
    """

    df = top_budget_df.merge(
        selection_df[["sample_index", "true_label", "predicted_class"]],
        on="sample_index"
    )

    df["correct"] = np.where(
        df["true_label"] == df["predicted_class"],
        "correct",
        "incorrect"
    )

    df = df.sort_values("predicted_probability")

    print()
    print("=" * 70)
    print(f"CONFIDENCE vs. STABILITY, ALL SAMPLES (nsamples={budget})")
    print("=" * 70)
    print()

    print(
        df[[
            "sample_index",
            "predicted_probability",
            "mean_pairwise_spearman",
            "correct",
        ]].to_string(index=False)
    )

    print()
    print("Correlation of predicted_probability with mean_pairwise_spearman:")
    print(correlation_line("all", df))
    print(correlation_line("correct", df[df["correct"] == "correct"]))
    print(correlation_line("incorrect", df[df["correct"] == "incorrect"]))

    excluded = df["sample_index"].isin(SENSITIVITY_EXCLUDED_SAMPLES)

    if excluded.any():

        excluded_label = ",".join(
            str(i) for i in SENSITIVITY_EXCLUDED_SAMPLES
        )
        kept = df[~excluded]

        print()
        print(f"Sensitivity: excluding sample(s) {excluded_label}")
        print(correlation_line(f"all excl. {excluded_label}", kept))
        print(correlation_line(
            f"correct excl. {excluded_label}",
            kept[kept["correct"] == "correct"]
        ))
        print(correlation_line(
            f"incorrect excl. {excluded_label}",
            kept[kept["correct"] == "incorrect"]
        ))



def main():

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Select samples and print the cost estimate, "
             "then exit without running KernelSHAP."
    )
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 70)
    print("KernelSHAP Confidence-Stratified Stability Experiment")
    print("=" * 70)

    print(f"Dataset:          {DATASET}")
    print(f"Background size:  {BACKGROUND_SIZE}")
    print(f"SHAP budgets:     {NSAMPLES_LIST}")
    print(f"Seeds:            {SEEDS}")
    print(f"Top-k:            {TOP_K}")
    print()

    setup = load_setup()


    selected = select_stratified_samples(setup)

    selection_df = pd.DataFrame(selected)

    print("Selected samples:")
    print(selection_df.to_string(index=False))
    print()


    total_runs = len(selected) * len(NSAMPLES_LIST) * len(SEEDS)

    estimated_seconds = len(selected) * len(SEEDS) * sum(
        OBSERVED_RUNTIME_PER_RUN.get(nsamples, np.nan)
        for nsamples in NSAMPLES_LIST
    )

    print(
        f"Total KernelSHAP runs: {len(selected)} samples x "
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

    for position, sample in enumerate(selected, start=1):

        sample_index = sample["sample_index"]

        print()
        print("#" * 70)
        print(
            f"Sample {position}/{len(selected)}: "
            f"index={sample_index} | "
            f"group={sample['confidence_group']} | "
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
            "predicted_probability": sample["predicted_probability"],
            "confidence_group": sample["confidence_group"],
        }

        run_rows += [{**row, **extra} for row in sample_runs]
        summary_rows += [{**row, **extra} for row in sample_summary]


    def with_new_columns_after_sample_index(df):
        columns = list(df.columns)
        new_columns = ["predicted_probability", "confidence_group"]
        for column in new_columns:
            columns.remove(column)
        position = columns.index("sample_index") + 1
        return df[columns[:position] + new_columns + columns[position:]]

    run_df = with_new_columns_after_sample_index(pd.DataFrame(run_rows))
    summary_df = with_new_columns_after_sample_index(
        pd.DataFrame(summary_rows)
    )

    np.save(RAW_OUTPUT_FILE, all_results, allow_pickle=True)

    run_df.to_csv(RUNS_OUTPUT_FILE, index=False)
    summary_df.to_csv(SUMMARY_OUTPUT_FILE, index=False)


    max_budget = max(NSAMPLES_LIST)

    top_budget_df = summary_df[summary_df["nsamples"] == max_budget]

    print()
    print("=" * 70)
    print(f"STABILITY vs. CONFIDENCE (nsamples={max_budget})")
    print("=" * 70)
    print()

    print(
        top_budget_df[[
            "confidence_group",
            "sample_index",
            "predicted_probability",
            "mean_pairwise_spearman",
            "mean_top10_overlap",
        ]].to_string(index=False)
    )

    print()
    print("Group statistics (std uses ddof=1):")

    group_df = (
        top_budget_df
        .groupby("confidence_group", sort=False)[[
            "predicted_probability",
            "mean_pairwise_spearman",
            "mean_top10_overlap",
        ]]
        .agg(["count", "mean", "std", "min", "max"])
    )

    for metric in [
        "predicted_probability",
        "mean_pairwise_spearman",
        "mean_top10_overlap",
    ]:
        print()
        print(f"  {metric}")
        print(group_df[metric].round(4).to_string())

    print_confidence_correlation(top_budget_df, selection_df, max_budget)

    print()
    print("Saved:")
    print(f"  {RAW_OUTPUT_FILE}")
    print(f"  {RUNS_OUTPUT_FILE}")
    print(f"  {SUMMARY_OUTPUT_FILE}")

    print()
    print("Experiment completed successfully.")


if __name__ == "__main__":
    main()
