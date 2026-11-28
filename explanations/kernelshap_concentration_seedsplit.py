import argparse
import os
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from explanations.kernelshap_stability_multiseed import (
    BACKGROUND_SIZE,
    DATASET,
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
)
from explanations.kernelshap_concentration_holdout import (
    RAW_OUTPUT_FILE as HOLDOUT_RAW_FILE,
    SUMMARY_OUTPUT_FILE as HOLDOUT_SUMMARY_FILE,
    top_k_share,
)



SPLIT_NSAMPLES = 5000

NEW_SEEDS = [47, 48, 49, 50, 51]

RAW_OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "kernelshap_concentration_seedsplit_ecg200.npy"
)

RUNS_OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "kernelshap_concentration_seedsplit_ecg200_runs.csv"
)

SUMMARY_OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "kernelshap_concentration_seedsplit_ecg200_summary.csv"
)

ANALYSIS_OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "kernelshap_concentration_seedsplit_ecg200_analysis.csv"
)



def correlation_line(label, df, x_column, y_column):
    """
    Format Pearson and Spearman correlation between two
    columns of df.
    """

    x = df[x_column].to_numpy()
    y = df[y_column].to_numpy()

    pearson_r, pearson_p = pearsonr(x, y)
    spearman_rho, spearman_p = spearmanr(x, y)

    return (
        f"  {label:<44} n={len(df):>2}  "
        f"Pearson r={pearson_r:+.3f} (p={pearson_p:.3g})  "
        f"Spearman rho={spearman_rho:+.3f} (p={spearman_p:.3g})"
    )


def load_previous_samples():
    """
    Load the 55 samples explained with SEEDS at
    SPLIT_NSAMPLES: 30 from the stratified experiment and
    25 from the held-out concentration experiment.

    Returns (samples_df, raw_results) where raw_results merges
    both experiments' SHAP arrays.
    """

    frames = []
    raw_results = {}

    for sample_set, raw_file, summary_file in [
        ("original", STRATIFIED_RAW_FILE, STRATIFIED_SUMMARY_FILE),
        ("holdout", HOLDOUT_RAW_FILE, HOLDOUT_SUMMARY_FILE),
    ]:
        summary = pd.read_csv(summary_file)
        summary = summary[summary["nsamples"] == SPLIT_NSAMPLES]

        frames.append(pd.DataFrame({
            "sample_set": sample_set,
            "sample_index": summary["sample_index"].to_numpy(),
            "predicted_probability":
                summary["predicted_probability"].to_numpy(),
            "stability_seeds_42_46":
                summary["mean_pairwise_spearman"].to_numpy(),
        }))

        raw_results.update(
            np.load(raw_file, allow_pickle=True).item()
        )

    samples_df = pd.concat(frames, ignore_index=True)

    if samples_df["sample_index"].duplicated().any():
        raise ValueError("Original and held-out samples overlap.")

    return samples_df, raw_results



def main():

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List samples and print the cost estimate, then "
             "exit without running KernelSHAP."
    )
    args = parser.parse_args()

    if set(NEW_SEEDS).intersection(SEEDS):
        raise ValueError("NEW_SEEDS must be disjoint from SEEDS.")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 70)
    print("KernelSHAP Attribution-Concentration Seed-Split Check")
    print("=" * 70)

    print(f"Dataset:          {DATASET}")
    print(f"Background size:  {BACKGROUND_SIZE}")
    print(f"SHAP budget:      {SPLIT_NSAMPLES}")
    print(f"Stability seeds:  {SEEDS} (existing runs)")
    print(f"Concentration seeds: {NEW_SEEDS} (new runs)")
    print(f"Top-k:            {TOP_K}")
    print()

    samples_df, previous_raw = load_previous_samples()

    print(
        f"Samples: {len(samples_df)} "
        f"({(samples_df['sample_set'] == 'original').sum()} original + "
        f"{(samples_df['sample_set'] == 'holdout').sum()} held-out)"
    )
    print()


    total_runs = len(samples_df) * len(NEW_SEEDS)

    estimated_seconds = (
        total_runs * OBSERVED_RUNTIME_PER_RUN[SPLIT_NSAMPLES]
    )

    print(
        f"Total KernelSHAP runs: {len(samples_df)} samples x "
        f"1 budget x {len(NEW_SEEDS)} seeds = {total_runs}"
    )
    print(
        f"Estimated KernelSHAP time: ~{estimated_seconds:.0f} s "
        "(from single-sample runtimes; excludes setup)"
    )
    print()

    if args.dry_run:
        print("Dry run: exiting before KernelSHAP.")
        return

    setup = load_setup()


    new_raw = {}
    run_rows = []
    summary_rows = []

    for position, sample in enumerate(
        samples_df.to_dict("records"), start=1
    ):

        sample_index = int(sample["sample_index"])

        print()
        print("#" * 70)
        print(
            f"Sample {position}/{len(samples_df)}: "
            f"index={sample_index} | set={sample['sample_set']}"
        )
        print("#" * 70)

        results_by_key, sample_runs, sample_summary = \
            run_sample_stability(
                setup,
                sample_index,
                nsamples_list=[SPLIT_NSAMPLES],
                seeds=NEW_SEEDS
            )

        for (nsamples, seed), values in results_by_key.items():
            key = (
                f"sample_{sample_index}_"
                f"nsamples_{nsamples}_seed_{seed}"
            )
            new_raw[key] = values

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

    np.save(RAW_OUTPUT_FILE, new_raw, allow_pickle=True)

    run_df.to_csv(RUNS_OUTPUT_FILE, index=False)
    summary_df.to_csv(SUMMARY_OUTPUT_FILE, index=False)


    analysis_df = samples_df.merge(
        summary_df[["sample_index", "mean_pairwise_spearman"]].rename(
            columns={"mean_pairwise_spearman": "stability_seeds_47_51"}
        ),
        on="sample_index"
    )

    analysis_df["top10_share_seeds_42_46"] = [
        top_k_share(previous_raw, i, SPLIT_NSAMPLES, seeds=SEEDS)
        for i in analysis_df["sample_index"]
    ]

    analysis_df["top10_share_seeds_47_51"] = [
        top_k_share(new_raw, i, SPLIT_NSAMPLES, seeds=NEW_SEEDS)
        for i in analysis_df["sample_index"]
    ]

    analysis_df = analysis_df[[
        "sample_set",
        "sample_index",
        "predicted_probability",
        "top10_share_seeds_42_46",
        "top10_share_seeds_47_51",
        "stability_seeds_42_46",
        "stability_seeds_47_51",
    ]]

    analysis_df.to_csv(ANALYSIS_OUTPUT_FILE, index=False)

    original = analysis_df[analysis_df["sample_set"] == "original"]
    holdout = analysis_df[analysis_df["sample_set"] == "holdout"]

    print()
    print("=" * 70)
    print(f"SEED-SPLIT ANALYSIS (nsamples={SPLIT_NSAMPLES})")
    print("=" * 70)

    print()
    print("Primary: top10_share (seeds 47-51) vs stability (seeds 42-46)")
    for label, df in [
        ("all", analysis_df),
        ("original", original),
        ("holdout", holdout),
    ]:
        print(correlation_line(
            label, df,
            "top10_share_seeds_47_51", "stability_seeds_42_46"
        ))

    print()
    print("Reverse split: top10_share (42-46) vs stability (47-51)")
    print(correlation_line(
        "all", analysis_df,
        "top10_share_seeds_42_46", "stability_seeds_47_51"
    ))

    print()
    print("Reference, shared seeds: top10_share (42-46) vs stability (42-46)")
    print(correlation_line(
        "all", analysis_df,
        "top10_share_seeds_42_46", "stability_seeds_42_46"
    ))

    print()
    print("Measure reliability across disjoint seed sets:")
    print(correlation_line(
        "top10_share (42-46) vs top10_share (47-51)", analysis_df,
        "top10_share_seeds_42_46", "top10_share_seeds_47_51"
    ))
    print(correlation_line(
        "stability (42-46) vs stability (47-51)", analysis_df,
        "stability_seeds_42_46", "stability_seeds_47_51"
    ))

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
