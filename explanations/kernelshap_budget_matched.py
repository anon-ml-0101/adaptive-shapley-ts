import argparse
import contextlib
import io
import os
import time
import warnings
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from explanations.kernelshap_stability_multiseed import (
    OUTPUT_DIR,
    SAMPLE_INDEX as STAGE1_SAMPLE_INDEX,
    SEEDS,
    load_setup,
    run_sample_stability,
)
from explanations.kernelshap_fixed_grouping import (
    FINE_GRAINED_GROUPS,
    NSAMPLES as GROUPED_NSAMPLES,
    RAW_OUTPUT_FILE as GROUPED_RAW_FILE,
    SAMPLES_OUTPUT_FILE as GROUPED_SAMPLES_FILE,
    expand_to_timesteps,
    fidelity_metrics,
    is_exact,
    load_fine_grained,
)
from explanations.kernelshap_concentration_seedsplit import NEW_SEEDS



MATCHED_NSAMPLES = {
    4: 2 ** 4 - 2,
    8: 2 ** 8 - 2,
    12: 2 ** 12 - 2,
    16: GROUPED_NSAMPLES,
}

NEW_NSAMPLES = [
    n for n in MATCHED_NSAMPLES.values() if n != GROUPED_NSAMPLES
]

RAW_OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "kernelshap_budget_matched_ecg200.npy"
)

RUNS_OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "kernelshap_budget_matched_ecg200_runs.csv"
)

SAMPLES_OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "kernelshap_budget_matched_ecg200_samples.csv"
)

TABLE_OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "kernelshap_budget_matched_ecg200_table.csv"
)

PAIRED_OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "kernelshap_budget_matched_ecg200_paired.csv"
)


def quiet(function, *args, **kwargs):
    """
    Call function with stdout and warnings suppressed.
    """

    with contextlib.redirect_stdout(io.StringIO()), \
            warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return function(*args, **kwargs)



def main():

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run a timing probe and print the cost estimate, "
             "then exit without the full experiment."
    )
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 70)
    print("Stage 2: Budget-Matched Fine-Grained vs Fixed Grouping")
    print("=" * 70)
    for group_count, nsamples in MATCHED_NSAMPLES.items():
        print(
            f"  G={group_count:>2} <-> fine-grained nsamples={nsamples:>4} "
            f"({nsamples * 20 + 21} model evaluations)"
        )
    print(f"Seeds: {SEEDS}")
    print(f"Fidelity reference: fine-grained mean over seeds {NEW_SEEDS}")
    print()

    setup = quiet(load_setup)
    sequence_length = setup["sequence_length"]

    samples, stage1_raw, reference, fine_runs = load_fine_grained()
    sample_indices = [int(i) for i in samples["sample_index"]]


    print(f"Timing probe (sample {STAGE1_SAMPLE_INDEX}, two seeds per budget):")
    seconds_per_run = {}
    for nsamples in NEW_NSAMPLES:
        start = time.perf_counter()
        _, probe_runs, _ = quiet(
            run_sample_stability,
            setup, STAGE1_SAMPLE_INDEX,
            nsamples_list=[nsamples], seeds=SEEDS[:2]
        )
        seconds_per_run[nsamples] = (time.perf_counter() - start) / 2
        print(
            f"  nsamples={nsamples:>4}: {seconds_per_run[nsamples]:.3f} s/run, "
            f"{probe_runs[0]['model_evaluations']} model evaluations"
        )

    total_runs = len(sample_indices) * len(NEW_NSAMPLES) * len(SEEDS)
    estimated_seconds = len(sample_indices) * len(SEEDS) * sum(
        seconds_per_run.values()
    )

    print()
    print(
        f"Total KernelSHAP runs: {len(sample_indices)} samples x "
        f"{len(NEW_NSAMPLES)} budgets x {len(SEEDS)} seeds = {total_runs}"
    )
    print(f"Estimated time: ~{estimated_seconds:.0f} s")
    print()

    if args.dry_run:
        print("Dry run: exiting before the full experiment.")
        return


    all_results = {}
    run_rows = []
    fine_summaries = {}

    for position, sample_index in enumerate(sample_indices, start=1):

        print(
            f"Sample {position}/{len(sample_indices)} "
            f"(index {sample_index})"
        )

        results_by_key, runs, summary = quiet(
            run_sample_stability,
            setup, sample_index,
            nsamples_list=NEW_NSAMPLES, seeds=SEEDS
        )

        for (nsamples, seed), values in results_by_key.items():
            all_results[
                f"sample_{sample_index}_nsamples_{nsamples}_seed_{seed}"
            ] = values

        run_rows += runs
        for row in summary:
            fine_summaries[(sample_index, row["nsamples"])] = row

    np.save(RAW_OUTPUT_FILE, all_results, allow_pickle=True)
    run_df = pd.DataFrame(run_rows)
    run_df.to_csv(RUNS_OUTPUT_FILE, index=False)


    grouped_raw = np.load(GROUPED_RAW_FILE, allow_pickle=True).item()
    grouped_samples = pd.read_csv(GROUPED_SAMPLES_FILE)

    rows = []

    for sample_index in sample_indices:

        target = reference[sample_index]

        for group_count in MATCHED_NSAMPLES:
            fidelity = pd.DataFrame([
                fidelity_metrics(
                    expand_to_timesteps(
                        grouped_raw[
                            f"sample_{sample_index}_groups_{group_count}_"
                            f"nsamples_{GROUPED_NSAMPLES}_seed_{seed}"
                        ],
                        group_count,
                        sequence_length
                    ),
                    target
                )
                for seed in SEEDS
            ]).mean().to_dict()

            previous = grouped_samples[
                (grouped_samples["sample_index"] == sample_index)
                & (grouped_samples["group_count"] == group_count)
            ].iloc[0]

            rows.append({
                "sample_index": sample_index,
                "method": "grouped",
                "group_count": group_count,
                "matched_group_count": group_count,
                "nsamples": GROUPED_NSAMPLES,
                "exact": "enumerated" if is_exact(group_count) else "sampled",
                "model_evaluations": previous["mean_model_evaluations"],
                "runtime_seconds": previous["mean_runtime_seconds"],
                **fidelity,
                "stability_spearman": previous["stability_spearman"],
            })

        for group_count, nsamples in MATCHED_NSAMPLES.items():

            if nsamples == GROUPED_NSAMPLES:
                raw = stage1_raw
                sample_runs = fine_runs[fine_runs["sample_index"] == sample_index]
                stability = float(samples.loc[
                    samples["sample_index"] == sample_index,
                    "stability_seeds_42_46"
                ].iloc[0])
            else:
                raw = all_results
                sample_runs = run_df[
                    (run_df["sample_index"] == sample_index)
                    & (run_df["nsamples"] == nsamples)
                ]
                stability = fine_summaries[
                    (sample_index, nsamples)
                ]["mean_pairwise_spearman"]

            fidelity = pd.DataFrame([
                fidelity_metrics(
                    raw[
                        f"sample_{sample_index}_nsamples_{nsamples}_seed_{seed}"
                    ],
                    target
                )
                for seed in SEEDS
            ]).mean().to_dict()

            rows.append({
                "sample_index": sample_index,
                "method": "fine_grained",
                "group_count": FINE_GRAINED_GROUPS,
                "matched_group_count": group_count,
                "nsamples": nsamples,
                "exact": "sampled",
                "model_evaluations": sample_runs["model_evaluations"].mean(),
                "runtime_seconds": sample_runs["runtime_seconds"].mean(),
                **fidelity,
                "stability_spearman": stability,
            })

    samples_df = pd.DataFrame(rows)
    samples_df.to_csv(SAMPLES_OUTPUT_FILE, index=False)


    table = (
        samples_df
        .groupby(["matched_group_count", "method"], sort=False)
        .agg(
            features=("group_count", "first"),
            nsamples=("nsamples", "first"),
            exact=("exact", "first"),
            model_evaluations=("model_evaluations", "mean"),
            runtime_seconds=("runtime_seconds", "mean"),
            fidelity_spearman=("fidelity_spearman", "mean"),
            fidelity_spearman_std=("fidelity_spearman", "std"),
            fidelity_top10_overlap=("fidelity_top10_overlap", "mean"),
            fidelity_mae=("fidelity_mae", "mean"),
            fidelity_rmse=("fidelity_rmse", "mean"),
            stability_spearman=("stability_spearman", "mean"),
        )
        .reset_index()
        .rename(columns={"matched_group_count": "budget_of_G"})
    )

    table.to_csv(TABLE_OUTPUT_FILE, index=False)


    paired_rows = []
    for group_count in MATCHED_NSAMPLES:
        pair = samples_df[samples_df["matched_group_count"] == group_count]
        grouped = pair[pair["method"] == "grouped"].set_index("sample_index")
        fine = pair[pair["method"] == "fine_grained"].set_index("sample_index")

        for metric in ["fidelity_spearman", "fidelity_top10_overlap"]:
            difference = (grouped[metric] - fine[metric]).loc[sample_indices]
            nonzero = difference[difference != 0]
            p_value = (
                wilcoxon(nonzero).pvalue if len(nonzero) > 0 else np.nan
            )
            paired_rows.append({
                "budget_of_G": group_count,
                "model_evaluations": MATCHED_NSAMPLES[group_count] * 20 + 21,
                "fine_grained_underdetermined":
                    MATCHED_NSAMPLES[group_count] < sequence_length,
                "metric": metric,
                "grouped_mean": grouped[metric].mean(),
                "fine_grained_mean": fine[metric].mean(),
                "mean_difference": difference.mean(),
                "grouped_better_fraction": (difference > 0).mean(),
                "wilcoxon_p": p_value,
            })

    paired_df = pd.DataFrame(paired_rows)
    paired_df.to_csv(PAIRED_OUTPUT_FILE, index=False)

    print()
    print("=" * 70)
    print(
        "GROUPED vs FINE-GRAINED AT MATCHED COST "
        f"(mean over {len(sample_indices)} samples)"
    )
    print("=" * 70)
    print()
    with pd.option_context("display.width", 250):
        print(table.round(4).to_string(index=False))

    print()
    print("Paired per-sample comparison (grouped - fine-grained):")
    with pd.option_context("display.width", 250):
        print(paired_df.round(4).to_string(index=False))

    underdetermined = [
        group_count for group_count, nsamples in MATCHED_NSAMPLES.items()
        if nsamples < sequence_length
    ]
    for group_count in underdetermined:
        print()
        print(
            f"NOTE: at the G={group_count} budget, fine-grained KernelSHAP "
            f"has nsamples={MATCHED_NSAMPLES[group_count]} coalitions for "
            f"{sequence_length} features, so its regression is "
            "underdetermined. This row shows fine-grained failing to solve "
            "its own regression, not a like-for-like fidelity contest; "
            "the comparisons at budgets with nsamples >= "
            f"{sequence_length} are the meaningful ones."
        )

    print()
    print(
        "Fidelity: vs fine-grained mean over seeds "
        f"{NEW_SEEDS} at nsamples={GROUPED_NSAMPLES}; grouped values "
        "expanded by equal division; top-10 overlap is the expected "
        "overlap under random tie-breaking."
    )
    print(
        "Stability: mean pairwise Spearman across seeds "
        f"{SEEDS} (grouped: over G features; fine-grained: over 96)."
    )

    print()
    print("Saved:")
    for path in [
        RAW_OUTPUT_FILE, RUNS_OUTPUT_FILE, SAMPLES_OUTPUT_FILE,
        TABLE_OUTPUT_FILE, PAIRED_OUTPUT_FILE,
    ]:
        print(f"  {path}")

    print()
    print("Experiment completed successfully.")


if __name__ == "__main__":
    main()
