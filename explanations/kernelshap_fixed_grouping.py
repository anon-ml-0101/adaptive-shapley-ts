import argparse
import contextlib
import io
import os
import time
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from explanations.kernelshap_stability_multiseed import (
    BACKGROUND_SIZE,
    DATASET,
    OUTPUT_DIR,
    RAW_OUTPUT_FILE as STAGE1_RAW_FILE,
    SAMPLE_INDEX as STAGE1_SAMPLE_INDEX,
    SEEDS,
    SUMMARY_OUTPUT_FILE as STAGE1_SUMMARY_FILE,
    TOP_K,
    load_setup,
    run_sample_stability,
)
from explanations.kernelshap_stability_stratified import (
    RAW_OUTPUT_FILE as STRATIFIED_RAW_FILE,
    RUNS_OUTPUT_FILE as STRATIFIED_RUNS_FILE,
)
from explanations.kernelshap_concentration_holdout import (
    RAW_OUTPUT_FILE as HOLDOUT_RAW_FILE,
    RUNS_OUTPUT_FILE as HOLDOUT_RUNS_FILE,
)
from explanations.kernelshap_concentration_seedsplit import (
    ANALYSIS_OUTPUT_FILE as SEEDSPLIT_ANALYSIS_FILE,
    NEW_SEEDS,
    RAW_OUTPUT_FILE as SEEDSPLIT_RAW_FILE,
)



GROUP_COUNTS = [4, 8, 12, 16]

NSAMPLES = 5000

FINE_GRAINED_GROUPS = 96

RAW_OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "kernelshap_fixed_grouping_ecg200.npy"
)

RUNS_OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "kernelshap_fixed_grouping_ecg200_runs.csv"
)

SAMPLES_OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "kernelshap_fixed_grouping_ecg200_samples.csv"
)

TABLE_OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "kernelshap_fixed_grouping_ecg200_table.csv"
)



def group_assignment(sequence_length, group_count):
    """
    Map every timestep to its contiguous group index.
    """

    if sequence_length % group_count != 0:
        raise ValueError(
            f"{sequence_length} timesteps cannot be split into "
            f"{group_count} equal groups."
        )

    group_size = sequence_length // group_count
    return np.arange(sequence_length) // group_size


def make_group_predict(setup, x_explain, groups, evaluation_counter):
    """
    Prediction function over group masks; see the module
    docstring for how absent groups are filled.
    """

    model_predict = setup["predict"]
    background = setup["background"]

    def predict_groups(masks):

        masks = np.atleast_2d(np.asarray(masks))

        keep = masks[:, groups] > 0.5
        full = keep.all(axis=1)

        results = {}

        if full.any():
            probabilities = model_predict(x_explain.reshape(1, -1))
            evaluation_counter["count"] += 1
            results["full"] = np.repeat(probabilities, full.sum(), axis=0)

        partial = ~full
        if partial.any():
            rows = np.where(
                keep[partial][:, None, :],
                x_explain[None, None, :],
                background[None, :, :]
            )
            n_masks, n_background, sequence_length = rows.shape

            probabilities = model_predict(
                rows.reshape(-1, sequence_length)
            )
            evaluation_counter["count"] += n_masks * n_background

            results["partial"] = probabilities.reshape(
                n_masks, n_background, -1
            ).mean(axis=1)

        num_outputs = next(iter(results.values())).shape[1]
        outputs = np.empty((len(masks), num_outputs))
        if "full" in results:
            outputs[full] = results["full"]
        if "partial" in results:
            outputs[partial] = results["partial"]

        return outputs

    return predict_groups


def run_grouped_stability(
    setup, sample_index, group_count, seeds, pad_parity=False
):
    """
    Run the Stage 1 multi-seed KernelSHAP procedure
    (run_sample_stability) in group space for one sample.

    pad_parity=True pads sampled passes with an even group count to
    an odd count (explanations/parity_padding.py). Default False
    reproduces the original (pre-fix) Stage 2 results.

    run_sample_stability explains X_test_shap[sample_index]
    against setup["background"] with setup["predict"]; the
    grouped setup substitutes the all-ones group instance, the
    all-zeros group background and the group prediction wrapper.
    """

    groups = group_assignment(setup["sequence_length"], group_count)
    x_explain = setup["X_test_shap"][sample_index]

    evaluation_counter = {"count": 0}

    grouped_setup = {
        **setup,
        "X_test_shap": np.ones((len(setup["X_test_shap"]), group_count)),
        "sequence_length": group_count,
        "background": np.zeros((1, group_count)),
        "predict": make_group_predict(
            setup, x_explain, groups, evaluation_counter
        ),
        "evaluation_counter": evaluation_counter,
    }

    if pad_parity:
        from explanations.parity_padding import run_parity_padded
        return run_parity_padded(grouped_setup, sample_index, NSAMPLES, seeds)

    return run_sample_stability(
        grouped_setup,
        sample_index,
        nsamples_list=[NSAMPLES],
        seeds=seeds
    )


def expand_to_timesteps(group_values, group_count, sequence_length):
    """
    Divide each group's SHAP value equally among its timesteps.
    """

    groups = group_assignment(sequence_length, group_count)
    group_size = sequence_length // group_count
    return np.asarray(group_values)[groups] / group_size


def top_k_membership(values, k):
    """
    Probability that each feature is in the top-k by absolute
    value when ties at the k-th place are broken uniformly at
    random: 1 above the tie, (k - above) / tied for tied
    features, 0 below.
    """

    magnitude = np.abs(np.asarray(values))
    threshold = np.sort(magnitude)[::-1][k - 1]

    tied = np.isclose(magnitude, threshold, rtol=1e-12, atol=0.0)
    above = (magnitude > threshold) & ~tied

    membership = above.astype(float)
    membership[tied] = (k - above.sum()) / tied.sum()
    return membership


def expected_top_k_overlap(values_a, values_b, k=TOP_K):
    """
    Tie-aware top-k overlap: expected |top_k(a) & top_k(b)| / k
    under independent random tie-breaking. Equals Stage 1's
    top_k_overlap when neither vector has ties at the k-th place.

    Grouped explanations expanded to timesteps have blocks of
    equal values, so the plain argsort-based overlap would depend
    on sort order among tied timesteps.
    """

    return float(
        np.sum(top_k_membership(values_a, k) * top_k_membership(values_b, k))
        / k
    )


def fidelity_metrics(values, reference):
    """
    Stage 1 comparison metrics between an explanation and the
    fine-grained reference, with tie-aware top-10 overlap.
    """

    rho, _ = spearmanr(values, reference)
    return {
        "fidelity_spearman": 0.0 if np.isnan(rho) else rho,
        "fidelity_mae": np.mean(np.abs(values - reference)),
        "fidelity_rmse": np.sqrt(np.mean((values - reference) ** 2)),
        "fidelity_top10_overlap": expected_top_k_overlap(values, reference),
    }


def is_exact(group_count):
    """
    KernelExplainer enumerates all 2^M - 2 coalitions (exact
    Shapley values, seed-independent) when that fits in nsamples.
    """

    return group_count <= 30 and 2 ** group_count - 2 <= NSAMPLES


def quiet(function, *args, **kwargs):
    """
    Call function with its stdout suppressed.
    """

    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)



def equivalence_check(setup):
    """
    With G = 96 (group size 1) the grouped game equals the
    Stage 1 game. Rerun Stage 1's sample and seeds through the
    grouped path and compare against the saved Stage 1 results.
    """

    print("=" * 70)
    print(
        f"EQUIVALENCE CHECK: G={FINE_GRAINED_GROUPS} (group size 1) vs "
        f"Stage 1, sample {STAGE1_SAMPLE_INDEX}, nsamples={NSAMPLES}"
    )
    print("=" * 70)

    stage1_raw = np.load(STAGE1_RAW_FILE, allow_pickle=True).item()
    stage1_summary = pd.read_csv(STAGE1_SUMMARY_FILE)
    stage1_summary = stage1_summary[stage1_summary["nsamples"] == NSAMPLES]

    grouped, runs, summary = quiet(
        run_grouped_stability,
        setup, STAGE1_SAMPLE_INDEX, FINE_GRAINED_GROUPS, SEEDS
    )

    max_differences = []
    for seed in SEEDS:
        stage1 = stage1_raw[f"nsamples_{NSAMPLES}_seed_{seed}"]
        difference = np.max(np.abs(grouped[(NSAMPLES, seed)] - stage1))
        relative = difference / np.max(np.abs(stage1))
        max_differences.append(difference)
        print(
            f"  seed {seed}: max |grouped - Stage 1| = {difference:.3e} "
            f"({relative:.2e} of max |SHAP|)"
        )

    evaluations = sorted({row["model_evaluations"] for row in runs})
    stage1_stability = float(
        stage1_summary["mean_pairwise_spearman"].iloc[0]
    )
    stability = summary[0]["mean_pairwise_spearman"]

    print(f"  model evaluations per run: {evaluations} (Stage 1: 100021)")
    print(
        f"  mean pairwise Spearman: {stability:.6f} "
        f"(Stage 1: {stage1_stability:.6f})"
    )

    matches = (
        max(max_differences) < 1e-6
        and abs(stability - stage1_stability) < 1e-4
    )
    print(f"  equivalent to Stage 1: {'YES' if matches else 'NO'}")
    print()

    return matches



def load_fine_grained():
    """
    Fine-grained (96-feature) results at NSAMPLES for the 55
    samples:
        stage1_raw:   seeds 42-46 (same seeds as the grouped runs)
        reference:    mean over seeds 47-51 per sample, used as the
                      fidelity reference so that it shares no runs
                      with anything it is compared against
        runtime:      mean per-run runtime for seeds 42-46
    """

    samples = pd.read_csv(SEEDSPLIT_ANALYSIS_FILE)

    stage1_raw = {}
    for raw_file in [STRATIFIED_RAW_FILE, HOLDOUT_RAW_FILE]:
        stage1_raw.update(np.load(raw_file, allow_pickle=True).item())

    seedsplit_raw = np.load(SEEDSPLIT_RAW_FILE, allow_pickle=True).item()

    reference = {
        i: np.mean([
            seedsplit_raw[f"sample_{i}_nsamples_{NSAMPLES}_seed_{seed}"]
            for seed in NEW_SEEDS
        ], axis=0)
        for i in samples["sample_index"]
    }

    runs = pd.concat([
        pd.read_csv(STRATIFIED_RUNS_FILE),
        pd.read_csv(HOLDOUT_RUNS_FILE),
    ])
    runs = runs[runs["nsamples"] == NSAMPLES]

    return samples, stage1_raw, reference, runs



def main():

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run the Stage 1 equivalence check and a timing "
             "probe, print the cost estimate, then exit."
    )
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 70)
    print("Stage 2: Fixed Temporal Grouping KernelSHAP")
    print("=" * 70)
    print(f"Dataset:          {DATASET}")
    print(f"Background size:  {BACKGROUND_SIZE} (averaged per coalition)")
    print(f"Group counts:     {GROUP_COUNTS}")
    print(f"nsamples:         {NSAMPLES}")
    print(f"Seeds:            {SEEDS}")
    print(f"Fidelity reference: fine-grained mean over seeds {NEW_SEEDS}")
    print()

    setup = quiet(load_setup)
    sequence_length = setup["sequence_length"]

    for group_count in GROUP_COUNTS:
        group_assignment(sequence_length, group_count)


    equivalent = equivalence_check(setup)

    samples, stage1_raw, reference, fine_runs = load_fine_grained()
    sample_indices = [int(i) for i in samples["sample_index"]]


    print("Timing probe (sample 0, one seed per group count):")
    seconds_per_run = {}
    for group_count in GROUP_COUNTS:
        start = time.perf_counter()
        _, probe_runs, _ = quiet(
            run_grouped_stability,
            setup, STAGE1_SAMPLE_INDEX, group_count, SEEDS[:2]
        )
        seconds_per_run[group_count] = (time.perf_counter() - start) / 2
        print(
            f"  G={group_count:>2} (size {sequence_length // group_count:>2}): "
            f"{seconds_per_run[group_count]:.3f} s/run, "
            f"{probe_runs[0]['model_evaluations']} model evaluations, "
            f"{'exact enumeration' if is_exact(group_count) else 'sampled'}"
        )

    total_runs = len(sample_indices) * len(GROUP_COUNTS) * len(SEEDS)
    estimated_seconds = len(sample_indices) * len(SEEDS) * sum(
        seconds_per_run.values()
    )

    print()
    print(
        f"Total KernelSHAP runs: {len(sample_indices)} samples x "
        f"{len(GROUP_COUNTS)} group counts x {len(SEEDS)} seeds "
        f"= {total_runs}"
    )
    print(f"Estimated time: ~{estimated_seconds:.0f} s")
    print()

    if args.dry_run:
        print("Dry run: exiting before the full experiment.")
        return

    if not equivalent:
        raise RuntimeError(
            "Grouped path does not reproduce Stage 1 at group size 1."
        )


    all_results = {}
    run_rows = []
    sample_rows = []

    for position, sample_index in enumerate(sample_indices, start=1):

        print(
            f"Sample {position}/{len(sample_indices)} "
            f"(index {sample_index})"
        )

        for group_count in GROUP_COUNTS:

            group_values, runs, summary = quiet(
                run_grouped_stability,
                setup, sample_index, group_count, SEEDS
            )

            fidelity = []
            for seed in SEEDS:
                values = group_values[(NSAMPLES, seed)]
                all_results[
                    f"sample_{sample_index}_groups_{group_count}_"
                    f"nsamples_{NSAMPLES}_seed_{seed}"
                ] = values
                fidelity.append(fidelity_metrics(
                    expand_to_timesteps(values, group_count, sequence_length),
                    reference[sample_index]
                ))

            extra = {
                "group_count": group_count,
                "group_size": sequence_length // group_count,
            }
            run_rows += [{**extra, **row} for row in runs]

            sample_rows.append({
                "sample_index": sample_index,
                **extra,
                "exact_enumeration": is_exact(group_count),
                "mean_model_evaluations": np.mean(
                    [row["model_evaluations"] for row in runs]
                ),
                "mean_runtime_seconds": np.mean(
                    [row["runtime_seconds"] for row in runs]
                ),
                **pd.DataFrame(fidelity).mean().to_dict(),
                "stability_spearman": summary[0]["mean_pairwise_spearman"],
                "stability_top10_overlap": summary[0]["mean_top10_overlap"],
            })

        sample_fine_runs = fine_runs[fine_runs["sample_index"] == sample_index]
        fidelity = [
            fidelity_metrics(
                stage1_raw[
                    f"sample_{sample_index}_nsamples_{NSAMPLES}_seed_{seed}"
                ],
                reference[sample_index]
            )
            for seed in SEEDS
        ]
        stability_row = samples[samples["sample_index"] == sample_index]

        sample_rows.append({
            "sample_index": sample_index,
            "group_count": FINE_GRAINED_GROUPS,
            "group_size": 1,
            "exact_enumeration": False,
            "mean_model_evaluations":
                sample_fine_runs["model_evaluations"].mean(),
            "mean_runtime_seconds":
                sample_fine_runs["runtime_seconds"].mean(),
            **pd.DataFrame(fidelity).mean().to_dict(),
            "stability_spearman":
                float(stability_row["stability_seeds_42_46"].iloc[0]),
            "stability_top10_overlap": np.nan,
        })


    np.save(RAW_OUTPUT_FILE, all_results, allow_pickle=True)
    pd.DataFrame(run_rows).to_csv(RUNS_OUTPUT_FILE, index=False)

    samples_df = pd.DataFrame(sample_rows)
    samples_df.to_csv(SAMPLES_OUTPUT_FILE, index=False)

    table = (
        samples_df
        .groupby("group_count")
        .agg(
            group_size=("group_size", "first"),
            exact_enumeration=("exact_enumeration", "first"),
            model_evaluations=("mean_model_evaluations", "mean"),
            runtime_seconds=("mean_runtime_seconds", "mean"),
            fidelity_spearman=("fidelity_spearman", "mean"),
            fidelity_spearman_std=("fidelity_spearman", "std"),
            fidelity_top10_overlap=("fidelity_top10_overlap", "mean"),
            fidelity_mae=("fidelity_mae", "mean"),
            fidelity_rmse=("fidelity_rmse", "mean"),
            stability_spearman=("stability_spearman", "mean"),
            stability_spearman_std=("stability_spearman", "std"),
        )
        .reset_index()
    )

    table.insert(
        2,
        "exact",
        np.where(table.pop("exact_enumeration"), "enumerated", "sampled")
    )

    table.to_csv(TABLE_OUTPUT_FILE, index=False)

    print()
    print("=" * 70)
    print(
        f"COST vs FIDELITY vs STABILITY (nsamples={NSAMPLES}, "
        f"mean over {len(sample_indices)} samples)"
    )
    print("=" * 70)
    print()
    with pd.option_context("display.width", 200):
        print(table.round(4).to_string(index=False))

    print()
    print(
        "Fidelity: each run's explanation (groups expanded by equal "
        "division) vs the fine-grained mean over seeds "
        f"{NEW_SEEDS}, averaged over seeds {SEEDS}."
    )
    print(
        f"Stability: mean pairwise Spearman across seeds {SEEDS}, "
        "computed at group level (G features)."
    )

    print()
    print("Saved:")
    print(f"  {RAW_OUTPUT_FILE}")
    print(f"  {RUNS_OUTPUT_FILE}")
    print(f"  {SAMPLES_OUTPUT_FILE}")
    print(f"  {TABLE_OUTPUT_FILE}")

    print()
    print("Experiment completed successfully.")


if __name__ == "__main__":
    main()
