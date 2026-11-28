import argparse
import contextlib
import io
import os
import time
import warnings
import numpy as np
import pandas as pd

from explanations.kernelshap_stability_multiseed import (
    BACKGROUND_SIZE,
    OUTPUT_DIR,
    load_setup,
    pairwise_metrics,
)
from explanations.kernelshap_fixed_grouping import fidelity_metrics
from explanations.parity_padding import run_parity_padded



DATASET = "FordA"

TARGETS = [
    (0.55, None),
    (0.75, 0),
    (0.95, None),
    (0.999, None),
]

NSAMPLES_LIST = [2000, 5000, 10000, 20000, 50000]
SEEDS = [42, 43, 44]

REFERENCE_NSAMPLES = 100000
REFERENCE_SEEDS = [47, 48, 49]

PREDICT_BATCH_SIZE = 50000

ECG200_REFERENCE_POINT = {
    "evaluations": 20021,
    "nsamples": 1000,
    "features": 97,
    "stability_spearman": 0.853,
    "fidelity_spearman": 0.914,
}

PREFIX = os.path.join(OUTPUT_DIR, "forda_kernelshap_convergence")
RAW_OUTPUT_FILE = PREFIX + ".npy"
RUNS_OUTPUT_FILE = PREFIX + "_runs.csv"
SUMMARY_OUTPUT_FILE = PREFIX + "_summary.csv"
TABLE_OUTPUT_FILE = PREFIX + "_table.csv"


def quiet_padded(setup, sample_index, nsamples, seeds):
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_parity_padded(setup, sample_index, nsamples, seeds)


def select_samples(setup):
    """
    One test sample per target probability (closest match).
    """

    probabilities = setup["predict"](setup["X_test_shap"])
    predicted = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)

    selected = []
    for target, required_class in TARGETS:
        order = np.argsort(np.abs(confidence - target))
        index = int(next(
            i for i in order
            if i not in [s["sample_index"] for s in selected]
            and (required_class is None or predicted[i] == required_class)
        ))
        selected.append({
            "sample_index": index,
            "target_probability": target,
            "required_class": required_class,
            "predicted_probability": float(confidence[index]),
            "predicted_class": int(predicted[index]),
            "true_label": int(setup["y_test"][index]),
        })
    return pd.DataFrame(selected)


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Time one run per budget and print the cost estimate, then exit."
    )
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    with contextlib.redirect_stdout(io.StringIO()):
        setup = load_setup(DATASET, predict_batch_size=PREDICT_BATCH_SIZE)
    sequence_length = setup["sequence_length"]

    print("=" * 70)
    print(f"{DATASET}: parity-padded fine-grained KernelSHAP convergence")
    print("=" * 70)
    print(
        f"Timesteps: {sequence_length} (padded to {sequence_length + 1}) | "
        f"background: first {BACKGROUND_SIZE} train rows"
    )
    print(f"Budgets (nsamples): {NSAMPLES_LIST} | seeds: {SEEDS}")
    print(
        f"Reference: nsamples={REFERENCE_NSAMPLES}, seeds {REFERENCE_SEEDS}"
    )
    print()

    samples = select_samples(setup)
    print("Explanation samples:")
    print(samples.to_string(index=False))
    print()


    probe_index = int(samples["sample_index"].iloc[0])
    seconds = {}
    print(f"Timing probe (sample {probe_index}, one seed per budget):")
    for nsamples in sorted(set(NSAMPLES_LIST + [REFERENCE_NSAMPLES])):
        start = time.perf_counter()
        _, rows, _ = quiet_padded(setup, probe_index, nsamples, [SEEDS[0]])
        seconds[nsamples] = time.perf_counter() - start
        print(
            f"  nsamples={nsamples:>6}: {seconds[nsamples]:6.1f} s, "
            f"{rows[0]['model_evaluations']:>8} evaluations, "
            f"|inert SHAP| {abs(rows[0]['inert_shap']):.1e}"
        )

    n_samples = len(samples)
    sweep_seconds = n_samples * len(SEEDS) * sum(seconds[n] for n in NSAMPLES_LIST)
    reference_seconds = n_samples * len(REFERENCE_SEEDS) * seconds[REFERENCE_NSAMPLES]
    sweep_runs = n_samples * len(SEEDS) * len(NSAMPLES_LIST)
    reference_runs = n_samples * len(REFERENCE_SEEDS)

    print()
    print(
        f"Sweep:     {n_samples} samples x {len(NSAMPLES_LIST)} budgets x "
        f"{len(SEEDS)} seeds = {sweep_runs} runs, ~{sweep_seconds / 60:.1f} min"
    )
    print(
        f"Reference: {n_samples} samples x {len(REFERENCE_SEEDS)} seeds at "
        f"nsamples={REFERENCE_NSAMPLES} = {reference_runs} runs, "
        f"~{reference_seconds / 60:.1f} min"
    )
    print(f"Total:     ~{(sweep_seconds + reference_seconds) / 60:.1f} min")
    print()

    if args.dry_run:
        print("Dry run: exiting before the full experiment.")
        return


    raw = {}
    run_rows = []

    def record(sample_index, nsamples, seeds, role):
        results, runs, _ = quiet_padded(setup, sample_index, nsamples, seeds)
        for row in runs:
            raw[f"sample_{sample_index}_nsamples_{nsamples}_seed_{row['seed']}"] = \
                results[(nsamples, row["seed"])]
            run_rows.append({"role": role, **row})
        return [results[(nsamples, seed)] for seed in seeds]

    summary_rows = []
    for position, sample in enumerate(samples.to_dict("records"), start=1):
        sample_index = sample["sample_index"]
        print(
            f"Sample {position}/{n_samples} (index {sample_index}, "
            f"p={sample['predicted_probability']:.3f})"
        )

        reference_runs_values = record(
            sample_index, REFERENCE_NSAMPLES, REFERENCE_SEEDS, "reference"
        )
        reference = np.mean(reference_runs_values, axis=0)
        reference_stability = pairwise_metrics(
            np.vstack(reference_runs_values)
        )["mean_pairwise_spearman"]

        for nsamples in NSAMPLES_LIST:
            values = record(sample_index, nsamples, SEEDS, "sweep")
            fidelity = pd.DataFrame([
                fidelity_metrics(v, reference) for v in values
            ]).mean().to_dict()
            budget_runs = [
                r for r in run_rows
                if r["role"] == "sweep" and r["sample_index"] == sample_index
                and r["nsamples"] == nsamples
            ]
            summary_rows.append({
                **sample,
                "nsamples": nsamples,
                "model_evaluations": np.mean([r["model_evaluations"] for r in budget_runs]),
                "runtime_seconds": np.mean([r["runtime_seconds"] for r in budget_runs]),
                "coalitions_per_feature": nsamples / (sequence_length + 1),
                "stability_spearman": pairwise_metrics(np.vstack(values))["mean_pairwise_spearman"],
                "stability_top10_overlap": pairwise_metrics(np.vstack(values))["mean_top10_overlap"],
                **fidelity,
                "max_abs_inert_shap": max(abs(r["inert_shap"]) for r in budget_runs),
                "max_additivity_error_unpadded": max(
                    r["additivity_error_unpadded"] for r in budget_runs
                ),
                "reference_stability_spearman": reference_stability,
            })

    np.save(RAW_OUTPUT_FILE, raw, allow_pickle=True)
    pd.DataFrame(run_rows).to_csv(RUNS_OUTPUT_FILE, index=False)
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(SUMMARY_OUTPUT_FILE, index=False)

    table = (
        summary_df
        .groupby("nsamples")
        .agg(
            model_evaluations=("model_evaluations", "mean"),
            coalitions_per_feature=("coalitions_per_feature", "first"),
            runtime_seconds=("runtime_seconds", "mean"),
            stability_spearman=("stability_spearman", "mean"),
            stability_min=("stability_spearman", "min"),
            fidelity_spearman=("fidelity_spearman", "mean"),
            fidelity_min=("fidelity_spearman", "min"),
            fidelity_top10_overlap=("fidelity_top10_overlap", "mean"),
            fidelity_rmse=("fidelity_rmse", "mean"),
            max_abs_inert_shap=("max_abs_inert_shap", "max"),
            max_additivity_error_unpadded=("max_additivity_error_unpadded", "max"),
        )
        .reset_index()
    )
    table.to_csv(TABLE_OUTPUT_FILE, index=False)

    print()
    print("=" * 70)
    print(f"{DATASET} CONVERGENCE (mean over {n_samples} samples, {len(SEEDS)} seeds)")
    print("=" * 70)
    with pd.option_context("display.width", 250):
        print(table.round(4).to_string(index=False))
        print()
        print("Per sample (stability / fidelity Spearman):")
        print(
            summary_df.pivot_table(
                index=["sample_index", "predicted_probability"],
                columns="nsamples",
                values=["stability_spearman", "fidelity_spearman"],
            ).round(3).to_string()
        )
    print()
    print(
        f"Reference stability (seeds {REFERENCE_SEEDS} at "
        f"nsamples={REFERENCE_NSAMPLES}): "
        f"{summary_df.groupby('sample_index')['reference_stability_spearman'].first().round(3).to_dict()}"
    )
    print(
        f"ECG200 comparison point: nsamples={ECG200_REFERENCE_POINT['nsamples']} "
        f"({ECG200_REFERENCE_POINT['evaluations']} evaluations, "
        f"{ECG200_REFERENCE_POINT['nsamples'] / ECG200_REFERENCE_POINT['features']:.1f} "
        "coalitions/feature): stability "
        f"{ECG200_REFERENCE_POINT['stability_spearman']}, fidelity "
        f"{ECG200_REFERENCE_POINT['fidelity_spearman']}"
    )

    print()
    print("Saved:")
    for path in [RAW_OUTPUT_FILE, RUNS_OUTPUT_FILE, SUMMARY_OUTPUT_FILE, TABLE_OUTPUT_FILE]:
        print(f"  {path}")


if __name__ == "__main__":
    main()
