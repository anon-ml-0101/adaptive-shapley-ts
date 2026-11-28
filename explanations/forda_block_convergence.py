import argparse
import contextlib
import io
import os
import time
import warnings
import numpy as np
import pandas as pd

from explanations.kernelshap_stability_multiseed import OUTPUT_DIR, load_setup
from explanations.kernelshap_adaptive_v1 import (
    contiguous_partition,
    partition_setup,
)
from explanations.parity_padding import is_enumerated, run_parity_padded
from explanations.faithfulness import faithfulness
from explanations.forda_fine_grained_convergence import (
    DATASET,
    PREDICT_BATCH_SIZE,
    RAW_OUTPUT_FILE as FINE_RAW_FILE,
    REFERENCE_NSAMPLES as FINE_REFERENCE_NSAMPLES,
    REFERENCE_SEEDS as FINE_REFERENCE_SEEDS,
    NSAMPLES_LIST as FINE_NSAMPLES_LIST,
    SEEDS,
    select_samples,
)



BLOCK_SIZES = [10, 25, 50]

BUDGETS = {
    10: [500, 1000, 2000, 5000, 10000, 20000, 50000, 100000],
    25: [200, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000],
    50: [50, 100, 200, 500, 1022],
}

CONVERGED_STABILITY = 0.85

FAITHFULNESS_FRACTIONS = [0.1, 0.2]

PREFIX = os.path.join(OUTPUT_DIR, "forda_block_convergence")
RAW_OUTPUT_FILE = PREFIX + ".npy"
RUNS_OUTPUT_FILE = PREFIX + "_runs.csv"
SUMMARY_OUTPUT_FILE = PREFIX + "_summary.csv"
FAITHFULNESS_OUTPUT_FILE = PREFIX + "_faithfulness.csv"
TABLE_OUTPUT_FILE = PREFIX + "_table.csv"
CONVERGENCE_OUTPUT_FILE = PREFIX + "_convergence.csv"


def evaluations(nsamples, feature_count):
    """
    Model evaluations of one pass (20 background rows).
    """

    if is_enumerated(feature_count, nsamples):
        nsamples = 2 ** feature_count - 2
    return nsamples * 20 + 21


def run_blocks(setup, sample_index, block_size, nsamples, seeds):
    explained = partition_setup(
        setup, sample_index,
        contiguous_partition(setup["sequence_length"], setup["sequence_length"] // block_size)
    )
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_parity_padded(explained, sample_index, nsamples, seeds)


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Time one run per (block size, budget) and print the cost estimate."
    )
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    with contextlib.redirect_stdout(io.StringIO()):
        setup = load_setup(DATASET, predict_batch_size=PREDICT_BATCH_SIZE)
    sequence_length = setup["sequence_length"]

    samples = select_samples(setup)
    sample_indices = [int(i) for i in samples["sample_index"]]

    print("=" * 70)
    print(f"{DATASET}: block-level KernelSHAP convergence + faithfulness")
    print("=" * 70)
    print(f"Samples: {sample_indices} | seeds: {SEEDS}")
    for block_size in BLOCK_SIZES:
        groups = sequence_length // block_size
        print(
            f"  block size {block_size:>2} -> {groups} blocks: nsamples "
            f"{BUDGETS[block_size]}"
        )
    print(f"Converged: seed stability >= {CONVERGED_STABILITY}")
    print()


    probe_index = sample_indices[0]
    seconds = {}
    print(f"Timing probe (sample {probe_index}, one seed):")
    print(f"  {'block':>5} {'blocks':>6} {'nsamples':>8} {'mode':>10} {'evals':>9} {'s/run':>6}")
    for block_size in BLOCK_SIZES:
        groups = sequence_length // block_size
        for nsamples in BUDGETS[block_size]:
            start = time.perf_counter()
            _, rows, _ = run_blocks(setup, probe_index, block_size, nsamples, [SEEDS[0]])
            seconds[(block_size, nsamples)] = time.perf_counter() - start
            mode = (
                "enumerated" if is_enumerated(groups, nsamples)
                else f"padded {groups + 1}" if rows[0]["padded"] else "sampled"
            )
            print(
                f"  {block_size:>5} {groups:>6} {nsamples:>8} {mode:>10} "
                f"{rows[0]['model_evaluations']:>9} {seconds[(block_size, nsamples)]:6.2f}"
            )

    start = time.perf_counter()
    faithfulness(setup, probe_index, np.zeros(50), 10, FAITHFULNESS_FRACTIONS)
    faithfulness_seconds = time.perf_counter() - start

    block_runs = len(sample_indices) * len(SEEDS) * sum(len(b) for b in BUDGETS.values())
    block_seconds = len(sample_indices) * len(SEEDS) * sum(seconds.values())
    fine_explanations = len(sample_indices) * (
        len(SEEDS) * len(FINE_NSAMPLES_LIST) + len(FINE_REFERENCE_SEEDS)
    )
    scoring_seconds = (block_runs + fine_explanations) * faithfulness_seconds

    print()
    print(
        f"Block KernelSHAP: {len(sample_indices)} samples x "
        f"{sum(len(b) for b in BUDGETS.values())} (block size, budget) x "
        f"{len(SEEDS)} seeds = {block_runs} runs, ~{block_seconds / 60:.1f} min"
    )
    print(
        f"Faithfulness scoring: {block_runs} block + {fine_explanations} existing "
        f"fine-grained explanations at {faithfulness_seconds:.2f} s each, "
        f"~{scoring_seconds / 60:.1f} min (no KernelSHAP)"
    )
    print(f"Total: ~{(block_seconds + scoring_seconds) / 60:.1f} min")
    print()

    if args.dry_run:
        print("Dry run: exiting before the full experiment.")
        return


    raw = {}
    run_rows = []
    summary_rows = []
    faithfulness_rows = []

    for sample in samples.to_dict("records"):
        sample_index = sample["sample_index"]
        print(f"Sample {sample_index} (p={sample['predicted_probability']:.3f})")

        for block_size in BLOCK_SIZES:
            groups = sequence_length // block_size
            for nsamples in BUDGETS[block_size]:
                results, runs, summary = run_blocks(
                    setup, sample_index, block_size, nsamples, SEEDS
                )
                for row in runs:
                    raw[
                        f"sample_{sample_index}_block_{block_size}_"
                        f"nsamples_{nsamples}_seed_{row['seed']}"
                    ] = results[(nsamples, row["seed"])]
                    run_rows.append({"block_size": block_size, **row})

                    for f_row in faithfulness(
                        setup, sample_index, results[(nsamples, row["seed"])],
                        block_size, FAITHFULNESS_FRACTIONS
                    ):
                        faithfulness_rows.append({
                            "method": f"block_{block_size}",
                            "sample_index": sample_index,
                            "block_size": block_size,
                            "nsamples": nsamples,
                            "model_evaluations": row["model_evaluations"],
                            "seed": row["seed"],
                            **f_row,
                        })

                summary_rows.append({
                    **sample,
                    "block_size": block_size,
                    "blocks": groups,
                    "nsamples": nsamples,
                    "exact": is_enumerated(groups, nsamples),
                    "model_evaluations": np.mean([r["model_evaluations"] for r in runs]),
                    "runtime_seconds": np.mean([r["runtime_seconds"] for r in runs]),
                    "stability_spearman": summary[0]["mean_pairwise_spearman"],
                    "max_abs_inert_shap": max(abs(r["inert_shap"]) for r in runs),
                    "min_nonzero_features": min(r["nonzero_features"] for r in runs),
                })


    fine_raw = np.load(FINE_RAW_FILE, allow_pickle=True).item()
    fine_budgets = [(n, SEEDS) for n in FINE_NSAMPLES_LIST]
    fine_budgets.append((FINE_REFERENCE_NSAMPLES, FINE_REFERENCE_SEEDS))
    for sample_index in sample_indices:
        for nsamples, seeds in fine_budgets:
            for seed in seeds:
                for f_row in faithfulness(
                    setup, sample_index,
                    fine_raw[f"sample_{sample_index}_nsamples_{nsamples}_seed_{seed}"],
                    1, FAITHFULNESS_FRACTIONS
                ):
                    faithfulness_rows.append({
                        "method": "fine_grained",
                        "sample_index": sample_index,
                        "block_size": 1,
                        "nsamples": nsamples,
                        "model_evaluations": nsamples * 20 + 21,
                        "seed": seed,
                        **f_row,
                    })


    np.save(RAW_OUTPUT_FILE, raw, allow_pickle=True)
    pd.DataFrame(run_rows).to_csv(RUNS_OUTPUT_FILE, index=False)
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(SUMMARY_OUTPUT_FILE, index=False)
    faithfulness_df = pd.DataFrame(faithfulness_rows)
    faithfulness_df.to_csv(FAITHFULNESS_OUTPUT_FILE, index=False)

    faith = (
        faithfulness_df
        .groupby(["method", "nsamples", "fraction"])[["deletion_gap", "insertion_gap"]]
        .mean()
        .unstack("fraction")
    )
    faith.columns = [f"{m}_{int(f * 100)}pct" for m, f in faith.columns]
    faith = faith.reset_index()

    stability = (
        summary_df
        .groupby(["block_size", "nsamples"])
        .agg(
            blocks=("blocks", "first"),
            exact=("exact", "first"),
            model_evaluations=("model_evaluations", "mean"),
            runtime_seconds=("runtime_seconds", "mean"),
            stability_mean=("stability_spearman", "mean"),
            stability_min=("stability_spearman", "min"),
            max_abs_inert_shap=("max_abs_inert_shap", "max"),
            min_nonzero_features=("min_nonzero_features", "min"),
        )
        .reset_index()
    )
    stability["method"] = "block_" + stability["block_size"].astype(str)
    table = stability.merge(faith, on=["method", "nsamples"], how="left")
    table.to_csv(TABLE_OUTPUT_FILE, index=False)

    convergence_rows = []
    for block_size in BLOCK_SIZES:
        rows = table[table["block_size"] == block_size].sort_values("nsamples")
        for criterion, column in [("mean", "stability_mean"), ("min", "stability_min")]:
            reached = rows[rows[column] >= CONVERGED_STABILITY]
            first = reached.iloc[0] if len(reached) else None
            convergence_rows.append({
                "block_size": block_size,
                "blocks": int(rows["blocks"].iloc[0]),
                "criterion": f"{criterion} stability >= {CONVERGED_STABILITY}",
                "nsamples": int(first["nsamples"]) if first is not None else np.nan,
                "model_evaluations": first["model_evaluations"] if first is not None else np.nan,
                "exact": bool(first["exact"]) if first is not None else np.nan,
                "highest_budget_stability": rows[column].iloc[-1],
            })
    convergence_df = pd.DataFrame(convergence_rows)
    convergence_df.to_csv(CONVERGENCE_OUTPUT_FILE, index=False)

    fine_faith = faith[faith["method"] == "fine_grained"]

    print()
    print("=" * 70)
    print(f"{DATASET} BLOCK-LEVEL CONVERGENCE (mean over {len(sample_indices)} samples, {len(SEEDS)} seeds)")
    print("=" * 70)
    with pd.option_context("display.width", 250):
        print(table.drop(columns=["method"]).round(4).to_string(index=False))
        print()
        print("Budget at convergence:")
        print(convergence_df.round(4).to_string(index=False))
        print()
        print("Fine-grained (per-timestep) faithfulness, existing explanations:")
        print(fine_faith.round(4).to_string(index=False))
        print()
        print("Per-sample stability (block size x nsamples):")
        print(
            summary_df.pivot_table(
                index="sample_index", columns=["block_size", "nsamples"],
                values="stability_spearman"
            ).round(2).to_string()
        )
    print()
    print(
        "Faithfulness gaps: prediction change for the top-ranked segments minus "
        f"random segments of the same size, removing/keeping {FAITHFULNESS_FRACTIONS} "
        "of the sequence; averaged over samples and seeds."
    )

    print()
    print("Saved:")
    for path in [
        RAW_OUTPUT_FILE, RUNS_OUTPUT_FILE, SUMMARY_OUTPUT_FILE,
        FAITHFULNESS_OUTPUT_FILE, TABLE_OUTPUT_FILE, CONVERGENCE_OUTPUT_FILE,
    ]:
        print(f"  {path}")


if __name__ == "__main__":
    main()
