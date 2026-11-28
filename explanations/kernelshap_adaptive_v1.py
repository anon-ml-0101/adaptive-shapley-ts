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
    BACKGROUND_SIZE,
    OUTPUT_DIR,
    SAMPLE_INDEX as STAGE1_SAMPLE_INDEX,
    SEEDS,
    load_setup,
    pairwise_metrics,
    run_sample_stability,
)
from explanations.kernelshap_fixed_grouping import (
    fidelity_metrics,
    load_fine_grained,
    make_group_predict,
)
from explanations.kernelshap_budget_matched import (
    SAMPLES_OUTPUT_FILE as STAGE2_SAMPLES_FILE,
)
from explanations.kernelshap_concentration_seedsplit import NEW_SEEDS
from explanations.parity_padding import run_parity_padded
from explanations.build_padded_reference import (
    RAW_OUTPUT_FILE as PADDED_REFERENCE_FILE,
    load_padded_reference,
)
from explanations.kernelshap_fixed_grouping import (
    RAW_OUTPUT_FILE as STAGE2_GROUPED_RAW_FILE,
    expand_to_timesteps,
)
from explanations.kernelshap_budget_matched import (
    RAW_OUTPUT_FILE as STAGE2_FINE_RAW_FILE,
)



COARSE_GROUPS = 8
COARSE_NSAMPLES = 5000          # capped to 254 by KernelExplainer: exact

PROBE_SPLIT = 3                 # sub-groups per coarse group (24 total)
PROBE_NSAMPLES = 200

REFINE_KS = [2, 3, 4]

STRATEGIES = [
    "importance",
    "importance_x_uncertainty",
    "importance_x_concentration",
]

PROBE_STRATEGIES = {"importance_x_uncertainty", "importance_x_concentration"}

FINE_MATCHED_NSAMPLES = 1000
TOTAL_BUDGET = FINE_MATCHED_NSAMPLES * BACKGROUND_SIZE + BACKGROUND_SIZE + 1

def output_files(pad_parity, padded_reference=False):
    """
    Result paths; the unpadded (pre-fix) run keeps the original
    names, parity-controlled runs get a _parity suffix and runs
    scored against the padded reference a _padref suffix.
    """

    stem = (
        "kernelshap_adaptive_v1_ecg200"
        + ("_parity" if pad_parity else "")
        + ("_padref" if padded_reference else "")
    )
    return {
        name: os.path.join(OUTPUT_DIR, stem + suffix)
        for name, suffix in [
            ("raw", ".npy"),
            ("runs", "_runs.csv"),
            ("samples", "_samples.csv"),
            ("table", "_table.csv"),
            ("paired", "_paired.csv"),
        ]
    }


PREFIX_RAW_FILE = output_files(False)["raw"]



def pass_cost(nsamples, feature_count):
    """
    Model evaluations of one KernelSHAP pass: coalitions x
    background rows, plus background rows for E[f] and 1 for f(x).
    KernelExplainer enumerates (caps nsamples at 2^M - 2) when
    that is smaller.
    """

    if feature_count <= 30:
        nsamples = min(nsamples, 2 ** feature_count - 2)
    return nsamples * BACKGROUND_SIZE + BACKGROUND_SIZE + 1


def budget_plan(strategy, refine_k, sequence_length):
    """
    Evaluation budget of every pass for one configuration.
    """

    coarse = pass_cost(COARSE_NSAMPLES, COARSE_GROUPS)
    probe = (
        pass_cost(PROBE_NSAMPLES, COARSE_GROUPS * PROBE_SPLIT)
        if strategy in PROBE_STRATEGIES else 0
    )

    group_size = sequence_length // COARSE_GROUPS
    refine_features = COARSE_GROUPS - refine_k + refine_k * group_size

    overhead = BACKGROUND_SIZE + 1
    refine_nsamples = (TOTAL_BUDGET - coarse - probe - overhead) // BACKGROUND_SIZE
    refine = pass_cost(refine_nsamples, refine_features)

    return {
        "coarse_evaluations": coarse,
        "probe_evaluations": probe,
        "refine_features": refine_features,
        "refine_nsamples": refine_nsamples,
        "refine_evaluations": refine,
        "total_evaluations": coarse + probe + refine,
    }



def contiguous_partition(sequence_length, group_count):
    """
    Timestep -> feature index for equal contiguous groups.
    """

    return np.arange(sequence_length) // (sequence_length // group_count)


def mixed_partition(sequence_length, refined_groups):
    """
    Timestep -> feature index where the refined coarse groups are
    split into single timesteps and the others stay blocks.
    """

    coarse = contiguous_partition(sequence_length, COARSE_GROUPS)
    refined = np.isin(coarse, refined_groups)

    assignment = np.empty(sequence_length, dtype=int)
    next_feature = 0
    for group in range(COARSE_GROUPS):
        members = np.flatnonzero(coarse == group)
        if refined[members[0]]:
            assignment[members] = next_feature + np.arange(len(members))
            next_feature += len(members)
        else:
            assignment[members] = next_feature
            next_feature += 1
    return assignment


def partition_setup(setup, sample_index, assignment):
    """
    Setup for explaining one sample in the feature space of a
    timestep partition: all-ones instance, all-zeros background,
    Stage 2 group-masking wrapper.
    """

    feature_count = int(assignment.max()) + 1
    evaluation_counter = {"count": 0}

    return {
        **setup,
        "X_test_shap": np.ones((len(setup["X_test_shap"]), feature_count)),
        "sequence_length": feature_count,
        "background": np.zeros((1, feature_count)),
        "predict": make_group_predict(
            setup,
            setup["X_test_shap"][sample_index],
            assignment,
            evaluation_counter
        ),
        "evaluation_counter": evaluation_counter,
    }


def run_partition(setup, sample_index, assignment, nsamples, seed, pad_parity):
    """
    One KernelSHAP pass over an arbitrary timestep partition
    (Stage 1 run_sample_stability procedure), parity-padded when
    pad_parity is set. Returns (feature SHAP values, run row).
    """

    explained = partition_setup(setup, sample_index, assignment)

    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if pad_parity:
            results, runs, _ = run_parity_padded(
                explained, sample_index, nsamples, [seed]
            )
        else:
            results, runs, _ = run_sample_stability(
                explained, sample_index,
                nsamples_list=[nsamples], seeds=[seed]
            )
            runs[0].update({
                "padded": False,
                "inert_shap": 0.0,
                "additivity_error_unpadded": runs[0]["additivity_error"],
            })

    return results[(nsamples, seed)], runs[0]


def expand_partition(values, assignment):
    """
    Feature SHAP values -> timestep vector, dividing each feature's
    value equally among its timesteps.
    """

    sizes = np.bincount(assignment)
    return np.asarray(values)[assignment] / sizes[assignment]



def score_importance(coarse_values, probe_values):
    return np.abs(coarse_values)


def probe_concentration(probe_values):
    """
    Per coarse group: largest |sub-group SHAP| / sum over its
    sub-groups, in [1/PROBE_SPLIT, 1]. All-zero groups count as
    fully diffuse.
    """

    sub = np.abs(probe_values).reshape(COARSE_GROUPS, PROBE_SPLIT)
    totals = sub.sum(axis=1)
    return np.divide(
        sub.max(axis=1), totals,
        out=np.full(COARSE_GROUPS, 1 / PROBE_SPLIT),
        where=totals > 0
    )


def score_importance_x_uncertainty(coarse_values, probe_values):
    uncertainty = (
        (1 - probe_concentration(probe_values)) / (1 - 1 / PROBE_SPLIT)
    )
    return np.abs(coarse_values) * uncertainty


def score_importance_x_concentration(coarse_values, probe_values):
    return np.abs(coarse_values) * probe_concentration(probe_values)


SCORERS = {
    "importance": score_importance,
    "importance_x_uncertainty": score_importance_x_uncertainty,
    "importance_x_concentration": score_importance_x_concentration,
}


def select_groups(scores, refine_k):
    """
    Indices of the refine_k highest-scoring coarse groups (ties go
    to the earlier group).
    """

    return np.sort(np.argsort(-scores, kind="stable")[:refine_k])



def explain_sample(
    setup, sample_index, seed, coarse_values, sequence_length, pad_parity
):
    """
    Probe (once per seed) and one refinement pass per
    strategy x refine_k. Returns {(strategy, k): (vector, row)}.
    """

    probe_values = None
    probe_row = None
    if PROBE_STRATEGIES.intersection(STRATEGIES):
        probe_values, probe_row = run_partition(
            setup, sample_index,
            contiguous_partition(sequence_length, COARSE_GROUPS * PROBE_SPLIT),
            PROBE_NSAMPLES, seed, pad_parity
        )

    outputs = {}
    for strategy in STRATEGIES:
        scores = SCORERS[strategy](coarse_values, probe_values)
        for refine_k in REFINE_KS:
            plan = budget_plan(strategy, refine_k, sequence_length)
            selected = select_groups(scores, refine_k)
            assignment = mixed_partition(sequence_length, selected)

            values, refine_row = run_partition(
                setup, sample_index, assignment, plan["refine_nsamples"], seed,
                pad_parity
            )

            coarse_evaluations = plan["coarse_evaluations"]
            probe_evaluations = (
                probe_row["model_evaluations"] if plan["probe_evaluations"] else 0
            )

            outputs[(strategy, refine_k)] = (
                expand_partition(values, assignment),
                {
                    "sample_index": sample_index,
                    "strategy": strategy,
                    "refine_k": refine_k,
                    "seed": seed,
                    "selected_groups": " ".join(map(str, selected)),
                    "coarse_evaluations": coarse_evaluations,
                    "probe_evaluations": probe_evaluations,
                    "refine_features": plan["refine_features"],
                    "refine_nsamples": plan["refine_nsamples"],
                    "refine_evaluations": refine_row["model_evaluations"],
                    "total_evaluations": (
                        coarse_evaluations + probe_evaluations
                        + refine_row["model_evaluations"]
                    ),
                    "refine_runtime_seconds": refine_row["runtime_seconds"],
                    "probe_runtime_seconds": (
                        probe_row["runtime_seconds"] if plan["probe_evaluations"] else 0.0
                    ),
                    "refine_additivity_error": refine_row["additivity_error"],
                    "refine_padded": refine_row["padded"],
                    "refine_inert_shap": refine_row["inert_shap"],
                    "refine_additivity_error_unpadded":
                        refine_row["additivity_error_unpadded"],
                    "probe_padded": (
                        probe_row["padded"] if plan["probe_evaluations"] else False
                    ),
                    "probe_inert_shap": (
                        probe_row["inert_shap"] if plan["probe_evaluations"] else 0.0
                    ),
                },
            )
    return outputs


def run_fine_grained(setup, sample_index, seeds, pad_parity):
    """
    Fine-grained (96-feature) baseline at the matched budget,
    parity-padded (96 -> 97 features) when pad_parity is set.
    """

    if pad_parity:
        return run_parity_padded(
            setup, sample_index, FINE_MATCHED_NSAMPLES, seeds
        )
    return run_sample_stability(
        setup, sample_index,
        nsamples_list=[FINE_MATCHED_NSAMPLES], seeds=seeds
    )



def main():

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the cost breakdown and a timing estimate, then exit."
    )
    parser.add_argument(
        "--pad-parity",
        action="store_true",
        help="Pad sampled passes with an even feature count to an odd "
             "count (see explanations/parity_padding.py)."
    )
    parser.add_argument(
        "--padded-reference",
        action="store_true",
        help="Score fidelity against the parity-padded fine-grained "
             "reference (explanations/build_padded_reference.py)."
    )
    args = parser.parse_args()
    padded_reference = args.padded_reference
    pad_parity = args.pad_parity
    files = output_files(pad_parity, padded_reference)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    with contextlib.redirect_stdout(io.StringIO()):
        setup = load_setup()
    sequence_length = setup["sequence_length"]

    samples, _, reference, _ = load_fine_grained()
    if padded_reference:
        if os.path.exists(PADDED_REFERENCE_FILE):
            reference = load_padded_reference()
        elif not args.dry_run:
            raise FileNotFoundError(
                f"{PADDED_REFERENCE_FILE} missing: run "
                "explanations/build_padded_reference.py first."
            )
    sample_indices = [int(i) for i in samples["sample_index"]]

    print("=" * 70)
    print("Stage 3 prototype v1: adaptive temporal refinement")
    print("=" * 70)
    print(
        f"Coarse: G={COARSE_GROUPS} | probe: {COARSE_GROUPS * PROBE_SPLIT} "
        f"sub-groups, nsamples={PROBE_NSAMPLES} | refine_k: {REFINE_KS}"
    )
    print(
        f"Total budget per explanation: {TOTAL_BUDGET} evaluations "
        f"(= fine-grained nsamples={FINE_MATCHED_NSAMPLES})"
    )
    print(f"Seeds: {SEEDS} | samples: {len(sample_indices)}")
    print(
        "Parity control: " + (
            "ON (sampled passes with even M padded to odd)" if pad_parity
            else "OFF (pre-fix, parity-confounded)"
        )
    )
    print(
        "Fidelity reference: " + (
            f"parity-padded fine-grained (97 features), seeds {NEW_SEEDS}"
            if padded_reference
            else f"original fine-grained (96 features, unpadded), seeds {NEW_SEEDS}"
        )
    )
    print()


    plans = pd.DataFrame([
        {"strategy": s, "refine_k": k, **budget_plan(s, k, sequence_length)}
        for s in STRATEGIES for k in REFINE_KS
    ])
    print("Cost breakdown per explanation (model evaluations):")
    print(plans.to_string(index=False))
    print()


    start = time.perf_counter()
    coarse_values, _ = run_partition(
        setup, STAGE1_SAMPLE_INDEX,
        contiguous_partition(sequence_length, COARSE_GROUPS),
        COARSE_NSAMPLES, SEEDS[0], pad_parity
    )
    coarse_seconds = time.perf_counter() - start

    start = time.perf_counter()
    explain_sample(
        setup, STAGE1_SAMPLE_INDEX, SEEDS[0], coarse_values, sequence_length,
        pad_parity
    )
    seed_seconds = time.perf_counter() - start

    start = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run_fine_grained(setup, STAGE1_SAMPLE_INDEX, [SEEDS[0]], pad_parity)
    fine_seconds = time.perf_counter() - start

    adaptive_runs = len(sample_indices) * (
        1 + len(SEEDS) * (1 + len(STRATEGIES) * len(REFINE_KS))
    )
    fine_runs = len(sample_indices) * len(SEEDS)
    estimated = len(sample_indices) * (
        coarse_seconds + len(SEEDS) * (seed_seconds + fine_seconds)
    )

    print(
        f"KernelSHAP passes: {adaptive_runs} adaptive "
        f"(coarse once per sample, probe + {len(STRATEGIES) * len(REFINE_KS)} "
        f"refinements per seed) + {fine_runs} fine-grained baseline "
        f"at nsamples={FINE_MATCHED_NSAMPLES}"
    )
    print(
        f"Timing probe: coarse {coarse_seconds:.2f} s, one seed of all "
        f"configurations {seed_seconds:.2f} s, fine-grained run {fine_seconds:.2f} s"
    )
    print(f"Estimated time: ~{estimated:.0f} s")
    print()

    if args.dry_run:
        print("Dry run: exiting before the full experiment.")
        return


    vectors = {}
    run_rows = []
    fine_rows = {}

    for position, sample_index in enumerate(sample_indices, start=1):
        print(f"Sample {position}/{len(sample_indices)} (index {sample_index})")

        coarse_values, _ = run_partition(
            setup, sample_index,
            contiguous_partition(sequence_length, COARSE_GROUPS),
            COARSE_NSAMPLES, SEEDS[0], pad_parity
        )

        for seed in SEEDS:
            for (strategy, refine_k), (vector, row) in explain_sample(
                setup, sample_index, seed, coarse_values, sequence_length,
                pad_parity
            ).items():
                vectors[(sample_index, strategy, refine_k, seed)] = vector
                run_rows.append(row)

        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fine_results, fine_runs_rows, fine_summary = run_fine_grained(
                setup, sample_index, SEEDS, pad_parity
            )
        for seed in SEEDS:
            vectors[(sample_index, "fine_grained", 0, seed)] = \
                fine_results[(FINE_MATCHED_NSAMPLES, seed)]
        fine_rows[sample_index] = {
            "total_evaluations": np.mean([r["model_evaluations"] for r in fine_runs_rows]),
            "runtime_seconds": np.mean([r["runtime_seconds"] for r in fine_runs_rows]),
            "max_abs_inert_shap": max(
                abs(r.get("inert_shap", 0.0)) for r in fine_runs_rows
            ),
            "max_additivity_error_unpadded": max(
                r.get("additivity_error_unpadded", r["additivity_error"])
                for r in fine_runs_rows
            ),
        }

    np.save(
        files["raw"],
        {
            f"sample_{i}_{strategy}_k{k}_seed_{seed}": v
            for (i, strategy, k, seed), v in vectors.items()
        },
        allow_pickle=True
    )
    run_df = pd.DataFrame(run_rows)
    run_df.to_csv(files["runs"], index=False)


    configurations = [(s, k) for s in STRATEGIES for k in REFINE_KS]
    configurations.append(("fine_grained", 0))

    rows = []
    for sample_index in sample_indices:
        for strategy, refine_k in configurations:
            runs = [vectors[(sample_index, strategy, refine_k, seed)] for seed in SEEDS]
            fidelity = pd.DataFrame([
                fidelity_metrics(v, reference[sample_index]) for v in runs
            ]).mean().to_dict()

            if strategy == "fine_grained":
                cost = fine_rows[sample_index]
                runtime = cost["runtime_seconds"]
                selection_agreement = np.nan
            else:
                sample_runs = run_df[
                    (run_df["sample_index"] == sample_index)
                    & (run_df["strategy"] == strategy)
                    & (run_df["refine_k"] == refine_k)
                ]
                cost = {"total_evaluations": sample_runs["total_evaluations"].mean()}
                runtime = (
                    sample_runs["refine_runtime_seconds"]
                    + sample_runs["probe_runtime_seconds"]
                ).mean()
                selection_agreement = (
                    sample_runs["selected_groups"].value_counts().iloc[0]
                    / len(sample_runs)
                )

            rows.append({
                "sample_index": sample_index,
                "method": strategy,
                "refine_k": refine_k,
                "total_evaluations": cost["total_evaluations"],
                "runtime_seconds": runtime,
                **fidelity,
                "stability_spearman":
                    pairwise_metrics(np.vstack(runs))["mean_pairwise_spearman"],
                "selection_agreement": selection_agreement,
            })

    stage2 = pd.read_csv(STAGE2_SAMPLES_FILE)
    stage2 = stage2[stage2["matched_group_count"] == COARSE_GROUPS]
    stage2_grouped_raw = np.load(STAGE2_GROUPED_RAW_FILE, allow_pickle=True).item()
    stage2_fine_raw = np.load(STAGE2_FINE_RAW_FILE, allow_pickle=True).item()
    for _, row in stage2.iterrows():
        sample_index = int(row["sample_index"])
        if row["method"] == "grouped":
            method = f"stage2_fixed_G{COARSE_GROUPS}"
            runs = [
                expand_to_timesteps(
                    stage2_grouped_raw[
                        f"sample_{sample_index}_groups_{COARSE_GROUPS}_"
                        f"nsamples_5000_seed_{seed}"
                    ],
                    COARSE_GROUPS, sequence_length
                )
                for seed in SEEDS
            ]
        else:
            method = f"stage2_fine_grained_n{int(row['nsamples'])}_prefix"
            runs = [
                stage2_fine_raw[
                    f"sample_{sample_index}_nsamples_{int(row['nsamples'])}_seed_{seed}"
                ]
                for seed in SEEDS
            ]
        fidelity = pd.DataFrame([
            fidelity_metrics(v, reference[sample_index]) for v in runs
        ]).mean().to_dict()
        rows.append({
            "sample_index": sample_index,
            "method": method,
            "refine_k": 0,
            "total_evaluations": row["model_evaluations"],
            "runtime_seconds": row["runtime_seconds"],
            **fidelity,
            "stability_spearman": row["stability_spearman"],
            "selection_agreement": np.nan,
        })

    samples_df = pd.DataFrame(rows)
    samples_df.to_csv(files["samples"], index=False)

    table = (
        samples_df
        .groupby(["method", "refine_k"], sort=False)
        .agg(
            total_evaluations=("total_evaluations", "mean"),
            runtime_seconds=("runtime_seconds", "mean"),
            fidelity_spearman=("fidelity_spearman", "mean"),
            fidelity_spearman_std=("fidelity_spearman", "std"),
            fidelity_top10_overlap=("fidelity_top10_overlap", "mean"),
            fidelity_rmse=("fidelity_rmse", "mean"),
            stability_spearman=("stability_spearman", "mean"),
            selection_agreement=("selection_agreement", "mean"),
        )
        .reset_index()
    )
    table.to_csv(files["table"], index=False)


    def paired(label, method_a, k_a, method_b, k_b):
        a = samples_df[(samples_df["method"] == method_a) & (samples_df["refine_k"] == k_a)]
        b = samples_df[(samples_df["method"] == method_b) & (samples_df["refine_k"] == k_b)]
        a = a.set_index("sample_index").loc[sample_indices]
        b = b.set_index("sample_index").loc[sample_indices]
        out = []
        for metric in ["fidelity_spearman", "fidelity_top10_overlap"]:
            difference = a[metric] - b[metric]
            nonzero = difference[difference != 0]
            out.append({
                "comparison": label,
                "metric": metric,
                "mean_difference": difference.mean(),
                "first_better_fraction": (difference > 0).mean(),
                "wilcoxon_p": wilcoxon(nonzero).pvalue if len(nonzero) else np.nan,
            })
        return out

    paired_rows = []
    for k in REFINE_KS:
        for first, second in [
            ("importance_x_uncertainty", "importance"),
            ("importance_x_concentration", "importance"),
            ("importance_x_concentration", "importance_x_uncertainty"),
        ]:
            paired_rows += paired(
                f"{first} k={k} - {second} k={k}", first, k, second, k
            )
    for strategy in STRATEGIES:
        for k in REFINE_KS:
            paired_rows += paired(
                f"{strategy} k={k} - fine n={FINE_MATCHED_NSAMPLES}",
                strategy, k, "fine_grained", 0
            )
    paired_df = pd.DataFrame(paired_rows)
    paired_df.to_csv(files["paired"], index=False)

    print()
    print("=" * 70)
    print(f"ADAPTIVE v1 vs BASELINES (mean over {len(sample_indices)} samples)")
    print("=" * 70)
    print()
    with pd.option_context("display.width", 250):
        print(table.round(4).to_string(index=False))
        print()
        print("Paired per-sample comparisons:")
        print(paired_df.round(4).to_string(index=False))

    print()
    print(
        f"Fidelity vs {'parity-padded ' if padded_reference else ''}"
        f"fine-grained mean over seeds {NEW_SEEDS} at nsamples=5000; "
        "tie-aware top-10 overlap. Stability: mean pairwise Spearman of the "
        f"96-length vectors across seeds {SEEDS} (stage2_fixed_G8: over 8 features)."
    )
    print(
        "selection_agreement: fraction of seeds choosing the most common set "
        "of refined groups."
    )

    if pad_parity:
        padded = run_df[run_df["refine_padded"]]
        print()
        print("Parity padding diagnostics (inert feature should be ~0):")
        print(
            f"  refinement passes padded: {len(padded)}/{len(run_df)}, "
            f"max |inert SHAP| {padded['refine_inert_shap'].abs().max():.2e}, "
            f"max additivity error without inert "
            f"{run_df['refine_additivity_error_unpadded'].max():.2e}"
        )
        print(
            f"  probe passes padded: {run_df['probe_padded'].sum()} run rows, "
            f"max |inert SHAP| {run_df['probe_inert_shap'].abs().max():.2e}"
        )
        print(
            "  fine-grained baseline: max |inert SHAP| "
            f"{max(r['max_abs_inert_shap'] for r in fine_rows.values()):.2e}, "
            "max additivity error without inert "
            f"{max(r['max_additivity_error_unpadded'] for r in fine_rows.values()):.2e}"
        )

        if os.path.exists(PREFIX_RAW_FILE):
            prefix_raw = np.load(PREFIX_RAW_FILE, allow_pickle=True).item()
            prefix_rows = []
            for strategy, refine_k in configurations:
                for sample_index in sample_indices:
                    runs = [
                        prefix_raw[f"sample_{sample_index}_{strategy}_k{refine_k}_seed_{seed}"]
                        for seed in SEEDS
                    ]
                    prefix_rows.append({
                        "method": strategy,
                        "refine_k": refine_k,
                        **pd.DataFrame([
                            fidelity_metrics(v, reference[sample_index]) for v in runs
                        ]).mean().to_dict(),
                        "stability_spearman": pairwise_metrics(
                            np.vstack(runs)
                        )["mean_pairwise_spearman"],
                    })
            prefix = (
                pd.DataFrame(prefix_rows)
                .groupby(["method", "refine_k"], sort=False)
                .mean()
                .reset_index()
            )
            comparison = table.merge(
                prefix, on=["method", "refine_k"], suffixes=("", "_prefix")
            )[[
                "method", "refine_k",
                "fidelity_spearman_prefix", "fidelity_spearman",
                "fidelity_top10_overlap_prefix", "fidelity_top10_overlap",
                "stability_spearman_prefix", "stability_spearman",
            ]]
            print()
            print(
                "Pre-fix (parity-confounded) vs parity-controlled, both "
                "scored against the same reference:"
            )
            with pd.option_context("display.width", 250):
                print(comparison.round(4).to_string(index=False))

    print()
    print("Saved:")
    for path in [
        files["raw"], files["runs"], files["samples"],
        files["table"], files["paired"],
    ]:
        print(f"  {path}")

    print()
    print("Experiment completed successfully.")


if __name__ == "__main__":
    main()
