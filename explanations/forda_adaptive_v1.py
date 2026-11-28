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
from explanations.kernelshap_adaptive_v1 import (
    contiguous_partition,
    expand_partition,
    partition_setup,
    run_partition,
)
from explanations.parity_padding import needs_padding, run_parity_padded
from explanations.faithfulness import faithfulness
from explanations.forda_block_convergence import (
    RAW_OUTPUT_FILE as BLOCK_RAW_FILE,
    RUNS_OUTPUT_FILE as BLOCK_RUNS_FILE,
    FAITHFULNESS_FRACTIONS,
)
from explanations.forda_fine_grained_convergence import (
    DATASET,
    PREDICT_BATCH_SIZE,
    SEEDS,
    select_samples,
)



BLOCK_SIZE = 25                 # coarse: 20 blocks
SUB_BLOCK_SIZE = 5              # refinement: 5 sub-blocks per block
COARSE_NSAMPLES = 500           # reused from forda_block_convergence

PROBE_SPLIT = 3                 # probe sub-blocks per block (9/8/8)
PROBE_NSAMPLES = 500

REFINE_KS = [2, 4, 6]
REFINE_COALITIONS_PER_FEATURE = 25   # = coarse pass: 500 / 20
BUDGET_MULTIPLIERS = [1, 4, 16]

STRATEGIES = ["importance", "importance_x_concentration"]
PROBE_STRATEGIES = {"importance_x_concentration"}

BASELINES = {"uniform_block25": BLOCK_SIZE, "uniform_block5": SUB_BLOCK_SIZE}
METHODS = [f"adaptive_{s}" for s in STRATEGIES] + list(BASELINES)

REFERENCE_BLOCK_SIZE = 10
REFERENCE_NSAMPLES = 100000
REFERENCE_SEEDS = SEEDS         # old reference: 42-44, forda_block_convergence
FRESH_REFERENCE_SEEDS = [1042, 1043, 1044]   # unused by any other pass

FIDELITY_RESOLUTIONS = [10, 50]
FAITHFULNESS_SEGMENT_SIZES = [5, 10]

PASS_OVERHEAD = 2

PREFIX = os.path.join(OUTPUT_DIR, "forda_adaptive_v1")
OUTPUT_FILES = {
    name: PREFIX + suffix
    for name, suffix in [
        ("raw", ".npy"),
        ("runs", "_runs.csv"),
        ("samples", "_samples.csv"),
        ("faithfulness", "_faithfulness.csv"),
        ("table", "_table.csv"),
        ("paired", "_paired.csv"),
        ("seed_leakage", "_seed_leakage.csv"),
    ]
}
INDEPENDENCE_FILE = PREFIX + "_seed_independence_aligned.csv"
INDEPENDENCE_EARLY_DRAWS = 200
REFERENCE_FILES = {
    "raw": PREFIX + "_reference.npy",
    "runs": PREFIX + "_reference_runs.csv",
    "agreement": PREFIX + "_reference_agreement.csv",
}



def mixed_partition(sequence_length, refined_blocks):
    """
    Timestep -> feature index: refined 25-timestep blocks split
    into 5-timestep sub-blocks, the others stay single blocks.
    (v1's mixed_partition with sub-blocks instead of timesteps.)
    """

    coarse = contiguous_partition(sequence_length, sequence_length // BLOCK_SIZE)

    assignment = np.empty(sequence_length, dtype=int)
    next_feature = 0
    for block in range(sequence_length // BLOCK_SIZE):
        members = np.flatnonzero(coarse == block)
        if block in refined_blocks:
            assignment[members] = next_feature + np.arange(len(members)) // SUB_BLOCK_SIZE
            next_feature += len(members) // SUB_BLOCK_SIZE
        else:
            assignment[members] = next_feature
            next_feature += 1
    return assignment


def probe_partition(sequence_length):
    """
    Every block split into PROBE_SPLIT contiguous sub-blocks
    (9/8/8 timesteps); feature = block x PROBE_SPLIT + sub-block.
    """

    offset = np.arange(sequence_length) % BLOCK_SIZE
    block = np.arange(sequence_length) // BLOCK_SIZE
    return block * PROBE_SPLIT + offset * PROBE_SPLIT // BLOCK_SIZE


def pass_cost(nsamples):
    return nsamples * BACKGROUND_SIZE + PASS_OVERHEAD


def nsamples_for(evaluations):
    return (evaluations - PASS_OVERHEAD) // BACKGROUND_SIZE


def budget_plan(refine_k, multiplier, sequence_length, coarse_evaluations):
    """
    Planned passes for every method at one (refine_k, multiplier);
    all methods share the total of importance_x_concentration.
    """

    blocks = sequence_length // BLOCK_SIZE
    split = BLOCK_SIZE // SUB_BLOCK_SIZE
    refine_features = blocks - refine_k + split * refine_k
    probe_features = blocks * PROBE_SPLIT

    probe = pass_cost(PROBE_NSAMPLES)
    concentration_nsamples = (
        REFINE_COALITIONS_PER_FEATURE * multiplier * refine_features
    )
    total = coarse_evaluations + probe + pass_cost(concentration_nsamples)

    def row(method, passes):
        return {
            "refine_k": refine_k,
            "multiplier": multiplier,
            "method": method,
            "passes": " + ".join(
                f"{name}[M={m}{'+1' if needs_padding(m, n) else ''}, n={n}]"
                for name, m, n in passes
            ),
            "total_evaluations": sum(
                coarse_evaluations if name == "coarse" else pass_cost(n)
                for name, _, n in passes
            ),
            "pass_nsamples": passes[-1][2],
        }

    baseline_nsamples = nsamples_for(total)
    return [
        row("adaptive_importance", [
            ("coarse", blocks, COARSE_NSAMPLES),
            ("refine", refine_features, nsamples_for(total - coarse_evaluations)),
        ]),
        row("adaptive_importance_x_concentration", [
            ("coarse", blocks, COARSE_NSAMPLES),
            ("probe", probe_features, PROBE_NSAMPLES),
            ("refine", refine_features, concentration_nsamples),
        ]),
        row("uniform_block25", [("single", blocks, baseline_nsamples)]),
        row("uniform_block5", [
            ("single", sequence_length // SUB_BLOCK_SIZE, baseline_nsamples)
        ]),
    ]


def plan_nsamples(plans, method, refine_k, multiplier):
    return int(next(
        p["pass_nsamples"] for p in plans
        if p["method"] == method and p["refine_k"] == refine_k
        and p["multiplier"] == multiplier
    ))



def to_resolution(timestep_values, segment_size):
    """
    Sum a timestep vector into contiguous segments.
    """

    return np.asarray(timestep_values).reshape(-1, segment_size).sum(axis=1)


def expand_blocks(values, block_size):
    """
    Values of equal contiguous blocks -> timestep vector (equal split).
    """

    return np.repeat(np.asarray(values) / block_size, block_size)



def probe_concentration(probe_values, blocks):
    """
    Per block: largest |sub-block SHAP| / sum over its PROBE_SPLIT
    sub-blocks, in [1/PROBE_SPLIT, 1]; all-zero blocks count as
    fully diffuse.
    """

    sub = np.abs(np.asarray(probe_values)).reshape(blocks, PROBE_SPLIT)
    totals = sub.sum(axis=1)
    return np.divide(
        sub.max(axis=1), totals,
        out=np.full(blocks, 1 / PROBE_SPLIT),
        where=totals > 0
    )


def select_blocks(scores, refine_k):
    """
    refine_k highest scores (ties -> earlier block).
    """

    return np.sort(np.argsort(-np.asarray(scores), kind="stable")[:refine_k])



def explain_seed(setup, sample_index, seed, coarse_values, coarse_evaluations, plans):
    """
    Probe, adaptive refinements and baselines for one seed at every
    (refine_k, multiplier).
    Returns ({(method, k, multiplier): timestep vector}, [run rows]).
    """

    sequence_length = setup["sequence_length"]
    blocks = sequence_length // BLOCK_SIZE
    importance = np.abs(coarse_values)

    probe_values, probe_row = run_partition(
        setup, sample_index, probe_partition(sequence_length),
        PROBE_NSAMPLES, seed, True
    )
    concentration = probe_concentration(probe_values, blocks)
    scores = {
        "importance": importance,
        "importance_x_concentration": importance * concentration,
    }

    vectors = {}
    rows = []

    def pass_fields(row):
        return {
            "pass_evaluations": row["model_evaluations"],
            "runtime_seconds": row["runtime_seconds"],
            "nonzero_features": row["nonzero_features"],
            "padded": row["padded"],
            "inert_shap": row["inert_shap"],
            "additivity_error_unpadded": row["additivity_error_unpadded"],
        }

    for refine_k in REFINE_KS:
        selections = {s: select_blocks(scores[s], refine_k) for s in STRATEGIES}
        importance_top = set(select_blocks(importance, refine_k))

        for multiplier in BUDGET_MULTIPLIERS:
            base = {
                "sample_index": sample_index, "seed": seed,
                "refine_k": refine_k, "multiplier": multiplier,
            }

            for strategy in STRATEGIES:
                method = f"adaptive_{strategy}"
                selected = selections[strategy]
                assignment = mixed_partition(sequence_length, selected)
                nsamples = plan_nsamples(plans, method, refine_k, multiplier)
                values, row = run_partition(
                    setup, sample_index, assignment, nsamples, seed, True
                )
                vectors[(method, refine_k, multiplier)] = expand_partition(
                    values, assignment
                )

                uses_probe = strategy in PROBE_STRATEGIES
                probe_evaluations = probe_row["model_evaluations"] if uses_probe else 0
                fields = pass_fields(row)
                if uses_probe:
                    fields["runtime_seconds"] += probe_row["runtime_seconds"]
                rows.append({
                    **base,
                    "method": method,
                    "selected_blocks": " ".join(map(str, selected)),
                    "same_selection_as_importance": bool(
                        np.array_equal(selected, selections["importance"])
                    ),
                    "blocks_outside_importance_top_k": len(
                        set(selected) - importance_top
                    ),
                    "selected_concentration": (
                        float(np.mean(concentration[selected])) if uses_probe else np.nan
                    ),
                    "features": int(assignment.max()) + 1,
                    "nsamples": nsamples,
                    "coarse_evaluations": coarse_evaluations,
                    "probe_evaluations": probe_evaluations,
                    "total_evaluations": (
                        coarse_evaluations + probe_evaluations + row["model_evaluations"]
                    ),
                    **fields,
                    "probe_padded": probe_row["padded"] if uses_probe else False,
                    "probe_inert_shap": probe_row["inert_shap"] if uses_probe else 0.0,
                })

            for method, segment_size in BASELINES.items():
                nsamples = plan_nsamples(plans, method, refine_k, multiplier)
                assignment = contiguous_partition(
                    sequence_length, sequence_length // segment_size
                )
                values, row = run_partition(
                    setup, sample_index, assignment, nsamples, seed, True
                )
                vectors[(method, refine_k, multiplier)] = expand_partition(
                    values, assignment
                )
                rows.append({
                    **base,
                    "method": method,
                    "features": int(assignment.max()) + 1,
                    "nsamples": nsamples,
                    "coarse_evaluations": 0,
                    "probe_evaluations": 0,
                    "total_evaluations": row["model_evaluations"],
                    **pass_fields(row),
                })

    return vectors, rows



def load_reused(sample_indices):
    """
    Coarse passes (block 25, nsamples 500) with their measured
    costs, and the 10-block reference per seed (timestep vectors),
    from forda_block_convergence.
    """

    raw = np.load(BLOCK_RAW_FILE, allow_pickle=True).item()
    runs = pd.read_csv(BLOCK_RUNS_FILE)

    coarse = {}
    coarse_costs = {}
    reference_by_seed = {}
    for sample_index in sample_indices:
        for seed in SEEDS:
            coarse[(sample_index, seed)] = raw[
                f"sample_{sample_index}_block_{BLOCK_SIZE}_"
                f"nsamples_{COARSE_NSAMPLES}_seed_{seed}"
            ]
            coarse_costs[(sample_index, seed)] = int(runs[
                (runs["block_size"] == BLOCK_SIZE)
                & (runs["nsamples"] == COARSE_NSAMPLES)
                & (runs["sample_index"] == sample_index)
                & (runs["seed"] == seed)
            ]["model_evaluations"].iloc[0])
        for seed in REFERENCE_SEEDS:
            reference_by_seed[(sample_index, seed)] = expand_blocks(
                raw[
                    f"sample_{sample_index}_block_{REFERENCE_BLOCK_SIZE}_"
                    f"nsamples_{REFERENCE_NSAMPLES}_seed_{seed}"
                ],
                REFERENCE_BLOCK_SIZE
            )
    reference = {
        i: np.mean([reference_by_seed[(i, s)] for s in REFERENCE_SEEDS], axis=0)
        for i in sample_indices
    }
    return coarse, coarse_costs, reference, reference_by_seed


def load_fresh_reference(sample_indices):
    """
    Fresh-seed 10-block reference (mean over FRESH_REFERENCE_SEEDS,
    timestep vector) and its measured cost per sample.
    """

    raw = np.load(REFERENCE_FILES["raw"], allow_pickle=True).item()
    runs = pd.read_csv(REFERENCE_FILES["runs"])
    reference = {
        i: expand_blocks(
            np.mean([raw[f"sample_{i}_seed_{s}"] for s in FRESH_REFERENCE_SEEDS], axis=0),
            REFERENCE_BLOCK_SIZE
        )
        for i in sample_indices
    }
    costs = runs.groupby("sample_index")["model_evaluations"].sum().to_dict()
    return reference, costs


def build_reference(setup, sample_indices, old_reference):
    """
    10-block KernelSHAP at REFERENCE_NSAMPLES with the fresh seeds,
    through the same path as forda_block_convergence.run_blocks.
    """

    sequence_length = setup["sequence_length"]
    assignment = contiguous_partition(
        sequence_length, sequence_length // REFERENCE_BLOCK_SIZE
    )
    raw = {}
    run_rows = []
    agreement_rows = []
    for sample_index in sample_indices:
        explained = partition_setup(setup, sample_index, assignment)
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            results, runs, summary = run_parity_padded(
                explained, sample_index, REFERENCE_NSAMPLES, FRESH_REFERENCE_SEEDS
            )
        for row in runs:
            raw[f"sample_{sample_index}_seed_{row['seed']}"] = \
                results[(REFERENCE_NSAMPLES, row["seed"])]
            run_rows.append(row)

        fresh = np.mean(
            [results[(REFERENCE_NSAMPLES, s)] for s in FRESH_REFERENCE_SEEDS], axis=0
        )
        old = to_resolution(old_reference[sample_index], REFERENCE_BLOCK_SIZE)
        agreement_rows.append({
            "sample_index": sample_index,
            "fresh_seed_stability": summary[0]["mean_pairwise_spearman"],
            "min_nonzero_features": min(r["nonzero_features"] for r in runs),
            "max_abs_inert_shap": max(abs(r["inert_shap"]) for r in runs),
            **{
                f"{name}_fresh_vs_old": value
                for name, value in fidelity_metrics(fresh, old).items()
            },
        })
        print(f"  sample {sample_index} done")

    np.save(REFERENCE_FILES["raw"], raw, allow_pickle=True)
    pd.DataFrame(run_rows).to_csv(REFERENCE_FILES["runs"], index=False)
    agreement = pd.DataFrame(agreement_rows)
    agreement.to_csv(REFERENCE_FILES["agreement"], index=False)

    print()
    print(
        f"Fresh-seed reference (seeds {FRESH_REFERENCE_SEEDS}) vs old "
        f"(seeds {REFERENCE_SEEDS}), both 10-block at nsamples={REFERENCE_NSAMPLES}:"
    )
    with pd.option_context("display.width", 250):
        print(agreement.round(4).to_string(index=False))
    print()
    print("Saved:")
    for path in REFERENCE_FILES.values():
        print(f"  {path}")



def record_coalitions(setup, sample_index, assignment, nsamples, seed):
    """
    Run one parity-padded pass exactly as run_partition does and
    return its evaluated coalitions as boolean feature masks
    (inert column dropped), in evaluation order, without the
    empty / full rows.
    """

    explained = partition_setup(setup, sample_index, assignment)
    feature_count = explained["sequence_length"]
    predict = explained["predict"]
    recorded = []

    def recording_predict(masks):
        masks = np.atleast_2d(np.asarray(masks))
        recorded.append(masks[:, :feature_count] > 0.5)
        return predict(masks)

    explained["predict"] = recording_predict
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run_parity_padded(explained, sample_index, nsamples, [seed])

    masks = np.vstack(recorded)
    return masks[masks.any(axis=1) & ~masks.all(axis=1)]


def deterministic_prefix(masks_by_seed):
    """
    Length of the leading coalitions shared by every seed: shap
    enumerates whole subset sizes first (seed-independent) and only
    then samples. Everything after the prefix is seed-dependent.
    """

    seeds = list(masks_by_seed)
    prefix = min(len(m) for m in masks_by_seed.values())
    for a in seeds:
        for b in seeds:
            if a < b:
                n = min(len(masks_by_seed[a]), len(masks_by_seed[b]))
                differs = np.flatnonzero(
                    (masks_by_seed[a][:n] != masks_by_seed[b][:n]).any(axis=1)
                )
                prefix = min(prefix, int(differs[0]) if len(differs) else n)
    return prefix


def compare_coalitions(a, b, early=INDEPENDENCE_EARLY_DRAWS):
    """
    Two sampled (random-section) coalition sequences in timestep
    space, aligned from their first random draw: mean fraction of
    timesteps on which the masks agree, and correlation of the
    coalition sizes, over the common length and over the first
    `early` draws (where a shared uniform stream would line up
    best, before duplicate draws shift the alignment).
    """

    n = min(len(a), len(b))
    sizes_a, sizes_b = a[:n].mean(axis=1), b[:n].mean(axis=1)
    m = min(n, early)
    return {
        "positions": n,
        "timestep_agreement": float((a[:n] == b[:n]).mean()),
        "size_correlation": float(np.corrcoef(sizes_a, sizes_b)[0, 1]),
        "size_correlation_early": float(np.corrcoef(sizes_a[:m], sizes_b[:m])[0, 1]),
    }


def independence_passes(sequence_length, coarse_values, plans):
    """
    Every pass type of the experiment as (label, assignment,
    nsamples). Sampled coalitions in feature space depend on
    (M, nsamples, seed) only, not on the explained sample;
    refinement partitions use the importance selection (the
    concentration strategy's partition has the same M).
    """

    passes = [
        ("coarse", contiguous_partition(sequence_length, sequence_length // BLOCK_SIZE),
         COARSE_NSAMPLES),
        ("probe", probe_partition(sequence_length), PROBE_NSAMPLES),
    ]
    for refine_k in REFINE_KS:
        refined = mixed_partition(
            sequence_length, select_blocks(np.abs(coarse_values), refine_k)
        )
        for multiplier in BUDGET_MULTIPLIERS:
            for method in METHODS:
                assignment = (
                    refined if method.startswith("adaptive_")
                    else contiguous_partition(
                        sequence_length, sequence_length // BASELINES[method]
                    )
                )
                passes.append((
                    f"{method} k={refine_k} x{multiplier}", assignment,
                    plan_nsamples(plans, method, refine_k, multiplier),
                ))
    return passes


def random_sections(setup, sample_index, assignments, nsamples):
    """
    Record one pass per seed, strip the shared deterministic prefix
    and map the random sections to timestep masks.
    Returns ({seed: timestep masks}, prefix length, total rows).
    """

    masks = {
        seed: record_coalitions(setup, sample_index, assignments[seed], nsamples, seed)
        for seed in assignments
    }
    prefix = deterministic_prefix(masks)
    sections = {
        seed: m[prefix:][:, assignments[seed]] for seed, m in masks.items()
    }
    return sections, prefix, min(len(m) for m in masks.values())


def check_independence(setup, sample_index, coarse, plans):
    sequence_length = setup["sequence_length"]
    reference_assignment = contiguous_partition(
        sequence_length, sequence_length // REFERENCE_BLOCK_SIZE
    )

    print("Recording reference coalitions ...")
    reference, reference_prefix, reference_rows = random_sections(
        setup, sample_index, {s: reference_assignment for s in REFERENCE_SEEDS},
        REFERENCE_NSAMPLES
    )
    print(
        f"  reference: {reference_rows} coalitions, deterministic prefix "
        f"{reference_prefix}"
    )

    passes_by_seed = {
        seed: independence_passes(sequence_length, coarse[(sample_index, seed)], plans)
        for seed in SEEDS
    }

    rows = []
    for position, (label, _, nsamples) in enumerate(passes_by_seed[SEEDS[0]]):
        sections, prefix, total = random_sections(
            setup, sample_index,
            {s: passes_by_seed[s][position][1] for s in SEEDS}, nsamples
        )
        base = {"pass": label, "nsamples": nsamples, "coalitions": total,
                "deterministic_prefix": prefix}
        if min(len(m) for m in sections.values()) < 2:
            rows.append({**base, "same_seed": np.nan})
            continue
        for seed in SEEDS:
            for reference_seed in REFERENCE_SEEDS:
                rows.append({
                    **base, "seed": seed, "reference_seed": reference_seed,
                    "same_seed": seed == reference_seed,
                    **compare_coalitions(sections[seed], reference[reference_seed]),
                })
    print(f"  {len(passes_by_seed[SEEDS[0]])} pass types done")

    for i, a in enumerate(REFERENCE_SEEDS):
        for b in REFERENCE_SEEDS[i + 1:]:
            rows.append({
                "pass": "reference (control)", "nsamples": REFERENCE_NSAMPLES,
                "coalitions": reference_rows, "deterministic_prefix": reference_prefix,
                "seed": a, "reference_seed": b, "same_seed": False,
                **compare_coalitions(reference[a], reference[b]),
            })

    df = pd.DataFrame(rows)
    df.to_csv(INDEPENDENCE_FILE, index=False)

    metrics = ["timestep_agreement", "size_correlation", "size_correlation_early"]
    compared = df[(df["pass"] != "reference (control)") & df["same_seed"].notna()]
    summary = (
        compared.groupby(["pass", "same_seed"], sort=False)[metrics]
        .mean()
        .unstack("same_seed")
    )
    summary.columns = [
        f"{metric}_{'same' if same else 'diff'}" for metric, same in summary.columns
    ]
    for metric in metrics:
        summary[f"{metric}_delta"] = summary[f"{metric}_same"] - summary[f"{metric}_diff"]
    summary = summary.join(
        df.groupby("pass", sort=False)[["coalitions", "deterministic_prefix"]].first()
    )

    spread = (
        compared[~compared["same_seed"].astype(bool)]
        .groupby("pass", sort=False)[metrics].std()
    )

    print()
    print("Seed independence, random sections aligned from their first draw")
    print("(same = explanation seed equals reference seed):")
    with pd.option_context("display.width", 300, "display.max_columns", 20):
        print(summary.round(4).to_string())
        print()
        print("Largest |delta| over pass types, and typical SD among different-seed pairs:")
        for metric in metrics:
            print(
                f"  {metric}: max |delta| {summary[f'{metric}_delta'].abs().max():.4f}, "
                f"median different-seed SD {spread[metric].median():.4f}"
            )
        print()
        print("Same-game control (reference seed vs reference seed):")
        print(df[df["pass"] == "reference (control)"].round(4).to_string(index=False))
        skipped = df[df["same_seed"].isna()]
        if len(skipped):
            print()
            print("Pass types with no random section (fully deterministic):")
            print(skipped[["pass", "nsamples", "coalitions"]].to_string(index=False))
    print(f"\nSaved: {INDEPENDENCE_FILE}")




def main():

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the cost breakdown and a timing estimate, then exit."
    )
    parser.add_argument(
        "--build-reference",
        action="store_true",
        help="Build only the fresh-seed 10-block reference."
    )
    parser.add_argument(
        "--check-independence",
        action="store_true",
        help="Run only the coalition-level seed-independence check."
    )
    args = parser.parse_args()

    if args.check_independence and os.path.exists(INDEPENDENCE_FILE):
        raise FileExistsError(f"Refusing to overwrite: {INDEPENDENCE_FILE}")
    if args.build_reference and any(os.path.exists(p) for p in REFERENCE_FILES.values()):
        raise FileExistsError(f"Refusing to overwrite: {REFERENCE_FILES}")
    existing = [p for p in OUTPUT_FILES.values() if os.path.exists(p)]
    if existing and not (args.dry_run or args.check_independence or args.build_reference):
        raise FileExistsError(f"Refusing to overwrite: {existing}")

    with contextlib.redirect_stdout(io.StringIO()):
        setup = load_setup(DATASET, predict_batch_size=PREDICT_BATCH_SIZE)
    sequence_length = setup["sequence_length"]
    blocks = sequence_length // BLOCK_SIZE

    samples = select_samples(setup)
    sample_indices = [int(i) for i in samples["sample_index"]]
    coarse, coarse_costs, old_reference, reference_by_seed = load_reused(sample_indices)

    if args.build_reference:
        build_reference(setup, sample_indices, old_reference)
        return
    have_reference = os.path.exists(REFERENCE_FILES["raw"])
    if not have_reference and not args.dry_run:
        raise FileNotFoundError(
            f"{REFERENCE_FILES['raw']} missing: run with --build-reference first."
        )
    reference, reference_costs = (
        load_fresh_reference(sample_indices) if have_reference else ({}, {})
    )

    coarse_evaluations = max(coarse_costs.values())
    plans = [
        row
        for k in REFINE_KS
        for multiplier in BUDGET_MULTIPLIERS
        for row in budget_plan(k, multiplier, sequence_length, coarse_evaluations)
    ]
    plans_df = pd.DataFrame(plans)

    if args.check_independence:
        check_independence(setup, sample_indices[0], coarse, plans)
        return

    print("=" * 70)
    print(f"{DATASET}: adaptive refinement v1 (25-step blocks -> 5-step sub-blocks)")
    print("=" * 70)
    print(f"Samples: {sample_indices} | seeds: {SEEDS}")
    print(
        f"Coarse: {blocks} blocks x {BLOCK_SIZE}, nsamples={COARSE_NSAMPLES} "
        f"(reused, measured {sorted(set(coarse_costs.values()))} evaluations)"
    )
    print(
        f"Probe: all {blocks} blocks x {PROBE_SPLIT} sub-blocks (9/8/8), "
        f"nsamples={PROBE_NSAMPLES}"
    )
    print(
        f"Refinement: k={REFINE_KS}, {REFINE_COALITIONS_PER_FEATURE} x "
        f"{BUDGET_MULTIPLIERS} coalitions per feature for importance_x_concentration; "
        "the others matched to its total"
    )
    print(
        f"Reference: block {REFERENCE_BLOCK_SIZE}, nsamples={REFERENCE_NSAMPLES}, "
        f"mean over fresh seeds {FRESH_REFERENCE_SEEDS} "
        + ("(built)" if have_reference else "(NOT BUILT YET: --build-reference)")
    )
    print(
        f"Seed-leakage diagnostic: explanations vs old single-seed references "
        f"{REFERENCE_SEEDS}, same vs other seed"
    )
    print()
    print("Cost breakdown per explanation (model evaluations; M+1 = parity-padded):")
    with pd.option_context("display.width", 250, "display.max_colwidth", 120):
        print(plans_df.drop(columns=["pass_nsamples"]).to_string(index=False))
    print()
    per_budget = plans_df.groupby(["refine_k", "multiplier"])["total_evaluations"].agg(
        ["min", "max"]
    )
    print("Budget match per (k, multiplier) (min / max total over methods):")
    print(per_budget.to_string())
    print()


    probe_index = sample_indices[0]
    start = time.perf_counter()
    _, rows = explain_seed(
        setup, probe_index, SEEDS[0], coarse[(probe_index, SEEDS[0])],
        coarse_costs[(probe_index, SEEDS[0])], plans
    )
    seed_seconds = time.perf_counter() - start

    measured = pd.DataFrame(rows)[
        ["method", "refine_k", "multiplier", "total_evaluations", "runtime_seconds"]
    ].merge(
        plans_df[["method", "refine_k", "multiplier", "total_evaluations"]],
        on=["method", "refine_k", "multiplier"], suffixes=("_measured", "_planned")
    )
    mismatched = measured[
        measured["total_evaluations_measured"] != measured["total_evaluations_planned"]
    ]
    print(
        f"Timing probe (sample {probe_index}, seed {SEEDS[0]}): {len(measured)} "
        f"configurations, {len(mismatched)} with measured != planned evaluations; "
        f"{seed_seconds:.1f} s for all of them"
    )
    if len(mismatched):
        print(mismatched.to_string(index=False))
    print(
        "  runtime per pass by multiplier (s): "
        + ", ".join(
            f"x{m}: {measured[measured['multiplier'] == m]['runtime_seconds'].mean():.2f}"
            for m in BUDGET_MULTIPLIERS
        )
    )
    print()

    start = time.perf_counter()
    faithfulness(setup, probe_index, np.zeros(100), 5, FAITHFULNESS_FRACTIONS)
    faithfulness_seconds = time.perf_counter() - start

    runs = len(sample_indices) * len(SEEDS)
    configurations = len(REFINE_KS) * len(BUDGET_MULTIPLIERS) * len(METHODS)
    scored = runs * configurations + len(sample_indices) * (len(SEEDS) + 1)
    kernel_seconds = runs * seed_seconds
    scoring_seconds = scored * len(FAITHFULNESS_SEGMENT_SIZES) * faithfulness_seconds
    evaluations = runs * (
        pass_cost(PROBE_NSAMPLES) + sum(r["pass_evaluations"] for r in rows)
    )
    print(
        f"KernelSHAP: {len(sample_indices)} samples x {len(SEEDS)} seeds x "
        f"(1 probe + {configurations} configurations) = "
        f"{runs * (1 + configurations)} passes, "
        f"{evaluations / 1e6:.1f}M new model evaluations, ~{kernel_seconds / 60:.1f} min"
    )
    print(
        f"Faithfulness: {scored} explanations x {len(FAITHFULNESS_SEGMENT_SIZES)} "
        f"segment sizes at {faithfulness_seconds:.2f} s, ~{scoring_seconds / 60:.1f} min"
    )
    print(f"Total: ~{(kernel_seconds + scoring_seconds) / 60:.1f} min")

    reference_seconds = 9.0 * len(REFERENCE_SEEDS)
    independence_passes_count = len(SEEDS) * (2 + configurations)
    print(
        f"--check-independence (separate run): {len(REFERENCE_SEEDS)} reference "
        f"replays (~{reference_seconds:.0f} s) + {independence_passes_count} "
        f"explanation passes on one sample (~{(seed_seconds * len(SEEDS)) / 60:.1f} min)"
    )
    print()

    if args.dry_run:
        print("Dry run: exiting before the full experiment.")
        return


    vectors = {}
    run_rows = []
    for sample_index in sample_indices:
        print(f"Sample {sample_index}")
        for seed in SEEDS:
            seed_vectors, rows = explain_seed(
                setup, sample_index, seed, coarse[(sample_index, seed)],
                coarse_costs[(sample_index, seed)], plans
            )
            for (method, k, multiplier), vector in seed_vectors.items():
                vectors[(sample_index, method, k, multiplier, seed)] = vector
            run_rows += rows
            vectors[(sample_index, "coarse_only", 0, 0, seed)] = expand_blocks(
                coarse[(sample_index, seed)], BLOCK_SIZE
            )
        vectors[(sample_index, "reference_block10", 0, 0, 0)] = reference[sample_index]

    np.save(
        OUTPUT_FILES["raw"],
        {
            f"sample_{i}_{method}_k{k}_x{m}_seed_{seed}": v
            for (i, method, k, m, seed), v in vectors.items()
        },
        allow_pickle=True
    )
    run_df = pd.DataFrame(run_rows)
    run_df.to_csv(OUTPUT_FILES["runs"], index=False)


    keys = ["sample_index", "method", "refine_k", "multiplier"]
    cost = {
        tuple(r[c] for c in keys + ["seed"]): r["total_evaluations"] for r in run_rows
    }
    for key in vectors:
        sample_index, method, _, _, seed = key
        if method == "coarse_only":
            cost[key] = coarse_costs[(sample_index, seed)]
        elif method == "reference_block10":
            cost[key] = reference_costs[sample_index]

    explanation_rows = []
    faithfulness_rows = []
    leakage_rows = []
    for key, vector in vectors.items():
        sample_index, method, k, multiplier, seed = key
        row = dict(zip(keys + ["seed"], key), total_evaluations=cost[key])
        for resolution in FIDELITY_RESOLUTIONS:
            for name, value in fidelity_metrics(
                to_resolution(vector, resolution),
                to_resolution(reference[sample_index], resolution)
            ).items():
                row[f"{name}_res{resolution}"] = value
        explanation_rows.append(row)

        for segment_size in FAITHFULNESS_SEGMENT_SIZES:
            for f_row in faithfulness(
                setup, sample_index, to_resolution(vector, segment_size),
                segment_size, FAITHFULNESS_FRACTIONS
            ):
                faithfulness_rows.append({
                    **{c: row[c] for c in keys + ["seed", "total_evaluations"]},
                    "segment_size": segment_size,
                    **f_row,
                })

        if seed in REFERENCE_SEEDS and method != "reference_block10":
            def spearman(reference_seed):
                return fidelity_metrics(
                    to_resolution(vector, 10),
                    to_resolution(reference_by_seed[(sample_index, reference_seed)], 10)
                )["fidelity_spearman"]
            matched = spearman(seed)
            others = [spearman(s) for s in REFERENCE_SEEDS if s != seed]
            leakage_rows.append({
                **{c: row[c] for c in keys + ["seed"]},
                "spearman_same_seed_reference": matched,
                "spearman_other_seed_references": float(np.mean(others)),
                "difference": matched - float(np.mean(others)),
            })

    explanation_df = pd.DataFrame(explanation_rows)
    faithfulness_df = pd.DataFrame(faithfulness_rows)
    faithfulness_df.to_csv(OUTPUT_FILES["faithfulness"], index=False)
    leakage_df = pd.DataFrame(leakage_rows)
    leakage_df.to_csv(OUTPUT_FILES["seed_leakage"], index=False)

    faith = (
        faithfulness_df
        .groupby(keys + ["segment_size", "fraction"])[["deletion_gap", "insertion_gap"]]
        .mean()
        .unstack(["segment_size", "fraction"])
    )
    faith.columns = [
        f"{m}_seg{s}_{int(round(f * 100))}pct" for m, s, f in faith.columns
    ]

    sample_rows = []
    for key, group in explanation_df.groupby(keys, sort=False):
        sample_index, method, k, multiplier = key
        seeds = sorted(group["seed"])
        out = {
            **dict(zip(keys, key)),
            **group.drop(columns=keys + ["seed"]).mean().to_dict(),
            "stability_spearman_res10": (
                pairwise_metrics(np.vstack([
                    to_resolution(vectors[(*key, s)], 10) for s in seeds
                ]))["mean_pairwise_spearman"] if len(seeds) > 1 else np.nan
            ),
            "selection_agreement": np.nan,
            "min_nonzero_features": np.nan,
        }
        runs_here = run_df[
            (run_df["sample_index"] == sample_index) & (run_df["method"] == method)
            & (run_df["refine_k"] == k) & (run_df["multiplier"] == multiplier)
        ]
        if len(runs_here):
            out["min_nonzero_features"] = runs_here["nonzero_features"].min()
        if method.startswith("adaptive_"):
            selected = runs_here["selected_blocks"]
            out["selection_agreement"] = selected.value_counts().iloc[0] / len(selected)
        sample_rows.append(out)

    samples_df = pd.DataFrame(sample_rows).merge(faith.reset_index(), on=keys)
    samples_df.to_csv(OUTPUT_FILES["samples"], index=False)

    metric_columns = [c for c in samples_df.columns if c not in keys]
    table = (
        samples_df.groupby(["refine_k", "multiplier", "method"], sort=False)[metric_columns]
        .mean()
        .reset_index()
    )
    table.to_csv(OUTPUT_FILES["table"], index=False)


    compared = [
        "fidelity_spearman_res10", "fidelity_top10_overlap_res10",
        "fidelity_spearman_res50", "stability_spearman_res10",
    ] + list(faith.columns)
    indexed = samples_df.set_index(["method", "refine_k", "multiplier", "sample_index"])
    paired_rows = []
    for k in REFINE_KS:
        for multiplier in BUDGET_MULTIPLIERS:
            for first, second in [
                ("adaptive_importance_x_concentration", "adaptive_importance"),
                ("adaptive_importance", "uniform_block25"),
                ("adaptive_importance", "uniform_block5"),
                ("adaptive_importance_x_concentration", "uniform_block25"),
                ("adaptive_importance_x_concentration", "uniform_block5"),
                ("uniform_block25", "uniform_block5"),
            ]:
                a = indexed.loc[(first, k, multiplier)].loc[sample_indices]
                b = indexed.loc[(second, k, multiplier)].loc[sample_indices]
                for metric in compared:
                    difference = a[metric] - b[metric]
                    paired_rows.append({
                        "refine_k": k,
                        "multiplier": multiplier,
                        "comparison": f"{first} - {second}",
                        "evaluations_first": a["total_evaluations"].mean(),
                        "evaluations_second": b["total_evaluations"].mean(),
                        "metric": metric,
                        "mean_difference": difference.mean(),
                        "samples_first_better": int((difference > 0).sum()),
                        "samples": len(difference),
                    })
    paired_df = pd.DataFrame(paired_rows)
    paired_df.to_csv(OUTPUT_FILES["paired"], index=False)


    print()
    print("=" * 70)
    print(f"{DATASET} ADAPTIVE v1 (mean over {len(sample_indices)} samples; seeds averaged)")
    print("=" * 70)
    with pd.option_context("display.width", 300, "display.max_columns", 60):
        print(table.round(4).to_string(index=False))
        print()
        print("Paired per-sample differences (first - second):")
        headline = paired_df[paired_df["metric"].isin([
            "fidelity_spearman_res10", "deletion_gap_seg5_10pct",
            "insertion_gap_seg5_10pct", "deletion_gap_seg10_10pct",
        ])]
        print(headline.round(4).to_string(index=False))
        print()
        print("Seed leakage check (Spearman vs same-seed minus other-seed references):")
        print(
            leakage_df.groupby(["method", "multiplier"])["difference"]
            .agg(["mean", "std", "min", "max"]).round(5).to_string()
        )

    padded = run_df[run_df["padded"]]
    print()
    print(
        f"Parity padding: {len(padded)}/{len(run_df)} passes padded, max |inert SHAP| "
        f"{padded['inert_shap'].abs().max():.2e}; max additivity error without inert "
        f"{run_df['additivity_error_unpadded'].max():.2e}"
    )
    adaptive = run_df[run_df["method"] == "adaptive_importance_x_concentration"]
    print(
        "importance_x_concentration: same blocks as importance in "
        f"{adaptive['same_selection_as_importance'].mean():.0%} of explanations; "
        "mean blocks selected outside importance's top k: "
        f"{adaptive['blocks_outside_importance_top_k'].mean():.2f}"
    )
    over = run_df.groupby(["refine_k", "multiplier"])["total_evaluations"].agg(["min", "max"])
    print("Measured total evaluations per (k, multiplier) (min / max over methods):")
    print(over.to_string())

    print()
    print("Saved:")
    for path in OUTPUT_FILES.values():
        print(f"  {path}")


if __name__ == "__main__":
    main()
