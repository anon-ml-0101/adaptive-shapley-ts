import numpy as np

from explanations.kernelshap_adaptive_v1 import contiguous_partition
from explanations.forda_baseline_common import expand, pass_cost, run_paired


BLOCK_SIZE = 8
SUB_BLOCK_SIZE = 2
PROBE_SPLIT = 2
COARSE_NSAMPLES = 500
PROBE_NSAMPLES = 500
REFINE_K = 4                    # default; wafer_baselines.py --k overrides
COALITIONS_PER_FEATURE = 25
MULTIPLIERS = [1, 4, 16]
STRATEGIES = ["importance", "importance_x_concentration"]
ALL_STRATEGIES = STRATEGIES + ["probe_abs"]


def refine_features(sequence_length, refine_k=REFINE_K):
    blocks = sequence_length // BLOCK_SIZE
    return blocks - refine_k + (BLOCK_SIZE // SUB_BLOCK_SIZE) * refine_k


def refine_nsamples_per_mult(sequence_length, refine_k=REFINE_K):
    """25 coalitions per refined feature, rounded up to even (k=4: 776)."""
    n = COALITIONS_PER_FEATURE * refine_features(sequence_length, refine_k)
    return n + n % 2


def planned_budgets(sequence_length, refine_k=REFINE_K, coarse_nsamples=COARSE_NSAMPLES,
                    probe_nsamples=PROBE_NSAMPLES):
    blocks = sequence_length // BLOCK_SIZE
    fixed = pass_cost(coarse_nsamples, blocks) + pass_cost(probe_nsamples, blocks * PROBE_SPLIT)
    per_mult = refine_nsamples_per_mult(sequence_length, refine_k)
    features = refine_features(sequence_length, refine_k)
    return {m: fixed + pass_cost(per_mult * m, features) for m in MULTIPLIERS}


def mixed_partition(sequence_length, refined_blocks):
    """
    Timestep -> feature index: refined blocks split into SUB_BLOCK_SIZE
    sub-blocks, the others stay single blocks.
    """

    blocks = sequence_length // BLOCK_SIZE
    coarse = contiguous_partition(sequence_length, blocks)
    refined_blocks = set(int(b) for b in refined_blocks)
    assignment = np.empty(sequence_length, dtype=int)
    next_feature = 0
    for block in range(blocks):
        members = np.flatnonzero(coarse == block)
        if block in refined_blocks:
            assignment[members] = next_feature + np.arange(len(members)) // SUB_BLOCK_SIZE
            next_feature += len(members) // SUB_BLOCK_SIZE
        else:
            assignment[members] = next_feature
            next_feature += 1
    return assignment


def adaptive_explain(setup, sample_index, seed, budgets, refine_k=REFINE_K,
                     coarse_nsamples=COARSE_NSAMPLES, strategies=STRATEGIES,
                     probe_nsamples=PROBE_NSAMPLES):
    """
    Both adaptive strategies at every multiplier for one sample and seed,
    refining the refine_k highest-scoring blocks; the coarse pass uses
    coarse_nsamples coalitions and the probe probe_nsamples (budgets must have been
    planned with the same).
    Returns a list of dicts: method, multiplier, assignment, feature_values,
    feature_se, values (timesteps), total_evaluations, selected_blocks,
    efficiency_error.
    """

    length = setup["sequence_length"]
    blocks = length // BLOCK_SIZE

    coarse = run_paired(setup, sample_index, contiguous_partition(length, blocks),
                        coarse_nsamples, seed, (20,))
    probe = run_paired(setup, sample_index, contiguous_partition(length, blocks * PROBE_SPLIT),
                       probe_nsamples, seed, (21,))

    importance = np.abs(coarse["values"])
    sub = np.abs(probe["values"]).reshape(blocks, PROBE_SPLIT)
    totals = sub.sum(axis=1)
    concentration = np.divide(sub.max(axis=1), totals,
                              out=np.full(blocks, 1 / PROBE_SPLIT), where=totals > 0)
    scores = {"importance": importance,
              "importance_x_concentration": importance * concentration,
              "probe_abs": totals}

    out = []
    for multiplier in MULTIPLIERS:
        budget = budgets[multiplier]
        for strategy in strategies:
            selected = np.sort(np.argsort(-scores[strategy], kind="stable")[:refine_k])
            assignment = mixed_partition(length, selected)
            if strategy == "importance":
                nsamples = (budget - coarse["model_evaluations"] - 21) // 20
                nsamples -= nsamples % 2
                fixed = coarse["model_evaluations"]
            else:
                nsamples = refine_nsamples_per_mult(length, refine_k) * multiplier
                fixed = coarse["model_evaluations"] + probe["model_evaluations"]
            r = run_paired(setup, sample_index, assignment, nsamples, seed, (22,))
            out.append({
                "method": f"adaptive_{strategy}", "multiplier": multiplier,
                "assignment": assignment, "feature_values": r["values"],
                "feature_se": r["se"], "values": expand(r["values"], assignment),
                "total_evaluations": fixed + r["model_evaluations"],
                "efficiency_error": r["efficiency_error"],
                "selected_blocks": " ".join(map(str, selected)),
                "features": len(r["values"]),
            })
    return out