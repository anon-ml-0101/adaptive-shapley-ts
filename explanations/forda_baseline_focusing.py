import numpy as np

from explanations.forda_baseline_common import (
    BACKGROUND_ROWS, nsamples_for, pass_cost, run_paired,
)
from explanations.kernelshap_adaptive_v1 import contiguous_partition
from explanations.kernelshap_fixed_grouping import make_group_predict
from explanations.paired_kernelshap import paired_kernelshap


START_BLOCKS = 20
KEEP = 2
SPLIT = 3


def refinement_rounds(block_size):
    rounds = 0
    while block_size > 1:
        block_size = int(np.ceil(block_size / SPLIT))
        rounds += 1
    return rounds


def focused_game(setup, sample_index, sub_blocks):
    """
    Value function over the given sub-blocks (lists of timesteps);
    every other timestep is always present (instance value).
    """

    length = setup["sequence_length"]
    assignment = np.full(length, len(sub_blocks))        # "rest" feature
    for feature, members in enumerate(sub_blocks):
        assignment[members] = feature
    counter = {"count": 0}
    predict = make_group_predict(setup, setup["X_test_shap"][sample_index], assignment, counter)

    def value_fn(masks):
        masks = np.atleast_2d(masks).astype(float)
        return predict(np.hstack([masks, np.ones((len(masks), 1))]))

    return value_fn, counter


def focusing(setup, sample_index, budget, seed):
    length = setup["sequence_length"]
    block_size = length // START_BLOCKS
    later = refinement_rounds(block_size)
    reserve = later * pass_cost(2 ** (KEEP * SPLIT), KEEP * SPLIT)

    assignment = contiguous_partition(length, START_BLOCKS)
    first = run_paired(setup, sample_index, assignment, nsamples_for(budget - reserve), seed, (3, 1))
    spent = first["model_evaluations"]

    values = np.asarray(first["values"])[assignment] / block_size
    se = np.asarray(first["se"])[assignment] / block_size
    players = [np.flatnonzero(assignment == b) for b in range(START_BLOCKS)]
    player_values = np.asarray(first["values"])
    kept_history = []
    features = [(members, float(v), float(e)) for members, v, e in
                zip(players, first["values"], first["se"])]

    for round_number in range(2, later + 2):
        kept = [players[p] for p in np.argsort(-np.abs(player_values), kind="stable")[:KEEP]]
        kept_history.append([(int(k[0]), int(k[-1]) + 1) for k in kept])
        sub_blocks = [part for block in kept for part in np.array_split(block, min(SPLIT, len(block)))]
        value_fn, counter = focused_game(setup, sample_index, sub_blocks)
        setup["evaluation_counter"]["count"] = 0
        r = paired_kernelshap(value_fn, len(sub_blocks), 2 ** len(sub_blocks), seed)
        evaluations = BACKGROUND_ROWS * (r["n_coalitions"] + 1) + 1
        if evaluations != counter["count"] or evaluations != setup["evaluation_counter"]["count"]:
            raise RuntimeError("focusing round: evaluation count mismatch")
        spent += evaluations
        for member, value in zip(sub_blocks, r["values"]):
            values[member] = value / len(member)
            se[member] = 0.0
        kept_sets = [set(k.tolist()) for k in kept]
        features = [f for f in features if set(f[0].tolist()) not in kept_sets]
        features += [(member, float(value), 0.0) for member, value in zip(sub_blocks, r["values"])]
        players, player_values = sub_blocks, np.asarray(r["values"])
        if all(len(p) == 1 for p in sub_blocks):
            break

    feature_assignment = np.empty(length, dtype=int)
    for feature, (members, _, _) in enumerate(features):
        feature_assignment[members] = feature

    return {
        "values": values, "timestep_se": se, "total_evaluations": spent,
        "feature_values": np.array([f[1] for f in features]),
        "feature_se": np.array([f[2] for f in features]),
        "feature_assignment": feature_assignment,
        "round1_values": first["values"], "round1_se": first["se"],
        "round1_assignment": assignment, "round1_nsamples": nsamples_for(budget - reserve),
        "refinement_rounds": len(kept_history),
        "kept_regions": str(kept_history),
        "efficiency_error_round1": first["efficiency_error"],
        "assembled_sum_minus_delta": float(values.sum() - (first["fx"] - first["expected_value"])),
    }
