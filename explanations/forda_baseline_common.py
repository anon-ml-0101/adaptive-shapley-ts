import contextlib
import io
import warnings
import numpy as np
from scipy.stats import spearmanr

from explanations.paired_kernelshap import explain_partition


BACKGROUND_ROWS = 20


def pass_cost(nsamples, feature_count):
    """
    Paired-solver model evaluations: 20 (U + 1) + 1 with
    U = min(even nsamples, 2^M - 2).
    """

    total = 2 ** feature_count - 2 if feature_count <= 60 else float("inf")
    u = int(min(nsamples - nsamples % 2, total))
    return BACKGROUND_ROWS * (u + 1) + 1


def nsamples_for(evaluations):
    return max(0, (int(evaluations) - BACKGROUND_ROWS - 1) // BACKGROUND_ROWS)


def run_paired(setup, sample_index, assignment, nsamples, seed, stream_extra=()):
    """
    One paired KernelSHAP pass on a timestep partition. Returns the
    solver result with 'predict_counter' added; raises if the
    reported evaluations differ from the counter.
    """

    assignment = np.asarray(assignment)
    M = int(assignment.max()) + 1
    setup["evaluation_counter"]["count"] = 0
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = explain_partition(
            setup, sample_index, assignment, nsamples, seed,
            stream_key=(M, int(nsamples), int(sample_index)) + tuple(stream_extra),
        )
    r["predict_counter"] = setup["evaluation_counter"]["count"]
    if r["predict_counter"] != r["model_evaluations"]:
        raise RuntimeError("model-evaluation counter does not match the cost formula")
    return r


def to_resolution(timestep_values, segment_size):
    return np.asarray(timestep_values).reshape(-1, segment_size).sum(axis=1)


def expand(values, assignment):
    """
    Feature values -> timestep vector (equal split within a feature),
    as kernelshap_adaptive_v1.expand_partition.
    """

    assignment = np.asarray(assignment)
    return np.asarray(values)[assignment] / np.bincount(assignment)[assignment]


def se_predicted_stability(values, se, assignment, resolution, rng, draws=200):
    """
    Expected Spearman between two independent runs at the given
    timestep resolution, simulated from one run's feature values and
    SEs (independent normal errors per feature, then expansion and
    aggregation). Captures estimation noise for the given partition
    only, not variation in which partition an adaptive method picks.
    """

    values, se = np.asarray(values), np.asarray(se)
    if not np.any(se > 0):
        return 1.0
    out = []
    for _ in range(draws):
        a = to_resolution(expand(values + rng.normal(0, se), assignment), resolution)
        b = to_resolution(expand(values + rng.normal(0, se), assignment), resolution)
        out.append(spearmanr(a, b)[0])
    return float(np.mean(out))
