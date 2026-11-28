import numpy as np

from explanations.forda_baseline_common import nsamples_for, pass_cost, run_paired
from explanations.kernelshap_adaptive_v1 import contiguous_partition


N_W = 20
LOOP_COALITIONS_PER_WINDOW = 2
EXPLORE_FRACTION = 0.5

CALIBRATION_SHARE = 0.05
CALIBRATION_BLOCKS = 20
CALIBRATION_NSAMPLES = 2000
CALIBRATION_SEED = 42


def windows_to_assignment(windows, length):
    assignment = np.empty(length, dtype=int)
    for feature, (start, stop) in enumerate(windows):
        assignment[start:stop] = feature
    return assignment


def calibrate_delta(setup, calibration_samples):
    """
    DELTA = median over samples of CALIBRATION_SHARE x sum |phi| at
    CALIBRATION_BLOCKS blocks. Returns (delta, per-sample rows).
    """

    assignment = contiguous_partition(setup["sequence_length"], CALIBRATION_BLOCKS)
    rows = []
    for i in calibration_samples:
        r = run_paired(setup, i, assignment, CALIBRATION_NSAMPLES, CALIBRATION_SEED, (5,))
        total = float(np.abs(r["values"]).sum())
        rows.append({
            "sample_index": i, "sum_abs_attribution": total,
            "share_level": CALIBRATION_SHARE * total,
            "max_abs_block": float(np.abs(r["values"]).max()),
            "model_evaluations": r["model_evaluations"],
        })
    return float(np.median([r["share_level"] for r in rows])), rows


def dynamic_windowshap(setup, sample_index, budget, seed, delta):
    length = setup["sequence_length"]
    windows = [(0, length)]
    spent = 0
    rounds = 0
    stop_reason = None

    while True:
        M = len(windows)
        nsamples = LOOP_COALITIONS_PER_WINDOW * M
        if spent + pass_cost(nsamples, M) > EXPLORE_FRACTION * budget:
            stop_reason = "exploration guard"
            break
        assignment = windows_to_assignment(windows, length)
        rounds += 1
        r = run_paired(setup, sample_index, assignment, nsamples, seed, (1, rounds))
        spent += r["model_evaluations"]

        if M >= N_W:
            stop_reason = "window cap"
            break
        values = np.abs(np.asarray(r["values"]))
        new_windows = []
        for w, (start, stop) in enumerate(windows):
            if values[w] > delta and stop - start > 1:
                middle = (start + stop) // 2
                new_windows += [(start, middle), (middle, stop)]
            else:
                new_windows.append((start, stop))
        if len(new_windows) == M:
            stop_reason = "nothing above delta"
            break
        windows = new_windows

    assignment = windows_to_assignment(windows, length)
    final_nsamples = nsamples_for(budget - spent)
    final = run_paired(setup, sample_index, assignment, final_nsamples, seed, (2,))
    spent += final["model_evaluations"]

    return {
        "values": final["values"], "se": final["se"], "assignment": assignment,
        "total_evaluations": spent,
        "exploration_evaluations": spent - final["model_evaluations"],
        "rounds": rounds, "final_windows": len(windows), "stop_reason": stop_reason,
        "final_nsamples": final_nsamples,
        "min_window": min(stop - start for start, stop in windows),
        "max_window": max(stop - start for start, stop in windows),
        "efficiency_error": final["efficiency_error"],
        "fx": final["fx"], "expected_value": final["expected_value"],
    }
