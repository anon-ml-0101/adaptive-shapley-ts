import warnings
import numpy as np

from explanations.paired_kernelshap import build_design, make_partition_value_fn, solve_constrained


def paired_kernelshap_with_replicates(value_fn, M, nsamples, seed, stream_key=None,
                                      jackknife_groups=50, output="predicted"):
    rng = np.random.default_rng(
        np.random.SeedSequence([int(seed)] + list(stream_key or (M, int(nsamples))))
    )
    ends = np.atleast_2d(np.asarray(value_fn(np.vstack([np.zeros(M, bool), np.ones(M, bool)])), float))
    v_empty, v_full = ends[0], ends[1]
    delta = v_full - v_empty
    K = len(v_full)

    design = build_design(M, nsamples, rng, True)
    Z_bool = design["Z"]
    y = np.asarray(value_fn(Z_bool), float).reshape(len(Z_bool), K) - v_empty
    Z = Z_bool.astype(float)
    enumerated = design["enum_weight"] > 0
    w_E = design["enum_weight"][enumerated]
    G_E = Z[enumerated].T @ (w_E[:, None] * Z[enumerated])
    h_E = Z[enumerated].T @ (w_E[:, None] * y[enumerated])
    draws = design["draws"]
    D = len(draws)

    def sampled_sums(draw_rows):
        rows = draw_rows.reshape(-1)
        return Z[rows].T @ Z[rows], Z[rows].T @ y[rows], len(draw_rows)

    def fit(G_S, h_S, n_draws):
        if n_draws:
            scale = design["W_R"] / (2 * n_draws)
            return solve_constrained(G_E + scale * G_S, h_E + scale * h_S, delta)
        return solve_constrained(G_E, h_E, delta)

    G_S, h_S = (sampled_sums(draws)[:2] if D else (np.zeros((M, M)), np.zeros((M, K))))
    phi, underdetermined = fit(G_S, h_S, D)

    index = int(np.argmax(v_full)) if output == "predicted" else int(output)
    J = min(jackknife_groups, D) if D >= 2 else 0
    if J:
        groups = np.arange(D) % J
        leave_out = []
        for g in range(J):
            G_g, h_g, D_g = sampled_sums(draws[groups == g])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                leave_out.append(fit(G_S - G_g, h_S - h_g, D - D_g)[0])
        leave_out = np.stack(leave_out)[:, :, index]
        se = np.sqrt((J - 1) / J * ((leave_out - leave_out.mean(axis=0)) ** 2).sum(axis=0))
    else:
        leave_out = np.zeros((0, M))
        se = np.zeros(M)

    return {
        "values": phi[:, index], "se": se, "leave_out": leave_out, "jackknife_groups": J,
        "expected_value": float(v_empty[index]), "fx": float(v_full[index]),
        "output_index": index, "n_coalitions": len(Z),
        "efficiency_error": float(np.max(np.abs(phi.sum(axis=0) - delta))),
        "underdetermined": underdetermined,
    }


def pseudo_replicates(result):
    """
    Rescaled jackknife pseudo-replicates [J, M] (variance SE^2 per feature).
    """

    leave_out = result["leave_out"]
    J = len(leave_out)
    if J < 2:
        return result["values"][None, :]
    return result["values"] + np.sqrt(J - 1) * (leave_out - leave_out.mean(axis=0))


def explain_partition_with_replicates(setup, sample_index, assignment, nsamples, seed, stream_key):
    """
    As paired_kernelshap.explain_partition, plus replicates; checks
    the model-evaluation formula against both counters.
    """

    assignment = np.asarray(assignment)
    M = int(assignment.max()) + 1
    value_fn, counter = make_partition_value_fn(setup, sample_index, assignment)
    setup["evaluation_counter"]["count"] = 0
    result = paired_kernelshap_with_replicates(value_fn, M, nsamples, seed, stream_key)
    result["model_evaluations"] = len(setup["background"]) * (result["n_coalitions"] + 1) + 1
    if not (result["model_evaluations"] == counter["count"] == setup["evaluation_counter"]["count"]):
        raise RuntimeError("model-evaluation count mismatch")
    return result


def check_identical(setup, sample_index, assignment, nsamples, seed, stream_key):
    """
    Max |difference| in values and SEs against paired_kernelshap for the
    same call (should be 0).
    """

    from explanations.forda_baseline_common import run_paired
    a = explain_partition_with_replicates(setup, sample_index, assignment, nsamples, seed, stream_key)
    b = run_paired(setup, sample_index, assignment, nsamples, seed, stream_key[3:])
    return (float(np.abs(a["values"] - b["values"]).max()), float(np.abs(a["se"] - b["se"]).max()),
            a, b)
