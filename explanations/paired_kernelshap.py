import itertools
import math
import warnings
from math import comb

import numpy as np

from explanations.kernelshap_fixed_grouping import make_group_predict


MAX_DRAW_FACTOR = 50
DRAW_BATCH = 4096



def size_pair_table(M):
    """
    Per size pair s = 1 .. floor(M/2): number of coalitions, total
    kernel weight W(s) and per-coalition weight w(s).
    """

    rows = []
    for s in range(1, M // 2 + 1):
        paired = s != M - s
        per_size = (M - 1) / (s * (M - s))        # sum of w over one size
        rows.append({
            "size": s,
            "paired": paired,
            "n_subsets": comb(M, s) * (2 if paired else 1),
            "weight_total": per_size * (2 if paired else 1),
            "weight_each": per_size / comb(M, s),
        })
    return rows


def exact_kernel_moment(M):
    """
    A = E[z z^T] under the Shapley kernel distribution over
    non-empty proper coalitions, scaled by the total kernel mass
    (so it is directly comparable with sum_S w(S) z_S z_S^T).
    """

    sizes = np.arange(1, M)
    mass = (M - 1) / (sizes * (M - sizes))            # total weight per size
    diagonal = np.sum(mass * sizes / M)
    off = np.sum(mass * sizes * (sizes - 1) / (M * (M - 1))) if M > 1 else 0.0
    A = np.full((M, M), off)
    np.fill_diagonal(A, diagonal)
    return A



def _key(mask):
    return np.packbits(mask).tobytes()


def build_design(M, nsamples, rng, enumerate_sizes=True):
    """
    Enumerated and sampled coalitions for one call.

    Returns dict with
        Z:           bool [U, M] distinct coalitions
        enum_weight: float [U] kernel weight for enumerated rows
                     (0 for sampled-only rows)
        draws:       int [D, 2] row indices of each pair draw
        W_R:         kernel mass of the sampled size pairs
        enumerated_sizes, n_enumerated, warnings
    """

    total = 2 ** M - 2
    budget = int(min(nsamples, total))
    budget -= budget % 2
    table = size_pair_table(M)

    rows, enum_weight, index = [], [], {}
    enumerated = []

    def add(mask, weight):
        key = _key(mask)
        if key in index:
            enum_weight[index[key]] += weight
            return index[key]
        index[key] = len(rows)
        rows.append(mask.copy())
        enum_weight.append(weight)
        return index[key]

    full_enumeration = budget >= total
    remaining = list(range(len(table)))
    if enumerate_sizes or full_enumeration:
        budget_left = budget
        for position, entry in enumerate(table):
            later = sum(t["weight_total"] for t in table[position:])
            if full_enumeration or (
                budget_left * entry["weight_total"] / later
                >= entry["n_subsets"] * (1 - 1e-8)
            ):
                s = entry["size"]
                for members in itertools.combinations(range(M), s):
                    mask = np.zeros(M, bool)
                    mask[list(members)] = True
                    add(mask, entry["weight_each"])
                    if entry["paired"]:
                        add(~mask, entry["weight_each"])
                budget_left -= entry["n_subsets"]
                enumerated.append(s)
                remaining.remove(position)
            else:
                break

    n_enumerated = len(rows)
    draws = []
    issues = []
    W_R = sum(table[p]["weight_total"] for p in remaining)

    if remaining and len(rows) < budget:
        sizes = np.array([table[p]["size"] for p in remaining])
        probabilities = np.array([table[p]["weight_total"] for p in remaining])
        probabilities = probabilities / probabilities.sum()
        attempts = 0
        max_attempts = MAX_DRAW_FACTOR * (budget - len(rows)) + DRAW_BATCH
        while len(rows) < budget and attempts < max_attempts:
            drawn_sizes = rng.choice(sizes, size=DRAW_BATCH, p=probabilities)
            order = rng.random((DRAW_BATCH, M)).argsort(axis=1)
            masks = np.zeros((DRAW_BATCH, M), bool)
            np.put_along_axis(
                masks, order, np.arange(M)[None, :] < drawn_sizes[:, None], axis=1
            )
            for mask in masks:
                attempts += 1
                draws.append((add(mask, 0.0), add(~mask, 0.0)))
                if len(rows) >= budget:
                    break
        if len(rows) < budget:
            issues.append(
                f"sampling stalled: {len(rows)} of {budget} distinct coalitions "
                f"after {attempts} draws"
            )

    return {
        "Z": np.array(rows, bool).reshape(-1, M),
        "enum_weight": np.array(enum_weight, float),
        "draws": np.array(draws, int).reshape(-1, 2),
        "W_R": W_R if draws else 0.0,
        "enumerated_sizes": enumerated,
        "n_enumerated": n_enumerated,
        "full_enumeration": full_enumeration,
        "budget": budget,
        "issues": issues,
    }



def solve_constrained(G, h, delta):
    """
    phi minimising the weighted least squares with normal matrix G
    and right-hand side h, subject to sum(phi) = delta (per output).
    Returns (phi [M, K], underdetermined).
    """

    M = G.shape[0]
    kkt = np.zeros((M + 1, M + 1))
    kkt[:M, :M] = G
    kkt[:M, M] = 1.0
    kkt[M, :M] = 1.0
    rhs = np.vstack([h, delta[None, :]])

    rank = np.linalg.matrix_rank(G)
    if rank < M:
        solution = np.linalg.lstsq(kkt, rhs, rcond=None)[0]
        return solution[:M], True
    return np.linalg.solve(kkt, rhs)[:M], False


def paired_kernelshap(
    value_fn,
    M,
    nsamples,
    seed,
    output="predicted",
    return_se=True,
    estimator="consistent",
    enumerate_sizes=True,
    jackknife_groups=50,
    stream_key=None,
):
    """
    Paired KernelSHAP for the game value_fn over M players.

    value_fn(masks bool [n, M]) -> array [n, K]
    nsamples: budget of distinct coalitions (see module docstring)
    output: "predicted" (argmax of v(full)), "all", or an int index
    estimator: "consistent" (default) or "unbiased" (Covert & Lee)
    enumerate_sizes: False = pure paired sampling (no enumeration
        unless the budget covers every coalition)

    Returns a dict:
        values [M] (or [M, K] for output="all"), se (same shape),
        expected_value, fx, output_index, efficiency_error,
        n_coalitions (U), n_value_calls (U + 2), n_enumerated,
        n_pair_draws, enumerated_sizes, jackknife_groups,
        underdetermined, estimator
    Model evaluations for the partition wrapper: B x (U + 1) + 1.
    """

    if estimator not in ("consistent", "unbiased"):
        raise ValueError(f"unknown estimator {estimator!r}")
    rng = np.random.default_rng(
        np.random.SeedSequence([int(seed)] + list(stream_key or (M, int(nsamples))))
    )

    ends = value_fn(np.vstack([np.zeros(M, bool), np.ones(M, bool)]))
    ends = np.atleast_2d(np.asarray(ends, float))
    v_empty, v_full = ends[0], ends[1]
    delta = v_full - v_empty
    K = len(v_full)

    if M == 1:
        design = {"Z": np.zeros((0, 1), bool), "enum_weight": np.zeros(0),
                  "draws": np.zeros((0, 2), int), "W_R": 0.0,
                  "enumerated_sizes": [], "n_enumerated": 0,
                  "full_enumeration": True, "budget": 0, "issues": []}
        y = np.zeros((0, K))
    else:
        design = build_design(M, nsamples, rng, enumerate_sizes)
        Z = design["Z"]
        y = (np.asarray(value_fn(Z), float).reshape(len(Z), K) - v_empty) if len(Z) else np.zeros((0, K))
    for issue in design["issues"]:
        warnings.warn(issue)

    Z = design["Z"].astype(float)
    enumerated = design["enum_weight"] > 0
    Z_E = Z[enumerated]
    w_E = design["enum_weight"][enumerated]
    G_E = Z_E.T @ (w_E[:, None] * Z_E)
    h_E = Z_E.T @ (w_E[:, None] * y[enumerated])

    draws = design["draws"]
    D = len(draws)
    A_exact = exact_kernel_moment(M) if estimator == "unbiased" else None

    def sampled_sums(draw_rows):
        rows = draw_rows.reshape(-1)
        Z_s = Z[rows]
        return Z_s.T @ Z_s, Z_s.T @ y[rows], len(draw_rows)

    def fit(G_S, h_S, n_draws):
        if n_draws:
            scale = design["W_R"] / (2 * n_draws)
            G, h = G_E + scale * G_S, h_E + scale * h_S
        else:
            G, h = G_E, h_E
        if estimator == "unbiased":
            G = A_exact
        return solve_constrained(G, h, delta)

    if D:
        G_S, h_S, _ = sampled_sums(draws)
    else:
        G_S, h_S = np.zeros((M, M)), np.zeros((M, K))
    if M == 1:
        phi, underdetermined = delta[None, :].copy(), False
    else:
        phi, underdetermined = fit(G_S, h_S, D)
    if underdetermined:
        warnings.warn(
            f"paired_kernelshap: {len(Z)} coalitions for M={M} players; the "
            "least-squares problem is underdetermined, returning the "
            "minimum-norm solution."
        )

    se = np.zeros_like(phi)
    J = 0
    if return_se and D >= 2:
        J = min(jackknife_groups, D)
        groups = np.arange(D) % J
        leave_out = []
        for g in range(J):
            G_g, h_g, D_g = sampled_sums(draws[groups == g])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                leave_out.append(fit(G_S - G_g, h_S - h_g, D - D_g)[0])
        leave_out = np.stack(leave_out)
        se = np.sqrt((J - 1) / J * ((leave_out - leave_out.mean(axis=0)) ** 2).sum(axis=0))

    if output == "all":
        index = None
        values, errors = phi, se
        expected, fx = v_empty, v_full
    else:
        index = int(np.argmax(v_full)) if output == "predicted" else int(output)
        values, errors = phi[:, index], se[:, index]
        expected, fx = float(v_empty[index]), float(v_full[index])

    return {
        "values": values,
        "se": errors,
        "expected_value": expected,
        "fx": fx,
        "output_index": index,
        "efficiency_error": float(np.max(np.abs(phi.sum(axis=0) - delta))),
        "n_coalitions": len(Z),
        "n_value_calls": len(Z) + 2,
        "n_enumerated": design["n_enumerated"],
        "n_pair_draws": D,
        "enumerated_sizes": design["enumerated_sizes"],
        "full_enumeration": design["full_enumeration"],
        "jackknife_groups": J,
        "underdetermined": underdetermined,
        "estimator": estimator,
    }



def make_partition_value_fn(setup, sample_index, assignment, max_elements=25_000_000):
    """
    Value function over the features of a timestep partition
    (assignment: timestep -> feature index), using the Stage 2
    masking wrapper make_group_predict (absent features filled from
    each of the background rows, outputs averaged; the full
    coalition evaluated once on x). Coalitions are evaluated in
    chunks of at most max_elements input values, on top of
    setup["predict"]'s own batching (load_setup(predict_batch_size)).

    Returns (value_fn, counter) where counter["count"] is the
    wrapper's model-evaluation count.
    """

    counter = {"count": 0}
    predict_groups = make_group_predict(
        setup, setup["X_test_shap"][sample_index], np.asarray(assignment), counter
    )
    rows_per_coalition = len(setup["background"]) * setup["sequence_length"]
    chunk = max(1, max_elements // rows_per_coalition)

    def value_fn(masks):
        masks = np.atleast_2d(masks).astype(float)
        return np.concatenate([
            predict_groups(masks[start:start + chunk])
            for start in range(0, len(masks), chunk)
        ])

    return value_fn, counter


def explain_partition(setup, sample_index, assignment, nsamples, seed, **kwargs):
    """
    paired_kernelshap on a timestep partition. Adds
    model_evaluations (the formula B x (U + 1) + 1) and
    model_evaluations_counted (the wrapper's counter) to the result.
    """

    assignment = np.asarray(assignment)
    M = int(assignment.max()) + 1
    value_fn, counter = make_partition_value_fn(setup, sample_index, assignment)
    result = paired_kernelshap(value_fn, M, nsamples, seed, **kwargs)
    result["model_evaluations"] = (
        len(setup["background"]) * (result["n_coalitions"] + 1) + 1
    )
    result["model_evaluations_counted"] = counter["count"]
    return result


def expand_to_timesteps(values, assignment):
    """
    Feature values -> timestep vector, each feature's value split
    equally over its timesteps (same as adaptive v1's
    expand_partition).
    """

    assignment = np.asarray(assignment)
    sizes = np.bincount(assignment)
    return np.asarray(values)[assignment] / sizes[assignment]


def near_equal_partition(sequence_length, feature_count):
    """
    Contiguous partition into feature_count groups whose sizes
    differ by at most one (for counts that do not divide the
    sequence length, e.g. 96 timesteps into 41 groups).
    """

    return np.arange(sequence_length) * feature_count // sequence_length



def brute_force_shapley(value_fn, M):
    """
    Shapley values from the definition, over all 2^M coalitions.
    Returns (phi [M, K], v_table [2^M, K]) with coalitions indexed by
    bitmask (bit i = player i present).
    """

    codes = np.arange(2 ** M)
    masks = ((codes[:, None] >> np.arange(M)[None, :]) & 1).astype(bool)
    v = np.atleast_2d(np.asarray(value_fn(masks), float))
    sizes = masks.sum(axis=1)
    factor = np.array([
        math.factorial(s) * math.factorial(M - s - 1) / math.factorial(M)
        if s < M else 0.0
        for s in range(M + 1)
    ])
    phi = np.zeros((M, v.shape[1]))
    for i in range(M):
        without = codes[~masks[:, i]]
        phi[i] = (factor[sizes[without]][:, None] * (v[without | (1 << i)] - v[without])).sum(axis=0)
    return phi, v


def table_value_fn(v_table):
    """
    Value function that looks coalitions up in a table indexed by
    bitmask (as returned by brute_force_shapley).
    """

    def value_fn(masks):
        masks = np.atleast_2d(masks).astype(bool)
        codes = (masks * (1 << np.arange(masks.shape[1]))).sum(axis=1)
        return v_table[codes]

    return value_fn
