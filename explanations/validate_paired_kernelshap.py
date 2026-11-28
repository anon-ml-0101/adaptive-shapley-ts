import argparse
import contextlib
import io
import os
import time
import warnings
import numpy as np
import pandas as pd

from explanations.kernelshap_stability_multiseed import OUTPUT_DIR, load_setup, pairwise_metrics
from explanations.kernelshap_fixed_grouping import fidelity_metrics
import shap

from explanations.kernelshap_adaptive_v1 import contiguous_partition, partition_setup, run_partition
from explanations.parity_padding import needs_padding
from explanations.kernelshap_concentration_seedsplit import ANALYSIS_OUTPUT_FILE as SEEDSPLIT_ANALYSIS_FILE
from explanations.build_padded_reference import load_padded_reference
from explanations.forda_block_convergence import RAW_OUTPUT_FILE as FORDA_BLOCK_RAW_FILE
from explanations.forda_fine_grained_convergence import (
    DATASET as FORDA, PREDICT_BATCH_SIZE as FORDA_BATCH, select_samples as forda_samples,
)
from explanations.paired_kernelshap import (
    brute_force_shapley, explain_partition, make_partition_value_fn,
    near_equal_partition, paired_kernelshap, table_value_fn,
)



SEEDS = [42, 43, 44, 45, 46]
REFERENCE_SEEDS = [2042, 2043]          # unused anywhere else in the project
FORDA_SEEDS = [42, 43, 44]

EXACT_MS = list(range(5, 11))
EXACT_TOLERANCE = 1e-8
EFFICIENCY_TOLERANCE = 1e-10

PARITY_MS = [41, 42, 43, 44]
PARITY_BUDGETS = [744, 5000]
PARITY_GAP = 0.05
REFERENCE_NSAMPLES_PARITY = 50000

FINE_NSAMPLES = 1000
FINE_TOLERANCE = 0.01                   # "at least as good", minus noise
SE_BUDGETS = [1000, 2000, 5000]
SE_SEEDS = SEEDS[:3]                    # at 2000 / 5000 (1000 reuses check d)
REFERENCE_NSAMPLES_FINE = 100000
COVERAGE_RANGE = (0.90, 0.98)

FORDA_GAMES = {20: [200, 500, 2000], 100: [1000, 5000, 20000]}
FORDA_REFERENCE_KEY = "sample_{i}_block_25_nsamples_100000_seed_{s}"

RUNTIME_REPEATS = 5
ESTIMATOR_GAMES = {42: [744, 5000], 96: [1000, 5000]}

PADDED_SHAP_FILE = os.path.join(OUTPUT_DIR, "kernelshap_adaptive_v1_ecg200_parity_padref.npy")

PREFIX = os.path.join(OUTPUT_DIR, "paired_kernelshap_validation")
TABLES = ["exactness", "parity", "fine", "se", "forda", "cost", "runtime",
          "estimator", "summary"]
OUTPUT_FILES = {name: f"{PREFIX}_{name}.csv" for name in TABLES}
OUTPUT_FILES["raw"] = PREFIX + "_raw.npy"



def ecg_samples():
    """
    FINE_SAMPLES: 20 of the 55 Stage 1 samples, evenly spaced in
    predicted probability. PARITY_SAMPLES: sample 0 plus 4 of those,
    spread over the same range.
    """

    samples = pd.read_csv(SEEDSPLIT_ANALYSIS_FILE).sort_values("predicted_probability")
    order = samples["sample_index"].to_numpy()
    fine = [int(order[i]) for i in np.linspace(0, len(order) - 1, 20).round().astype(int)]
    if 0 not in fine:
        fine[int(np.argmin([abs(x) for x in fine]))] = 0
    others = [i for i in fine if i != 0]
    parity = [0] + [others[j] for j in np.linspace(0, len(others) - 1, 4).round().astype(int)]
    return sorted(set(fine)), parity



class Log:
    def __init__(self):
        self.cost = []
        self.raw = {}


def quiet():
    stack = contextlib.ExitStack()
    stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
    stack.enter_context(warnings.catch_warnings())
    warnings.simplefilter("ignore")
    return stack


def solver(log, setup, check, i, assignment, nsamples, seed, **kwargs):
    setup["evaluation_counter"]["count"] = 0
    start = time.perf_counter()
    M_features = int(np.max(assignment)) + 1
    kwargs.setdefault("stream_key", (M_features, int(nsamples), int(i)))
    with quiet():
        r = explain_partition(setup, i, assignment, nsamples, seed, **kwargs)
    r["runtime_seconds"] = time.perf_counter() - start
    M = int(np.max(assignment)) + 1
    log.cost.append({
        "check": check, "dataset": setup["dataset"], "sample_index": i, "M": M,
        "nsamples": nsamples, "seed": seed, "estimator": r["estimator"],
        "stream_key": "seed, M, nsamples, sample_index",
        "n_coalitions": r["n_coalitions"], "n_enumerated": r["n_enumerated"],
        "n_pair_draws": r["n_pair_draws"],
        "evaluations_formula": r["model_evaluations"],
        "evaluations_wrapper": r["model_evaluations_counted"],
        "evaluations_predict_counter": setup["evaluation_counter"]["count"],
        "efficiency_error": r["efficiency_error"],
        "runtime_seconds": r["runtime_seconds"],
        "underdetermined": r["underdetermined"],
    })
    log.raw[f"{check}|{setup['dataset']}|{i}|M{M}|n{nsamples}|s{seed}|{r['estimator']}"] = (
        r["values"], r["se"]
    )
    return r


def shap_run(setup, i, assignment, nsamples, seed, padded):
    with quiet():
        values, row = run_partition(setup, i, np.asarray(assignment), nsamples, seed, padded)
    return values, row


def shap_run_no_lars(setup, i, assignment, nsamples, seed, padded):
    """
    shap KernelExplainer on the same partition game as run_partition
    (partition_setup wrapper; inert feature appended for sampled
    even-M passes when padded), but with l1_reg=False.
    Returns (values [M], row with runtime_seconds, model_evaluations).
    """

    explained = partition_setup(setup, i, np.asarray(assignment))
    M = explained["sequence_length"]
    predict = explained["predict"]
    x = explained["X_test_shap"][i]
    background = explained["background"]
    pad = padded and needs_padding(M, nsamples)
    if pad:
        x = np.append(x, 1.0)
        background = np.hstack([background, np.zeros((len(background), 1))])
        base_predict = predict
        predict = lambda X: base_predict(np.atleast_2d(np.asarray(X))[:, :M])
    predicted_class = int(np.argmax(explained["predict"](explained["X_test_shap"][i][None, :])[0]))

    np.random.seed(seed)
    explained["evaluation_counter"]["count"] = 0
    start = time.perf_counter()
    with quiet():
        explainer = shap.KernelExplainer(predict, background)
        raw = explainer.shap_values(x[None, :], nsamples=nsamples, l1_reg=False)
    runtime = time.perf_counter() - start
    features = M + int(pad)
    values = np.asarray(raw)
    if isinstance(raw, list):
        values = np.asarray(raw[predicted_class]).reshape(-1)
    elif values.shape[1] == features:
        values = values[0, :, predicted_class]
    else:
        values = values[0, predicted_class, :]
    return values[:M], {"runtime_seconds": runtime,
                        "model_evaluations": explained["evaluation_counter"]["count"]}


def reference(log, setup, check, i, assignment, nsamples):
    runs = [solver(log, setup, check + "_reference", i, assignment, nsamples, s)
            for s in REFERENCE_SEEDS]
    values = np.mean([r["values"] for r in runs], axis=0)
    se = np.sqrt(np.sum([r["se"] ** 2 for r in runs], axis=0)) / len(runs)
    return values, se


def fidelity(values, ref):
    f = fidelity_metrics(values, ref)
    return {
        "fidelity_spearman": f["fidelity_spearman"],
        "normalized_rmse": f["fidelity_rmse"] / np.sqrt(np.mean(ref ** 2)),
    }


def coverage_rows(values, se, ref, ref_se):
    error = np.abs(values - ref)
    combined = np.sqrt(se ** 2 + ref_se ** 2)
    return {
        "n_attributions": len(values),
        "covered_2se": int((error <= 2 * se).sum()),
        "covered_2se_with_reference": int((error <= 2 * combined).sum()),
        "sum_sq_error": float((error ** 2).sum()),
        "median_se": float(np.median(se)),
        "median_reference_se": float(np.median(ref_se)),
    }



def check_exactness(log, setup):
    rows = []
    rng = np.random.default_rng(0)
    for M in EXACT_MS:
        assignment = near_equal_partition(setup["sequence_length"], M)
        value_fn, _ = make_partition_value_fn(setup, 0, assignment)
        phi_bf, table = brute_force_shapley(value_fn, M)
        cached = table_value_fn(table)
        for estimator in ["consistent", "unbiased"]:
            r = paired_kernelshap(cached, M, 2 ** M, seed=42, output="all", estimator=estimator)
            live = paired_kernelshap(value_fn, M, 2 ** M, seed=42, output="all", estimator=estimator)
            rows.append({
                "game": "ECG200 sample 0 (cached table)", "M": M, "estimator": estimator,
                "max_abs_diff": float(np.abs(r["values"] - phi_bf).max()),
                "max_abs_diff_live_model": float(np.abs(live["values"] - phi_bf).max()),
                "max_se": float(np.abs(r["se"]).max()),
                "efficiency_error": r["efficiency_error"],
            })
        synthetic = rng.normal(size=(2 ** M, 2))
        phi_s, _ = brute_force_shapley(table_value_fn(synthetic), M)
        for estimator in ["consistent", "unbiased"]:
            r = paired_kernelshap(table_value_fn(synthetic), M, 2 ** M, seed=42,
                                  output="all", estimator=estimator)
            rows.append({
                "game": "random table (2 outputs)", "M": M, "estimator": estimator,
                "max_abs_diff": float(np.abs(r["values"] - phi_s).max()),
                "max_abs_diff_live_model": np.nan,
                "max_se": float(np.abs(r["se"]).max()),
                "efficiency_error": r["efficiency_error"],
            })
    return pd.DataFrame(rows)


def check_parity(log, setup, samples):
    rows, se_rows, refs = [], [], {}
    for i in samples:
        for M in PARITY_MS:
            assignment = near_equal_partition(setup["sequence_length"], M)
            ref, ref_se = reference(log, setup, "parity", i, assignment, REFERENCE_NSAMPLES_PARITY)
            refs[(i, M)] = (ref, ref_se)
            for nsamples in PARITY_BUDGETS:
                for method in ["paired_kernelshap", "shap_unpadded", "shap_padded"]:
                    vectors, runtimes, evaluations = [], [], []
                    for seed in SEEDS:
                        if method == "paired_kernelshap":
                            r = solver(log, setup, "parity", i, assignment, nsamples, seed)
                            vectors.append(r["values"])
                            runtimes.append(r["runtime_seconds"])
                            evaluations.append(r["model_evaluations"])
                            se_rows.append({"check": "parity", "sample_index": i, "M": M,
                                            "nsamples": nsamples, "seed": seed,
                                            **coverage_rows(r["values"], r["se"], ref, ref_se)})
                        else:
                            values, row = shap_run_no_lars(setup, i, assignment, nsamples, seed,
                                                           method == "shap_padded")
                            vectors.append(values)
                            runtimes.append(row["runtime_seconds"])
                            evaluations.append(row["model_evaluations"])
                    fid = pd.DataFrame([fidelity(v, ref) for v in vectors]).mean()
                    rows.append({
                        "sample_index": i, "M": M, "parity": "even" if M % 2 == 0 else "odd",
                        "nsamples": nsamples, "method": method, "seeds": " ".join(map(str, SEEDS)),
                        "shap_l1_reg": "False" if method != "paired_kernelshap" else "",
                        "reference": f"paired_kernelshap n={REFERENCE_NSAMPLES_PARITY} seeds {REFERENCE_SEEDS}",
                        "stability_spearman": pairwise_metrics(np.vstack(vectors))["mean_pairwise_spearman"],
                        **fid,
                        "runtime_seconds": np.mean(runtimes),
                        "model_evaluations": np.mean(evaluations),
                    })
    return pd.DataFrame(rows), se_rows, refs


def check_fine(log, setup, samples):
    identity = np.arange(setup["sequence_length"])
    padded_ref = load_padded_reference()
    padded_shap = np.load(PADDED_SHAP_FILE, allow_pickle=True).item()
    rows, runs = [], {}
    for i in samples:
        for method in ["paired_kernelshap", "shap_padded (saved)"]:
            if method == "paired_kernelshap":
                results = [solver(log, setup, "fine", i, identity, FINE_NSAMPLES, s) for s in SEEDS]
                runs[i] = results
                vectors = [r["values"] for r in results]
            else:
                vectors = [padded_shap[f"sample_{i}_fine_grained_k0_seed_{s}"] for s in SEEDS]
            fid = pd.DataFrame([fidelity_metrics(v, padded_ref[i]) for v in vectors]).mean()
            rows.append({
                "sample_index": i, "method": method, "M": 96, "nsamples": FINE_NSAMPLES,
                "seeds": " ".join(map(str, SEEDS)),
                "reference": "padded shap, seeds 47-51, nsamples 5000",
                "fidelity_spearman": fid["fidelity_spearman"],
                "fidelity_top10_overlap": fid["fidelity_top10_overlap"],
                "stability_spearman": pairwise_metrics(np.vstack(vectors))["mean_pairwise_spearman"],
            })
    return pd.DataFrame(rows), runs


def check_se(log, setup, samples, fine_runs):
    identity = np.arange(setup["sequence_length"])
    rows, refs = [], {}
    for i in samples:
        ref, ref_se = reference(log, setup, "se", i, identity, REFERENCE_NSAMPLES_FINE)
        refs[i] = (ref, ref_se)
        for nsamples in SE_BUDGETS:
            if nsamples == FINE_NSAMPLES:
                results = list(zip(SEEDS, fine_runs[i]))
            else:
                results = [(s, solver(log, setup, "se", i, identity, nsamples, s)) for s in SE_SEEDS]
            for seed, r in results:
                rows.append({"check": "se", "sample_index": i, "M": 96, "nsamples": nsamples,
                             "seed": seed, **coverage_rows(r["values"], r["se"], ref, ref_se)})
    return rows, refs


def summarize_coverage(rows):
    df = pd.DataFrame(rows)
    out = df.groupby(["check", "M", "nsamples"]).agg(
        runs=("seed", "size"),
        n_attributions=("n_attributions", "sum"),
        covered_2se=("covered_2se", "sum"),
        covered_2se_with_reference=("covered_2se_with_reference", "sum"),
        sum_sq_error=("sum_sq_error", "sum"),
        median_se=("median_se", "median"),
        median_reference_se=("median_reference_se", "median"),
    ).reset_index()
    out["coverage_2se"] = out["covered_2se"] / out["n_attributions"]
    out["coverage_2se_with_reference"] = out["covered_2se_with_reference"] / out["n_attributions"]
    out["rms_error"] = np.sqrt(out["sum_sq_error"] / out["n_attributions"])
    out["median_se_over_rms_error"] = out["median_se"] / out["rms_error"]
    return out, df


def check_forda(log, forda):
    samples = [int(i) for i in forda_samples(forda)["sample_index"]]
    raw = np.load(FORDA_BLOCK_RAW_FILE, allow_pickle=True).item()
    rows, se_rows = [], []
    for i in samples:
        ref20 = np.array([raw[FORDA_REFERENCE_KEY.format(i=i, s=s)] for s in FORDA_SEEDS])
        ref, ref_se = ref20.mean(axis=0), ref20.std(axis=0, ddof=1) / np.sqrt(len(ref20))
        for M, budgets in FORDA_GAMES.items():
            assignment = contiguous_partition(forda["sequence_length"], M)
            for nsamples in budgets:
                for method in ["paired_kernelshap", "shap_unpadded", "shap_padded"]:
                    vectors, runtimes = [], []
                    for seed in FORDA_SEEDS:
                        if method == "paired_kernelshap":
                            r = solver(log, forda, "forda", i, assignment, nsamples, seed)
                            vectors.append(r["values"])
                            runtimes.append(r["runtime_seconds"])
                            if M == 20:
                                se_rows.append({"check": "forda", "sample_index": i, "M": M,
                                                "nsamples": nsamples, "seed": seed,
                                                **coverage_rows(r["values"], r["se"], ref, ref_se)})
                        else:
                            values, row = shap_run(forda, i, assignment, nsamples, seed,
                                                   method == "shap_padded")
                            vectors.append(values)
                            runtimes.append(row["runtime_seconds"])
                    row = {
                        "sample_index": i, "M": M, "nsamples": nsamples, "method": method,
                        "seeds": " ".join(map(str, FORDA_SEEDS)),
                        "shap_l1_reg": "num_features(M) (pipeline)" if method != "paired_kernelshap" else "",
                        "stability_spearman": pairwise_metrics(np.vstack(vectors))["mean_pairwise_spearman"],
                        "runtime_seconds": np.mean(runtimes),
                    }
                    if M == 20:
                        row["reference"] = "shap padded block 25, nsamples 100000, seeds 42-44"
                        row.update(pd.DataFrame([fidelity(v, ref) for v in vectors]).mean().to_dict())
                    rows.append(row)
    return pd.DataFrame(rows), se_rows


def check_runtime(log, setup):
    identity = np.arange(setup["sequence_length"])
    rows = []
    for method in ["paired_kernelshap", "paired_kernelshap (no SE)", "shap_unpadded", "shap_padded"]:
        times = []
        for repeat in range(RUNTIME_REPEATS):
            seed = SEEDS[repeat % len(SEEDS)]
            if method.startswith("paired"):
                r = solver(log, setup, "runtime", 0, identity, FINE_NSAMPLES, seed,
                           return_se=method == "paired_kernelshap")
                times.append(r["runtime_seconds"])
            else:
                start = time.perf_counter()
                shap_run(setup, 0, identity, FINE_NSAMPLES, seed, method == "shap_padded")
                times.append(time.perf_counter() - start)
        rows.append({"method": method, "M": 96, "nsamples": FINE_NSAMPLES, "sample_index": 0,
                     "repeats": RUNTIME_REPEATS, "median_seconds": float(np.median(times))})
    df = pd.DataFrame(rows)
    shap_time = df.loc[df["method"] == "shap_unpadded", "median_seconds"].iloc[0]
    df["ratio_to_shap_unpadded"] = df["median_seconds"] / shap_time
    return df


def check_estimator(log, setup, samples, parity_refs, fine_refs):
    rows = []
    for M, budgets in ESTIMATOR_GAMES.items():
        assignment = near_equal_partition(setup["sequence_length"], M)
        for i in samples:
            ref = parity_refs[(i, M)][0] if M in PARITY_MS else fine_refs[i][0]
            for nsamples in budgets:
                for estimator in ["consistent", "unbiased"]:
                    results = [solver(log, setup, "estimator", i, assignment, nsamples, s,
                                      estimator=estimator) for s in SEEDS]
                    vectors = [r["values"] for r in results]
                    rows.append({
                        "sample_index": i, "M": M, "nsamples": nsamples, "estimator": estimator,
                        "seeds": " ".join(map(str, SEEDS)),
                        "stability_spearman": pairwise_metrics(np.vstack(vectors))["mean_pairwise_spearman"],
                        **pd.DataFrame([fidelity(v, ref) for v in vectors]).mean().to_dict(),
                        "mean_se": float(np.mean([r["se"].mean() for r in results])),
                    })
    return pd.DataFrame(rows)



def plan(fine_samples, parity_samples):
    """
    Planned KernelSHAP calls as (check, dataset, method, M, nsamples, count).
    """

    p = []
    for M in PARITY_MS:
        p.append(("c", "ECG200", "paired", M, REFERENCE_NSAMPLES_PARITY, len(parity_samples) * len(REFERENCE_SEEDS)))
        for n in PARITY_BUDGETS:
            for method in ["paired", "shap_unpadded", "shap_padded"]:
                p.append(("c", "ECG200", method, M, n, len(parity_samples) * len(SEEDS)))
    p.append(("d", "ECG200", "paired", 96, FINE_NSAMPLES, len(fine_samples) * len(SEEDS)))
    p.append(("e", "ECG200", "paired", 96, REFERENCE_NSAMPLES_FINE, len(fine_samples) * len(REFERENCE_SEEDS)))
    for n in SE_BUDGETS:
        if n != FINE_NSAMPLES:
            p.append(("e", "ECG200", "paired", 96, n, len(fine_samples) * len(SE_SEEDS)))
    for M, budgets in FORDA_GAMES.items():
        for n in budgets:
            for method in ["paired", "shap_unpadded", "shap_padded"]:
                p.append(("f", "FordA", method, M, n, 4 * len(FORDA_SEEDS)))
    for method in ["paired", "paired", "shap_unpadded", "shap_padded"]:
        p.append(("h", "ECG200", method, 96, FINE_NSAMPLES, RUNTIME_REPEATS))
    for M, budgets in ESTIMATOR_GAMES.items():
        for n in budgets:
            p.append(("i", "ECG200", "paired", M, n, len(parity_samples) * len(SEEDS) * 2))
    df = pd.DataFrame(p, columns=["check", "dataset", "method", "M", "nsamples", "calls"])
    df["evaluations"] = df["calls"] * (20 * df["nsamples"] + 21)
    return df


def time_call(setup, dataset, method, M, nsamples):
    assignment = (near_equal_partition(setup["sequence_length"], M) if dataset == "ECG200"
                  else contiguous_partition(setup["sequence_length"], M))
    start = time.perf_counter()
    if method == "paired":
        with quiet():
            explain_partition(setup, 0 if dataset == "ECG200" else 286, assignment, nsamples, 1)
    else:
        shap_run(setup, 0 if dataset == "ECG200" else 286, assignment, nsamples, 1,
                 method == "shap_padded")
    return time.perf_counter() - start



def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    existing = [p for p in OUTPUT_FILES.values() if os.path.exists(p)]
    if existing and not args.dry_run:
        raise FileExistsError(f"Refusing to overwrite: {existing}")

    with contextlib.redirect_stdout(io.StringIO()):
        ecg = load_setup("ECG200")
        forda = load_setup(FORDA, predict_batch_size=FORDA_BATCH)
    fine_samples, parity_samples = ecg_samples()

    print("=" * 70)
    print("Paired KernelSHAP validation")
    print("=" * 70)
    print(f"ECG200 fine samples (20): {fine_samples}")
    print(f"ECG200 parity samples: {parity_samples}")
    print(f"Seeds {SEEDS}; references: paired_kernelshap seeds {REFERENCE_SEEDS}")

    planned = plan(fine_samples, parity_samples)
    print()
    print("Planned KernelSHAP work (check a is 2^M <= 1024 coalitions per game, negligible):")
    summary = planned.groupby(["check", "dataset", "method"]).agg(
        calls=("calls", "sum"), evaluations=("evaluations", "sum")).reset_index()

    rates = {}
    for (dataset, method, M), group in planned.groupby(["dataset", "method", "M"]):
        n = int(min(group["nsamples"].min() * 2, 5000))
        setup = ecg if dataset == "ECG200" else forda
        seconds = time_call(setup, dataset, method, M, n)
        rates[(dataset, method, M)] = seconds / (20 * n + 21)
    planned["seconds"] = [
        rates[(d, m, M)] * e for d, m, M, e in
        zip(planned["dataset"], planned["method"], planned["M"], planned["evaluations"])
    ]
    by_check = planned.groupby(["check", "dataset", "method"]).agg(
        calls=("calls", "sum"), evaluations=("evaluations", "sum"), est_seconds=("seconds", "sum")
    ).reset_index()
    with pd.option_context("display.width", 200):
        print(by_check.round(1).to_string(index=False))
    print()
    print(
        f"Total: {planned['calls'].sum()} calls, {planned['evaluations'].sum() / 1e6:.0f}M model "
        f"evaluations, estimated ~{planned['seconds'].sum() / 60:.1f} min "
        "(linear scaling from one probe per game; excludes scoring, which is negligible)"
    )
    print("Per-check estimate (min):",
          planned.groupby("check")["seconds"].sum().div(60).round(1).to_dict())

    if args.dry_run:
        print("\nDry run: exiting before the validation.")
        return

    print()
    print("Seeding: solver runs in checks c-i use SeedSequence([seed, M, nsamples, sample_index]); "
          "check a is fully enumerated (seed irrelevant).")
    print("shap: check c uses l1_reg=False (pipeline default LARS NOT used); checks f and h use "
          "the pipeline runner with LARS num_features(M).")

    log = Log()
    tables = {}
    tables["exactness"] = check_exactness(log, ecg)
    tables["parity"], se_parity, parity_refs = check_parity(log, ecg, parity_samples)
    tables["fine"], fine_runs = check_fine(log, ecg, fine_samples)
    se_fine, fine_refs = check_se(log, ecg, fine_samples, fine_runs)
    tables["forda"], se_forda = check_forda(log, forda)
    coverage, se_detail = summarize_coverage(se_parity + se_fine + se_forda)
    tables["se"] = coverage
    tables["runtime"] = check_runtime(log, ecg)
    tables["estimator"] = check_estimator(log, ecg, parity_samples, parity_refs, fine_refs)
    tables["cost"] = pd.DataFrame(log.cost)

    s = []

    def add(check, criterion, threshold, value, passed, note=""):
        s.append({"check": check, "criterion": criterion, "threshold": threshold,
                  "value": value, "pass": None if passed is None else bool(passed),
                  "note": note})

    ex = tables["exactness"]
    add("a", "max |phi - brute force| at full enumeration (cached table)", EXACT_TOLERANCE,
        ex["max_abs_diff"].max(), ex["max_abs_diff"].max() < EXACT_TOLERANCE)
    add("a", "SE at full enumeration", 0.0, ex["max_se"].max(), ex["max_se"].max() == 0)
    cost = tables["cost"]
    add("b", "max efficiency error, all runs", EFFICIENCY_TOLERANCE,
        cost["efficiency_error"].max(), cost["efficiency_error"].max() < EFFICIENCY_TOLERANCE)
    par = tables["parity"].groupby(["method", "nsamples", "M"])[["stability_spearman", "fidelity_spearman", "normalized_rmse"]].mean()
    for method in par.index.get_level_values(0).unique():
        for n in PARITY_BUDGETS:
            p = par.loc[(method, n)]
            for metric in ["stability_spearman", "fidelity_spearman"]:
                gaps = [abs(p.loc[42, metric] - (p.loc[41, metric] + p.loc[43, metric]) / 2),
                        abs(p.loc[44, metric] - p.loc[43, metric])]
                add("c", f"{method} n={n}: max |even - adjacent odd| {metric}", PARITY_GAP,
                    max(gaps), (max(gaps) <= PARITY_GAP) if method == "paired_kernelshap" else None,
                    "not graded (shap, l1_reg=False)" if method != "paired_kernelshap" else "graded")
    fine = tables["fine"].groupby("method")[["fidelity_spearman", "stability_spearman"]].mean()
    for metric in ["fidelity_spearman", "stability_spearman"]:
        a, b = fine.loc["paired_kernelshap", metric], fine.loc["shap_padded (saved)", metric]
        add("d", f"{metric}: paired - padded shap", -FINE_TOLERANCE, a - b, a - b >= -FINE_TOLERANCE,
            f"paired {a:.3f}, padded shap {b:.3f}")
    for row in coverage.to_dict("records"):
        add("e", f"coverage +/-2SE {row['check']} M={row['M']} n={row['nsamples']}",
            f"{COVERAGE_RANGE}", row["coverage_2se"],
            COVERAGE_RANGE[0] <= row["coverage_2se"] <= COVERAGE_RANGE[1],
            f"with reference SE: {row['coverage_2se_with_reference']:.3f}; "
            f"median SE / RMS error {row['median_se_over_rms_error']:.2f}")
    add("f", "FordA runs completed (chunked prediction)", "", len(tables["forda"]), True,
        "shap here: pipeline default l1_reg=num_features(M)")
    mismatch = int(((cost["evaluations_formula"] != cost["evaluations_wrapper"])
                    | (cost["evaluations_formula"] != cost["evaluations_predict_counter"])).sum())
    add("g", "runs with formula != counters", 0, mismatch, mismatch == 0, f"{len(cost)} runs")
    rt = tables["runtime"].set_index("method")
    add("h", "runtime ratio paired / shap unpadded (M=96, n=1000)", "", rt.loc["paired_kernelshap", "ratio_to_shap_unpadded"], True)
    tables["summary"] = pd.DataFrame(s)

    for name in TABLES:
        tables[name].to_csv(OUTPUT_FILES[name], index=False)
    se_detail.to_csv(PREFIX + "_se_runs.csv", index=False)
    np.save(OUTPUT_FILES["raw"], log.raw, allow_pickle=True)

    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 70):
        for name in TABLES:
            print(f"\n=== {name} ===")
            df = tables[name]
            if name == "parity":
                df = df.groupby(["method", "nsamples", "M"])[["stability_spearman", "fidelity_spearman", "normalized_rmse", "runtime_seconds"]].mean().reset_index()
            elif name == "fine":
                df = df.groupby("method")[["fidelity_spearman", "fidelity_top10_overlap", "stability_spearman"]].mean().reset_index()
            elif name == "forda":
                df = df.groupby(["M", "nsamples", "method"]).mean(numeric_only=True).drop(columns="sample_index").reset_index()
            elif name == "estimator":
                df = df.groupby(["M", "nsamples", "estimator"]).mean(numeric_only=True).drop(columns="sample_index").reset_index()
            elif name == "cost":
                df = df.groupby("check").agg(runs=("M", "size"), max_efficiency_error=("efficiency_error", "max")).reset_index()
            print(df.round(4).to_string(index=False))
    print("\nSaved:")
    for path in list(OUTPUT_FILES.values()) + [PREFIX + "_se_runs.csv"]:
        print(f"  {path}")


if __name__ == "__main__":
    main()
