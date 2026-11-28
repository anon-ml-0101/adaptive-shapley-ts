import argparse
import contextlib
import io
import os
import time
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

import explanations.forda_baseline_windowshap as ws
import explanations.forda_baseline_focusing as fc

ws.N_W = 12
ws.CALIBRATION_BLOCKS = 12
fc.START_BLOCKS = 12

from explanations.kernelshap_stability_multiseed import OUTPUT_DIR, load_setup, pairwise_metrics
from explanations.kernelshap_fixed_grouping import fidelity_metrics
from explanations.kernelshap_adaptive_v1 import contiguous_partition
from explanations.faithfulness_shape_matched import faithfulness_shape_matched
from explanations.forda_block_convergence import FAITHFULNESS_FRACTIONS
from explanations.paired_kernelshap import near_equal_partition
from explanations.forda_baseline_common import (
    expand, run_paired, se_predicted_stability, to_resolution,
)
from explanations.forda_baseline_partition import (
    owen_values, partition_grouped, partition_timesteps,
)
DATASET = "ECG200"
PREDICT_BATCH_SIZE = None
EVALUATION_SAMPLES = 20
CALIBRATION_SAMPLES = 10


def choose_evenly_by_confidence(setup, n, exclude=()):
    """Evenly spaced over predicted-class confidence, excluding `exclude`."""
    confidence = setup["predict"](setup["X_test_shap"]).max(axis=1)
    order = [int(i) for i in np.argsort(confidence) if int(i) not in exclude]
    picks = np.linspace(0, len(order) - 1, n).round().astype(int)
    return [order[p] for p in picks]

from explanations.wafer_adaptive import (
    ALL_STRATEGIES, COARSE_NSAMPLES, PROBE_NSAMPLES, MULTIPLIERS, STRATEGIES,
    adaptive_explain, planned_budgets,
)



LENGTH = 96
DEFAULT_K = 3
REFINE_K = DEFAULT_K
BUDGETS = planned_budgets(LENGTH, DEFAULT_K)    # main() resets for --k, --coarse, --probe
SEEDS = [42, 43, 44]
UNIFORM = {"uniform_block8": 8, "uniform_block4": 4, "uniform_block2": 2}
REFERENCE_GAME = "uniform_block4"

REFERENCE_BLOCK = 4
REFERENCE_NSAMPLES = 200000
REFERENCE_SEEDS = [4042, 4043]

STABILITY_RES = 4
FIDELITY_RESOLUTIONS = [4, 8]
FAITHFULNESS_SEGMENTS = [2, 4]
SE_DRAWS = 200

PARITY_MS = [12, 13, 24, 25]
PARITY_FRACTIONS = [0.10, 0.25, 0.50]
EXACT_OWEN_EVALS = 10 ** 6
DIAGNOSTIC_SAMPLES = 4

COARSE = COARSE_NSAMPLES
PROBE = PROBE_NSAMPLES
RUN_STRATEGIES = STRATEGIES


def output_files(refine_k, coarse=COARSE_NSAMPLES, probe_abs=False, held=False, probe=PROBE_NSAMPLES):
    """k=4, coarse 500 keeps the original names; others get _k{K}[_c{N}] suffixes."""
    suffix = ("" if refine_k == DEFAULT_K else f"_k{refine_k}") + ("" if coarse == COARSE_NSAMPLES else f"_c{coarse}") \
        + ("" if probe == PROBE_NSAMPLES else f"_p{probe}") \
        + ("_pa" if probe_abs else "") + ("_held" if held else "")
    prefix = os.path.join(OUTPUT_DIR, "ecg200_baselines" + suffix)
    files = {name: f"{prefix}_{name}.csv" for name in [
        "runs", "scores", "summary", "se_prediction", "se_coverage",
        "partition_parity", "reference_agreement", "windowshap_calibration",
    ]}
    files["raw"] = prefix + "_raw.npy"
    return files


OUTPUT_FILES = output_files(REFINE_K)



def record(raw, rows, i, method, multiplier, seed, values, feature_values, feature_se,
           assignment, total, start, **extra):
    raw[(i, method, multiplier, seed)] = {
        "values": values, "feature_values": feature_values,
        "feature_se": feature_se, "assignment": assignment}
    rows.append({"sample_index": i, "method": method, "multiplier": multiplier,
                 "budget": BUDGETS[multiplier], "seed": seed, "total_evaluations": total,
                 "runtime_seconds": time.perf_counter() - start, **extra})


def run_sample(setup, i, raw, rows, delta):
    """Every method at every budget (and seed) for one sample."""

    for seed in SEEDS:
        start = time.perf_counter()
        for a in adaptive_explain(setup, i, seed, BUDGETS, REFINE_K, COARSE, RUN_STRATEGIES, PROBE):
            record(raw, rows, i, a["method"], a["multiplier"], seed, a["values"],
                   a["feature_values"], a["feature_se"], a["assignment"],
                   a["total_evaluations"], start, efficiency_error=a["efficiency_error"],
                   features=a["features"], selected_blocks=a["selected_blocks"])

    for multiplier, budget in BUDGETS.items():
        for seed in SEEDS:
            for method, size in UNIFORM.items():
                assignment = contiguous_partition(LENGTH, LENGTH // size)
                start = time.perf_counter()
                r = run_paired(setup, i, assignment, (budget - 21) // 20, seed, (0,))
                record(raw, rows, i, method, multiplier, seed, expand(r["values"], assignment),
                       r["values"], r["se"], assignment, r["model_evaluations"], start,
                       efficiency_error=r["efficiency_error"], features=len(r["values"]))

            start = time.perf_counter()
            w = dynamic_windowshap(setup, i, budget, seed, delta)
            record(raw, rows, i, "dynamic_windowshap", multiplier, seed,
                   expand(w["values"], w["assignment"]), w["values"], w["se"], w["assignment"],
                   w["total_evaluations"], start, efficiency_error=w["efficiency_error"],
                   features=w["final_windows"], rounds=w["rounds"],
                   exploration_evaluations=w["exploration_evaluations"],
                   min_window=w["min_window"], max_window=w["max_window"],
                   stop_reason=w["stop_reason"], delta=delta, n_w=ws.N_W)

            start = time.perf_counter()
            f = focusing(setup, i, budget, seed)
            record(raw, rows, i, "focusing", multiplier, seed, f["values"], f["feature_values"],
                   f["feature_se"], f["feature_assignment"], f["total_evaluations"], start,
                   efficiency_error=f["efficiency_error_round1"], features=len(f["feature_values"]),
                   rounds=f["refinement_rounds"], kept_regions=f["kept_regions"],
                   assembled_sum_minus_delta=f["assembled_sum_minus_delta"])

        start = time.perf_counter()
        p = partition_timesteps(setup, i, budget)
        raw[(i, "partition_owen", multiplier, 0)] = {"values": p["values"]}
        rows.append({"sample_index": i, "method": "partition_owen", "multiplier": multiplier,
                     "budget": budget, "seed": 0, "total_evaluations": p["total_evaluations"],
                     "runtime_seconds": time.perf_counter() - start, "features": LENGTH,
                     "max_evals": p["max_evals"]})


def build_reference(setup, i):
    assignment = contiguous_partition(LENGTH, LENGTH // REFERENCE_BLOCK)
    runs = [run_paired(setup, i, assignment, REFERENCE_NSAMPLES, s, (9,)) for s in REFERENCE_SEEDS]
    values = np.mean([r["values"] for r in runs], axis=0)
    se = np.sqrt(np.sum([r["se"] ** 2 for r in runs], axis=0)) / len(runs)
    return {"values": values, "se": se, "evaluations": sum(r["model_evaluations"] for r in runs)}


def partition_parity(setup, samples):
    rows = []
    for i in samples:
        for M in PARITY_MS:
            assignment = near_equal_partition(LENGTH, M)
            exact, full_evals = partition_grouped(setup, i, assignment, EXACT_OWEN_EVALS)
            masks = (full_evals - 1) // 20 + 1
            for fraction in PARITY_FRACTIONS:
                values, evals = partition_grouped(setup, i, assignment, max(2, int(fraction * masks)))
                f = fidelity_metrics(values, exact)
                rows.append({"sample_index": i, "M": M, "parity": "even" if M % 2 == 0 else "odd",
                             "fraction_of_full_traversal": fraction, "evaluations": evals,
                             "full_traversal_evaluations": full_evals,
                             "spearman_vs_full": f["fidelity_spearman"],
                             "normalized_rmse_vs_full": f["fidelity_rmse"] / np.sqrt(np.mean(exact ** 2))})
    return pd.DataFrame(rows)



def score(setup, raw, reference):
    rng = np.random.default_rng(0)
    rows = []
    for (i, method, multiplier, seed), entry in raw.items():
        v = entry["values"]
        row = {"sample_index": i, "method": method, "multiplier": multiplier,
               "budget": BUDGETS[multiplier], "seed": seed}
        for res in FIDELITY_RESOLUTIONS:
            f = fidelity_metrics(to_resolution(v, res), to_resolution(reference[i]["timesteps"], res))
            row[f"fidelity_spearman_res{res}"] = f["fidelity_spearman"]
            row[f"fidelity_top10_res{res}"] = f["fidelity_top10_overlap"]
        for seg in FAITHFULNESS_SEGMENTS:
            for f in faithfulness_shape_matched(setup, i, to_resolution(v, seg), seg, FAITHFULNESS_FRACTIONS):
                pct = int(round(f["fraction"] * 100))
                row[f"deletion_gap_seg{seg}_{pct}pct"] = f["deletion_gap_shape"]
                row[f"insertion_gap_seg{seg}_{pct}pct"] = f["insertion_gap_shape"]
        if "feature_se" in entry and seed == SEEDS[0]:
            row[f"se_predicted_stability_res{STABILITY_RES}"] = se_predicted_stability(
                entry["feature_values"], entry["feature_se"], entry["assignment"],
                STABILITY_RES, rng, SE_DRAWS)
        rows.append(row)
    return pd.DataFrame(rows)


def stability(raw):
    rows = []
    keys = pd.DataFrame(list(raw), columns=["sample_index", "method", "multiplier", "seed"])
    for (i, method, multiplier), g in keys.groupby(["sample_index", "method", "multiplier"]):
        if len(g) < 2:
            rows.append({"sample_index": i, "method": method, "multiplier": multiplier,
                         f"stability_res{STABILITY_RES}": 1.0, "stability_note": "deterministic"})
            continue
        matrix = np.vstack([to_resolution(raw[(i, method, multiplier, s)]["values"], STABILITY_RES)
                            for s in g.seed])
        rows.append({"sample_index": i, "method": method, "multiplier": multiplier,
                     f"stability_res{STABILITY_RES}": pairwise_metrics(matrix)["mean_pairwise_spearman"],
                     "stability_note": f"{len(g)} seeds"})
    return pd.DataFrame(rows)



def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--samples", type=int, choices=[4, 20], default=4)
    parser.add_argument("--k", type=int, default=DEFAULT_K, help="blocks refined by the adaptive method")
    parser.add_argument("--probe-abs", action="store_true",
                        help="also run the probe_abs strategy (outputs get a _pa suffix)")
    parser.add_argument("--probe", type=int, default=PROBE_NSAMPLES,
                        help="coalitions in the adaptive method's probe pass (even; raises every method's budget)")
    parser.add_argument("--held", action="store_true",
                        help="run on the 10 held-out calibration samples instead (outputs get a _held suffix)")
    parser.add_argument("--coarse", type=int, default=COARSE_NSAMPLES,
                        help="coalitions in the adaptive method's coarse pass (even)")
    args = parser.parse_args()

    if args.coarse % 2:
        raise ValueError("--coarse must be even (paired solver)")
    if args.probe % 2:
        raise ValueError("--probe must be even (paired solver)")
    global BUDGETS, REFINE_K, COARSE, PROBE, OUTPUT_FILES, RUN_STRATEGIES
    REFINE_K, COARSE, PROBE = args.k, args.coarse, args.probe
    RUN_STRATEGIES = ALL_STRATEGIES if args.probe_abs else STRATEGIES
    BUDGETS = planned_budgets(LENGTH, REFINE_K, COARSE, PROBE)
    OUTPUT_FILES = output_files(REFINE_K, COARSE, args.probe_abs, args.held, PROBE)

    existing = [p for p in OUTPUT_FILES.values() if os.path.exists(p)]
    if existing and not args.dry_run:
        raise FileExistsError(f"Refusing to overwrite: {existing}")

    with contextlib.redirect_stdout(io.StringIO()):
        setup = load_setup(DATASET, predict_batch_size=PREDICT_BATCH_SIZE)
    assert setup["sequence_length"] == LENGTH

    print("=" * 70)
    print("ECG200: adaptive method and prior-work baselines")
    print("=" * 70)
    print(f"Adaptive k = {REFINE_K}, coarse nsamples = {COARSE}, probe nsamples = {PROBE}; budgets: {BUDGETS}; seeds {SEEDS}")

    evaluation = choose_evenly_by_confidence(setup, EVALUATION_SAMPLES)
    calibration_samples = choose_evenly_by_confidence(setup, CALIBRATION_SAMPLES, exclude=evaluation)
    delta, calibration_rows = calibrate_delta(setup, calibration_samples)
    calibration = pd.DataFrame(calibration_rows)
    print(f"\nWindowSHAP delta calibration on held-out samples {calibration_samples}:")
    print(calibration.round(4).to_string(index=False))
    print(f"delta = {delta:.4f}; n_w = {ws.N_W}")

    samples = list(calibration_samples) if args.held else evaluation[:args.samples]
    print(f"\nEvaluation samples ({len(evaluation)}): {evaluation}; running {len(samples)}"
          + (" (HELD-OUT calibration samples)" if args.held else ""))

    if args.dry_run:
        probe = samples[0]
        raw, rows = {}, []
        start = time.perf_counter()
        run_sample(setup, probe, raw, rows, delta)
        sample_seconds = time.perf_counter() - start
        start = time.perf_counter()
        build_reference(setup, probe)
        reference_seconds = time.perf_counter() - start
        runs = pd.DataFrame(rows)
        print("\nTotal evaluations per method and budget (mean over seeds), probe sample:")
        print(runs.groupby(["method", "multiplier"])["total_evaluations"].mean().unstack().round(0).to_string())
        print(f"\nOne sample: methods {sample_seconds:.0f} s, reference {reference_seconds:.0f} s")
        for n in (4, 20):
            print(f"{n} samples: ~{n * (sample_seconds + reference_seconds) / 60:.0f} min "
                  f"(plus scoring and diagnostics)")
        print("\nDry run: exiting before the full run.")
        return

    raw = {}
    cost_rows, reference, reference_rows = [], {}, []
    for position, i in enumerate(samples, start=1):
        ref = build_reference(setup, i)
        reference[i] = {**ref, "timesteps": np.repeat(ref["values"] / REFERENCE_BLOCK, REFERENCE_BLOCK)}
        reference_rows.append({"sample_index": i, "reference_evaluations": ref["evaluations"],
                               "median_reference_se": float(np.median(ref["se"]))})
        run_sample(setup, i, raw, cost_rows, delta)
        print(f"  sample {i} ({position}/{len(samples)}) done")

    scores = score(setup, raw, reference)
    scores = scores.merge(stability(raw), on=["sample_index", "method", "multiplier"], how="left")
    cost = pd.DataFrame(cost_rows).groupby(["sample_index", "method", "multiplier"])["total_evaluations"].mean()
    scores = scores.merge(cost.rename("total_evaluations").reset_index(),
                          on=["sample_index", "method", "multiplier"], how="left")

    stab_col = f"stability_res{STABILITY_RES}"
    se_col = f"se_predicted_stability_res{STABILITY_RES}"

    coverage_rows = []
    for (i, method, multiplier, seed), entry in raw.items():
        if method == REFERENCE_GAME:
            error = np.abs(entry["feature_values"] - reference[i]["values"])
            coverage_rows.append({
                "sample_index": i, "multiplier": multiplier, "seed": seed,
                "coverage_2se": float((error <= 2 * entry["feature_se"]).mean()),
                "coverage_2se_with_reference": float(
                    (error <= 2 * np.sqrt(entry["feature_se"] ** 2 + reference[i]["se"] ** 2)).mean()),
                "rms_se_over_rms_error": float(np.sqrt(np.mean(entry["feature_se"] ** 2) / np.mean(error ** 2))),
            })
    coverage = pd.DataFrame(coverage_rows).groupby("multiplier").mean(numeric_only=True).drop(
        columns=["sample_index", "seed"]).reset_index()

    per_sample = scores.groupby(["sample_index", "method", "multiplier"]).agg(
        se_predicted=(se_col, "first"), measured=(stab_col, "first")).reset_index().dropna()
    se_rows = []
    for (method, multiplier), g in per_sample.groupby(["method", "multiplier"]):
        se_rows.append({"method": method, "multiplier": multiplier, "n_samples": len(g),
                        "mean_predicted": g.se_predicted.mean(), "mean_measured": g.measured.mean(),
                        "pearson_r": pearsonr(g.se_predicted, g.measured)[0] if len(g) > 2 else np.nan,
                        "spearman_rho": spearmanr(g.se_predicted, g.measured)[0] if len(g) > 2 else np.nan})
    se_prediction = pd.DataFrame(se_rows)

    metric_columns = [c for c in scores.columns if c.startswith(("fidelity", "deletion", "insertion"))]
    summary = scores.groupby(["method", "multiplier"]).agg(
        n_samples=("sample_index", "nunique"), budget=("budget", "first"),
        mean_evaluations=("total_evaluations", "mean"), max_evaluations=("total_evaluations", "max"),
        **{stab_col: (stab_col, "mean"), se_col: (se_col, "mean")},
        **{c: (c, "mean") for c in metric_columns},
    ).reset_index()

    runs = pd.DataFrame(cost_rows)
    calibration.to_csv(OUTPUT_FILES["windowshap_calibration"], index=False)
    for name, df in [("runs", runs), ("scores", scores), ("summary", summary),
                     ("se_prediction", se_prediction), ("se_coverage", coverage),
                     ("reference_agreement", pd.DataFrame(reference_rows))]:
        df.to_csv(OUTPUT_FILES[name], index=False)

    diagnostic = samples[:DIAGNOSTIC_SAMPLES] if (REFINE_K == DEFAULT_K and COARSE == COARSE_NSAMPLES and PROBE == PROBE_NSAMPLES and not args.held) else []
    parity = partition_parity(setup, diagnostic) if diagnostic else pd.DataFrame()
    exact_rows = []
    for i in diagnostic:
        x = setup["X_test_shap"][i]
        cls = int(np.argmax(setup["predict"](x[None, :])[0]))
        exact, rows_used = owen_values(setup["predict"], x, setup["background"], EXACT_OWEN_EVALS, cls)
        for multiplier in BUDGETS:
            approx = raw[(i, "partition_owen", multiplier, 0)]["values"]
            exact_rows.append({
                "sample_index": i, "M": LENGTH, "parity": "timestep tree", "multiplier": multiplier,
                "evaluations": BUDGETS[multiplier], "full_traversal_evaluations": rows_used,
                "spearman_truncated_vs_exact_owen_res4": fidelity_metrics(
                    to_resolution(approx, 4), to_resolution(exact, 4))["fidelity_spearman"],
                "spearman_exact_owen_vs_shapley_reference_res4": fidelity_metrics(
                    to_resolution(exact, 4), to_resolution(reference[i]["timesteps"], 4))["fidelity_spearman"],
            })
    parity = pd.concat([parity, pd.DataFrame(exact_rows)], ignore_index=True)
    if diagnostic:
        parity.to_csv(OUTPUT_FILES["partition_parity"], index=False)
    np.save(OUTPUT_FILES["raw"], {"explanations": raw, "reference": reference}, allow_pickle=True)

    with pd.option_context("display.width", 300, "display.max_columns", 40):
        cols = ["method", "multiplier", "n_samples", "mean_evaluations", "fidelity_spearman_res4",
                "fidelity_spearman_res8", "deletion_gap_seg4_10pct", "insertion_gap_seg4_10pct",
                "deletion_gap_seg2_10pct", "insertion_gap_seg2_10pct", stab_col, se_col]
        print("\nSUMMARY (means over samples and seeds):")
        print(summary[cols].round(3).to_string(index=False))
        print("\nSE-predicted vs measured stability (across samples):")
        print(se_prediction.round(3).to_string(index=False))
        print(f"\nSE coverage, {REFERENCE_GAME} vs the reference (its own game):")
        print(coverage.round(3).to_string(index=False))
        print("\nReference agreement:")
        print(pd.DataFrame(reference_rows).round(3).to_string(index=False))
    print("\nSaved:")
    for path in OUTPUT_FILES.values():
        if os.path.exists(path):
            print(f"  {path}")


from explanations.forda_baseline_windowshap import calibrate_delta, dynamic_windowshap  # noqa: E402
from explanations.forda_baseline_focusing import focusing  # noqa: E402


if __name__ == "__main__":
    main()