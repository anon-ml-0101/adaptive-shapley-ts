import argparse
import contextlib
import io
import os
import time
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from explanations.kernelshap_stability_multiseed import OUTPUT_DIR, load_setup, pairwise_metrics
from explanations.kernelshap_fixed_grouping import fidelity_metrics
from explanations.kernelshap_adaptive_v1 import contiguous_partition
from explanations.faithfulness_shape_matched import faithfulness_shape_matched
from explanations.forda_block_convergence import FAITHFULNESS_FRACTIONS
from explanations.forda_fine_grained_convergence import (
    DATASET, PREDICT_BATCH_SIZE, select_samples,
)
from explanations.forda_adaptive_v1 import (
    OUTPUT_FILES as ADAPTIVE_FILES, REFERENCE_FILES as OLD_REFERENCE_FILES,
    FRESH_REFERENCE_SEEDS as OLD_REFERENCE_SEEDS,
)
from explanations.paired_kernelshap import near_equal_partition
from explanations.forda_baseline_common import (
    expand, run_paired, se_predicted_stability, to_resolution,
)
from explanations.forda_baseline_windowshap import (
    N_W, calibrate_delta, dynamic_windowshap,
)
from explanations.forda_baseline_focusing import focusing
from explanations.forda_baseline_partition import (
    owen_values, partition_grouped, partition_timesteps,
)



BUDGETS = {1: 38002, 4: 92002, 16: 308002}
SEEDS = [42, 43, 44]
UNIFORM = {"uniform_block25": 25, "uniform_block10": 10, "uniform_block5": 5}

REFERENCE_NSAMPLES = 200000
REFERENCE_SEEDS = [4042, 4043]
EXTRA_SAMPLES = 16
CALIBRATION_SAMPLES = 10              # held out: disjoint from the 20 evaluation samples

FIDELITY_RESOLUTIONS = [10, 50]
FAITHFULNESS_SEGMENTS = [5, 10]
SE_DRAWS = 200

PARITY_MS = [20, 21, 50, 51]
PARITY_FRACTIONS = [0.10, 0.25, 0.50]
EXACT_OWEN_EVALS = 10 ** 6            # > the 168,620 masks of a full traversal

PREFIX = os.path.join(OUTPUT_DIR, "forda_baselines")
OUTPUT_FILES = {name: f"{PREFIX}_{name}.csv" for name in [
    "runs", "scores", "summary", "se_prediction", "se_coverage",
    "partition_parity", "reference_agreement", "windowshap_calibration",
]}
OUTPUT_FILES["raw"] = PREFIX + "_raw.npy"



def choose_samples(setup, n_samples):
    """
    The 4 samples of forda_adaptive_v1, plus (n_samples = 20) 16 more
    evenly spaced over predicted-class probability, excluding those 4.
    """

    original = [int(i) for i in select_samples(setup)["sample_index"]]
    if n_samples == len(original):
        return original, original
    confidence = setup["predict"](setup["X_test_shap"]).max(axis=1)
    order = [int(i) for i in np.argsort(confidence) if int(i) not in original]
    picks = np.linspace(0, len(order) - 1, EXTRA_SAMPLES).round().astype(int)
    return original + [order[p] for p in picks], original


def choose_calibration_samples(setup):
    """
    CALIBRATION_SAMPLES test samples, evenly spaced over predicted-class
    probability, disjoint from the 20-sample evaluation set.
    """

    evaluation, _ = choose_samples(setup, 20)
    confidence = setup["predict"](setup["X_test_shap"]).max(axis=1)
    order = [int(i) for i in np.argsort(confidence) if int(i) not in evaluation]
    picks = np.linspace(0, len(order) - 1, CALIBRATION_SAMPLES + 2)[1:-1].round().astype(int)
    return [order[p] for p in picks]



def run_sample(setup, i, raw, rows, delta):
    """
    Every method at every budget (and seed) for one sample.
    """

    for multiplier, budget in BUDGETS.items():
        for seed in SEEDS:
            for method, size in UNIFORM.items():
                assignment = contiguous_partition(setup["sequence_length"], setup["sequence_length"] // size)
                start = time.perf_counter()
                r = run_paired(setup, i, assignment, (budget - 21) // 20, seed, (0,))
                raw[(i, method, multiplier, seed)] = {
                    "values": expand(r["values"], assignment), "feature_values": r["values"],
                    "feature_se": r["se"], "assignment": assignment}
                rows.append({"sample_index": i, "method": method, "multiplier": multiplier,
                             "budget": budget, "seed": seed, "total_evaluations": r["model_evaluations"],
                             "runtime_seconds": time.perf_counter() - start,
                             "efficiency_error": r["efficiency_error"], "features": len(r["values"])})

            start = time.perf_counter()
            w = dynamic_windowshap(setup, i, budget, seed, delta)
            raw[(i, "dynamic_windowshap", multiplier, seed)] = {
                "values": expand(w["values"], w["assignment"]), "feature_values": w["values"],
                "feature_se": w["se"], "assignment": w["assignment"]}
            rows.append({"sample_index": i, "method": "dynamic_windowshap", "multiplier": multiplier,
                         "budget": budget, "seed": seed, "total_evaluations": w["total_evaluations"],
                         "runtime_seconds": time.perf_counter() - start,
                         "efficiency_error": w["efficiency_error"], "features": w["final_windows"],
                         "rounds": w["rounds"], "exploration_evaluations": w["exploration_evaluations"],
                         "min_window": w["min_window"], "max_window": w["max_window"],
                         "stop_reason": w["stop_reason"], "delta": delta, "n_w": N_W})

            start = time.perf_counter()
            f = focusing(setup, i, budget, seed)
            raw[(i, "focusing", multiplier, seed)] = {
                "values": f["values"], "feature_values": f["feature_values"],
                "feature_se": f["feature_se"], "assignment": f["feature_assignment"]}
            rows.append({"sample_index": i, "method": "focusing", "multiplier": multiplier,
                         "budget": budget, "seed": seed, "total_evaluations": f["total_evaluations"],
                         "runtime_seconds": time.perf_counter() - start,
                         "efficiency_error": f["efficiency_error_round1"],
                         "features": len(f["feature_values"]), "rounds": f["refinement_rounds"],
                         "kept_regions": f["kept_regions"],
                         "assembled_sum_minus_delta": f["assembled_sum_minus_delta"]})

        start = time.perf_counter()
        p = partition_timesteps(setup, i, budget)
        raw[(i, "partition_owen", multiplier, 0)] = {"values": p["values"]}
        rows.append({"sample_index": i, "method": "partition_owen", "multiplier": multiplier,
                     "budget": budget, "seed": 0, "total_evaluations": p["total_evaluations"],
                     "runtime_seconds": time.perf_counter() - start, "features": 500,
                     "max_evals": p["max_evals"]})


def build_reference(setup, i):
    assignment = contiguous_partition(setup["sequence_length"], setup["sequence_length"] // 10)
    runs = [run_paired(setup, i, assignment, REFERENCE_NSAMPLES, s, (9,)) for s in REFERENCE_SEEDS]
    values = np.mean([r["values"] for r in runs], axis=0)
    se = np.sqrt(np.sum([r["se"] ** 2 for r in runs], axis=0)) / len(runs)
    return {"values": values, "se": se, "evaluations": sum(r["model_evaluations"] for r in runs)}


def load_saved(original):
    """
    Saved forda_adaptive_v1 explanations at the k=4 budgets.
    """

    raw = np.load(ADAPTIVE_FILES["raw"], allow_pickle=True).item()
    runs = pd.read_csv(ADAPTIVE_FILES["runs"])
    out, rows = {}, []
    for label, method in [("shap_uniform_block25 (saved)", "uniform_block25"),
                          ("shap_uniform_block5 (saved)", "uniform_block5"),
                          ("adaptive_importance_k4 (saved)", "adaptive_importance")]:
        for i in original:
            for multiplier, budget in BUDGETS.items():
                for seed in SEEDS:
                    out[(i, label, multiplier, seed)] = {
                        "values": raw[f"sample_{i}_{method}_k4_x{multiplier}_seed_{seed}"]}
                    cost = runs[(runs.sample_index == i) & (runs.method == method)
                                & (runs.refine_k == 4) & (runs.multiplier == multiplier)
                                & (runs.seed == seed)]["total_evaluations"].iloc[0]
                    rows.append({"sample_index": i, "method": label, "multiplier": multiplier,
                                 "budget": budget, "seed": seed, "total_evaluations": cost})
    return out, rows


def old_reference(original):
    raw = np.load(OLD_REFERENCE_FILES["raw"], allow_pickle=True).item()
    return {i: np.repeat(np.mean([raw[f"sample_{i}_seed_{s}"] for s in OLD_REFERENCE_SEEDS], axis=0) / 10, 10)
            for i in original}


def partition_parity(setup, samples):
    rows = []
    for i in samples:
        for M in PARITY_MS:
            assignment = near_equal_partition(setup["sequence_length"], M)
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



def score(setup, raw, cost_rows, reference, old_ref, original):
    rng = np.random.default_rng(0)
    cost = pd.DataFrame(cost_rows).set_index(["sample_index", "method", "multiplier", "seed"])["total_evaluations"]
    rows = []
    for (i, method, multiplier, seed), entry in raw.items():
        v = entry["values"]
        row = {"sample_index": i, "method": method, "multiplier": multiplier,
               "budget": BUDGETS[multiplier], "seed": seed,
               "total_evaluations": cost.loc[(i, method, multiplier, seed)]}
        for res in FIDELITY_RESOLUTIONS:
            f = fidelity_metrics(to_resolution(v, res), to_resolution(reference[i]["timesteps"], res))
            row[f"fidelity_spearman_res{res}"] = f["fidelity_spearman"]
            row[f"fidelity_top10_res{res}"] = f["fidelity_top10_overlap"]
        if i in old_ref:
            row["fidelity_spearman_res10_old_lars_reference"] = fidelity_metrics(
                to_resolution(v, 10), to_resolution(old_ref[i], 10))["fidelity_spearman"]
        for seg in FAITHFULNESS_SEGMENTS:
            for f in faithfulness_shape_matched(setup, i, to_resolution(v, seg), seg, FAITHFULNESS_FRACTIONS):
                pct = int(round(f["fraction"] * 100))
                row[f"deletion_gap_seg{seg}_{pct}pct"] = f["deletion_gap_shape"]
                row[f"insertion_gap_seg{seg}_{pct}pct"] = f["insertion_gap_shape"]
        if "feature_se" in entry and seed == SEEDS[0]:
            row["se_predicted_stability_res10"] = se_predicted_stability(
                entry["feature_values"], entry["feature_se"], entry["assignment"], 10, rng, SE_DRAWS)
        rows.append(row)
    return pd.DataFrame(rows)


def stability(raw):
    rows = []
    keys = pd.DataFrame(list(raw), columns=["sample_index", "method", "multiplier", "seed"])
    for (i, method, multiplier), g in keys.groupby(["sample_index", "method", "multiplier"]):
        if len(g) < 2:
            rows.append({"sample_index": i, "method": method, "multiplier": multiplier,
                         "stability_res10": 1.0, "stability_note": "deterministic"})
            continue
        matrix = np.vstack([to_resolution(raw[(i, method, multiplier, s)]["values"], 10) for s in g.seed])
        rows.append({"sample_index": i, "method": method, "multiplier": multiplier,
                     "stability_res10": pairwise_metrics(matrix)["mean_pairwise_spearman"],
                     "stability_note": f"{len(g)} seeds"})
    return pd.DataFrame(rows)



def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--samples", type=int, choices=[4, 20], default=4)
    args = parser.parse_args()

    existing = [p for p in OUTPUT_FILES.values() if os.path.exists(p)]
    if existing and not args.dry_run:
        raise FileExistsError(f"Refusing to overwrite: {existing}")

    with contextlib.redirect_stdout(io.StringIO()):
        setup = load_setup(DATASET, predict_batch_size=PREDICT_BATCH_SIZE)

    print("=" * 70)
    print("FordA prior-work baselines")
    print("=" * 70)
    print(f"Budgets (k=4 totals of forda_adaptive_v1): {BUDGETS}; seeds {SEEDS}")

    calibration_samples = choose_calibration_samples(setup)
    delta, calibration_rows = calibrate_delta(setup, calibration_samples)
    calibration = pd.DataFrame(calibration_rows)
    print(f"\nWindowSHAP delta calibration on {len(calibration_samples)} held-out samples "
          f"{calibration_samples}:")
    print(calibration.round(4).to_string(index=False))
    print(f"delta = median(0.05 x sum|phi|) = {delta:.4f}  (their published values: 0.01, 0.001); "
          f"n_w = {N_W}; calibration cost {calibration.model_evaluations.sum() / 1e6:.2f}M evaluations")

    if args.dry_run:
        probe = 286
        timing = {}
        stops = []
        for multiplier, budget in BUDGETS.items():
            for name, fn in [
                ("uniform x3", lambda: [run_paired(setup, probe, contiguous_partition(500, 500 // s), (budget - 21) // 20, 42, (0,)) for s in UNIFORM.values()]),
                ("dynamic_windowshap", lambda: stops.append(dynamic_windowshap(setup, probe, budget, 42, delta))),
                ("focusing", lambda: focusing(setup, probe, budget, 42)),
                ("partition_owen", lambda: partition_timesteps(setup, probe, budget)),
            ]:
                start = time.perf_counter()
                fn()
                timing[(name, multiplier)] = time.perf_counter() - start
        start = time.perf_counter()
        build_reference(setup, probe)
        timing[("reference", 0)] = time.perf_counter() - start
        start = time.perf_counter()
        partition_parity(setup, [probe])
        timing[("parity", 0)] = time.perf_counter() - start
        start = time.perf_counter()
        owen_values(setup["predict"], setup["X_test_shap"][probe], setup["background"], EXACT_OWEN_EVALS, 1)
        timing[("exact_owen", 0)] = time.perf_counter() - start

        print("\nWindowSHAP on the probe sample (per budget): "
              + "; ".join(f"{w['rounds']} rounds, {w['final_windows']} windows "
                          f"({w['min_window']}-{w['max_window']} steps), stop: {w['stop_reason']}, "
                          f"exploration {w['exploration_evaluations']} evals" for w in stops))
        print("\nTiming probe (sample 286, seed 42), seconds per call:")
        for (name, multiplier), seconds in timing.items():
            print(f"  {name:<20} x{multiplier:<3} {seconds:6.2f}")

        per_budget_evals = sum(BUDGETS.values())
        for n_samples in [4, 20]:
            paired_calls = n_samples * len(SEEDS) * (len(UNIFORM) + 2) * len(BUDGETS)
            paired_evals = n_samples * len(SEEDS) * (len(UNIFORM) + 2) * per_budget_evals
            partition_evals = n_samples * per_budget_evals
            reference_evals = n_samples * len(REFERENCE_SEEDS) * (20 * REFERENCE_NSAMPLES + 21)
            diagnostics_evals = 4 * (168620 * 20 + 4 * 60000)
            method_seconds = n_samples * sum(
                (len(SEEDS) if name != "partition_owen" else 1) * s
                for (name, m), s in timing.items() if m in BUDGETS)
            reference_seconds = n_samples * timing[("reference", 0)]
            diagnostics_seconds = 4 * (timing[("parity", 0)] + timing[("exact_owen", 0)])
            scoring_seconds = n_samples * (len(SEEDS) * 5 + 1) * len(BUDGETS) * 0.1
            total = method_seconds + reference_seconds + diagnostics_seconds + scoring_seconds
            print(f"\n{n_samples} samples:")
            print(f"  methods:     {paired_calls} paired runs + {n_samples * len(BUDGETS)} PartitionExplainer runs, "
                  f"{(paired_evals + partition_evals) / 1e6:.0f}M evaluations, ~{method_seconds / 60:.1f} min")
            print(f"  reference:   {n_samples * len(REFERENCE_SEEDS)} runs at n={REFERENCE_NSAMPLES}, "
                  f"{reference_evals / 1e6:.0f}M evaluations, ~{reference_seconds / 60:.1f} min")
            print(f"  diagnostics: partition parity + exact Owen on the 4 original samples, "
                  f"~{diagnostics_evals / 1e6:.0f}M evaluations, ~{diagnostics_seconds / 60:.1f} min")
            print(f"  scoring:     ~{scoring_seconds / 60:.1f} min")
            print(f"  TOTAL:       ~{(paired_evals + partition_evals + reference_evals + diagnostics_evals) / 1e6:.0f}M "
                  f"evaluations, ~{total / 60:.1f} min")
        samples, _ = choose_samples(setup, 20)
        print(f"\n20-sample set (4 original first): {samples}")
        print("\nDry run: exiting before the runs.")
        return

    samples, original = choose_samples(setup, args.samples)
    raw, cost_rows = {}, []
    reference, reference_rows = {}, []
    old_ref = old_reference(original)
    for position, i in enumerate(samples, start=1):
        ref = build_reference(setup, i)
        reference[i] = {**ref, "timesteps": np.repeat(ref["values"] / 10, 10)}
        row = {"sample_index": i, "reference_evaluations": ref["evaluations"],
               "median_reference_se": float(np.median(ref["se"]))}
        if i in old_ref:
            row["spearman_new_vs_old_lars_reference"] = spearmanr(
                ref["values"], to_resolution(old_ref[i], 10))[0]
        reference_rows.append(row)
        run_sample(setup, i, raw, cost_rows, delta)
        print(f"  sample {i} ({position}/{len(samples)}) done")

    saved, saved_rows = load_saved(original)
    raw.update(saved)
    cost_rows += saved_rows

    scores = score(setup, raw, cost_rows, reference, old_ref, original)
    stab = stability(raw)
    scores = scores.merge(stab, on=["sample_index", "method", "multiplier"], how="left")

    coverage_rows = []
    for (i, method, multiplier, seed), entry in raw.items():
        if method == "uniform_block10":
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
        se_predicted=("se_predicted_stability_res10", "first"),
        measured=("stability_res10", "first")).reset_index().dropna()
    se_rows = []
    for (method, multiplier), g in per_sample.groupby(["method", "multiplier"]):
        se_rows.append({"method": method, "multiplier": multiplier, "n_samples": len(g),
                        "mean_predicted": g.predicted.mean() if "predicted" in g else g.se_predicted.mean(),
                        "mean_measured": g.measured.mean(),
                        "pearson_r": pearsonr(g.se_predicted, g.measured)[0] if len(g) > 2 else np.nan,
                        "spearman_rho": spearmanr(g.se_predicted, g.measured)[0] if len(g) > 2 else np.nan})
    se_prediction = pd.DataFrame(se_rows)

    metric_columns = [c for c in scores.columns if c.startswith(("fidelity", "deletion", "insertion"))]
    summary = scores.groupby(["method", "multiplier"]).agg(
        n_samples=("sample_index", "nunique"), budget=("budget", "first"),
        mean_evaluations=("total_evaluations", "mean"), max_evaluations=("total_evaluations", "max"),
        stability_res10=("stability_res10", "mean"),
        se_predicted_stability_res10=("se_predicted_stability_res10", "mean"),
        **{c: (c, "mean") for c in metric_columns},
    ).reset_index()

    runs = pd.DataFrame(cost_rows)
    calibration.to_csv(OUTPUT_FILES["windowshap_calibration"], index=False)
    for name, df in [("runs", runs), ("scores", scores), ("summary", summary),
                     ("se_prediction", se_prediction), ("se_coverage", coverage),
                     ("reference_agreement", pd.DataFrame(reference_rows))]:
        df.to_csv(OUTPUT_FILES[name], index=False)
    parity = partition_parity(setup, original)
    exact_rows = []
    for i in original:
        x = setup["X_test_shap"][i]
        cls = int(np.argmax(setup["predict"](x[None, :])[0]))
        exact, rows_used = owen_values(setup["predict"], x, setup["background"], EXACT_OWEN_EVALS, cls)
        for multiplier in BUDGETS:
            approx = raw[(i, "partition_owen", multiplier, 0)]["values"]
            exact_rows.append({
                "sample_index": i, "M": 500, "parity": "timestep tree", "multiplier": multiplier,
                "evaluations": BUDGETS[multiplier], "full_traversal_evaluations": rows_used,
                "spearman_truncated_vs_exact_owen_res10": fidelity_metrics(
                    to_resolution(approx, 10), to_resolution(exact, 10))["fidelity_spearman"],
                "spearman_exact_owen_vs_shapley_reference_res10": fidelity_metrics(
                    to_resolution(exact, 10), to_resolution(reference[i]["timesteps"], 10))["fidelity_spearman"],
            })
    parity = pd.concat([parity, pd.DataFrame(exact_rows)], ignore_index=True)
    parity.to_csv(OUTPUT_FILES["partition_parity"], index=False)
    np.save(OUTPUT_FILES["raw"], {"explanations": raw, "reference": reference}, allow_pickle=True)

    with pd.option_context("display.width", 300, "display.max_columns", 40):
        cols = ["method", "multiplier", "n_samples", "mean_evaluations", "fidelity_spearman_res10",
                "fidelity_spearman_res50", "deletion_gap_seg10_10pct", "insertion_gap_seg10_10pct",
                "deletion_gap_seg5_10pct", "insertion_gap_seg5_10pct", "stability_res10",
                "se_predicted_stability_res10"]
        print("\nSUMMARY (means over samples and seeds):")
        print(summary[cols].round(3).to_string(index=False))
        print("\nSE-predicted vs measured stability (across samples):")
        print(se_prediction.round(3).to_string(index=False))
        print("\nSE coverage, uniform_block10 vs the reference (its own game):")
        print(coverage.round(3).to_string(index=False))
        print("\nPartitionExplainer parity (grouped games) and truncation vs exact Owen:")
        print(parity.groupby(["M", "fraction_of_full_traversal"], dropna=False)[
            ["spearman_vs_full", "normalized_rmse_vs_full"]].mean().round(4).to_string())
        print(pd.DataFrame(exact_rows).groupby("multiplier").mean(numeric_only=True).round(3).to_string())
        print("\nReference agreement:")
        print(pd.DataFrame(reference_rows).round(3).to_string(index=False))
    print(f"\nCost check: every paired run's formula matched the predict() counter (run_paired raises otherwise).")
    print("\nSaved:")
    for path in OUTPUT_FILES.values():
        print(f"  {path}")


if __name__ == "__main__":
    main()
