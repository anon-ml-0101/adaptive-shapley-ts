import argparse
import contextlib
import io
import os
import time
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from explanations.kernelshap_stability_multiseed import OUTPUT_DIR, load_setup, pairwise_metrics
from explanations.kernelshap_adaptive_v1 import contiguous_partition
from explanations.forda_fine_grained_convergence import DATASET, PREDICT_BATCH_SIZE
from explanations.forda_baselines import (
    BUDGETS, OUTPUT_FILES as BASELINE_FILES, SEEDS as BASELINE_SEEDS,
    choose_calibration_samples, choose_samples,
)
from explanations.forda_baseline_common import nsamples_for, run_paired
from explanations.se_stability_prediction import predicted_stability
from explanations.stage1_recheck_paired import OUTPUT_FILES as RECHECK_FILES


HOLDOUT_SAMPLES = 20
HOLDOUT_SEEDS = [6042, 6043, 6044, 6045, 6046]
HOLDOUT_MS = [100, 50]
WINDOW_SEEDS = [7043, 7044]
DRAWS = 200
CALIBRATION_TOLERANCE = 0.05
RANKING_TOLERANCE = 0.05

PREFIX = os.path.join(OUTPUT_DIR, "se_stability_prediction")
OUTPUT_FILES = {name: f"{PREFIX}_{name}.csv" for name in [
    "holdout_runs", "holdout_validation", "baseline_rescore", "windowshap_decomposition", "criteria"]}


def holdout_samples(setup):
    excluded = set(choose_samples(setup, 20)[0]) | set(choose_calibration_samples(setup))
    confidence = setup["predict"](setup["X_test_shap"]).max(axis=1)
    order = [int(i) for i in np.argsort(confidence) if int(i) not in excluded]
    picks = np.linspace(0, len(order) - 1, HOLDOUT_SAMPLES + 4)[2:-2].round().astype(int)
    return [order[p] for p in picks]


def to_res(v, assignment, resolution):
    assignment = np.asarray(assignment)
    sizes = np.bincount(assignment)
    return (np.asarray(v)[assignment] / sizes[assignment]).reshape(-1, resolution).sum(axis=1)


def summarize(df, keys):
    rows = []
    for key, g in df.groupby(keys):
        row = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
        row.update({
            "n_samples": len(g), "measured": g.measured.mean(),
            "plugin": g.plugin.mean(), "corrected": g.corrected.mean(),
            "bias_plugin": g.plugin.mean() - g.measured.mean(),
            "bias_corrected": g.corrected.mean() - g.measured.mean(),
            "r_plugin": pearsonr(g.plugin, g.measured)[0] if g.measured.std() > 0 else np.nan,
            "r_corrected": pearsonr(g.corrected, g.measured)[0] if g.measured.std() > 0 else np.nan,
        })
        rows.append(row)
    return pd.DataFrame(rows)


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    existing = [p for p in OUTPUT_FILES.values() if os.path.exists(p)]
    if existing and not args.dry_run:
        raise FileExistsError(f"Refusing to overwrite: {existing}")

    with contextlib.redirect_stdout(io.StringIO()):
        setup = load_setup(DATASET, predict_batch_size=PREDICT_BATCH_SIZE)
    samples = holdout_samples(setup)
    baseline_samples, _ = choose_samples(setup, 20)
    runs_csv = pd.read_csv(BASELINE_FILES["runs"])
    window_runs = runs_csv[runs_csv.method == "dynamic_windowshap"]

    holdout_calls = len(samples) * len(HOLDOUT_MS) * len(BUDGETS) * len(HOLDOUT_SEEDS)
    holdout_evals = len(samples) * len(HOLDOUT_MS) * len(HOLDOUT_SEEDS) * sum(BUDGETS.values())
    window_evals = sum(
        20 * nsamples_for(r.budget - r.exploration_evaluations) + 21
        for r in window_runs[window_runs.seed == BASELINE_SEEDS[0]].itertuples()) * len(WINDOW_SEEDS)
    window_calls = len(window_runs[window_runs.seed == BASELINE_SEEDS[0]]) * len(WINDOW_SEEDS)

    print("=" * 70)
    print("Shrinkage-corrected SE stability predictor: held-out validation + re-scoring")
    print("=" * 70)
    print(f"Held-out FordA samples ({len(samples)}): {samples}")
    print(f"  overlap with baseline / calibration samples: "
          f"{sorted(set(samples) & (set(baseline_samples) | set(choose_calibration_samples(setup))))}")
    print(f"Seeds: held-out {HOLDOUT_SEEDS}, WindowSHAP fixed-partition {WINDOW_SEEDS}")

    probe = time.perf_counter()
    run_paired(setup, samples[0], contiguous_partition(500, 100), (BUDGETS[16] - 21) // 20, 1, (0,))
    seconds_per_eval = (time.perf_counter() - probe) / BUDGETS[16]
    print(f"Held-out runs: {holdout_calls} calls, {holdout_evals / 1e6:.0f}M evaluations, "
          f"~{holdout_evals * seconds_per_eval / 60:.1f} min")
    print(f"WindowSHAP fixed-partition final passes: {window_calls} calls, {window_evals / 1e6:.0f}M evaluations, "
          f"~{window_evals * seconds_per_eval / 60:.1f} min")
    print("ECG200 check and baseline re-scoring: saved runs only (no model evaluations); "
          "predictions ~2-4 min of simulation")
    print(f"Total: ~{(holdout_evals + window_evals) / 1e6:.0f}M evaluations, "
          f"~{(holdout_evals + window_evals) * seconds_per_eval / 60 + 3:.0f} min")
    print(f"Pre-registered: |mean corrected - mean measured| <= {CALIBRATION_TOLERANCE} in every cell; "
          f"r(corrected) >= r(plug-in) - {RANKING_TOLERANCE}")

    if args.dry_run:
        print("\nDry run: exiting before the runs.")
        return

    rng = np.random.default_rng(0)

    rows, run_rows = [], []
    for position, i in enumerate(samples, start=1):
        for M in HOLDOUT_MS:
            assignment = contiguous_partition(setup["sequence_length"], M)
            for multiplier, budget in BUDGETS.items():
                results = [run_paired(setup, i, assignment, (budget - 21) // 20, s, (0,)) for s in HOLDOUT_SEEDS]
                for s, r in zip(HOLDOUT_SEEDS, results):
                    run_rows.append({"sample_index": i, "M": M, "multiplier": multiplier, "seed": s,
                                     "model_evaluations": r["model_evaluations"],
                                     "counted": r["predict_counter"]})
                predictor = results[0]
                for resolution in ([500 // M, 10] if M == 100 else [500 // M]):
                    measured = pairwise_metrics(np.vstack([
                        to_res(r["values"], assignment, resolution) for r in results[1:]]))["mean_pairwise_spearman"]
                    rows.append({
                        "dataset": "FordA (held-out)", "M": M, "multiplier": multiplier,
                        "resolution": resolution, "sample_index": i, "measured": measured,
                        "plugin": predicted_stability(predictor["values"], predictor["se"], assignment,
                                                      resolution, rng, DRAWS, corrected=False),
                        "corrected": predicted_stability(predictor["values"], predictor["se"], assignment,
                                                         resolution, rng, DRAWS, corrected=True),
                    })
        print(f"  held-out sample {position}/{len(samples)}")

    recheck = np.load(RECHECK_FILES["raw"], allow_pickle=True).item()
    table = pd.read_csv(RECHECK_FILES["samples"])
    table = table[table.source == "new: paired solver"]
    identity = np.arange(96)
    for record in table.itertuples():
        key = f"sample_{record.sample_index}_nsamples_5000_seed_47"
        values, se = recheck["values"][key], recheck["se"][key]
        rows.append({
            "dataset": "ECG200 (Stage 1 re-check)", "M": 96, "multiplier": 0, "resolution": 1,
            "sample_index": record.sample_index, "measured": record.stability_seeds_42_46,
            "plugin": predicted_stability(values, se, identity, 1, rng, DRAWS, corrected=False),
            "corrected": predicted_stability(values, se, identity, 1, rng, DRAWS, corrected=True),
        })
    holdout = pd.DataFrame(rows)
    validation = summarize(holdout, ["dataset", "M", "multiplier", "resolution"])

    saved = np.load(BASELINE_FILES["raw"], allow_pickle=True).item()["explanations"]
    scores = pd.read_csv(BASELINE_FILES["scores"])
    measured = scores.groupby(["sample_index", "method", "multiplier"]).stability_res10.first()
    rescore_rows = []
    for method in ["uniform_block25", "uniform_block10", "uniform_block5", "dynamic_windowshap", "focusing"]:
        for i in baseline_samples:
            for multiplier in BUDGETS:
                e = saved[(i, method, multiplier, BASELINE_SEEDS[0])]
                rescore_rows.append({
                    "method": method, "multiplier": multiplier, "sample_index": i,
                    "measured": measured.loc[(i, method, multiplier)],
                    "plugin": predicted_stability(e["feature_values"], e["feature_se"], e["assignment"],
                                                  10, rng, DRAWS, corrected=False),
                    "corrected": predicted_stability(e["feature_values"], e["feature_se"], e["assignment"],
                                                     10, rng, DRAWS, corrected=True),
                })
    rescore = pd.DataFrame(rescore_rows)
    rescore_summary = summarize(rescore, ["method", "multiplier"])

    decomposition_rows = []
    for i in baseline_samples:
        for multiplier, budget in BUDGETS.items():
            e = saved[(i, "dynamic_windowshap", multiplier, BASELINE_SEEDS[0])]
            row = window_runs[(window_runs.sample_index == i) & (window_runs.multiplier == multiplier)
                              & (window_runs.seed == BASELINE_SEEDS[0])].iloc[0]
            final_nsamples = nsamples_for(budget - row.exploration_evaluations)
            vectors = [to_res(e["feature_values"], e["assignment"], 10)]
            for s in WINDOW_SEEDS:
                r = run_paired(setup, i, e["assignment"], final_nsamples, s, (2,))
                vectors.append(to_res(r["values"], e["assignment"], 10))
            r0 = rescore[(rescore.method == "dynamic_windowshap") & (rescore.sample_index == i)
                         & (rescore.multiplier == multiplier)].iloc[0]
            decomposition_rows.append({
                "sample_index": i, "multiplier": multiplier,
                "measured_varying_partition": r0.measured,
                "measured_fixed_partition": pairwise_metrics(np.vstack(vectors))["mean_pairwise_spearman"],
                "plugin": r0.plugin, "corrected": r0.corrected,
            })
    decomposition = pd.DataFrame(decomposition_rows)
    d = decomposition.groupby("multiplier").mean(numeric_only=True).drop(columns="sample_index")
    d["total_gap_plugin_vs_varying"] = d.plugin - d.measured_varying_partition
    d["bias_part"] = d.plugin - d.corrected
    d["residual_prediction_error"] = d.corrected - d.measured_fixed_partition
    d["partition_instability_part"] = d.measured_fixed_partition - d.measured_varying_partition
    d["r_corrected_vs_fixed"] = [pearsonr(g.corrected, g.measured_fixed_partition)[0]
                                 for _, g in decomposition.groupby("multiplier")]

    criteria = []
    for row in validation.itertuples():
        criteria.append({"dataset": row.dataset, "M": row.M, "multiplier": row.multiplier,
                         "resolution": row.resolution,
                         "calibration_bias_corrected": row.bias_corrected,
                         "calibration_pass": abs(row.bias_corrected) <= CALIBRATION_TOLERANCE,
                         "r_plugin": row.r_plugin, "r_corrected": row.r_corrected,
                         "ranking_pass": (row.r_corrected >= row.r_plugin - RANKING_TOLERANCE)
                         if not np.isnan(row.r_plugin) else None})
    criteria = pd.DataFrame(criteria)

    pd.DataFrame(run_rows).to_csv(OUTPUT_FILES["holdout_runs"], index=False)
    holdout.to_csv(PREFIX + "_holdout_per_sample.csv", index=False)
    validation.to_csv(OUTPUT_FILES["holdout_validation"], index=False)
    rescore.to_csv(PREFIX + "_baseline_rescore_per_sample.csv", index=False)
    rescore_summary.to_csv(OUTPUT_FILES["baseline_rescore"], index=False)
    decomposition.to_csv(PREFIX + "_windowshap_per_sample.csv", index=False)
    d.reset_index().to_csv(OUTPUT_FILES["windowshap_decomposition"], index=False)
    criteria.to_csv(OUTPUT_FILES["criteria"], index=False)

    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print("\nHELD-OUT VALIDATION (means over samples):")
        print(validation.round(3).to_string(index=False))
        print("\nPRE-REGISTERED CRITERIA:")
        print(criteria.round(3).to_string(index=False))
        print("\nBASELINE RE-SCORING (10-step, seed-42 run vs saved 3-seed stability):")
        print(rescore_summary.round(3).to_string(index=False))
        print("\nWINDOWSHAP DECOMPOSITION (10-step):")
        print(d.round(3).to_string())
    counted = pd.DataFrame(run_rows)
    print(f"\nCost check: formula == counter in {int((counted.model_evaluations == counted.counted).sum())}"
          f"/{len(counted)} held-out runs (WindowSHAP re-runs checked inside run_paired)")
    print("\nSaved:")
    for path in list(OUTPUT_FILES.values()) + [PREFIX + s for s in
                                               ["_holdout_per_sample.csv", "_baseline_rescore_per_sample.csv",
                                                "_windowshap_per_sample.csv"]]:
        print(f"  {path}")


if __name__ == "__main__":
    main()
