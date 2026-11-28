import argparse
import contextlib
import io
import os
import time
import numpy as np
import pandas as pd

from explanations.kernelshap_stability_multiseed import OUTPUT_DIR, load_setup
from explanations.validate_paired_kernelshap import (
    OUTPUT_FILES as VALIDATION_FILES,
    SE_SEEDS,
    SEEDS,
    Log,
    coverage_rows,
    ecg_samples,
    solver,
)


M = 96
NEW_BUDGET = 20000
REFERENCE_NSAMPLES = 200000
REFERENCE_SEEDS = [3042, 3043]
EARLIER_BUDGETS = {1000: ("fine", SEEDS), 2000: ("se", SE_SEEDS), 5000: ("se", SE_SEEDS)}
NOMINAL = 0.954

PREFIX = os.path.join(OUTPUT_DIR, "paired_kernelshap_coverage_highbudget")
OUTPUT_FILES = {
    "runs": PREFIX + "_runs.csv",
    "summary": PREFIX + "_summary.csv",
    "raw": PREFIX + "_raw.npy",
}


def evaluations(nsamples):
    return 20 * nsamples + 21


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    existing = [p for p in OUTPUT_FILES.values() if os.path.exists(p)]
    if existing and not args.dry_run:
        raise FileExistsError(f"Refusing to overwrite: {existing}")

    with contextlib.redirect_stdout(io.StringIO()):
        setup = load_setup("ECG200")
    samples, _ = ecg_samples()
    identity = np.arange(setup["sequence_length"])

    reference_calls = len(samples) * len(REFERENCE_SEEDS)
    estimate_calls = len(samples) * len(SE_SEEDS)
    total_evaluations = (reference_calls * evaluations(REFERENCE_NSAMPLES)
                         + estimate_calls * evaluations(NEW_BUDGET))

    print("=" * 70)
    print(f"Paired KernelSHAP: SE coverage at nsamples={NEW_BUDGET} (ECG200, M={M})")
    print("=" * 70)
    print(f"Samples ({len(samples)}): {samples}")
    print(f"Estimates: nsamples={NEW_BUDGET}, seeds {SE_SEEDS}: {estimate_calls} calls, "
          f"{estimate_calls * evaluations(NEW_BUDGET) / 1e6:.1f}M evaluations")
    print(f"Reference: nsamples={REFERENCE_NSAMPLES}, seeds {REFERENCE_SEEDS}: {reference_calls} "
          f"calls, {reference_calls * evaluations(REFERENCE_NSAMPLES) / 1e6:.1f}M evaluations")
    print(f"Re-scored from saved check-e runs (no new calls): nsamples "
          f"{sorted(EARLIER_BUDGETS)}")

    probe = Log()
    times = {}
    for n in [NEW_BUDGET, REFERENCE_NSAMPLES]:
        start = time.perf_counter()
        solver(probe, setup, "probe", samples[0], identity, n, 1)
        times[n] = time.perf_counter() - start
    estimate = estimate_calls * times[NEW_BUDGET] + reference_calls * times[REFERENCE_NSAMPLES]
    print(f"Timing probe: {times[NEW_BUDGET]:.1f} s at n={NEW_BUDGET}, "
          f"{times[REFERENCE_NSAMPLES]:.1f} s at n={REFERENCE_NSAMPLES}")
    print(f"Total: {estimate_calls + reference_calls} calls, "
          f"{total_evaluations / 1e6:.0f}M model evaluations, estimated ~{estimate / 60:.1f} min")

    if args.dry_run:
        print("\nDry run: exiting before the runs.")
        return

    log = Log()
    earlier = np.load(VALIDATION_FILES["raw"], allow_pickle=True).item()
    rows = []
    for position, i in enumerate(samples, start=1):
        refs = [solver(log, setup, "reference", i, identity, REFERENCE_NSAMPLES, s)
                for s in REFERENCE_SEEDS]
        ref = np.mean([r["values"] for r in refs], axis=0)
        ref_se = np.sqrt(np.sum([r["se"] ** 2 for r in refs], axis=0)) / len(refs)

        for s in SE_SEEDS:
            r = solver(log, setup, "estimate", i, identity, NEW_BUDGET, s)
            rows.append({"sample_index": i, "nsamples": NEW_BUDGET, "seed": s, "source": "new run",
                         "sum_sq_se": float((r["se"] ** 2).sum()),
                         **coverage_rows(r["values"], r["se"], ref, ref_se)})
        for n, (check, seeds) in EARLIER_BUDGETS.items():
            for s in seeds:
                values, se = earlier[f"{check}|ECG200|{i}|M{M}|n{n}|s{s}|consistent"]
                rows.append({"sample_index": i, "nsamples": n, "seed": s,
                             "source": f"validation run (check {check}), re-scored",
                             "sum_sq_se": float((se ** 2).sum()),
                             **coverage_rows(values, se, ref, ref_se)})
        print(f"  sample {position}/{len(samples)} done")

    runs = pd.DataFrame(rows)
    runs["reference"] = f"paired_kernelshap n={REFERENCE_NSAMPLES} seeds {REFERENCE_SEEDS}"
    summary = runs.groupby("nsamples").agg(
        runs=("seed", "size"),
        n_attributions=("n_attributions", "sum"),
        covered_2se=("covered_2se", "sum"),
        covered_2se_with_reference=("covered_2se_with_reference", "sum"),
        sum_sq_error=("sum_sq_error", "sum"),
        sum_sq_se=("sum_sq_se", "sum"),
        median_se=("median_se", "median"),
        median_reference_se=("median_reference_se", "median"),
    ).reset_index()
    summary["coverage_2se"] = summary["covered_2se"] / summary["n_attributions"]
    summary["coverage_2se_with_reference"] = (
        summary["covered_2se_with_reference"] / summary["n_attributions"])
    summary["rms_error"] = np.sqrt(summary["sum_sq_error"] / summary["n_attributions"])
    summary["rms_se_over_rms_error"] = (
        np.sqrt(summary["sum_sq_se"] / summary["n_attributions"]) / summary["rms_error"])
    summary["median_se_over_rms_error"] = summary["median_se"] / summary["rms_error"]
    summary["reference_se_over_median_se"] = summary["median_reference_se"] / summary["median_se"]
    summary["nominal_coverage"] = NOMINAL

    runs.to_csv(OUTPUT_FILES["runs"], index=False)
    summary.to_csv(OUTPUT_FILES["summary"], index=False)
    np.save(OUTPUT_FILES["raw"], log.raw, allow_pickle=True)

    cost = pd.DataFrame(log.cost)
    print()
    with pd.option_context("display.width", 250):
        print(summary[["nsamples", "runs", "n_attributions", "coverage_2se",
                       "coverage_2se_with_reference", "rms_se_over_rms_error",
                       "median_se_over_rms_error", "reference_se_over_median_se"]]
              .round(4).to_string(index=False))
    print()
    print(f"Cost check: formula == counters in "
          f"{int(((cost.evaluations_formula == cost.evaluations_wrapper) & (cost.evaluations_formula == cost.evaluations_predict_counter)).sum())}"
          f"/{len(cost)} runs; max efficiency error {cost.efficiency_error.max():.1e}")
    print("\nSaved:")
    for path in OUTPUT_FILES.values():
        print(f"  {path}")


if __name__ == "__main__":
    main()
