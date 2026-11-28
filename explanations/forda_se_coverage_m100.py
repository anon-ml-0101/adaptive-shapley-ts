import argparse
import contextlib
import io
import os
import time
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from explanations.kernelshap_stability_multiseed import OUTPUT_DIR, load_setup, pairwise_metrics
from explanations.kernelshap_adaptive_v1 import contiguous_partition
from explanations.forda_fine_grained_convergence import DATASET, PREDICT_BATCH_SIZE
from explanations.forda_baselines import (
    BUDGETS, OUTPUT_FILES as BASELINE_FILES, SEEDS, choose_samples,
)
from explanations.forda_baseline_common import run_paired


M = 100
REFERENCE_NSAMPLES = 200000
REFERENCE_SEEDS = [5042, 5043]
ALTERNATIVE_NSAMPLES = 400000
SE_DRAWS = 500

PREFIX = os.path.join(OUTPUT_DIR, "forda_se_coverage_m100")
OUTPUT_FILES = {name: f"{PREFIX}_{name}.csv" for name in [
    "coverage", "correlation", "stability", "reference_gap", "per_run"]}
OUTPUT_FILES["reference"] = PREFIX + "_reference.npy"


def coverage(values, se, ref, ref_se):
    error = values - ref
    return {
        "n": len(error),
        "covered": int((np.abs(error) <= 2 * se).sum()),
        "covered_with_reference": int((np.abs(error) <= 2 * np.sqrt(se ** 2 + ref_se ** 2)).sum()),
        "sum_sq_error": float((error ** 2).sum()),
        "sum_sq_se": float((se ** 2).sum()),
    }


def pair_sum(v):
    return np.asarray(v).reshape(-1, 2).sum(axis=1)


def pair_se(se, rho=0.0):
    a, b = np.asarray(se).reshape(-1, 2).T
    return np.sqrt(np.maximum(a ** 2 + b ** 2 + 2 * rho * a * b, 0.0))


def pooled_correlation(z_a, z_b):
    return float(np.corrcoef(np.concatenate(z_a), np.concatenate(z_b))[0, 1])


def simulate_stability(values, se, resolution_pairs, rho, rng):
    """
    Expected Spearman between two runs: errors N(0, se^2) per 5-step
    block with correlation rho within each 10-step pair; compared at
    5-step (resolution_pairs=False) or 10-step (True).
    """

    a, b = np.asarray(se).reshape(-1, 2).T
    out = []
    for _ in range(SE_DRAWS):
        draws = []
        for _ in range(2):
            z1 = rng.standard_normal(len(a))
            z2 = rho * z1 + np.sqrt(1 - rho ** 2) * rng.standard_normal(len(a))
            e = np.column_stack([a * z1, b * z2]).reshape(-1)
            x = values + e
            draws.append(pair_sum(x) if resolution_pairs else x)
        out.append(spearmanr(*draws)[0])
    return float(np.mean(out))


def summarize(rows, keys):
    df = pd.DataFrame(rows)
    out = df.groupby(keys).sum(numeric_only=True).reset_index()
    out["coverage_2se"] = out["covered"] / out["n"]
    out["coverage_2se_with_reference"] = out["covered_with_reference"] / out["n"]
    out["rms_se_over_rms_error"] = np.sqrt(out["sum_sq_se"] / out["sum_sq_error"])
    return out[keys + ["n", "coverage_2se", "coverage_2se_with_reference", "rms_se_over_rms_error"]]


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    existing = [p for p in OUTPUT_FILES.values() if os.path.exists(p)]
    if existing and not args.dry_run:
        raise FileExistsError(f"Refusing to overwrite: {existing}")

    with contextlib.redirect_stdout(io.StringIO()):
        setup = load_setup(DATASET, predict_batch_size=PREDICT_BATCH_SIZE)
    samples, _ = choose_samples(setup, 20)
    assignment = contiguous_partition(setup["sequence_length"], M)

    saved = np.load(BASELINE_FILES["raw"], allow_pickle=True).item()
    runs, reference50 = saved["explanations"], saved["reference"]
    missing = [(i, m, s) for i in samples for m in BUDGETS for s in SEEDS
               if (i, "uniform_block5", m, s) not in runs]
    print("=" * 70)
    print("FordA SE calibration at M = 100 (5-step) + summing test")
    print("=" * 70)
    print(f"Samples (20, from forda_baselines): {samples}")
    print(f"Saved uniform_block5 runs found: {len(samples) * len(BUDGETS) * len(SEEDS) - len(missing)}"
          f" of {len(samples) * len(BUDGETS) * len(SEEDS)} (budgets {list(BUDGETS.values())}, seeds {SEEDS})")
    if missing:
        raise ValueError(f"missing saved runs: {missing[:5]}")

    start = time.perf_counter()
    run_paired(setup, samples[0], assignment, REFERENCE_NSAMPLES, 1, (9,))
    per_run = time.perf_counter() - start
    for n in [REFERENCE_NSAMPLES, ALTERNATIVE_NSAMPLES]:
        calls = len(samples) * len(REFERENCE_SEEDS)
        evaluations = calls * (20 * n + 21)
        seconds = calls * per_run * n / REFERENCE_NSAMPLES
        best_estimate = max(BUDGETS.values()) // 20
        print(f"Reference {len(REFERENCE_SEEDS)} x {n:,}: {calls} runs, {evaluations / 1e6:.0f}M evaluations, "
              f"~{seconds / 60:.1f} min; reference SE / estimate SE ~ "
              f"{np.sqrt(best_estimate / (len(REFERENCE_SEEDS) * n)):.2f} at x16, "
              f"{np.sqrt(1900 / (len(REFERENCE_SEEDS) * n)):.2f} at x1"
              + ("   <- default" if n == REFERENCE_NSAMPLES else ""))
    print("All other steps reuse saved runs (no model evaluations; ~1-2 min of simulation).")

    if args.dry_run:
        print("\nDry run: exiting before the runs.")
        return

    reference = {}
    for position, i in enumerate(samples, start=1):
        refs = [run_paired(setup, i, assignment, REFERENCE_NSAMPLES, s, (9,)) for s in REFERENCE_SEEDS]
        reference[i] = {
            "values": np.mean([r["values"] for r in refs], axis=0),
            "se": np.sqrt(np.sum([r["se"] ** 2 for r in refs], axis=0)) / len(refs),
            "evaluations": sum(r["model_evaluations"] for r in refs),
        }
        print(f"  reference {position}/{len(samples)}")
    np.save(OUTPUT_FILES["reference"], reference, allow_pickle=True)

    fold = {i: k % 2 for k, i in enumerate(samples)}

    offsets = {"within pair (2k, 2k+1)": (0, 1, 2), "across pair boundary (2k+1, 2k+2)": (1, 2, 2),
               "distance 2 (control)": (0, 2, 1), "distance 5 (control)": (0, 5, 1)}
    corr_rows, rho = [], {}
    for multiplier in BUDGETS:
        for f in [0, 1, "all"]:
            z = {name: ([], []) for name in offsets}
            for i in samples:
                if f != "all" and fold[i] != f:
                    continue
                ref = reference[i]
                for s in SEEDS:
                    r = runs[(i, "uniform_block5", multiplier, s)]
                    standardized = (r["feature_values"] - ref["values"]) / r["feature_se"]
                    for name, (a, b, step) in offsets.items():
                        idx = np.arange(a, M - (b - a), step)
                        z[name][0].append(standardized[idx])
                        z[name][1].append(standardized[idx + (b - a)])
            for name, (za, zb) in z.items():
                value = pooled_correlation(za, zb)
                corr_rows.append({"multiplier": multiplier, "fold": f, "pair": name,
                                  "correlation": value, "n_pairs": int(sum(len(x) for x in za))})
                if name.startswith("within"):
                    rho[(multiplier, f)] = value
    correlation = pd.DataFrame(corr_rows)

    rows, per_run_rows, gap_rows = [], [], []
    for i in samples:
        ref100, ref50 = reference[i], reference50[i]
        ref100_pairs = pair_sum(ref100["values"])
        ref100_pairs_se = pair_se(ref100["se"])          # reference seeds are independent runs
        gap = ref100_pairs - ref50["values"]
        gap_rows.append({"sample_index": i,
                         "rms_gap_pairsum100_vs_ref50": float(np.sqrt(np.mean(gap ** 2))),
                         "rms_ref50": float(np.sqrt(np.mean(ref50["values"] ** 2))),
                         "spearman_pairsum100_vs_ref50": spearmanr(ref100_pairs, ref50["values"])[0]})
        for multiplier in BUDGETS:
            rho_cross = rho[(multiplier, 1 - fold[i])]
            for s in SEEDS:
                r = runs[(i, "uniform_block5", multiplier, s)]
                v, se = r["feature_values"], r["feature_se"]
                cases = {
                    "A native 5-step vs M=100 reference": coverage(v, se, ref100["values"], ref100["se"]),
                    "B pair sums, independent SE, vs M=100 pair sums": coverage(
                        pair_sum(v), pair_se(se), ref100_pairs, ref100_pairs_se),
                    "B pair sums, correlated SE (cross-fitted rho), vs M=100 pair sums": coverage(
                        pair_sum(v), pair_se(se, rho_cross), ref100_pairs, ref100_pairs_se),
                    "C pair sums, independent SE, vs M=50 reference": coverage(
                        pair_sum(v), pair_se(se), ref50["values"], ref50["se"]),
                }
                for case, c in cases.items():
                    rows.append({"case": case, "multiplier": multiplier, **c})
                    per_run_rows.append({"sample_index": i, "multiplier": multiplier, "seed": s,
                                         "case": case, **c})
    cov = summarize(rows, ["case", "multiplier"])

    rng = np.random.default_rng(0)
    stab_rows = []
    for i in samples:
        for multiplier in BUDGETS:
            vs = [runs[(i, "uniform_block5", multiplier, s)]["feature_values"] for s in SEEDS]
            r0 = runs[(i, "uniform_block5", multiplier, SEEDS[0])]
            rho_cross = rho[(multiplier, 1 - fold[i])]
            stab_rows.append({
                "sample_index": i, "multiplier": multiplier,
                "measured_5step": pairwise_metrics(np.vstack(vs))["mean_pairwise_spearman"],
                "measured_10step": pairwise_metrics(np.vstack([pair_sum(v) for v in vs]))["mean_pairwise_spearman"],
                "predicted_5step": simulate_stability(r0["feature_values"], r0["feature_se"], False, 0.0, rng),
                "predicted_10step_independent": simulate_stability(r0["feature_values"], r0["feature_se"], True, 0.0, rng),
                "predicted_10step_correlated": simulate_stability(r0["feature_values"], r0["feature_se"], True, rho_cross, rng),
            })
    stability = pd.DataFrame(stab_rows)
    stab_summary = stability.groupby("multiplier").mean(numeric_only=True).drop(columns="sample_index")
    for column in ["predicted_5step", "predicted_10step_independent", "predicted_10step_correlated"]:
        target = "measured_5step" if column.endswith("5step") else "measured_10step"
        stab_summary[f"r({column}, measured)"] = [
            np.corrcoef(g[column], g[target])[0, 1] for _, g in stability.groupby("multiplier")]

    cov.to_csv(OUTPUT_FILES["coverage"], index=False)
    correlation.to_csv(OUTPUT_FILES["correlation"], index=False)
    stability.to_csv(OUTPUT_FILES["stability"], index=False)
    pd.DataFrame(gap_rows).to_csv(OUTPUT_FILES["reference_gap"], index=False)
    pd.DataFrame(per_run_rows).to_csv(OUTPUT_FILES["per_run"], index=False)

    with pd.option_context("display.width", 250, "display.max_colwidth", 80):
        print("\nCOVERAGE (+/- 2 SE):")
        print(cov.round(3).to_string(index=False))
        print("\nERROR CORRELATION (standardized errors vs the M=100 reference):")
        print(correlation.pivot_table(index=["pair"], columns=["multiplier", "fold"],
                                      values="correlation").round(3).to_string())
        print("\nSTABILITY, measured vs SE-predicted (means over 20 samples):")
        print(stab_summary.round(3).to_string())
        gaps = pd.DataFrame(gap_rows)
        print(f"\nReference gap (M=100 pair sums vs M=50 reference): RMS gap / RMS ref50 = "
              f"{(gaps.rms_gap_pairsum100_vs_ref50 / gaps.rms_ref50).median():.3f} (median), "
              f"Spearman {gaps.spearman_pairsum100_vs_ref50.median():.3f} (median)")
    print("\nSaved:")
    for path in OUTPUT_FILES.values():
        print(f"  {path}")


if __name__ == "__main__":
    main()
