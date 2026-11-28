import argparse
import contextlib
import io
import os
import time
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from explanations.kernelshap_stability_multiseed import (
    OUTPUT_DIR, SEEDS, load_setup, pairwise_metrics,
)
from explanations.kernelshap_stability_stratified import (
    SENSITIVITY_EXCLUDED_SAMPLES,
    SUMMARY_OUTPUT_FILE as STRATIFIED_SUMMARY_FILE,
)
from explanations.kernelshap_concentration_holdout import attribution_concentration
from explanations.kernelshap_concentration_seedsplit import (
    NEW_SEEDS, SPLIT_NSAMPLES, load_previous_samples,
)
from explanations.disentangle_concentration_magnitude import (
    load_samples as load_old_disentangle_samples,
    analyse as analyse_disentangle,
    partial_correlation,
)
from explanations.paired_kernelshap import explain_partition


M = 96
SE_SIMULATIONS = 200
SE_SIMULATION_SEED = 0

PREFIX = os.path.join(OUTPUT_DIR, "stage1_recheck_paired")
OUTPUT_FILES = {
    "raw": PREFIX + "_raw.npy",
    "runs": PREFIX + "_runs.csv",
    "samples": PREFIX + "_samples.csv",
    "comparison": PREFIX + "_comparison.csv",
    "disentangle": PREFIX + "_disentangle.csv",
    "se_predictors": PREFIX + "_se_predictors.csv",
    "absolute": PREFIX + "_absolute_stability.csv",
}



def run(setup, sample_index, seed):
    setup["evaluation_counter"]["count"] = 0
    start = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        r = explain_partition(
            setup, sample_index, np.arange(M), SPLIT_NSAMPLES, seed,
            stream_key=(M, SPLIT_NSAMPLES, int(sample_index)),
        )
    r["runtime_seconds"] = time.perf_counter() - start
    r["predict_counter"] = setup["evaluation_counter"]["count"]
    return r


def se_predicted_stability(values, se, rng):
    """
    Expected Spearman between two independent runs, simulated from
    one run's attributions and SEs.
    """

    draws = []
    for _ in range(SE_SIMULATIONS):
        a = values + rng.normal(0, se)
        b = values + rng.normal(0, se)
        draws.append(spearmanr(a, b)[0])
    return float(np.mean(draws))



def correlation(x, y):
    return {
        "pearson_r": pearsonr(x, y)[0], "pearson_p": pearsonr(x, y)[1],
        "spearman_rho": spearmanr(x, y)[0], "spearman_p": spearmanr(x, y)[1],
    }


def build_table(raw, samples, groups, label):
    """
    Per-sample stability, concentration and magnitude from a raw
    dict keyed sample_{i}_nsamples_{n}_seed_{s}.
    """

    rows = []
    for record in samples.to_dict("records"):
        i = int(record["sample_index"])
        row = {
            "source": label, "sample_set": record["sample_set"], "sample_index": i,
            "predicted_probability": record["predicted_probability"],
            "confidence_group": groups.get(i, ""),
        }
        for seeds, tag in [(SEEDS, "42_46"), (NEW_SEEDS, "47_51")]:
            matrix = np.vstack([raw[f"sample_{i}_nsamples_{SPLIT_NSAMPLES}_seed_{s}"] for s in seeds])
            c = attribution_concentration(raw, i, SPLIT_NSAMPLES, seeds=seeds)
            row[f"stability_seeds_{tag}"] = pairwise_metrics(matrix)["mean_pairwise_spearman"]
            row[f"top10_share_seeds_{tag}"] = c["top_k_share"]
            row[f"total_abs_attribution_seeds_{tag}"] = c["total_abs_attribution"]
        rows.append(row)
    return pd.DataFrame(rows)


def absolute_stability(table, label):
    """
    Absolute stability (and top10_share) per subset / group used in
    comparisons a-d: mean, SD, min, median, max.
    """

    subsets = [("all 55", table), ("original 30", table[table.sample_set == "original"]),
               ("holdout 25", table[table.sample_set == "holdout"])]
    subsets += [(f"group: {g}", df) for g, df in table[table.confidence_group != ""].groupby("confidence_group")]
    subsets.append(("original 30 excl. 24", table[(table.sample_set == "original")
                                                   & ~table.sample_index.isin(SENSITIVITY_EXCLUDED_SAMPLES)]))
    rows = []
    for subset, df in subsets:
        for column in ["stability_seeds_42_46", "stability_seeds_47_51", "top10_share_seeds_47_51"]:
            v = df[column]
            rows.append({"source": label, "subset": subset, "quantity": column, "n": len(v),
                         "mean": v.mean(), "sd": v.std(ddof=1), "min": v.min(),
                         "median": v.median(), "max": v.max()})
    return rows


def comparisons(table, label):
    out = []

    def add(comparison, statistic, value, n, detail=""):
        out.append({"source": label, "comparison": comparison, "statistic": statistic,
                    "value": value, "n": n, "detail": detail})

    grouped = table[table["confidence_group"] != ""]
    for group, g in grouped.groupby("confidence_group"):
        add("a_group_mean_stability", group, g["stability_seeds_42_46"].mean(), len(g))
    add("a_group_mean_stability", "max_minus_min",
        grouped.groupby("confidence_group")["stability_seeds_42_46"].mean().pipe(np.ptp), len(grouped))

    kept = grouped[~grouped["sample_index"].isin(SENSITIVITY_EXCLUDED_SAMPLES)]
    for subset, df in [("original 30", grouped), ("original 30 excl. 24", kept)]:
        for statistic, value in correlation(df["predicted_probability"], df["stability_seeds_42_46"]).items():
            add("b_probability_vs_stability", statistic, value, len(df), subset)

    for subset, df in [("all 55", table), ("original 30", table[table.sample_set == "original"]),
                       ("holdout 25", table[table.sample_set == "holdout"])]:
        for statistic, value in correlation(df["top10_share_seeds_47_51"], df["stability_seeds_42_46"]).items():
            add("c_concentration_vs_stability_seed_split", statistic, value, len(df), subset)
    return out



def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    existing = [p for p in OUTPUT_FILES.values() if os.path.exists(p)]
    if existing and not args.dry_run:
        raise FileExistsError(f"Refusing to overwrite: {existing}")

    with contextlib.redirect_stdout(io.StringIO()):
        setup = load_setup("ECG200")

    old_samples, _ = load_previous_samples()      # the 55, original order
    stratified = pd.read_csv(STRATIFIED_SUMMARY_FILE)
    groups = dict(zip(stratified["sample_index"], stratified["confidence_group"]))
    sample_indices = [int(i) for i in old_samples["sample_index"]]

    calls = len(sample_indices) * (len(SEEDS) + len(NEW_SEEDS))
    evaluations = calls * (20 * SPLIT_NSAMPLES + 21)
    print("=" * 70)
    print("Stage 1 re-check with paired KernelSHAP (ECG200, M=96, nsamples=5000)")
    print("=" * 70)
    print(f"Samples: {len(sample_indices)} ({(old_samples.sample_set == 'original').sum()} original "
          f"with saved confidence groups + {(old_samples.sample_set == 'holdout').sum()} held-out)")
    print(f"Seeds {SEEDS} (stability) and {NEW_SEEDS} (seed-split concentration)")
    print("Old results: shap KernelExplainer UNPADDED (M=96 even), as saved")

    start = time.perf_counter()
    probe = [run(setup, sample_indices[0], s) for s in [1, 2]]
    per_call = (time.perf_counter() - start) / 2
    print(f"Timing probe: {per_call:.2f} s per call; cost formula check "
          f"{all(r['model_evaluations'] == r['predict_counter'] for r in probe)}")
    print(f"Total: {calls} calls, {evaluations / 1e6:.1f}M model evaluations, "
          f"estimated ~{calls * per_call / 60:.1f} min (+ <1 min for SE simulations)")

    if args.dry_run:
        print("\nDry run: exiting before the runs.")
        return


    raw, ses, run_rows = {}, {}, []
    for position, i in enumerate(sample_indices, start=1):
        for seed in SEEDS + NEW_SEEDS:
            r = run(setup, i, seed)
            key = f"sample_{i}_nsamples_{SPLIT_NSAMPLES}_seed_{seed}"
            raw[key], ses[key] = r["values"], r["se"]
            run_rows.append({
                "sample_index": i, "seed": seed, "nsamples": SPLIT_NSAMPLES,
                "stream_key": "M, nsamples, sample_index", "estimator": r["estimator"],
                "model_evaluations": r["model_evaluations"],
                "model_evaluations_counted": r["predict_counter"],
                "efficiency_error": r["efficiency_error"],
                "mean_se": float(r["se"].mean()),
                "runtime_seconds": r["runtime_seconds"],
            })
        if position % 5 == 0:
            print(f"  {position}/{len(sample_indices)} samples")
    np.save(OUTPUT_FILES["raw"], {"values": raw, "se": ses}, allow_pickle=True)
    runs = pd.DataFrame(run_rows)
    runs.to_csv(OUTPUT_FILES["runs"], index=False)


    _, old_raw = load_previous_samples()
    old_raw.update(np.load(
        os.path.join(OUTPUT_DIR, "kernelshap_concentration_seedsplit_ecg200.npy"), allow_pickle=True
    ).item())
    old = build_table(old_raw, old_samples, groups, "old: shap unpadded")
    new = build_table(raw, old_samples, groups, "new: paired solver")

    saved = load_old_disentangle_samples().set_index("sample_index")
    check = old.set_index("sample_index").loc[saved.index]
    for column in ["stability_seeds_42_46", "top10_share_seeds_47_51", "total_abs_attribution_seeds_47_51"]:
        if not np.allclose(check[column], saved[column]):
            raise ValueError(f"Old {column} does not reproduce the saved Stage 1 values.")

    rng = np.random.default_rng(SE_SIMULATION_SEED)
    for record in new.to_dict("records"):
        i = record["sample_index"]
        keys = [f"sample_{i}_nsamples_{SPLIT_NSAMPLES}_seed_{s}" for s in NEW_SEEDS]
        per_run_se = np.vstack([ses[k] for k in keys])
        mean_values = np.vstack([raw[k] for k in keys]).mean(axis=0)
        new.loc[new.sample_index == i, "mean_se_47_51"] = per_run_se.mean()
        new.loc[new.sample_index == i, "relative_se_47_51"] = per_run_se.mean() / np.abs(mean_values).mean()
        new.loc[new.sample_index == i, "se_predicted_stability_seed47"] = se_predicted_stability(
            raw[keys[0]], ses[keys[0]], rng)

    samples_table = pd.concat([old, new], ignore_index=True)
    samples_table.to_csv(OUTPUT_FILES["samples"], index=False)

    absolute = pd.DataFrame(absolute_stability(old, "old: shap unpadded")
                            + absolute_stability(new, "new: paired solver"))
    absolute.to_csv(OUTPUT_FILES["absolute"], index=False)

    comparison = pd.DataFrame(comparisons(old, "old: shap unpadded") + comparisons(new, "new: paired solver"))
    comparison.to_csv(OUTPUT_FILES["comparison"], index=False)

    disentangle_rows = []
    for label, table in [("old: shap unpadded", old), ("new: paired solver", new)]:
        print()
        print("#" * 70)
        print(f"# Disentangling, {label}")
        print("#" * 70)
        for subset, df in [("all", table), ("original", table[table.sample_set == "original"]),
                           ("holdout", table[table.sample_set == "holdout"])]:
            for design in ["shared_seeds", "seed_split"]:
                for row in analyse_disentangle(df, design, subset):
                    disentangle_rows.append({"source": label, **row})
    disentangle = pd.DataFrame(disentangle_rows)
    disentangle.to_csv(OUTPUT_FILES["disentangle"], index=False)

    se_rows = []
    for subset, df in [("all 55", new), ("original 30", new[new.sample_set == "original"]),
                       ("holdout 25", new[new.sample_set == "holdout"])]:
        y = df["stability_seeds_42_46"].to_numpy()
        for predictor in ["top10_share_seeds_47_51", "mean_se_47_51", "relative_se_47_51",
                          "se_predicted_stability_seed47"]:
            se_rows.append({"subset": subset, "predictor": predictor, "n": len(df),
                            **correlation(df[predictor].to_numpy(), y)})
        partial_r, partial_p = partial_correlation(
            df["top10_share_seeds_47_51"].to_numpy(), y, df["se_predicted_stability_seed47"].to_numpy())
        se_rows.append({"subset": subset, "predictor": "top10_share | se_predicted_stability (partial)",
                        "n": len(df), "pearson_r": partial_r, "pearson_p": partial_p})
    se_table = pd.DataFrame(se_rows)
    se_table.to_csv(OUTPUT_FILES["se_predictors"], index=False)


    print()
    print("=" * 70)
    print("OLD (shap unpadded) vs NEW (paired solver)")
    print("=" * 70)
    with pd.option_context("display.width", 250, "display.max_colwidth", 60):
        print("ABSOLUTE VALUES (mean / SD / min / median / max):")
        a = absolute.copy()
        a["summary"] = a.apply(lambda r: f"{r['mean']:.3f} / {r.sd:.3f} / {r['min']:.3f} / "
                                         f"{r['median']:.3f} / {r['max']:.3f}", axis=1)
        print(a.pivot_table(index=["quantity", "subset"], columns="source", values="summary",
                            aggfunc="first").to_string())
        print()
        pivot = comparison.pivot_table(index=["comparison", "detail", "statistic"],
                                       columns="source", values="value", aggfunc="first")
        print(pivot.round(3).to_string())
        print()
        both = old.merge(new, on="sample_index", suffixes=("_old", "_new"))
        print("Stability (seeds 42-46): old mean "
              f"{old.stability_seeds_42_46.mean():.3f} (range {old.stability_seeds_42_46.min():.3f}-"
              f"{old.stability_seeds_42_46.max():.3f}), new mean {new.stability_seeds_42_46.mean():.3f} "
              f"(range {new.stability_seeds_42_46.min():.3f}-{new.stability_seeds_42_46.max():.3f}); "
              f"per-sample Spearman old vs new "
              f"{spearmanr(both.stability_seeds_42_46_old, both.stability_seeds_42_46_new)[0]:+.3f}")
        print("top10_share (47-51): per-sample Spearman old vs new "
              f"{spearmanr(both.top10_share_seeds_47_51_old, both.top10_share_seeds_47_51_new)[0]:+.3f}")
        print()
        d = disentangle[disentangle.analysis.str.startswith("partial")
                        & disentangle.statistic.isin(["pearson_r", "pearson_p", "rank_r", "rank_p"])]
        print("Disentangling partial correlations with stability:")
        print(d.pivot_table(index=["design", "subset", "term"], columns=["source", "statistic"],
                            values="value").round(3).to_string())
        print()
        print("Bonus: SE-based predictors vs top10_share (predictors from seeds 47-51, stability 42-46):")
        print(se_table.round(3).to_string(index=False))
    print()
    print(f"Cost: formula == counter in {int((runs.model_evaluations == runs.model_evaluations_counted).sum())}"
          f"/{len(runs)} runs; max efficiency error {runs.efficiency_error.max():.1e}")
    print("\nSaved:")
    for path in OUTPUT_FILES.values():
        print(f"  {path}")


if __name__ == "__main__":
    main()
