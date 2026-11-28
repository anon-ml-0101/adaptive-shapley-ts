import argparse
import contextlib
import io
import os
import time
import numpy as np
import pandas as pd

from explanations.kernelshap_stability_multiseed import OUTPUT_DIR, load_setup, pairwise_metrics
from explanations.kernelshap_adaptive_v1 import contiguous_partition
from explanations.forda_fine_grained_convergence import DATASET, PREDICT_BATCH_SIZE
from explanations.forda_adaptive_v1 import mixed_partition
from explanations.forda_baselines import (
    BUDGETS, OUTPUT_FILES as BASELINE_FILES, SEEDS, choose_samples, old_reference, score, stability,
)
from explanations.forda_baseline_common import expand, nsamples_for, run_paired, to_resolution
from explanations.paired_kernelshap_replicates import (
    check_identical, explain_partition_with_replicates, pseudo_replicates,
)
from explanations.se_stability_prediction import predicted_stability
from explanations.validate_se_stability_prediction import OUTPUT_FILES as RESCORE_FILES


COARSE_BLOCKS = 20
SUB = 5
COARSE_NSAMPLES = 500
PROBE_NSAMPLES = 500
TOP_K = 4
RELIABILITY_MIN = 0.2
AGREEMENTS = {"resolvability_adaptive": 0.8, "resolvability_adaptive_agree0.6": 0.6}
PRIMARY = "resolvability_adaptive"
DECOMPOSITION_SEEDS = [8043, 8044]
DRAWS = 200

PREFIX = os.path.join(OUTPUT_DIR, "forda_resolvability_v1")
OUTPUT_FILES = {name: f"{PREFIX}_{name}.csv" for name in [
    "runs", "candidates", "scores", "summary", "combined_summary", "selection_agreement",
    "reliability_check", "decomposition"]}
OUTPUT_FILES["raw"] = PREFIX + "_raw.npy"


def pass_cost(nsamples):
    return 20 * nsamples + 21



def coarse_pass(setup, i, seed):
    assignment = contiguous_partition(setup["sequence_length"], COARSE_BLOCKS)
    return explain_partition_with_replicates(
        setup, i, assignment, COARSE_NSAMPLES, seed, (COARSE_BLOCKS, COARSE_NSAMPLES, int(i), 10))


def probe_pass(setup, i, candidates, seed):
    assignment = mixed_partition(setup["sequence_length"], candidates)
    r = run_paired(setup, i, assignment, PROBE_NSAMPLES, seed, (12,))
    sub_values, sub_se = {}, {}
    for b in candidates:
        features = np.unique(assignment[b * 25:(b + 1) * 25])
        sub_values[int(b)] = np.asarray(r["values"])[features]
        sub_se[int(b)] = np.asarray(r["se"])[features]
    return r, sub_values, sub_se


def reliability(v, se, scale=1.0):
    s2 = max(np.var(v, ddof=1) - np.mean(se ** 2), 0.0)
    noise = np.mean(se ** 2) * scale
    return s2 / (s2 + noise) if s2 + noise > 0 else 0.0, s2


def candidates_table(coarse, probe_values, probe_se):
    values = np.asarray(coarse["values"])
    candidates = np.sort(np.argsort(-np.abs(values), kind="stable")[:TOP_K])
    replicates = pseudo_replicates(coarse)
    in_top = np.zeros(COARSE_BLOCKS)
    for r in replicates:
        in_top[np.argsort(-np.abs(r), kind="stable")[:TOP_K]] += 1
    frequency = in_top / len(replicates)
    return candidates, frequency



def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    existing = [p for p in OUTPUT_FILES.values() if os.path.exists(p)]
    if existing and not args.dry_run:
        raise FileExistsError(f"Refusing to overwrite: {existing}")

    with contextlib.redirect_stdout(io.StringIO()):
        setup = load_setup(DATASET, predict_batch_size=PREDICT_BATCH_SIZE)
    samples, original = choose_samples(setup, 20)
    fixed = pass_cost(COARSE_NSAMPLES) + pass_cost(PROBE_NSAMPLES)

    print("=" * 70)
    print("Resolvability-adaptive KernelSHAP v1 (FordA)")
    print("=" * 70)
    print(f"Coarse 20x25 n={COARSE_NSAMPLES} + probe (top-{TOP_K} split, M=36) n={PROBE_NSAMPLES}: "
          f"{fixed} evaluations fixed; final pass gets budget - {fixed}")
    print(f"Filters: top-{TOP_K} | projected within-block reliability >= {RELIABILITY_MIN} | "
          f"top-{TOP_K} frequency over 50 pseudo-replicates >= {list(AGREEMENTS.values())}")
    print(f"Budgets {BUDGETS}; seeds {SEEDS}")
    dv, dse, _, _ = check_identical(setup, samples[0], contiguous_partition(500, COARSE_BLOCKS),
                                    COARSE_NSAMPLES, 42, (COARSE_BLOCKS, COARSE_NSAMPLES, samples[0], 0))
    print(f"Replicate solver vs paired_kernelshap: max |d values| {dv:.1e}, max |d SE| {dse:.1e}")

    start = time.perf_counter()
    plan = {}
    candidate_rows = []
    for i in samples:
        for seed in SEEDS:
            coarse = coarse_pass(setup, i, seed)
            candidates, frequency = candidates_table(coarse, None, None)
            probe, sub_values, sub_se = probe_pass(setup, i, candidates, seed)
            for multiplier, budget in BUDGETS.items():
                final_nsamples = nsamples_for(budget - coarse["model_evaluations"] - probe["model_evaluations"])
                kept = {}
                for b in candidates:
                    rel, s2 = reliability(sub_values[int(b)], sub_se[int(b)], PROBE_NSAMPLES / final_nsamples)
                    candidate_rows.append({
                        "sample_index": i, "seed": seed, "multiplier": multiplier, "block": int(b),
                        "abs_phi": abs(coarse["values"][b]), "se": coarse["se"][b],
                        "top4_frequency": frequency[b], "within_signal_s2": s2,
                        "probe_mean_se2": float(np.mean(sub_se[int(b)] ** 2)),
                        "projected_reliability": rel, "resolvable": rel >= RELIABILITY_MIN,
                        "probe_reliability": reliability(sub_values[int(b)], sub_se[int(b)])[0],
                    })
                for variant, threshold in AGREEMENTS.items():
                    kept[variant] = tuple(int(b) for b in candidates
                                          if reliability(sub_values[int(b)], sub_se[int(b)],
                                                         PROBE_NSAMPLES / final_nsamples)[0] >= RELIABILITY_MIN
                                          and frequency[b] >= threshold)
                plan[(i, seed, multiplier)] = {
                    "coarse_evals": coarse["model_evaluations"], "probe_evals": probe["model_evaluations"],
                    "final_nsamples": final_nsamples, "kept": kept,
                    "sub_values": sub_values, "candidates": [int(b) for b in candidates]}
    selection_seconds = time.perf_counter() - start
    candidates_df = pd.DataFrame(candidate_rows)

    distinct_finals = {(i, s, m, plan[(i, s, m)]["kept"][v]) for (i, s, m) in plan for v in AGREEMENTS}
    final_evals = sum(pass_cost(plan[(i, s, m)]["final_nsamples"]) for (i, s, m, _) in distinct_finals)
    primary_only = sum(pass_cost(p["final_nsamples"]) for p in plan.values())
    decomposition_evals = len(DECOMPOSITION_SEEDS) * sum(
        pass_cost(plan[(i, SEEDS[0], m)]["final_nsamples"]) for i in samples for m in BUDGETS)
    selection_evals = len(samples) * len(SEEDS) * fixed

    probe_time = time.perf_counter()
    run_paired(setup, samples[0], contiguous_partition(500, 100), (BUDGETS[16] - 21) // 20, 1, (0,))
    per_eval = (time.perf_counter() - probe_time) / BUDGETS[16]

    print(f"\nSelection (coarse + probe, all samples/seeds) done in {selection_seconds / 60:.1f} min: "
          f"{selection_evals / 1e6:.1f}M evaluations")
    kept_counts = pd.DataFrame([{"multiplier": m, "variant": v, "n_kept": len(p["kept"][v])}
                                for (i, s, m), p in plan.items() for v in AGREEMENTS])
    print("Blocks refined per explanation (mean / share with none):")
    print(kept_counts.groupby(["variant", "multiplier"]).n_kept.agg(
        mean="mean", none=lambda x: (x == 0).mean()).round(2).to_string())
    print(f"Candidates passing resolvability, by budget: "
          f"{candidates_df.groupby('multiplier').resolvable.mean().round(2).to_dict()}")
    print("\nCost:")
    print(f"  charged per explanation = budget; {len(plan)} explanations per variant")
    print(f"  final passes: primary only {primary_only / 1e6:.1f}M; both variants (shared where identical) "
          f"{final_evals / 1e6:.1f}M -> extra for the 0.6 variant {(final_evals - primary_only) / 1e6:.1f}M "
          f"({len(distinct_finals) - len(plan)} extra final passes)")
    print(f"  fixed-partition decomposition: {decomposition_evals / 1e6:.1f}M")
    remaining = final_evals + decomposition_evals
    print(f"  still to compute: {remaining / 1e6:.1f}M evaluations, ~{remaining * per_eval / 60:.1f} min "
          f"+ ~3 min scoring")

    if args.dry_run:
        print("\nDry run: exiting before the final passes.")
        return

    saved = np.load(BASELINE_FILES["raw"], allow_pickle=True).item()
    reference = saved["reference"]
    finals, raw, cost_rows = {}, {}, []
    for (i, seed, multiplier), p in plan.items():
        for variant in AGREEMENTS:
            kept = p["kept"][variant]
            key = (i, seed, multiplier, kept)
            if key not in finals:
                assignment = mixed_partition(setup["sequence_length"], list(kept))
                finals[key] = (run_paired(setup, i, assignment, p["final_nsamples"], seed, (11,)), assignment)
            final, assignment = finals[key]
            raw[(i, variant, multiplier, seed)] = {
                "values": expand(final["values"], assignment), "feature_values": final["values"],
                "feature_se": final["se"], "assignment": assignment, "kept": kept}
            cost_rows.append({
                "sample_index": i, "method": variant, "multiplier": multiplier,
                "budget": BUDGETS[multiplier], "seed": seed,
                "coarse_evaluations": p["coarse_evals"], "probe_evaluations": p["probe_evals"],
                "final_evaluations": final["model_evaluations"],
                "total_evaluations": p["coarse_evals"] + p["probe_evals"] + final["model_evaluations"],
                "final_features": int(assignment.max()) + 1, "final_nsamples": p["final_nsamples"],
                "refined_blocks": " ".join(map(str, kept)), "n_refined": len(kept),
                "efficiency_error": final["efficiency_error"]})
    print(f"  final passes done ({len(finals)} distinct)")

    decomposition_rows = []
    for i in samples:
        for multiplier in BUDGETS:
            e = raw[(i, PRIMARY, multiplier, SEEDS[0])]
            vectors = [to_resolution(e["values"], 10)]
            for s in DECOMPOSITION_SEEDS:
                r = run_paired(setup, i, e["assignment"], plan[(i, SEEDS[0], multiplier)]["final_nsamples"], s, (11,))
                vectors.append(to_resolution(expand(r["values"], e["assignment"]), 10))
            decomposition_rows.append({"sample_index": i, "multiplier": multiplier,
                                       "measured_fixed_partition": pairwise_metrics(np.vstack(vectors))["mean_pairwise_spearman"]})
    print("  decomposition done")

    scores = score(setup, raw, cost_rows, reference, old_reference(original), original)
    scores = scores.merge(stability(raw), on=["sample_index", "method", "multiplier"], how="left")
    rng = np.random.default_rng(0)
    corrected = {(i, v, m): predicted_stability(e["feature_values"], e["feature_se"], e["assignment"],
                                                10, rng, DRAWS, corrected=True)
                 for (i, v, m, s), e in raw.items() if s == SEEDS[0]}
    scores["se_predicted_stability_corrected_res10"] = [
        corrected[(i, v, m)] if s == SEEDS[0] else np.nan
        for i, v, m, s in zip(scores.sample_index, scores.method, scores.multiplier, scores.seed)]
    metric_columns = [c for c in scores.columns if c.startswith(("fidelity", "deletion", "insertion"))]
    summary = scores.groupby(["method", "multiplier"]).agg(
        n_samples=("sample_index", "nunique"), budget=("budget", "first"),
        mean_evaluations=("total_evaluations", "mean"), max_evaluations=("total_evaluations", "max"),
        stability_res10=("stability_res10", "mean"),
        se_predicted_stability_res10=("se_predicted_stability_res10", "mean"),
        se_predicted_stability_corrected_res10=("se_predicted_stability_corrected_res10", "mean"),
        **{c: (c, "mean") for c in metric_columns},
    ).reset_index()
    runs = pd.DataFrame(cost_rows)
    summary = summary.merge(runs.groupby(["method", "multiplier"]).agg(
        mean_blocks_refined=("n_refined", "mean"), share_none_refined=("n_refined", lambda x: (x == 0).mean())
    ).reset_index(), on=["method", "multiplier"])

    baselines = pd.read_csv(BASELINE_FILES["summary"])
    rescored = pd.read_csv(RESCORE_FILES["baseline_rescore"])[["method", "multiplier", "corrected"]].rename(
        columns={"corrected": "se_predicted_stability_corrected_res10"})
    combined = pd.concat([baselines.merge(rescored, on=["method", "multiplier"], how="left"), summary],
                         ignore_index=True)

    rel_rows = []
    for i in samples:
        for b in range(COARSE_BLOCKS):
            probes = [(s, plan[(i, s, 1)]["sub_values"][b]) for s in SEEDS if b in plan[(i, s, 1)]["candidates"]]
            if len(probes) >= 2:
                centred = [v - v.mean() for _, v in probes]
                corr = [np.corrcoef(centred[a], centred[c])[0, 1]
                        for a in range(len(centred)) for c in range(a + 1, len(centred))]
                predicted = candidates_df[(candidates_df.sample_index == i) & (candidates_df.block == b)
                                          & (candidates_df.multiplier == 1)].probe_reliability.mean()
                rel_rows.append({"check": "probe budget (all candidates probed in >= 2 seeds)",
                                 "sample_index": i, "block": b, "multiplier": 0, "seeds": len(probes),
                                 "predicted": predicted, "measured": float(np.nanmean(corr))})
    for i in samples:
        for multiplier in BUDGETS:
            for b in range(COARSE_BLOCKS):
                seeds = [s for s in SEEDS if b in raw[(i, PRIMARY, multiplier, s)]["kept"]]
                if len(seeds) >= 2:
                    subs = []
                    for s in seeds:
                        e = raw[(i, PRIMARY, multiplier, s)]
                        features = np.unique(e["assignment"][b * 25:(b + 1) * 25])
                        v = np.asarray(e["feature_values"])[features]
                        subs.append(v - v.mean())
                    corr = [np.corrcoef(subs[a], subs[c])[0, 1]
                            for a in range(len(subs)) for c in range(a + 1, len(subs))]
                    predicted = candidates_df[(candidates_df.sample_index == i) & (candidates_df.block == b)
                                              & (candidates_df.multiplier == multiplier)
                                              & candidates_df.seed.isin(seeds)].projected_reliability.mean()
                    rel_rows.append({"check": "final budget (blocks refined in >= 2 seeds)",
                                     "sample_index": i, "block": b, "multiplier": multiplier, "seeds": len(seeds),
                                     "predicted": predicted, "measured": float(np.nanmean(corr))})
    reliability_check = pd.DataFrame(rel_rows)

    agree_rows = []
    for i in samples:
        tops = {s: set(plan[(i, s, 1)]["candidates"]) for s in SEEDS}
        freqs = {s: candidates_df[(candidates_df.sample_index == i) & (candidates_df.seed == s)
                                  & (candidates_df.multiplier == 1)].set_index("block").top4_frequency for s in SEEDS}
        for s in SEEDS:
            for b in tops[s]:
                agree_rows.append({"sample_index": i, "seed": s, "block": b,
                                   "predicted_frequency": freqs[s].loc[b],
                                   "realized_other_seeds": np.mean([b in tops[o] for o in SEEDS if o != s])})
    agreement = pd.DataFrame(agree_rows)
    agreement["bin"] = pd.cut(agreement.predicted_frequency, [0, 0.6, 0.8, 0.95, 1.0], include_lowest=True)

    decomposition = pd.DataFrame(decomposition_rows).merge(
        scores[(scores.method == PRIMARY) & (scores.seed == SEEDS[0])][
            ["sample_index", "multiplier", "stability_res10", "se_predicted_stability_res10",
             "se_predicted_stability_corrected_res10"]], on=["sample_index", "multiplier"])

    for name, df in [("runs", runs), ("candidates", candidates_df), ("scores", scores),
                     ("summary", summary), ("combined_summary", combined),
                     ("selection_agreement", agreement), ("reliability_check", reliability_check),
                     ("decomposition", decomposition)]:
        df.to_csv(OUTPUT_FILES[name], index=False)
    np.save(OUTPUT_FILES["raw"], raw, allow_pickle=True)

    with pd.option_context("display.width", 300, "display.max_columns", 40):
        cols = ["method", "multiplier", "n_samples", "mean_evaluations", "fidelity_spearman_res10",
                "fidelity_spearman_res50", "deletion_gap_seg10_10pct", "insertion_gap_seg10_10pct",
                "deletion_gap_seg5_10pct", "insertion_gap_seg5_10pct", "stability_res10",
                "se_predicted_stability_corrected_res10"]
        print("\nCOMBINED SUMMARY:")
        print(combined[cols].sort_values(["multiplier", "method"]).round(3).to_string(index=False))
        print("\nRefinement:")
        print(summary[["method", "multiplier", "mean_blocks_refined", "share_none_refined"]].round(2).to_string(index=False))
        print("\nReliability check (predicted vs measured):")
        print(reliability_check.groupby(["check", "multiplier"]).agg(
            n=("block", "size"), predicted=("predicted", "mean"), measured=("measured", "mean"),
            r=("predicted", lambda x: np.corrcoef(x, reliability_check.loc[x.index, "measured"])[0, 1]
               if len(x) > 2 else np.nan)).round(3).to_string())
        print("\nSelection agreement (top-4 frequency, predicted vs realized in other seeds):")
        print(agreement.groupby("bin", observed=True).agg(
            n=("block", "size"), predicted=("predicted_frequency", "mean"),
            realized=("realized_other_seeds", "mean")).round(3).to_string())
        print("\nFixed-partition decomposition (primary, 10-step):")
        print(decomposition.groupby("multiplier").mean(numeric_only=True).drop(columns="sample_index").round(3).to_string())
    print(f"\nCost: charged total <= budget in {int((runs.total_evaluations <= runs.budget).sum())}/{len(runs)}; "
          f"max efficiency error {runs.efficiency_error.max():.1e}")
    print("\nSaved:")
    for path in OUTPUT_FILES.values():
        print(f"  {path}")


if __name__ == "__main__":
    main()
