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
    BUDGETS, OUTPUT_FILES as BASELINE_FILES, SEEDS, choose_calibration_samples, choose_samples,
    old_reference, score, stability,
)
from explanations.forda_baseline_common import expand, nsamples_for, run_paired, to_resolution
from explanations.forda_resolvability_v1 import (
    COARSE_BLOCKS, PROBE_NSAMPLES, RELIABILITY_MIN, OUTPUT_FILES as V1_FILES, coarse_pass, pass_cost,
)
from explanations.paired_kernelshap_replicates import (
    explain_partition_with_replicates, pseudo_replicates,
)
from explanations.se_stability_prediction import predicted_stability
from explanations.validate_se_stability_prediction import OUTPUT_FILES as RESCORE_FILES


BATCH_SIZE = 4
PROBE_CAP_FRACTION = 0.5
K_CAP = 20
AGREEMENT = 0.8
SUB = 5
CALIBRATION_MS = [20, 50, 100]
CALIBRATION_NS = [1900, 7600]
CALIBRATION_SEED = 9042
DECOMPOSITION_SEEDS = [9043, 9044]
DRAWS = 200
METHOD = "resolvability_adaptive_v2"
FINAL_STREAM = (15,)

PREFIX = os.path.join(OUTPUT_DIR, "forda_resolvability_v2")
OUTPUT_FILES = {name: f"{PREFIX}_{name}.csv" for name in [
    "scaling_calibration", "runs", "realized_k", "candidates", "scores", "summary",
    "combined_summary", "selection_agreement", "reliability_check", "decomposition"]}
OUTPUT_FILES["raw"] = PREFIX + "_raw.npy"



def calibrate_scaling(setup, samples):
    rows = []
    for i in samples:
        for M in CALIBRATION_MS:
            for n in CALIBRATION_NS:
                r = run_paired(setup, i, contiguous_partition(setup["sequence_length"], M), n,
                               CALIBRATION_SEED, (13,))
                rows.append({"sample_index": i, "M": M, "nsamples": n,
                             "mean_se2": float(np.mean(np.asarray(r["se"]) ** 2))})
    df = pd.DataFrame(rows)
    X = np.column_stack([np.ones(len(df)), np.log(df.M), np.log(df.nsamples),
                         pd.get_dummies(df.sample_index, drop_first=True).to_numpy(float)])
    coef = np.linalg.lstsq(X, np.log(df.mean_se2), rcond=None)[0]
    return float(coef[1]), float(coef[2]), df



def within_block(v, se):
    return max(np.var(v, ddof=1) - np.mean(se ** 2), 0.0)


def run_batch(setup, i, blocks, seed, batch_index):
    """
    One probe batch with jackknife replicates; per block: point s2, SE^2
    and the s2 of each pseudo-replicate.
    """

    assignment = mixed_partition(setup["sequence_length"], list(blocks))
    M = int(assignment.max()) + 1
    r = explain_partition_with_replicates(
        setup, i, assignment, PROBE_NSAMPLES, seed, (M, PROBE_NSAMPLES, int(i), 14, batch_index))
    replicates = pseudo_replicates(r)
    stats = {}
    for b in blocks:
        features = np.unique(assignment[b * 25:(b + 1) * 25])
        v, se = np.asarray(r["values"])[features], np.asarray(r["se"])[features]
        stats[int(b)] = {"s2": within_block(v, se), "se2": float(np.mean(se ** 2)), "values": v,
                         "replicate_s2": np.array([within_block(rep[features], se) for rep in replicates]),
                         "m_probe": M, "batch": batch_index}
    return r, stats


def projected(s2, se2, m_probe, m_final, n_final, gamma, beta):
    se2_final = se2 * (m_final / m_probe) ** gamma * (n_final / PROBE_NSAMPLES) ** beta
    return s2 / (s2 + se2_final) if s2 + se2_final > 0 else 0.0


def greedy(order, stats, n_final, gamma, beta, replicate=None):
    """
    Skip rule. replicate = index of the joint pseudo-replicate whose probe
    s2 to use (None = point estimates).
    """

    chosen, trace = [], []
    for b in order:
        b = int(b)
        if len(chosen) >= K_CAP:
            break
        if b not in stats:
            continue
        st = stats[b]
        s2 = st["s2"] if replicate is None else st["replicate_s2"][replicate]
        m_final = COARSE_BLOCKS + (SUB - 1) * (len(chosen) + 1)
        rel = projected(s2, st["se2"], st["m_probe"], m_final, n_final, gamma, beta)
        trace.append((b, rel))
        if rel >= RELIABILITY_MIN:
            chosen.append(b)
    return chosen, trace


def plan_explanation(setup, i, seed, budget, gamma, beta, cache):
    if (i, seed) not in cache:
        cache[(i, seed)] = coarse_pass(setup, i, seed)
    coarse = cache[(i, seed)]
    order = [int(b) for b in np.argsort(-np.abs(coarse["values"]), kind="stable")]
    spent = coarse["model_evaluations"]
    stats, batches, stop_reason, probe_evals = {}, 0, "all candidates probed", 0
    while batches * BATCH_SIZE < COARSE_BLOCKS:
        if batches > 0 and spent + pass_cost(PROBE_NSAMPLES) > PROBE_CAP_FRACTION * budget:
            stop_reason = "probe cap"
            break
        blocks = order[batches * BATCH_SIZE:(batches + 1) * BATCH_SIZE]
        key = (i, seed, "batch", batches)
        if key not in cache:
            cache[key] = run_batch(setup, i, blocks, seed, batches)
        probe, batch_stats = cache[key]
        stats.update(batch_stats)
        spent += probe["model_evaluations"]
        probe_evals += probe["model_evaluations"]
        batches += 1
        chosen, _ = greedy(order, stats, nsamples_for(budget - spent), gamma, beta)
        if not set(chosen) & set(blocks):
            stop_reason = "last batch had no passing candidate"
            break
    n_final = nsamples_for(budget - spent)
    point, trace = greedy(order, stats, n_final, gamma, beta)

    coarse_replicates = pseudo_replicates(coarse)
    n_replicates = min(len(coarse_replicates), min(len(s["replicate_s2"]) for s in stats.values()))
    counts = np.zeros(COARSE_BLOCKS)
    for g in range(n_replicates):
        chosen, _ = greedy(np.argsort(-np.abs(coarse_replicates[g]), kind="stable"),
                           stats, n_final, gamma, beta, replicate=g)
        counts[chosen] += 1
    frequency = counts / n_replicates
    kept = sorted(b for b in point if frequency[b] >= AGREEMENT)
    return {"coarse": coarse, "stats": stats, "batches": batches, "stop_reason": stop_reason,
            "coarse_evaluations": coarse["model_evaluations"], "probe_evaluations": probe_evals,
            "selection_evaluations": spent, "n_final": n_final, "point": point, "kept": kept,
            "frequency": frequency, "trace": trace, "replicates": n_replicates}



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
    calibration_samples = choose_calibration_samples(setup)

    print("=" * 70)
    print("Resolvability-adaptive KernelSHAP v2 (FordA): budget-aware k, joint selection stability")
    print("=" * 70)
    start = time.perf_counter()
    gamma, beta, calibration = calibrate_scaling(setup, calibration_samples)
    print(f"SE scaling (held-out {calibration_samples}): mean SE^2 ~ M^{gamma:.2f} x n^{beta:.2f} "
          f"({time.perf_counter() - start:.0f} s)")

    blocks = [0, 5, 10, 15]
    assignment = mixed_partition(setup["sequence_length"], blocks)
    M = int(assignment.max()) + 1
    a = explain_partition_with_replicates(setup, samples[0], assignment, PROBE_NSAMPLES, 42,
                                          (M, PROBE_NSAMPLES, samples[0], 14, 0))
    b = run_paired(setup, samples[0], assignment, PROBE_NSAMPLES, 42, (14, 0))
    print(f"Probe replicate solver vs run_paired: max |d values| {np.abs(a['values'] - b['values']).max():.1e}, "
          f"max |d SE| {np.abs(a['se'] - b['se']).max():.1e}")

    start = time.perf_counter()
    cache, plans, k_rows, cand_rows = {}, {}, [], []
    for i in samples:
        for seed in SEEDS:
            for multiplier, budget in BUDGETS.items():
                p = plan_explanation(setup, i, seed, budget, gamma, beta, cache)
                plans[(i, seed, multiplier)] = p
                k_rows.append({"sample_index": i, "seed": seed, "multiplier": multiplier,
                               "batches": p["batches"], "stop_reason": p["stop_reason"],
                               "coarse_evaluations": p["coarse_evaluations"],
                               "probe_evaluations": p["probe_evaluations"],
                               "selection_evaluations": p["selection_evaluations"],
                               "final_nsamples": p["n_final"], "k_greedy": len(p["point"]),
                               "k_kept": len(p["kept"]), "refined_blocks": " ".join(map(str, p["kept"])),
                               "zero_signal_probed": sum(s["s2"] == 0 for s in p["stats"].values()),
                               "joint_replicates": p["replicates"]})
                for bl, rel in p["trace"]:
                    st = p["stats"][bl]
                    cand_rows.append({"sample_index": i, "seed": seed, "multiplier": multiplier, "block": bl,
                                      "projected_reliability": rel, "s2": st["s2"], "probe_se2": st["se2"],
                                      "probe_reliability": st["s2"] / (st["s2"] + st["se2"]) if st["s2"] + st["se2"] > 0 else 0.0,
                                      "joint_frequency": p["frequency"][bl],
                                      "in_greedy": bl in p["point"], "kept": bl in p["kept"]})
    selection_seconds = time.perf_counter() - start
    realized_k = pd.DataFrame(k_rows)
    candidates = pd.DataFrame(cand_rows)
    computed_selection = sum(v[0]["model_evaluations"] if isinstance(v, tuple) else v["model_evaluations"]
                             for v in cache.values())

    print(f"\nSelection for {len(plans)} explanations: {selection_seconds / 60:.1f} min, "
          f"{computed_selection / 1e6:.1f}M evaluations computed (coarse and batches shared across budgets)")
    with pd.option_context("display.width", 200):
        print("Realized k (mean over 20 samples x 3 seeds):")
        print(realized_k.groupby("multiplier").agg(
            batches=("batches", "mean"), k_greedy=("k_greedy", "mean"), k_kept=("k_kept", "mean"),
            k_kept_min=("k_kept", "min"), k_kept_max=("k_kept", "max"),
            none_refined=("k_kept", lambda x: (x == 0).mean()),
            selection_share=("selection_evaluations", "mean")).round(2).to_string())
        print("\nRealized k kept per sample (mean over seeds) - 4 original samples:")
        print(realized_k[realized_k.sample_index.isin(original)].pivot_table(
            index="sample_index", columns="multiplier", values="k_kept").round(2).to_string())
        print("\nStop reasons:", realized_k.groupby("multiplier").stop_reason.value_counts().to_dict())

    final_evals = sum(pass_cost(p["n_final"]) for p in plans.values())
    decomposition_evals = len(DECOMPOSITION_SEEDS) * sum(pass_cost(plans[(i, SEEDS[0], m)]["n_final"])
                                                         for i in samples for m in BUDGETS)
    probe = time.perf_counter()
    run_paired(setup, samples[0], contiguous_partition(500, 100), (BUDGETS[16] - 21) // 20, 1, (0,))
    per_eval = (time.perf_counter() - probe) / BUDGETS[16]
    print(f"\nCost: charged = budget per explanation ({len(plans)} explanations, "
          f"{len(plans) * np.mean(list(BUDGETS.values())) / 1e6:.1f}M charged)")
    print(f"  still to compute: final passes {final_evals / 1e6:.1f}M, decomposition {decomposition_evals / 1e6:.1f}M "
          f"-> ~{(final_evals + decomposition_evals) * per_eval / 60:.1f} min + ~3 min scoring "
          f"(+ selection {selection_seconds / 60:.1f} min, re-done in the full run)")

    if args.dry_run:
        print("\nDry run: exiting before the final passes.")
        return

    saved = np.load(BASELINE_FILES["raw"], allow_pickle=True).item()
    reference = saved["reference"]
    raw, cost_rows = {}, []
    for (i, seed, multiplier), p in plans.items():
        assignment = mixed_partition(setup["sequence_length"], p["kept"])
        final = run_paired(setup, i, assignment, p["n_final"], seed, FINAL_STREAM)
        raw[(i, METHOD, multiplier, seed)] = {
            "values": expand(final["values"], assignment), "feature_values": final["values"],
            "feature_se": final["se"], "assignment": assignment, "kept": tuple(p["kept"])}
        cost_rows.append({"sample_index": i, "method": METHOD, "multiplier": multiplier,
                          "budget": BUDGETS[multiplier], "seed": seed,
                          "coarse_evaluations": p["coarse_evaluations"],
                          "probe_evaluations": p["probe_evaluations"],
                          "final_evaluations": final["model_evaluations"],
                          "total_evaluations": p["selection_evaluations"] + final["model_evaluations"],
                          "final_features": int(assignment.max()) + 1, "final_nsamples": p["n_final"],
                          "n_refined": len(p["kept"]), "efficiency_error": final["efficiency_error"]})
    print("  final passes done")

    decomposition_rows = []
    for i in samples:
        for multiplier in BUDGETS:
            e = raw[(i, METHOD, multiplier, SEEDS[0])]
            vectors = [to_resolution(e["values"], 10)]
            for s in DECOMPOSITION_SEEDS:
                r = run_paired(setup, i, e["assignment"], plans[(i, SEEDS[0], multiplier)]["n_final"], s, FINAL_STREAM)
                vectors.append(to_resolution(expand(r["values"], e["assignment"]), 10))
            decomposition_rows.append({"sample_index": i, "multiplier": multiplier,
                                       "measured_fixed_partition": pairwise_metrics(np.vstack(vectors))["mean_pairwise_spearman"]})
    print("  decomposition done")

    scores = score(setup, raw, cost_rows, reference, old_reference(original), original)
    scores = scores.merge(stability(raw), on=["sample_index", "method", "multiplier"], how="left")
    rng = np.random.default_rng(0)
    corrected = {(i, m): predicted_stability(e["feature_values"], e["feature_se"], e["assignment"],
                                             10, rng, DRAWS, corrected=True)
                 for (i, v, m, s), e in raw.items() if s == SEEDS[0]}
    scores["se_predicted_stability_corrected_res10"] = [
        corrected[(i, m)] if s == SEEDS[0] else np.nan
        for i, m, s in zip(scores.sample_index, scores.multiplier, scores.seed)]
    metric_columns = [c for c in scores.columns if c.startswith(("fidelity", "deletion", "insertion"))]
    runs = pd.DataFrame(cost_rows)
    summary = scores.groupby(["method", "multiplier"]).agg(
        n_samples=("sample_index", "nunique"), budget=("budget", "first"),
        mean_evaluations=("total_evaluations", "mean"), max_evaluations=("total_evaluations", "max"),
        stability_res10=("stability_res10", "mean"),
        se_predicted_stability_res10=("se_predicted_stability_res10", "mean"),
        se_predicted_stability_corrected_res10=("se_predicted_stability_corrected_res10", "mean"),
        **{c: (c, "mean") for c in metric_columns},
    ).reset_index().merge(runs.groupby(["method", "multiplier"]).agg(
        mean_blocks_refined=("n_refined", "mean"), share_none_refined=("n_refined", lambda x: (x == 0).mean())
    ).reset_index(), on=["method", "multiplier"])

    baselines = pd.read_csv(BASELINE_FILES["summary"]).merge(
        pd.read_csv(RESCORE_FILES["baseline_rescore"])[["method", "multiplier", "corrected"]].rename(
            columns={"corrected": "se_predicted_stability_corrected_res10"}),
        on=["method", "multiplier"], how="left")
    v1 = pd.read_csv(V1_FILES["summary"])
    combined = pd.concat([baselines, v1, summary], ignore_index=True)

    agree_rows = []
    for (i, seed, multiplier), p in plans.items():
        others = [plans[(i, o, multiplier)]["kept"] for o in SEEDS if o != seed]
        for bl in p["point"]:
            agree_rows.append({"sample_index": i, "seed": seed, "multiplier": multiplier, "block": bl,
                               "predicted_frequency": p["frequency"][bl], "kept": bl in p["kept"],
                               "realized_other_seeds": np.mean([bl in k for k in others])})
    agreement = pd.DataFrame(agree_rows)
    agreement["bin"] = pd.cut(agreement.predicted_frequency, [0, 0.6, 0.8, 0.95, 1.0], include_lowest=True)

    rel_rows = []
    for i in samples:
        for bl in range(COARSE_BLOCKS):
            probes = [plans[(i, s, 1)]["stats"][bl] for s in SEEDS if bl in plans[(i, s, 16)]["stats"]
                      and bl in plans[(i, s, 1)]["stats"]] or [
                      plans[(i, s, 16)]["stats"][bl] for s in SEEDS if bl in plans[(i, s, 16)]["stats"]]
            if len(probes) >= 2:
                centred = [st["values"] - st["values"].mean() for st in probes]
                corr = [np.corrcoef(centred[x], centred[y])[0, 1]
                        for x in range(len(centred)) for y in range(x + 1, len(centred))]
                predicted = np.mean([st["s2"] / (st["s2"] + st["se2"]) if st["s2"] + st["se2"] > 0 else 0.0
                                     for st in probes])
                rel_rows.append({"check": "probe budget (blocks probed in >= 2 seeds)", "sample_index": i,
                                 "block": bl, "multiplier": 0, "predicted": predicted,
                                 "measured": float(np.nanmean(corr))})
        for multiplier in BUDGETS:
            for bl in range(COARSE_BLOCKS):
                seeds = [s for s in SEEDS if bl in raw[(i, METHOD, multiplier, s)]["kept"]]
                if len(seeds) >= 2:
                    subs, predicted = [], []
                    for s in seeds:
                        e = raw[(i, METHOD, multiplier, s)]
                        features = np.unique(e["assignment"][bl * 25:(bl + 1) * 25])
                        v = np.asarray(e["feature_values"])[features]
                        subs.append(v - v.mean())
                        st = plans[(i, s, multiplier)]["stats"][bl]
                        predicted.append(projected(st["s2"], st["se2"], st["m_probe"],
                                                   int(e["assignment"].max()) + 1,
                                                   plans[(i, s, multiplier)]["n_final"], gamma, beta))
                    corr = [np.corrcoef(subs[x], subs[y])[0, 1]
                            for x in range(len(subs)) for y in range(x + 1, len(subs))]
                    rel_rows.append({"check": "final budget (blocks refined in >= 2 seeds)", "sample_index": i,
                                     "block": bl, "multiplier": multiplier, "predicted": float(np.mean(predicted)),
                                     "measured": float(np.nanmean(corr))})
    reliability_check = pd.DataFrame(rel_rows)

    decomposition = pd.DataFrame(decomposition_rows).merge(
        scores[scores.seed == SEEDS[0]][["sample_index", "multiplier", "stability_res10",
                                         "se_predicted_stability_res10",
                                         "se_predicted_stability_corrected_res10"]],
        on=["sample_index", "multiplier"])

    for name, df in [("scaling_calibration", calibration), ("runs", runs), ("realized_k", realized_k),
                     ("candidates", candidates), ("scores", scores), ("summary", summary),
                     ("combined_summary", combined), ("selection_agreement", agreement),
                     ("reliability_check", reliability_check), ("decomposition", decomposition)]:
        df.to_csv(OUTPUT_FILES[name], index=False)
    np.save(OUTPUT_FILES["raw"], raw, allow_pickle=True)

    with pd.option_context("display.width", 300, "display.max_columns", 40):
        cols = ["method", "multiplier", "n_samples", "mean_evaluations", "fidelity_spearman_res10",
                "fidelity_spearman_res50", "deletion_gap_seg10_10pct", "insertion_gap_seg10_10pct",
                "deletion_gap_seg5_10pct", "insertion_gap_seg5_10pct", "deletion_gap_seg10_20pct",
                "insertion_gap_seg10_20pct", "stability_res10", "se_predicted_stability_corrected_res10"]
        print("\nCOMBINED SUMMARY:")
        print(combined[cols].sort_values(["multiplier", "method"]).round(3).to_string(index=False))
        print("\nRealized k (kept):")
        print(realized_k.groupby("multiplier").k_kept.describe().round(2).to_string())
        print("\nSelection agreement (joint-replicate frequency vs realized in other seeds, same budget):")
        print(agreement.groupby(["multiplier", "bin"], observed=True).agg(
            n=("block", "size"), predicted=("predicted_frequency", "mean"),
            realized=("realized_other_seeds", "mean")).round(3).to_string())
        print("\nReliability check:")
        print(reliability_check.groupby(["check", "multiplier"]).apply(lambda g: pd.Series({
            "n": len(g), "predicted": g.predicted.mean(), "measured": g.measured.mean(),
            "r": np.corrcoef(g.predicted, g.measured)[0, 1] if len(g) > 2 else np.nan}),
            include_groups=False).round(3).to_string())
        d = decomposition.groupby("multiplier").mean(numeric_only=True).drop(columns="sample_index")
        d["partition_instability"] = d.measured_fixed_partition - d.stability_res10
        print("\nFixed-partition decomposition (10-step):")
        print(d.round(3).to_string())
    print(f"\nCost: charged total <= budget in {int((runs.total_evaluations <= runs.budget).sum())}/{len(runs)}; "
          f"max efficiency error {runs.efficiency_error.max():.1e}")
    print("\nSaved:")
    for path in OUTPUT_FILES.values():
        print(f"  {path}")


if __name__ == "__main__":
    main()
