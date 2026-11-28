import argparse
import contextlib
import io
import os
import time
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from explanations.kernelshap_stability_multiseed import OUTPUT_DIR, load_setup, pairwise_metrics
from explanations.kernelshap_fixed_grouping import fidelity_metrics
from explanations.kernelshap_adaptive_v1 import contiguous_partition
from explanations.forda_fine_grained_convergence import DATASET, PREDICT_BATCH_SIZE
from explanations.forda_baselines import (
    BUDGETS, SEEDS, REFERENCE_NSAMPLES, REFERENCE_SEEDS, choose_calibration_samples, choose_samples,
)
from explanations.forda_baseline_common import expand, nsamples_for, run_paired, to_resolution
from explanations.forda_baseline_partition import partition_timesteps
from explanations.faithfulness_shape_matched import faithfulness_shape_matched
from explanations.paired_kernelshap_replicates import explain_partition_with_replicates, pseudo_replicates
from explanations.se_stability_prediction import predicted_stability
from explanations.validate_se_stability_prediction import holdout_samples
from explanations.forda_resolvability_v1 import pass_cost, reliability


GEOMETRY = "20to10"
GEOMETRIES = {"20to10": {"coarse": 20, "sub": 10, "top_k": 5},
              "25to10": {"coarse": 25, "sub": 10, "top_k": 4}}
COARSE_NSAMPLES = 500
PROBE_NSAMPLES = 500
RELIABILITY_MIN = 0.2
AGREEMENT = 0.8
N_FRESH = 20
DECOMPOSITION_SEEDS = [9143, 9144]
DRAWS = 200
FRACTIONS = [0.1, 0.2]
METHOD = "resolvability_v3_10step"
UNIFORM = {"uniform_block10": 10, "uniform_block20": 20}

PREFIX = os.path.join(OUTPUT_DIR, "forda_resolvability_v3_10step")
OUTPUT_FILES = {name: f"{PREFIX}_{name}.csv" for name in [
    "samples", "runs", "realized_k", "candidates", "scores", "summary", "paired",
    "selection_agreement", "reliability_check", "decomposition"]}
OUTPUT_FILES["raw"] = PREFIX + "_raw.npy"



def fresh_samples(setup):
    used = set(choose_samples(setup, 20)[0]) | set(choose_calibration_samples(setup)) | set(holdout_samples(setup))
    confidence = setup["predict"](setup["X_test_shap"]).max(axis=1)
    order = [int(i) for i in np.argsort(confidence) if int(i) not in used]
    picks = np.linspace(0, len(order) - 1, N_FRESH + 6)[3:-3].round().astype(int)
    return [order[p] for p in picks], used


def mixed(length, coarse, sub, refined):
    """
    Timestep -> feature: refined coarse blocks split into sub-blocks of
    `sub` timesteps (remainder as a shorter last piece), others whole.
    """

    assignment = np.empty(length, dtype=int)
    feature = 0
    for b in range(length // coarse):
        members = np.arange(b * coarse, (b + 1) * coarse)
        if b in refined:
            parts = (members - members[0]) // sub
            assignment[members] = feature + parts
            feature += parts.max() + 1
        else:
            assignment[members] = feature
            feature += 1
    return assignment



def coarse_pass(setup, i, seed, g):
    assignment = contiguous_partition(setup["sequence_length"], setup["sequence_length"] // g["coarse"])
    M = int(assignment.max()) + 1
    return explain_partition_with_replicates(setup, i, assignment, COARSE_NSAMPLES, seed,
                                             (M, COARSE_NSAMPLES, int(i), 20)), assignment


def select(setup, i, seed, g, coarse, cache):
    values = np.asarray(coarse["values"])
    blocks = len(values)
    candidates = sorted(int(b) for b in np.argsort(-np.abs(values), kind="stable")[:g["top_k"]])
    key = (i, seed, "probe")
    if key not in cache:
        assignment = mixed(setup["sequence_length"], g["coarse"], g["sub"], candidates)
        probe = run_paired(setup, i, assignment, PROBE_NSAMPLES, seed, (21,))
        sub = {}
        for b in candidates:
            features = np.unique(assignment[b * g["coarse"]:(b + 1) * g["coarse"]])
            sub[b] = (np.asarray(probe["values"])[features], np.asarray(probe["se"])[features])
        cache[key] = (probe, sub, int(assignment.max()) + 1)
    probe, sub, m_probe = cache[key]
    replicates = pseudo_replicates(coarse)
    in_top = np.zeros(blocks)
    for r in replicates:
        in_top[np.argsort(-np.abs(r), kind="stable")[:g["top_k"]]] += 1
    frequency = in_top / len(replicates)
    return candidates, probe, sub, m_probe, frequency


def plan(setup, i, seed, budget, g, cache):
    if (i, seed, "coarse") not in cache:
        cache[(i, seed, "coarse")] = coarse_pass(setup, i, seed, g)
    coarse, _ = cache[(i, seed, "coarse")]
    candidates, probe, sub, m_probe, frequency = select(setup, i, seed, g, coarse, cache)
    selection_evals = coarse["model_evaluations"] + probe["model_evaluations"]
    n_final = nsamples_for(budget - selection_evals)
    rows, kept = [], []
    for b in candidates:
        v, se = sub[b]
        rel, s2 = reliability(v, se, PROBE_NSAMPLES / n_final)
        probe_rel, _ = reliability(v, se)
        passes = rel >= RELIABILITY_MIN and frequency[b] >= AGREEMENT
        if passes:
            kept.append(b)
        rows.append({"block": b, "abs_phi": abs(coarse["values"][b]), "coarse_se": coarse["se"][b],
                     "s2": s2, "probe_mean_se2": float(np.mean(se ** 2)),
                     "probe_reliability": probe_rel, "projected_reliability": rel,
                     "top_k_frequency": frequency[b], "kept": passes})
    return {"coarse": coarse, "probe": probe, "selection_evaluations": selection_evals,
            "n_final": n_final, "kept": kept, "candidates": rows, "sub": sub, "m_probe": m_probe}



def faith_rows(setup, i, timestep_values):
    out = {}
    for f in faithfulness_shape_matched(setup, i, to_resolution(timestep_values, 10), 10, FRACTIONS):
        pct = int(round(f["fraction"] * 100))
        out.update({f"deletion_gap_{pct}pct": f["deletion_gap_shape"], f"insertion_gap_{pct}pct": f["insertion_gap_shape"],
                    f"deletion_top_{pct}pct": f["deletion"], f"insertion_top_{pct}pct": f["insertion"]})
    return out


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    existing = [p for p in OUTPUT_FILES.values() if os.path.exists(p)]
    if existing and not args.dry_run:
        raise FileExistsError(f"Refusing to overwrite: {existing}")

    with contextlib.redirect_stdout(io.StringIO()):
        setup = load_setup(DATASET, predict_batch_size=PREDICT_BATCH_SIZE)
    samples, used = fresh_samples(setup)
    confidence = setup["predict"](setup["X_test_shap"][samples]).max(axis=1)
    g = GEOMETRIES[GEOMETRY]

    print("=" * 70)
    print(f"Resolvability v3 (10-step target), geometry {GEOMETRY}: coarse {g['coarse']}-step "
          f"({500 // g['coarse']} blocks), refined -> {g['sub']}-step, top-{g['top_k']}")
    print("=" * 70)
    print(f"Fresh samples ({len(samples)}): {samples}; overlap with the {len(used)} used so far: "
          f"{sorted(set(samples) & used)}; predicted confidence {confidence.min():.3f}-{confidence.max():.3f}")

    if args.dry_run:
        rows = []
        for name, geometry in GEOMETRIES.items():
            cache = {}
            for i in samples[:4]:
                for multiplier, budget in BUDGETS.items():
                    p = plan(setup, i, 42, budget, geometry, cache)
                    m_final = int(mixed(500, geometry["coarse"], geometry["sub"], p["kept"]).max()) + 1
                    rows.append({"geometry": name, "sample": i, "x": multiplier,
                                 "selection_evals": p["selection_evaluations"], "final_n": p["n_final"],
                                 "k_kept": len(p["kept"]), "final_M": m_final,
                                 "candidates (block: probe rel / projected rel / freq)": "  ".join(
                                     f"{c['block']}:{c['probe_reliability']:.2f}/{c['projected_reliability']:.2f}/{c['top_k_frequency']:.2f}"
                                     for c in p["candidates"])})
        k = pd.DataFrame(rows)
        with pd.option_context("display.width", 260, "display.max_colwidth", 130):
            print("\nSanity check (first 4 fresh samples, seed 42):")
            print(k.to_string(index=False))
            print("\nMean k kept by geometry and budget:")
            print(k.groupby(["geometry", "x"]).k_kept.mean().round(2).to_string())
        per_sample_ref = len(REFERENCE_SEEDS) * pass_cost(REFERENCE_NSAMPLES)
        per_sample_methods = len(SEEDS) * sum(BUDGETS.values()) * (1 + len(UNIFORM)) + sum(BUDGETS.values())
        per_sample_decomp = len(DECOMPOSITION_SEEDS) * sum(BUDGETS.values())
        total = len(samples) * (per_sample_ref + per_sample_methods + per_sample_decomp)
        probe = time.perf_counter()
        run_paired(setup, samples[0], contiguous_partition(500, 50), REFERENCE_NSAMPLES // 4, 1, (0,))
        per_eval = (time.perf_counter() - probe) / pass_cost(REFERENCE_NSAMPLES // 4)
        print(f"\nCost ({len(samples)} fresh samples): reference {len(samples) * per_sample_ref / 1e6:.0f}M, "
              f"method + uniform_block10 + uniform_block20 (3 seeds) + PartitionExplainer "
              f"{len(samples) * per_sample_methods / 1e6:.0f}M, decomposition {len(samples) * per_sample_decomp / 1e6:.0f}M "
              f"-> {total / 1e6:.0f}M evaluations, ~{total * per_eval / 60:.0f} min + ~5 min scoring "
              f"(PartitionExplainer and faithfulness)")
        print("\nDry run: exiting before the full run.")
        return

    from explanations.forda_baselines import build_reference

    cache, plans, k_rows, cand_rows = {}, {}, [], []
    for i in samples:
        for seed in SEEDS:
            for multiplier, budget in BUDGETS.items():
                p = plan(setup, i, seed, budget, g, cache)
                plans[(i, seed, multiplier)] = p
                k_rows.append({"sample_index": i, "seed": seed, "multiplier": multiplier,
                               "k_kept": len(p["kept"]), "refined_blocks": " ".join(map(str, p["kept"])),
                               "selection_evaluations": p["selection_evaluations"], "final_nsamples": p["n_final"]})
                for c in p["candidates"]:
                    cand_rows.append({"sample_index": i, "seed": seed, "multiplier": multiplier, **c})
    print("  selection done")

    raw, cost_rows, reference = {}, [], {}
    for position, i in enumerate(samples, start=1):
        ref = build_reference(setup, i)
        reference[i] = {**ref, "timesteps": np.repeat(ref["values"] / 10, 10)}
        for multiplier, budget in BUDGETS.items():
            for seed in SEEDS:
                p = plans[(i, seed, multiplier)]
                assignment = mixed(setup["sequence_length"], g["coarse"], g["sub"], p["kept"])
                final = run_paired(setup, i, assignment, p["n_final"], seed, (22,))
                raw[(i, METHOD, multiplier, seed)] = {
                    "values": expand(final["values"], assignment), "feature_values": final["values"],
                    "feature_se": final["se"], "assignment": assignment}
                cost_rows.append({"sample_index": i, "method": METHOD, "multiplier": multiplier, "seed": seed,
                                  "total_evaluations": p["selection_evaluations"] + final["model_evaluations"],
                                  "final_features": int(assignment.max()) + 1, "n_refined": len(p["kept"]),
                                  "efficiency_error": final["efficiency_error"]})
                for name, size in UNIFORM.items():
                    a = contiguous_partition(setup["sequence_length"], setup["sequence_length"] // size)
                    r = run_paired(setup, i, a, (budget - 21) // 20, seed, (0,))
                    raw[(i, name, multiplier, seed)] = {"values": expand(r["values"], a),
                                                        "feature_values": r["values"], "feature_se": r["se"],
                                                        "assignment": a}
                    cost_rows.append({"sample_index": i, "method": name, "multiplier": multiplier, "seed": seed,
                                      "total_evaluations": r["model_evaluations"], "final_features": int(a.max()) + 1,
                                      "n_refined": np.nan, "efficiency_error": r["efficiency_error"]})
            owen = partition_timesteps(setup, i, budget)
            raw[(i, "partition_owen", multiplier, 0)] = {"values": owen["values"]}
            cost_rows.append({"sample_index": i, "method": "partition_owen", "multiplier": multiplier, "seed": 0,
                              "total_evaluations": owen["total_evaluations"], "final_features": 500,
                              "n_refined": np.nan, "efficiency_error": np.nan})
        print(f"  sample {i} ({position}/{len(samples)})")

    decomposition_rows = []
    for i in samples:
        for multiplier in BUDGETS:
            e = raw[(i, METHOD, multiplier, SEEDS[0])]
            vectors = [to_resolution(e["values"], 10)]
            for s in DECOMPOSITION_SEEDS:
                r = run_paired(setup, i, e["assignment"], plans[(i, SEEDS[0], multiplier)]["n_final"], s, (22,))
                vectors.append(to_resolution(expand(r["values"], e["assignment"]), 10))
            decomposition_rows.append({"sample_index": i, "multiplier": multiplier,
                                       "measured_fixed_partition": pairwise_metrics(np.vstack(vectors))["mean_pairwise_spearman"]})

    rng = np.random.default_rng(0)
    cost = pd.DataFrame(cost_rows).set_index(["sample_index", "method", "multiplier", "seed"])
    score_rows = []
    for (i, method, multiplier, seed), e in raw.items():
        row = {"sample_index": i, "method": method, "multiplier": multiplier, "budget": BUDGETS[multiplier],
               "seed": seed, "total_evaluations": cost.loc[(i, method, multiplier, seed), "total_evaluations"]}
        for res in [10, 20, 50]:
            row[f"fidelity_spearman_res{res}"] = fidelity_metrics(
                to_resolution(e["values"], res), to_resolution(reference[i]["timesteps"], res))["fidelity_spearman"]
        row.update(faith_rows(setup, i, e["values"]))
        if "feature_se" in e and seed == SEEDS[0]:
            for label, corrected in [("plugin", False), ("corrected", True)]:
                row[f"se_predicted_stability_{label}_res10"] = predicted_stability(
                    e["feature_values"], e["feature_se"], e["assignment"], 10, rng, DRAWS, corrected=corrected)
        score_rows.append(row)
    scores = pd.DataFrame(score_rows)
    stab = []
    for (i, method, multiplier), grp in scores.groupby(["sample_index", "method", "multiplier"]):
        seeds = sorted(grp.seed)
        stab.append({"sample_index": i, "method": method, "multiplier": multiplier,
                     "stability_res10": 1.0 if len(seeds) < 2 else pairwise_metrics(np.vstack(
                         [to_resolution(raw[(i, method, multiplier, s)]["values"], 10) for s in seeds]))["mean_pairwise_spearman"]})
    scores = scores.merge(pd.DataFrame(stab), on=["sample_index", "method", "multiplier"])

    metrics = [c for c in scores.columns if c.startswith(("fidelity", "deletion", "insertion", "se_predicted", "stability"))]
    summary = scores.groupby(["method", "multiplier"]).agg(
        n_samples=("sample_index", "nunique"), mean_evaluations=("total_evaluations", "mean"),
        **{c: (c, "mean") for c in metrics}).reset_index()
    runs = pd.DataFrame(cost_rows)
    summary = summary.merge(runs.groupby(["method", "multiplier"]).n_refined.mean().rename("mean_blocks_refined").reset_index(),
                            on=["method", "multiplier"], how="left")

    per = scores.groupby(["method", "multiplier", "sample_index"])[metrics].mean()
    paired_rows = []
    for other in ["uniform_block10", "partition_owen", "uniform_block20"]:
        for multiplier in BUDGETS:
            a = per.loc[(METHOD, multiplier)]
            o = per.loc[(other, multiplier)].loc[a.index]
            for metric in ["deletion_gap_10pct", "insertion_gap_10pct", "deletion_top_10pct", "insertion_top_10pct",
                           "fidelity_spearman_res10", "fidelity_spearman_res20", "fidelity_spearman_res50",
                           "stability_res10", "deletion_gap_20pct", "insertion_gap_20pct"]:
                d = (a[metric] - o[metric]).sort_values()
                paired_rows.append({"vs": other, "multiplier": multiplier, "metric": metric,
                                    "mean_diff": d.mean(), "median_diff": d.median(), "wins": int((d > 0).sum()),
                                    "n": len(d), "wilcoxon_p": wilcoxon(d).pvalue if (d != 0).any() else np.nan,
                                    "mean_diff_without_top3": d.iloc[:-3].mean()})
    paired = pd.DataFrame(paired_rows)

    agree_rows = []
    for (i, seed, multiplier), p in plans.items():
        others = [{c["block"] for c in plans[(i, o, multiplier)]["candidates"]} for o in SEEDS if o != seed]
        for c in p["candidates"]:
            agree_rows.append({"sample_index": i, "seed": seed, "multiplier": multiplier, "block": c["block"],
                               "predicted_frequency": c["top_k_frequency"], "kept": c["kept"],
                               "realized_kept_other_seeds": np.mean([c["block"] in k for k in others])})
    agreement = pd.DataFrame(agree_rows)
    agreement["bin"] = pd.cut(agreement.predicted_frequency, [0, 0.6, 0.8, 0.95, 1.0], include_lowest=True)

    def ratio_reliability(vectors):
        centred = [v - v.mean() for v in vectors]
        cross = [centred[x] @ centred[y] for x in range(len(centred)) for y in range(x + 1, len(centred))]
        own = np.mean([c @ c for c in centred])
        return float(np.mean(cross) / own) if own > 0 else np.nan

    rel_rows = []
    for i in samples:
        blocks = {c["block"] for s in SEEDS for c in plans[(i, s, 1)]["candidates"]}
        for b in blocks:
            seeds = [s for s in SEEDS if b in plans[(i, s, 1)]["sub"]]
            if len(seeds) >= 2:
                rel_rows.append({"check": "probe budget", "sample_index": i, "block": b, "multiplier": 0,
                                 "predicted": float(np.mean([reliability(*plans[(i, s, 1)]["sub"][b])[0] for s in seeds])),
                                 "measured": ratio_reliability([plans[(i, s, 1)]["sub"][b][0] for s in seeds])})
        for multiplier in BUDGETS:
            for b in range(500 // g["coarse"]):
                seeds = [s for s in SEEDS if b in plans[(i, s, multiplier)]["kept"]]
                if len(seeds) >= 2:
                    subs = []
                    for s in seeds:
                        e = raw[(i, METHOD, multiplier, s)]
                        features = np.unique(e["assignment"][b * g["coarse"]:(b + 1) * g["coarse"]])
                        subs.append(np.asarray(e["feature_values"])[features])
                    predicted = np.mean([[c["projected_reliability"] for c in plans[(i, s, multiplier)]["candidates"]
                                          if c["block"] == b][0] for s in seeds])
                    rel_rows.append({"check": "final budget", "sample_index": i, "block": b, "multiplier": multiplier,
                                     "predicted": float(predicted), "measured": ratio_reliability(subs)})
    reliability_check = pd.DataFrame(rel_rows)
    decomposition = pd.DataFrame(decomposition_rows).merge(
        scores[(scores.method == METHOD) & (scores.seed == SEEDS[0])][
            ["sample_index", "multiplier", "stability_res10", "se_predicted_stability_corrected_res10"]],
        on=["sample_index", "multiplier"])

    samples_df = pd.DataFrame({"sample_index": samples, "predicted_confidence": confidence})
    for name, df in [("samples", samples_df), ("runs", runs), ("realized_k", pd.DataFrame(k_rows)),
                     ("candidates", pd.DataFrame(cand_rows)), ("scores", scores), ("summary", summary),
                     ("paired", paired), ("selection_agreement", agreement),
                     ("reliability_check", reliability_check), ("decomposition", decomposition)]:
        df.to_csv(OUTPUT_FILES[name], index=False)
    np.save(OUTPUT_FILES["raw"], {"explanations": raw, "reference": reference}, allow_pickle=True)

    with pd.option_context("display.width", 300, "display.max_columns", 40):
        cols = ["method", "multiplier", "mean_evaluations", "deletion_gap_10pct", "insertion_gap_10pct",
                "deletion_top_10pct", "insertion_top_10pct", "fidelity_spearman_res10", "fidelity_spearman_res20",
                "fidelity_spearman_res50", "stability_res10", "se_predicted_stability_corrected_res10",
                "deletion_gap_20pct", "insertion_gap_20pct", "mean_blocks_refined"]
        print("\nSUMMARY (fresh samples):")
        print(summary[cols].sort_values(["multiplier", "method"]).round(3).to_string(index=False))
        print("\nPAIRED (v3 - other):")
        print(paired.round(3).to_string(index=False))
        print("\nSelection agreement:")
        print(agreement.groupby(["multiplier", "bin"], observed=True).agg(
            n=("block", "size"), predicted=("predicted_frequency", "mean"),
            realized=("realized_kept_other_seeds", "mean")).round(3).to_string())
        print("\nReliability check:")
        print(reliability_check.groupby(["check", "multiplier"]).agg(
            n=("block", "size"), predicted=("predicted", "mean"), measured=("measured", "mean")).round(3).to_string())
        d = decomposition.groupby("multiplier").mean(numeric_only=True).drop(columns="sample_index")
        d["partition_instability"] = d.measured_fixed_partition - d.stability_res10
        print("\nFixed-partition decomposition:")
        print(d.round(3).to_string())
    print(f"\nCost: max total / budget {max(r['total_evaluations'] / BUDGETS[r['multiplier']] for r in cost_rows):.4f}")
    print("\nSaved:")
    for path in OUTPUT_FILES.values():
        print(f"  {path}")


if __name__ == "__main__":
    main()
