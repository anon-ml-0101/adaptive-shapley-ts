import argparse
import contextlib
import io
import os
import time
import numpy as np
import pandas as pd

import explanations.forda_baselines as fb
from explanations.forda_baseline_common import run_paired


LENGTH = 500
BLOCK_SIZE = 25
SUB_BLOCK_SIZE = 5
PROBE_SIZES = [9, 8, 8]               # the 25 steps of a block, as in forda_adaptive_v1
PROBE_SPLIT = len(PROBE_SIZES)
COARSE_NSAMPLES = 500
PROBE_NSAMPLES = 500
REFINE_K = 4
STRATEGIES = ["importance", "importance_x_concentration", "probe_abs"]


def block_partition(length=LENGTH):
    return np.arange(length) // BLOCK_SIZE


def probe_partition(length=LENGTH):
    """Timestep -> probe feature (block * 3 + part), parts of 9/8/8 steps."""

    assignment = np.empty(length, dtype=int)
    for block in range(length // BLOCK_SIZE):
        position = block * BLOCK_SIZE
        for part, size in enumerate(PROBE_SIZES):
            assignment[position:position + size] = block * PROBE_SPLIT + part
            position += size
    return assignment


def mixed_partition(refined_blocks, length=LENGTH):
    """Timestep -> feature: refined blocks split into 5-step sub-blocks, others single blocks."""

    refined_blocks = set(int(b) for b in refined_blocks)
    assignment = np.empty(length, dtype=int)
    next_feature = 0
    for block in range(length // BLOCK_SIZE):
        members = np.arange(block * BLOCK_SIZE, (block + 1) * BLOCK_SIZE)
        if block in refined_blocks:
            assignment[members] = next_feature + np.arange(len(members)) // SUB_BLOCK_SIZE
            next_feature += len(members) // SUB_BLOCK_SIZE
        else:
            assignment[members] = next_feature
            next_feature += 1
    return assignment


def refinement_nsamples(budget, fixed_evaluations):
    """Largest even nsamples whose pass fits in what is left of the budget."""

    nsamples = (budget - fixed_evaluations - 21) // 20
    return nsamples - nsamples % 2


def adaptive_explain(setup, sample_index, seed, budgets, refine_k, coarse_nsamples, probe_nsamples,
                     strategies=STRATEGIES):
    """
    Every strategy at every budget for one sample and seed. Returns a list of
    dicts: method, multiplier, assignment, feature_values, feature_se, values
    (timesteps), total_evaluations, efficiency_error, selected_blocks, features.
    """

    blocks = LENGTH // BLOCK_SIZE
    coarse = run_paired(setup, sample_index, block_partition(), coarse_nsamples, seed, (20,))
    probe = run_paired(setup, sample_index, probe_partition(), probe_nsamples, seed, (21,))

    importance = np.abs(coarse["values"])
    sub = np.abs(probe["values"]).reshape(blocks, PROBE_SPLIT)
    totals = sub.sum(axis=1)
    concentration = np.divide(sub.max(axis=1), totals, out=np.full(blocks, 1 / PROBE_SPLIT), where=totals > 0)
    scores = {"importance": importance,
              "importance_x_concentration": importance * concentration,
              "probe_abs": totals}

    out = []
    for multiplier, budget in budgets.items():
        for strategy in strategies:
            selected = np.sort(np.argsort(-scores[strategy], kind="stable")[:refine_k])
            assignment = mixed_partition(selected)
            fixed = coarse["model_evaluations"]
            if strategy != "importance":
                fixed += probe["model_evaluations"]
            r = run_paired(setup, sample_index, assignment, refinement_nsamples(budget, fixed), seed, (22,))
            out.append({
                "method": f"adaptive_{strategy}", "multiplier": multiplier,
                "assignment": assignment, "feature_values": r["values"], "feature_se": r["se"],
                "values": fb.expand(r["values"], assignment),
                "total_evaluations": fixed + r["model_evaluations"],
                "efficiency_error": r["efficiency_error"],
                "selected_blocks": " ".join(map(str, selected)), "features": len(r["values"]),
            })
    return out


def run_adaptive(setup, i, raw, cost_rows, refine_k, coarse_nsamples, probe_nsamples):
    for seed in fb.SEEDS:
        for a in adaptive_explain(setup, i, seed, fb.BUDGETS, refine_k, coarse_nsamples, probe_nsamples):
            raw[(i, a["method"], a["multiplier"], seed)] = {
                "values": a["values"], "feature_values": a["feature_values"],
                "feature_se": a["feature_se"], "assignment": a["assignment"]}
            cost_rows.append({
                "sample_index": i, "method": a["method"], "multiplier": a["multiplier"],
                "budget": fb.BUDGETS[a["multiplier"]], "seed": seed,
                "total_evaluations": a["total_evaluations"], "efficiency_error": a["efficiency_error"],
                "features": a["features"], "selected_blocks": a["selected_blocks"]})


def output_files(refine_k, coarse, probe, held):
    suffix = ("" if refine_k == REFINE_K else f"_k{refine_k}") + ("" if coarse == COARSE_NSAMPLES else f"_c{coarse}") \
        + ("" if probe == PROBE_NSAMPLES else f"_p{probe}") + ("_held" if held else "")
    prefix = os.path.join(fb.OUTPUT_DIR, "forda_adaptive_fair" + suffix)
    files = {name: f"{prefix}_{name}.csv" for name in ["runs", "scores", "summary"]}
    files["raw"] = prefix + "_raw.npy"
    return files


def summarize(scores):
    metric_columns = [c for c in scores.columns if c.startswith(("fidelity", "deletion", "insertion"))]
    return scores.groupby(["method", "multiplier"]).agg(
        n_samples=("sample_index", "nunique"), budget=("budget", "first"),
        mean_evaluations=("total_evaluations", "mean"), max_evaluations=("total_evaluations", "max"),
        stability_res10=("stability_res10", "mean"),
        **{c: (c, "mean") for c in metric_columns}).reset_index()


def score_adaptive(setup, raw, cost_rows, reference):
    scores = fb.score(setup, raw, cost_rows, reference, {}, [])
    return scores.merge(fb.stability(raw), on=["sample_index", "method", "multiplier"], how="left")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--held", action="store_true", help="10 held-out samples, everything from scratch")
    parser.add_argument("--k", type=int, default=REFINE_K)
    parser.add_argument("--coarse", type=int, default=COARSE_NSAMPLES)
    parser.add_argument("--probe", type=int, default=PROBE_NSAMPLES)
    args = parser.parse_args()
    if args.coarse % 2 or args.probe % 2:
        raise ValueError("--coarse and --probe must be even (paired solver)")

    files = output_files(args.k, args.coarse, args.probe, args.held)
    existing = [p for p in files.values() if os.path.exists(p)]
    if existing and not args.dry_run:
        raise FileExistsError(f"Refusing to overwrite: {existing}")

    with contextlib.redirect_stdout(io.StringIO()):
        setup = fb.load_setup(fb.DATASET, predict_batch_size=fb.PREDICT_BATCH_SIZE)
    assert setup["sequence_length"] == LENGTH

    fixed = 20 * (args.coarse + 1) + 1
    probe_cost = 20 * (args.probe + 1) + 1
    print("=" * 70)
    print(f"FordA adaptive (budget-matched){' on the 10 held-out samples' if args.held else ''}")
    print("=" * 70)
    print(f"k = {args.k}, coarse {args.coarse} ({fixed} evals), probe {args.probe} ({probe_cost} evals); "
          f"budgets {fb.BUDGETS}; seeds {fb.SEEDS}")
    print(f"refined features per explanation: {LENGTH // BLOCK_SIZE + (BLOCK_SIZE // SUB_BLOCK_SIZE - 1) * args.k}")
    for multiplier, budget in fb.BUDGETS.items():
        n_imp = refinement_nsamples(budget, fixed)
        n_probe = refinement_nsamples(budget, fixed + probe_cost)
        print(f"  x{multiplier}: refinement coalitions importance {n_imp}, probe-based {n_probe}; "
              f"total evaluations {fixed + 20 * (n_imp + 1) + 1} / {fixed + probe_cost + 20 * (n_probe + 1) + 1} "
              f"(budget {budget})")

    if args.held:
        samples = fb.choose_calibration_samples(setup)
    else:
        samples, _ = fb.choose_samples(setup, 20)
    print(f"\nSamples ({len(samples)}): {samples}")

    if args.dry_run:
        start = time.perf_counter()
        adaptive_explain(setup, samples[0], fb.SEEDS[0], fb.BUDGETS, args.k, args.coarse, args.probe)
        seconds = time.perf_counter() - start
        print(f"\nOne sample, one seed, all strategies and budgets: {seconds:.0f} s -> "
              f"{len(samples)} samples x {len(fb.SEEDS)} seeds ~ {len(samples) * len(fb.SEEDS) * seconds / 60:.0f} min "
              f"for the adaptive methods"
              + ("; --held additionally runs the references and every baseline (hours)." if args.held else "."))
        print("Dry run: exiting before the full run.")
        return

    raw, cost_rows = {}, []
    if args.held:
        calibration_samples = samples
        delta, _ = fb.calibrate_delta(setup, calibration_samples)
        print(f"WindowSHAP delta (calibrated on these held-out samples) = {delta:.4f}")
        reference = {}
        for position, i in enumerate(samples, start=1):
            ref = fb.build_reference(setup, i)
            reference[i] = {**ref, "timesteps": np.repeat(ref["values"] / 10, 10)}
            fb.run_sample(setup, i, raw, cost_rows, delta)
            run_adaptive(setup, i, raw, cost_rows, args.k, args.coarse, args.probe)
            print(f"  sample {i} ({position}/{len(samples)}) done")
        scores = score_adaptive(setup, raw, cost_rows, reference)
        runs = pd.DataFrame(cost_rows)
    else:
        saved = np.load(fb.OUTPUT_FILES["raw"], allow_pickle=True).item()
        reference = saved["reference"]
        missing = [i for i in samples if i not in reference]
        if missing:
            raise RuntimeError(f"saved baselines lack samples {missing}: forda_baselines.py was run with --samples 4; "
                               "run it with --samples 20 first")
        base_scores = pd.read_csv(fb.OUTPUT_FILES["scores"])
        base_runs = pd.read_csv(fb.OUTPUT_FILES["runs"])
        for position, i in enumerate(samples, start=1):
            run_adaptive(setup, i, raw, cost_rows, args.k, args.coarse, args.probe)
            print(f"  sample {i} ({position}/{len(samples)}) done")
        adaptive_scores = score_adaptive(setup, raw, cost_rows, {i: reference[i] for i in samples})
        scores = pd.concat([base_scores, adaptive_scores], ignore_index=True)
        runs = pd.concat([base_runs, pd.DataFrame(cost_rows)], ignore_index=True)

    summary = summarize(scores)
    scores.to_csv(files["scores"], index=False)
    runs.to_csv(files["runs"], index=False)
    summary.to_csv(files["summary"], index=False)
    np.save(files["raw"], {"explanations": raw, "reference": reference}, allow_pickle=True)

    with pd.option_context("display.width", 300, "display.max_columns", 40):
        cols = ["method", "multiplier", "n_samples", "mean_evaluations", "fidelity_spearman_res10",
                "fidelity_spearman_res50", "deletion_gap_seg10_10pct", "insertion_gap_seg10_10pct", "stability_res10"]
        print("\nSUMMARY (means over samples and seeds):")
        print(summary[cols].round(3).to_string(index=False))
    print("\nSaved:")
    for path in files.values():
        print(f"  {path}")


if __name__ == "__main__":
    main()