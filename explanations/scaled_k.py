import argparse
import contextlib
import importlib
import io
import os
import time

import numpy as np
import pandas as pd

from explanations.kernelshap_adaptive_v1 import contiguous_partition
from explanations.forda_baseline_common import expand, run_paired
from explanations.wafer_adaptive import (
    BLOCK_SIZE, SUB_BLOCK_SIZE, PROBE_SPLIT, COALITIONS_PER_FEATURE, MULTIPLIERS,
    mixed_partition, planned_budgets,
)

METHOD = "adaptive_probe_abs_kscaled"
MODULES = {"wafer": "explanations.wafer_baselines", "ecg200": "explanations.ecg200_baselines"}


def features(blocks, k):
    return blocks - k + (BLOCK_SIZE // SUB_BLOCK_SIZE) * k


def choose_k(blocks, base_k, available, multiplier, alpha):
    need = COALITIONS_PER_FEATURE * multiplier ** alpha
    for k in range(blocks, base_k - 1, -1):
        if available / features(blocks, k) >= need:
            return k
    return base_k


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=sorted(MODULES))
    parser.add_argument("--k", type=int, required=True, help="base k of the main run")
    parser.add_argument("--probe", type=int, default=None, help="probe coalitions of the main run")
    parser.add_argument("--coarse", type=int, default=None, help="coarse coalitions of the main run")
    parser.add_argument("--alpha", type=float, default=0.8)
    parser.add_argument("--ks", type=str, default=None,
                        help="k sweep at equal budget, e.g. 2,4,8,12,19: refine exactly k blocks at every "
                             "multiplier (method adaptive_probe_abs_k<k>); overrides --alpha")
    parser.add_argument("--held", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    R = importlib.import_module(MODULES[args.dataset])
    coarse = args.coarse or R.COARSE_NSAMPLES
    probe = args.probe or R.PROBE_NSAMPLES
    length = R.LENGTH
    blocks = length // BLOCK_SIZE
    R.BUDGETS = planned_budgets(length, args.k, coarse, probe)   # score() reads this

    files = R.output_files(args.k, coarse, True, args.held, probe)
    raw_in, scores_in = files["raw"], files["scores"]
    for p in (raw_in, scores_in):
        if not os.path.exists(p):
            raise FileNotFoundError(f"main run output missing: {p}")
    ks = [int(x) for x in args.ks.split(",")] if args.ks else None
    if ks and not all(1 <= k <= blocks for k in ks):
        raise ValueError(f"--ks values must be between 1 and {blocks}")
    tag = "_ksweep" if ks else f"_kscaled_a{str(args.alpha).replace('.', '')}"
    out_scores = scores_in.replace("_scores.csv", f"{tag}_scores.csv")
    out_raw = raw_in.replace("_raw.npy", f"{tag}_raw.npy")
    if (os.path.exists(out_scores) or os.path.exists(out_raw)) and not args.dry_run:
        raise FileExistsError(f"Refusing to overwrite {out_scores}")

    with contextlib.redirect_stdout(io.StringIO()):
        setup = R.load_setup(R.DATASET, predict_batch_size=R.PREDICT_BATCH_SIZE)
    evaluation = R.choose_evenly_by_confidence(setup, R.EVALUATION_SAMPLES)
    calibration = R.choose_evenly_by_confidence(setup, R.CALIBRATION_SAMPLES, exclude=evaluation)
    samples = list(calibration) if args.held else list(evaluation)

    saved = np.load(raw_in, allow_pickle=True).item()
    reference = saved["reference"]
    missing = [i for i in samples if i not in reference]
    if missing:
        raise ValueError(f"samples {missing} have no saved reference in {raw_in}")

    print(f"{args.dataset}: base k={args.k}, coarse={coarse}, probe={probe}, alpha={args.alpha}, "
          f"{'held-out' if args.held else 'evaluation'} samples ({len(samples)})")
    print(f"budgets: {R.BUDGETS}")

    raw, cost_rows = {}, []
    for position, i in enumerate(samples, start=1):
        for seed in R.SEEDS:
            start = time.perf_counter()
            c = run_paired(setup, i, contiguous_partition(length, blocks), coarse, seed, (20,))
            p = run_paired(setup, i, contiguous_partition(length, blocks * PROBE_SPLIT), probe, seed, (21,))
            totals = np.abs(p["values"]).reshape(blocks, PROBE_SPLIT).sum(axis=1)
            order = np.argsort(-totals, kind="stable")
            fixed = c["model_evaluations"] + p["model_evaluations"]
            for multiplier in MULTIPLIERS:
                available = (R.BUDGETS[multiplier] - fixed - 21) // 20
                available -= available % 2
                if ks:
                    options = [(f"adaptive_probe_abs_k{k}", k) for k in ks]
                else:
                    options = [(METHOD, choose_k(blocks, args.k, available, multiplier, args.alpha))]
                for method, k in options:
                    if args.dry_run:
                        print(f"  m={multiplier}: budget {R.BUDGETS[multiplier]}, refinement coalitions {available}, "
                              f"{method} k={k} ({features(blocks, k)} features, "
                              f"{available / features(blocks, k):.0f} per feature)")
                        continue
                    selected = np.sort(order[:k])
                    assignment = mixed_partition(length, selected)
                    r = run_paired(setup, i, assignment, available, seed, (22,))
                    raw[(i, method, multiplier, seed)] = {
                        "values": expand(r["values"], assignment), "feature_values": r["values"],
                        "feature_se": r["se"], "assignment": assignment}
                    cost_rows.append({"sample_index": i, "method": method, "multiplier": multiplier, "seed": seed,
                                      "total_evaluations": fixed + r["model_evaluations"], "k": k,
                                      "selected_blocks": " ".join(map(str, selected))})
            if args.dry_run:
                return
        print(f"  sample {i} ({position}/{len(samples)}) done")

    scores = R.score(setup, raw, reference)
    scores = scores.merge(R.stability(raw), on=["sample_index", "method", "multiplier"], how="left")
    cost = pd.DataFrame(cost_rows)
    scores = scores.merge(cost.groupby(["sample_index", "method", "multiplier"])
                          .agg(total_evaluations=("total_evaluations", "mean"), k=("k", "mean")).reset_index(),
                          on=["sample_index", "method", "multiplier"], how="left")
    scores.to_csv(out_scores, index=False)
    np.save(out_raw, {"explanations": raw}, allow_pickle=True)

    base = pd.read_csv(scores_in)
    base = base[base.method.isin(["adaptive_probe_abs", "partition_owen"])]
    both = pd.concat([base, scores], ignore_index=True)
    both = both[both.sample_index.isin(samples)]
    cols = [c for c in both.columns if c.startswith(("fidelity_spearman", "stability_res"))]
    table = both.groupby(["method", "multiplier"])[cols + ["k"]].mean().round(3)
    print("\nMean over samples and seeds (k only for the scaled variant):")
    print(table.to_string())
    print(f"\nSaved:\n  {out_scores}\n  {out_raw}")


if __name__ == "__main__":
    main()