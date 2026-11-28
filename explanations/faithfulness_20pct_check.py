import contextlib
import io
import os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from explanations.kernelshap_stability_multiseed import OUTPUT_DIR, load_setup
from explanations.faithfulness import RANDOM_REPEATS, masked_class_probability, segment_masks
from explanations.faithfulness_shape_matched import faithfulness_shape_matched, run_lengths
from explanations.forda_fine_grained_convergence import DATASET, PREDICT_BATCH_SIZE
from explanations.forda_baselines import BUDGETS, OUTPUT_FILES as BASELINE_FILES, SEEDS, choose_samples
from explanations.forda_baseline_common import to_resolution
from explanations.forda_resolvability_v1 import OUTPUT_FILES as RESOLVABILITY_FILES


SEGMENT = 10
FRACTIONS = [0.1, 0.2]
METHODS = ["resolvability_adaptive", "uniform_block10", "partition_owen", "uniform_block25"]
PREFIX = os.path.join(OUTPUT_DIR, "faithfulness_20pct_check")
OUTPUT_FILES = {name: f"{PREFIX}_{name}.csv" for name in ["per_explanation", "paired", "components"]}


def circular_faithfulness(setup, sample_index, values, segment_size, fractions, seed=0):
    x = setup["X_test_shap"][sample_index]
    n = len(x) // segment_size
    segment_of_timestep = np.arange(len(x)) // segment_size
    class_index = int(np.argmax(setup["predict"](x.reshape(1, -1))[0]))
    full = masked_class_probability(setup, x, np.ones(len(x), bool), class_index)[0]
    empty = masked_class_probability(setup, x, np.zeros(len(x), bool), class_index)[0]
    order = np.argsort(-np.asarray(values), kind="stable")
    rng = np.random.default_rng(seed)
    rows = []
    for fraction in fractions:
        k = int(round(fraction * n))
        top = order[:k]
        shifts = rng.integers(1, n, size=RANDOM_REPEATS)
        random_sets = [(top + s) % n for s in shifts]
        top_mask = segment_masks(segment_of_timestep, [top])
        random_masks = segment_masks(segment_of_timestep, random_sets)
        deletion = full - masked_class_probability(setup, x, ~top_mask, class_index)[0]
        deletion_random = float(np.mean(full - masked_class_probability(setup, x, ~random_masks, class_index)))
        insertion = masked_class_probability(setup, x, top_mask, class_index)[0] - empty
        insertion_random = float(np.mean(masked_class_probability(setup, x, random_masks, class_index) - empty))
        rows.append({"fraction": fraction, "deletion": float(deletion),
                     "deletion_random_circular": deletion_random,
                     "deletion_gap_circular": float(deletion - deletion_random),
                     "insertion": float(insertion), "insertion_random_circular": insertion_random,
                     "insertion_gap_circular": float(insertion - insertion_random)})
    return rows


def main():

    existing = [p for p in OUTPUT_FILES.values() if os.path.exists(p)]
    if existing:
        raise FileExistsError(f"Refusing to overwrite: {existing}")

    with contextlib.redirect_stdout(io.StringIO()):
        setup = load_setup(DATASET, predict_batch_size=PREDICT_BATCH_SIZE)
    samples, _ = choose_samples(setup, 20)
    raw = np.load(BASELINE_FILES["raw"], allow_pickle=True).item()["explanations"]
    raw.update(np.load(RESOLVABILITY_FILES["raw"], allow_pickle=True).item())

    rows = []
    for i in samples:
        for method in METHODS:
            for multiplier in BUDGETS:
                for seed in ([0] if method == "partition_owen" else SEEDS):
                    v = to_resolution(raw[(i, method, multiplier, seed)]["values"], SEGMENT)
                    shape = faithfulness_shape_matched(setup, i, v, SEGMENT, FRACTIONS)
                    circ = circular_faithfulness(setup, i, v, SEGMENT, FRACTIONS)
                    for s, c in zip(shape, circ):
                        rows.append({"sample_index": i, "method": method, "multiplier": multiplier,
                                     "seed": seed, "fraction": s["fraction"], "top_runs": s["top_runs"],
                                     "longest_run": max(map(int, s["top_run_lengths"].split())),
                                     "deletion_top": s["deletion"],
                                     "deletion_random_shape": s["deletion_random_shape"],
                                     "deletion_gap_shape": s["deletion_gap_shape"],
                                     "deletion_random_circular": c["deletion_random_circular"],
                                     "deletion_gap_circular": c["deletion_gap_circular"],
                                     "insertion_top": s["insertion"],
                                     "insertion_gap_shape": s["insertion_gap_shape"],
                                     "insertion_gap_circular": c["insertion_gap_circular"]})
    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_FILES["per_explanation"], index=False)

    per_sample = df.groupby(["method", "multiplier", "fraction", "sample_index"]).mean(numeric_only=True)
    components = df.groupby(["method", "fraction"]).agg(
        top_runs=("top_runs", "mean"), longest_run=("longest_run", "mean"),
        deletion_top=("deletion_top", "mean"),
        deletion_random_shape=("deletion_random_shape", "mean"),
        deletion_random_circular=("deletion_random_circular", "mean"),
        deletion_gap_shape=("deletion_gap_shape", "mean"),
        deletion_gap_circular=("deletion_gap_circular", "mean"),
        insertion_gap_shape=("insertion_gap_shape", "mean"),
        insertion_gap_circular=("insertion_gap_circular", "mean")).reset_index()
    components.to_csv(OUTPUT_FILES["components"], index=False)

    paired_rows = []
    for other in METHODS[1:]:
        for multiplier in BUDGETS:
            for fraction in FRACTIONS:
                a = per_sample.loc[("resolvability_adaptive", multiplier, fraction)]
                b = per_sample.loc[(other, multiplier, fraction)].loc[a.index]
                for metric in ["deletion_gap_shape", "deletion_gap_circular",
                               "insertion_gap_shape", "insertion_gap_circular"]:
                    d = (a[metric] - b[metric]).sort_values()
                    paired_rows.append({
                        "vs": other, "multiplier": multiplier, "fraction": fraction, "metric": metric,
                        "mean_diff": d.mean(), "median_diff": d.median(),
                        "wins": int((d > 0).sum()), "n": len(d),
                        "wilcoxon_p": wilcoxon(d).pvalue,
                        "mean_diff_without_top3": d.iloc[:-3].mean(),
                        "mean_diff_without_bottom3": d.iloc[3:].mean(),
                        "largest_3": " ".join(f"{x:+.2f}" for x in d.iloc[-3:]),
                    })
    paired = pd.DataFrame(paired_rows)
    paired.to_csv(OUTPUT_FILES["paired"], index=False)

    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print("COMPONENTS (means over samples, seeds, budgets):")
        print(components.round(3).to_string(index=False))
        print("\nPAIRED: resolvability_adaptive - other (per-sample means over seeds):")
        print(paired.round(3).to_string(index=False))
        u = per_sample.loc["uniform_block10"].reset_index()
        pivot = u.pivot_table(index="sample_index", columns="fraction", values="deletion_gap_shape")
        pivot["drop_10_to_20"] = pivot[0.1] - pivot[0.2]
        print("\nuniform_block10 deletion gap (shape) per sample, mean over budgets and seeds:")
        print(pivot.round(3).sort_values("drop_10_to_20").to_string())
    print("\nSaved:")
    for path in OUTPUT_FILES.values():
        print(f"  {path}")


if __name__ == "__main__":
    main()
