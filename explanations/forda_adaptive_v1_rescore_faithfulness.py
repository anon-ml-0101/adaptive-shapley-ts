import contextlib
import io
import os
import re
import numpy as np
import pandas as pd

from explanations.kernelshap_stability_multiseed import load_setup
from explanations.faithfulness_shape_matched import faithfulness_shape_matched
from explanations.forda_adaptive_v1 import (
    FAITHFULNESS_SEGMENT_SIZES,
    OUTPUT_FILES as ADAPTIVE_FILES,
    REFINE_KS,
    BUDGET_MULTIPLIERS,
    to_resolution,
)
from explanations.forda_block_convergence import FAITHFULNESS_FRACTIONS
from explanations.forda_fine_grained_convergence import DATASET, PREDICT_BATCH_SIZE


PREFIX = os.path.join(os.path.dirname(ADAPTIVE_FILES["raw"]), "forda_adaptive_v1_shape")
OUTPUT_FILES = {
    "faithfulness": PREFIX + "_faithfulness.csv",
    "table": PREFIX + "_table.csv",
    "paired": PREFIX + "_paired.csv",
}

KEY = re.compile(r"sample_(\d+)_(.+)_k(\d+)_x(\d+)_seed_(\d+)$")
KEYS = ["sample_index", "method", "refine_k", "multiplier"]


def main():

    existing = [p for p in OUTPUT_FILES.values() if os.path.exists(p)]
    if existing:
        raise FileExistsError(f"Refusing to overwrite: {existing}")

    with contextlib.redirect_stdout(io.StringIO()):
        setup = load_setup(DATASET, predict_batch_size=PREDICT_BATCH_SIZE)

    raw = np.load(ADAPTIVE_FILES["raw"], allow_pickle=True).item()

    rows = []
    for key, vector in raw.items():
        sample_index, method, k, multiplier, seed = KEY.match(key).groups()
        for segment_size in FAITHFULNESS_SEGMENT_SIZES:
            for row in faithfulness_shape_matched(
                setup, int(sample_index), to_resolution(vector, segment_size),
                segment_size, FAITHFULNESS_FRACTIONS
            ):
                rows.append({
                    "sample_index": int(sample_index), "method": method,
                    "refine_k": int(k), "multiplier": int(multiplier),
                    "seed": int(seed), "segment_size": segment_size, **row,
                })

    shape = pd.DataFrame(rows)
    original = pd.read_csv(ADAPTIVE_FILES["faithfulness"])
    merged = shape.merge(
        original[KEYS + ["seed", "segment_size", "fraction", "deletion_gap",
                         "insertion_gap", "deletion", "insertion"]],
        on=KEYS + ["seed", "segment_size", "fraction"],
        suffixes=("", "_original_check"),
    )
    assert np.allclose(merged["deletion"], merged["deletion_original_check"])
    assert np.allclose(merged["insertion"], merged["insertion_original_check"])
    merged = merged.drop(columns=["deletion_original_check", "insertion_original_check"])
    merged.to_csv(OUTPUT_FILES["faithfulness"], index=False)

    per_sample = (
        merged.groupby(KEYS + ["segment_size", "fraction"])
        [["deletion_gap_shape", "insertion_gap_shape", "deletion_gap",
          "insertion_gap", "top_runs"]]
        .mean()
        .unstack(["segment_size", "fraction"])
    )
    per_sample.columns = [
        f"{m}_seg{s}_{int(round(f * 100))}pct" for m, s, f in per_sample.columns
    ]
    per_sample = per_sample.reset_index()

    table = (
        per_sample.groupby(["refine_k", "multiplier", "method"], sort=False)
        .mean(numeric_only=True)
        .drop(columns=["sample_index"])
        .reset_index()
        .sort_values(["refine_k", "multiplier", "method"])
    )
    table.to_csv(OUTPUT_FILES["table"], index=False)

    sample_indices = sorted(per_sample["sample_index"].unique())
    indexed = per_sample.set_index(["method", "refine_k", "multiplier", "sample_index"])
    metrics = [
        c for c in per_sample.columns
        if c.startswith(("deletion_gap_shape", "insertion_gap_shape"))
    ]
    paired_rows = []
    for k in REFINE_KS:
        for multiplier in BUDGET_MULTIPLIERS:
            for first, second in [
                ("adaptive_importance_x_concentration", "adaptive_importance"),
                ("adaptive_importance", "uniform_block25"),
                ("adaptive_importance", "uniform_block5"),
                ("adaptive_importance_x_concentration", "uniform_block25"),
                ("adaptive_importance_x_concentration", "uniform_block5"),
                ("uniform_block25", "uniform_block5"),
            ]:
                a = indexed.loc[(first, k, multiplier)].loc[sample_indices]
                b = indexed.loc[(second, k, multiplier)].loc[sample_indices]
                for metric in metrics:
                    difference = a[metric] - b[metric]
                    paired_rows.append({
                        "refine_k": k, "multiplier": multiplier,
                        "comparison": f"{first} - {second}", "metric": metric,
                        "mean_difference": difference.mean(),
                        "samples_first_better": int((difference > 0).sum()),
                        "samples": len(difference),
                    })
    paired = pd.DataFrame(paired_rows)
    paired.to_csv(OUTPUT_FILES["paired"], index=False)

    columns = ["refine_k", "multiplier", "method"] + [
        f"{m}_seg{s}_10pct"
        for s in FAITHFULNESS_SEGMENT_SIZES
        for m in ["top_runs", "deletion_gap", "deletion_gap_shape",
                  "insertion_gap", "insertion_gap_shape"]
    ]
    with pd.option_context("display.width", 300, "display.max_columns", 30):
        print(table[columns].round(3).to_string(index=False))
    print()
    print("Saved:")
    for path in OUTPUT_FILES.values():
        print(f"  {path}")


if __name__ == "__main__":
    main()
