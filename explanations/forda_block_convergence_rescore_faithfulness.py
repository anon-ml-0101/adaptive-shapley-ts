import contextlib
import io
import os
import numpy as np
import pandas as pd

from explanations.kernelshap_stability_multiseed import OUTPUT_DIR, load_setup
from explanations.faithfulness_shape_matched import faithfulness_shape_matched
from explanations.forda_block_convergence import (
    FAITHFULNESS_FRACTIONS,
    FAITHFULNESS_OUTPUT_FILE,
    RAW_OUTPUT_FILE as BLOCK_RAW_FILE,
)
from explanations.forda_fine_grained_convergence import (
    DATASET,
    PREDICT_BATCH_SIZE,
    RAW_OUTPUT_FILE as FINE_RAW_FILE,
)


PREFIX = os.path.join(OUTPUT_DIR, "forda_block_convergence_shape")
OUTPUT_FILES = {
    "faithfulness": PREFIX + "_faithfulness.csv",
    "table": PREFIX + "_table.csv",
}

ROW_KEYS = ["method", "sample_index", "block_size", "nsamples", "seed"]


def main():

    existing = [p for p in OUTPUT_FILES.values() if os.path.exists(p)]
    if existing:
        raise FileExistsError(f"Refusing to overwrite: {existing}")

    with contextlib.redirect_stdout(io.StringIO()):
        setup = load_setup(DATASET, predict_batch_size=PREDICT_BATCH_SIZE)

    block_raw = np.load(BLOCK_RAW_FILE, allow_pickle=True).item()
    fine_raw = np.load(FINE_RAW_FILE, allow_pickle=True).item()
    original = pd.read_csv(FAITHFULNESS_OUTPUT_FILE)

    rows = []
    for explanation in original[ROW_KEYS].drop_duplicates().to_dict("records"):
        sample_index = explanation["sample_index"]
        block_size = explanation["block_size"]
        if explanation["method"] == "fine_grained":
            values = fine_raw[
                f"sample_{sample_index}_nsamples_{explanation['nsamples']}_"
                f"seed_{explanation['seed']}"
            ]
        else:
            values = block_raw[
                f"sample_{sample_index}_block_{block_size}_"
                f"nsamples_{explanation['nsamples']}_seed_{explanation['seed']}"
            ]
        for row in faithfulness_shape_matched(
            setup, sample_index, values, block_size, FAITHFULNESS_FRACTIONS
        ):
            rows.append({**explanation, **row})

    merged = pd.DataFrame(rows).merge(
        original[ROW_KEYS + ["fraction", "model_evaluations", "deletion", "insertion",
                             "deletion_gap", "insertion_gap"]],
        on=ROW_KEYS + ["fraction"],
        suffixes=("", "_original_check"),
    )
    assert len(merged) == len(original)
    assert np.allclose(merged["deletion"], merged["deletion_original_check"])
    assert np.allclose(merged["insertion"], merged["insertion_original_check"])
    merged = merged.drop(columns=["deletion_original_check", "insertion_original_check"])
    merged.to_csv(OUTPUT_FILES["faithfulness"], index=False)

    table = (
        merged.groupby(["method", "nsamples", "fraction"])
        .agg(
            model_evaluations=("model_evaluations", "mean"),
            top_runs=("top_runs", "mean"),
            deletion_gap=("deletion_gap", "mean"),
            deletion_gap_shape=("deletion_gap_shape", "mean"),
            deletion_gap_shape_min=("deletion_gap_shape", "min"),
            insertion_gap=("insertion_gap", "mean"),
            insertion_gap_shape=("insertion_gap_shape", "mean"),
            insertion_gap_shape_min=("insertion_gap_shape", "min"),
        )
        .reset_index()
    )
    table.to_csv(OUTPUT_FILES["table"], index=False)

    with pd.option_context("display.width", 250):
        print(table.round(4).to_string(index=False))
    print()
    print("Saved:")
    for path in OUTPUT_FILES.values():
        print(f"  {path}")


if __name__ == "__main__":
    main()
