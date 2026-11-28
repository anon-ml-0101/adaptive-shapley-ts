import argparse
import contextlib
import io
import os
import time
import warnings
import numpy as np
import pandas as pd

from explanations.kernelshap_stability_multiseed import (
    OUTPUT_DIR,
    SAMPLE_INDEX as STAGE1_SAMPLE_INDEX,
    load_setup,
)
from explanations.kernelshap_concentration_seedsplit import (
    ANALYSIS_OUTPUT_FILE as SEEDSPLIT_ANALYSIS_FILE,
    NEW_SEEDS,
    SPLIT_NSAMPLES,
)
from explanations.parity_padding import run_parity_padded


RAW_OUTPUT_FILE = os.path.join(
    OUTPUT_DIR, "kernelshap_reference_padded_ecg200.npy"
)
RUNS_OUTPUT_FILE = os.path.join(
    OUTPUT_DIR, "kernelshap_reference_padded_ecg200_runs.csv"
)


def load_padded_reference():
    """
    {sample_index: mean over NEW_SEEDS of the padded fine-grained
    SHAP vectors at SPLIT_NSAMPLES}.
    """

    raw = np.load(RAW_OUTPUT_FILE, allow_pickle=True).item()
    samples = pd.read_csv(SEEDSPLIT_ANALYSIS_FILE)["sample_index"]
    return {
        int(i): np.mean([
            raw[f"sample_{i}_nsamples_{SPLIT_NSAMPLES}_seed_{seed}"]
            for seed in NEW_SEEDS
        ], axis=0)
        for i in samples
    }


def quiet_padded(setup, sample_index, seeds):
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_parity_padded(setup, sample_index, SPLIT_NSAMPLES, seeds)


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Time one run and print the cost estimate, then exit."
    )
    args = parser.parse_args()

    with contextlib.redirect_stdout(io.StringIO()):
        setup = load_setup()

    sample_indices = [
        int(i) for i in pd.read_csv(SEEDSPLIT_ANALYSIS_FILE)["sample_index"]
    ]

    start = time.perf_counter()
    quiet_padded(setup, STAGE1_SAMPLE_INDEX, NEW_SEEDS[:2])
    seconds_per_run = (time.perf_counter() - start) / 2

    total_runs = len(sample_indices) * len(NEW_SEEDS)
    print(
        f"Padded reference: {len(sample_indices)} samples x "
        f"{len(NEW_SEEDS)} seeds {NEW_SEEDS} at nsamples={SPLIT_NSAMPLES}, "
        f"97 features = {total_runs} runs, "
        f"{SPLIT_NSAMPLES * 20 + 21} evaluations each"
    )
    print(
        f"Timing probe: {seconds_per_run:.2f} s/run -> "
        f"estimated ~{total_runs * seconds_per_run:.0f} s"
    )

    if args.dry_run:
        print("Dry run: exiting before building the reference.")
        return

    raw = {}
    run_rows = []
    for position, sample_index in enumerate(sample_indices, start=1):
        print(f"Sample {position}/{len(sample_indices)} (index {sample_index})")
        results, runs, _ = quiet_padded(setup, sample_index, NEW_SEEDS)
        for seed in NEW_SEEDS:
            raw[f"sample_{sample_index}_nsamples_{SPLIT_NSAMPLES}_seed_{seed}"] = \
                results[(SPLIT_NSAMPLES, seed)]
        run_rows += runs

    np.save(RAW_OUTPUT_FILE, raw, allow_pickle=True)
    run_df = pd.DataFrame(run_rows)
    run_df.to_csv(RUNS_OUTPUT_FILE, index=False)

    print()
    print(
        f"All runs padded: {run_df['padded'].all()} | "
        f"max |inert SHAP| {run_df['inert_shap'].abs().max():.2e} | "
        f"max additivity error without inert "
        f"{run_df['additivity_error_unpadded'].max():.2e} | "
        f"evaluations per run {sorted(run_df['model_evaluations'].unique())}"
    )
    print(f"Saved: {RAW_OUTPUT_FILE}, {RUNS_OUTPUT_FILE}")


if __name__ == "__main__":
    main()
