import numpy as np
import pandas as pd

from explanations.kernelshap_stability_multiseed import load_setup
from explanations.kernelshap_adaptive_v1 import contiguous_partition
from explanations.forda_baseline_common import run_paired

DATASET = "ECG200"
PREDICT_BATCH_SIZE = None

CALIBRATION_MS = [16, 32, 48]
CALIBRATION_NS = [1900, 7600]
CALIBRATION_SEED = 9042
CALIBRATION_SAMPLES = 10
EVALUATION_SAMPLES = 20

OUTPUT_CSV = "results/ecg200_calibration.csv"


def choose_evenly_by_confidence(setup, n, exclude=()):
    """Evenly spaced over predicted-class confidence, excluding `exclude`."""
    confidence = setup["predict"](setup["X_test_shap"]).max(axis=1)
    order = [int(i) for i in np.argsort(confidence) if int(i) not in exclude]
    picks = np.linspace(0, len(order) - 1, n).round().astype(int)
    return [order[p] for p in picks]


def calibrate_scaling(setup, samples):
    rows = []
    for i in samples:
        for M in CALIBRATION_MS:
            for n in CALIBRATION_NS:
                r = run_paired(
                    setup, i, contiguous_partition(setup["sequence_length"], M),
                    n, CALIBRATION_SEED, (13,),
                )
                rows.append({
                    "sample_index": i, "M": M, "nsamples": n,
                    "mean_se2": float(np.mean(np.asarray(r["se"]) ** 2)),
                })
    df = pd.DataFrame(rows)
    X = np.column_stack([
        np.ones(len(df)), np.log(df.M), np.log(df.nsamples),
        pd.get_dummies(df.sample_index, drop_first=True).to_numpy(float),
    ])
    coef = np.linalg.lstsq(X, np.log(df.mean_se2), rcond=None)[0]
    return float(coef[1]), float(coef[2]), df


def main():
    setup = load_setup(DATASET, predict_batch_size=PREDICT_BATCH_SIZE)

    evaluation = choose_evenly_by_confidence(setup, EVALUATION_SAMPLES)
    print(f"Evaluation samples ({len(evaluation)}): {evaluation}")

    calibration = choose_evenly_by_confidence(
        setup, CALIBRATION_SAMPLES, exclude=evaluation
    )
    print(f"Calibration samples ({len(calibration)}): {calibration}")

    gamma, beta, df = calibrate_scaling(setup, calibration)
    print(f"\ngamma (M exponent): {gamma:.3f}")
    print(f"beta  (n exponent): {beta:.3f}")
    print(f"SE^2 ~ M^{gamma:.2f} * n^{beta:.2f}")

    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nWrote per-run calibration data to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
