import numpy as np

from explanations.kernelshap_stability_multiseed import (
    pairwise_metrics,
    run_sample_stability,
)


def is_enumerated(feature_count, nsamples):
    """
    KernelExplainer enumerates all coalitions when 2^M - 2 fits.
    """

    return feature_count <= 30 and 2 ** feature_count - 2 <= nsamples


def needs_padding(feature_count, nsamples):
    return feature_count % 2 == 0 and not is_enumerated(feature_count, nsamples)


def run_parity_padded(setup, sample_index, nsamples, seeds):
    """
    run_sample_stability at one budget, padded with an inert
    feature when M is even and the pass is sampled.

    Returns (results, run_rows, summary) like run_sample_stability,
    with the inert feature removed from every SHAP vector, summary
    stability recomputed on the unpadded vectors, and per-run
    fields padded, inert_shap and additivity_error_unpadded
    (additivity of the returned vector alone).
    """

    feature_count = setup["sequence_length"]

    if not needs_padding(feature_count, nsamples):
        results, runs, summary = run_sample_stability(
            setup, sample_index, nsamples_list=[nsamples], seeds=seeds
        )
        for row in runs:
            row.update({
                "padded": False,
                "inert_shap": 0.0,
                "additivity_error_unpadded": row["additivity_error"],
            })
        return results, runs, summary

    predict = setup["predict"]

    def predict_without_inert(X):
        return predict(np.atleast_2d(np.asarray(X))[:, :feature_count])

    padded_setup = {
        **setup,
        "X_test_shap": np.hstack([
            setup["X_test_shap"],
            np.ones((len(setup["X_test_shap"]), 1)),
        ]),
        "background": np.hstack([
            setup["background"],
            np.zeros((len(setup["background"]), 1)),
        ]),
        "sequence_length": feature_count + 1,
        "predict": predict_without_inert,
    }

    padded_results, runs, summary = run_sample_stability(
        padded_setup, sample_index, nsamples_list=[nsamples], seeds=seeds
    )

    results = {}
    for row in runs:
        values = padded_results[(nsamples, row["seed"])]
        results[(nsamples, row["seed"])] = values[:feature_count]
        inert = float(values[feature_count])
        row.update({
            "padded": True,
            "inert_shap": inert,
            "additivity_error_unpadded": abs(
                row["reconstructed_probability"] - inert
                - row["actual_probability"]
            ),
        })

    if len(seeds) > 1:
        summary[0].update(pairwise_metrics(np.vstack([
            results[(nsamples, seed)] for seed in seeds
        ])))

    return results, runs, summary
