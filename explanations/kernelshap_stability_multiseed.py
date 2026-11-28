import os
import time
import numpy as np
import pandas as pd
import shap
import torch
from scipy.stats import spearmanr

from data.torch_dataset import get_datasets
from models.cnn1d import CNN1D



DATASET = "ECG200"
SAMPLE_INDEX = 0

BACKGROUND_SIZE = 20

NSAMPLES_LIST = [500, 1000, 2000, 5000]

SEEDS = [42, 43, 44, 45, 46]

TOP_K = 10

MODEL_PATH = f"models/saved/{DATASET}_cnn1d.pt"

OUTPUT_DIR = "results"

RAW_OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "kernelshap_stability_multiseed_ecg200.npy"
)

RUNS_OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "kernelshap_stability_multiseed_ecg200_runs.csv"
)

SUMMARY_OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "kernelshap_stability_multiseed_ecg200_summary.csv"
)



def top_k_overlap(values_a, values_b, k=10):
    """
    Compute overlap between the top-k features ranked by
    absolute SHAP value.
    """
    top_a = set(np.argsort(np.abs(values_a))[-k:])
    top_b = set(np.argsort(np.abs(values_b))[-k:])
    return len(top_a.intersection(top_b)) / k


def pairwise_metrics(shap_matrix):
    """
    Compute pairwise stability metrics between explanations.

    shap_matrix shape:
        [number_of_runs, number_of_features]
    """
    n_runs = shap_matrix.shape[0]

    spearman_scores = []
    mae_scores = []
    rmse_scores = []
    top10_scores = []

    for i in range(n_runs):
        for j in range(i + 1, n_runs):

            a = shap_matrix[i]
            b = shap_matrix[j]

            rho, _ = spearmanr(a, b)

            if np.isnan(rho):
                rho = 0.0

            spearman_scores.append(rho)

            mae = np.mean(np.abs(a - b))
            mae_scores.append(mae)

            rmse = np.sqrt(np.mean((a - b) ** 2))
            rmse_scores.append(rmse)

            overlap = top_k_overlap(a, b, k=TOP_K)
            top10_scores.append(overlap)

    return {
        "mean_pairwise_spearman": np.mean(spearman_scores),
        "std_pairwise_spearman": np.std(spearman_scores),
        "mean_pairwise_mae": np.mean(mae_scores),
        "std_pairwise_mae": np.std(mae_scores),
        "mean_pairwise_rmse": np.mean(rmse_scores),
        "std_pairwise_rmse": np.std(rmse_scores),
        "mean_top10_overlap": np.mean(top10_scores),
        "std_top10_overlap": np.std(top10_scores),
    }



def load_setup(dataset=DATASET, predict_batch_size=None):
    """
    Load device, dataset, trained model and the model
    prediction function used by KernelSHAP.

    dataset: UCR dataset name; the model is loaded from
        models/saved/{dataset}_cnn1d.pt.
    predict_batch_size: if set, predict() runs the model in
        chunks of this many rows (needed for long sequences at
        large nsamples). None (default) runs one batch, the
        original behaviour.

    Returns a dict with the objects needed to explain
    any test sample.
    """

    model_path = f"models/saved/{dataset}_cnn1d.pt"


    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Device: {device}")

    if torch.cuda.is_available():
        print(f"GPU:    {torch.cuda.get_device_name(0)}")

    print()


    train_dataset, test_dataset = get_datasets(dataset)

    X_train = train_dataset.X.numpy()
    y_train = train_dataset.y.numpy()

    X_test = test_dataset.X.numpy()
    y_test = test_dataset.y.numpy()

    print(f"Original train shape: {X_train.shape}")
    print(f"Original test shape:  {X_test.shape}")

    if X_train.ndim == 3:
        X_train_shap = X_train[:, 0, :]
        X_test_shap = X_test[:, 0, :]
    elif X_train.ndim == 2:
        X_train_shap = X_train
        X_test_shap = X_test
    else:
        raise ValueError(f"Unexpected X_train ndim: {X_train.ndim}")

    print(f"SHAP train shape:     {X_train_shap.shape}")
    print(f"SHAP test shape:      {X_test_shap.shape}")

    sequence_length = X_train_shap.shape[1]

    print(f"Sequence length:      {sequence_length}")
    print()


    model = CNN1D(
        num_classes=len(np.unique(y_train))
    ).to(device)

    checkpoint = torch.load(
        model_path,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print(f"Loaded model: {model_path}")
    print()


    evaluation_counter = {
        "count": 0
    }

    def predict(X):

        X = np.asarray(X)

        if X.ndim == 1:
            X = X.reshape(1, -1)

        evaluation_counter["count"] += X.shape[0]

        def run_model(rows):

            X_tensor = torch.tensor(
                rows,
                dtype=torch.float32,
                device=device
            )

            X_tensor = X_tensor.unsqueeze(1)

            with torch.no_grad():
                logits = model(X_tensor)
                probabilities = torch.softmax(logits, dim=1)

            return probabilities.cpu().numpy()

        if predict_batch_size is None:
            return run_model(X)

        return np.concatenate([
            run_model(X[start:start + predict_batch_size])
            for start in range(0, len(X), predict_batch_size)
        ])


    background = X_train_shap[:BACKGROUND_SIZE]

    print(f"Background shape:   {background.shape}")
    print()

    return {
        "dataset": dataset,
        "checkpoint": checkpoint,
        "device": device,
        "model": model,
        "X_train_shap": X_train_shap,
        "X_test_shap": X_test_shap,
        "y_train": y_train,
        "y_test": y_test,
        "sequence_length": sequence_length,
        "predict": predict,
        "evaluation_counter": evaluation_counter,
        "background": background,
    }


def run_sample_stability(
    setup,
    sample_index,
    nsamples_list=NSAMPLES_LIST,
    seeds=SEEDS
):
    """
    Run KernelSHAP for one test sample across every
    nsamples_list x seeds combination and compute
    within-budget stability metrics.

    Returns:
        all_results:  {(nsamples, seed): shap_array}
        run_rows:     list of per-run dicts
        summary_rows: list of per-budget dicts
    """

    X_test_shap = setup["X_test_shap"]
    y_test = setup["y_test"]
    sequence_length = setup["sequence_length"]
    predict = setup["predict"]
    evaluation_counter = setup["evaluation_counter"]
    background = setup["background"]


    x_explain = X_test_shap[sample_index]
    true_label = int(y_test[sample_index])

    print(f"Explanation sample: {sample_index}")
    print(f"True label:         {true_label}")


    original_prediction = predict(
        x_explain.reshape(1, -1)
    )[0]

    predicted_class = int(np.argmax(original_prediction))

    print(f"Predicted class:    {predicted_class}")
    print(f"Probabilities:      {original_prediction}")
    print()


    all_results = {}
    run_rows = []
    summary_rows = []


    total_runs = len(nsamples_list) * len(seeds)
    run_number = 0

    for nsamples in nsamples_list:

        print()
        print("-" * 70)
        print(f"NSAMPLES = {nsamples}")
        print("-" * 70)

        budget_shap_values = []

        budget_runtimes = []
        budget_evaluations = []
        budget_additivity_errors = []

        for seed in seeds:

            run_number += 1

            print()
            print(
                f"Run {run_number}/{total_runs} | "
                f"nsamples={nsamples} | seed={seed}"
            )


            np.random.seed(seed)
            torch.manual_seed(seed)

            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)


            evaluation_counter["count"] = 0


            explainer = shap.KernelExplainer(
                predict,
                background
            )


            start_time = time.perf_counter()

            shap_values = explainer.shap_values(
                x_explain.reshape(1, -1),
                nsamples=nsamples,
                l1_reg=f"num_features({sequence_length})"
            )

            runtime = time.perf_counter() - start_time


            shap_array = np.asarray(shap_values)

            if isinstance(shap_values, list):


                shap_array = np.asarray(
                    shap_values[predicted_class]
                )

                shap_array = np.squeeze(shap_array)

            else:


                num_outputs = original_prediction.shape[0]

                if shap_array.ndim == 3:

                    if shap_array.shape[1:] == (sequence_length, num_outputs):

                        shap_array = shap_array[0, :, predicted_class]

                    elif shap_array.shape[1:] == (num_outputs, sequence_length):

                        shap_array = shap_array[0, predicted_class, :]

                    else:

                        raise ValueError(
                            "Unexpected 3D SHAP output shape: "
                            f"{shap_array.shape}"
                        )

                else:

                    shap_array = np.squeeze(shap_array)

            shap_array = np.asarray(
                shap_array,
                dtype=float
            ).reshape(-1)

            if shap_array.shape[0] != sequence_length:

                raise ValueError(
                    "Unexpected SHAP shape after "
                    f"class selection: {shap_array.shape}. "
                    f"Expected ({sequence_length},)."
                )

            if seed == seeds[0] and nsamples == nsamples_list[0]:

                print(
                    "  SHAP output original shape: "
                    f"{np.asarray(shap_values).shape}"
                )

                print(
                    f"  SHAP selected shape: {shap_array.shape}"
                )

                print(
                    f"  Predicted class: {predicted_class}"
                )


            expected_value = explainer.expected_value

            if isinstance(expected_value, (list, np.ndarray)):

                expected_value_for_class = float(
                    np.asarray(expected_value)[predicted_class]
                )

            else:

                expected_value_for_class = float(expected_value)


            reconstructed_probability = (
                expected_value_for_class
                + np.sum(shap_array)
            )

            actual_probability = float(
                original_prediction[predicted_class]
            )

            additivity_error = abs(
                reconstructed_probability
                - actual_probability
            )


            shap_min = float(np.min(shap_array))
            shap_max = float(np.max(shap_array))
            shap_mean = float(np.mean(shap_array))
            shap_std = float(np.std(shap_array))

            nonzero_count = int(
                np.count_nonzero(np.abs(shap_array) > 1e-12)
            )


            all_results[(nsamples, seed)] = shap_array.copy()

            budget_shap_values.append(shap_array)

            budget_runtimes.append(runtime)
            budget_evaluations.append(evaluation_counter["count"])
            budget_additivity_errors.append(additivity_error)

            run_rows.append({
                "dataset": DATASET,
                "sample_index": sample_index,
                "nsamples": nsamples,
                "seed": seed,
                "runtime_seconds": runtime,
                "model_evaluations": evaluation_counter["count"],
                "expected_value": expected_value_for_class,
                "actual_probability": actual_probability,
                "reconstructed_probability": reconstructed_probability,
                "additivity_error": additivity_error,
                "shap_min": shap_min,
                "shap_max": shap_max,
                "shap_mean": shap_mean,
                "shap_std": shap_std,
                "nonzero_features": nonzero_count
            })

            print(f"  Runtime:           {runtime:.4f} s")
            print(f"  Model evaluations: {evaluation_counter['count']}")
            print(f"  Additivity error:  {additivity_error:.3e}")
            print(f"  SHAP std:          {shap_std:.6f}")
            print(f"  Nonzero features:  {nonzero_count}")


        budget_matrix = np.vstack(budget_shap_values)

        metrics = pairwise_metrics(budget_matrix)

        summary_rows.append({
            "dataset": DATASET,
            "sample_index": sample_index,
            "nsamples": nsamples,
            "num_seeds": len(seeds),
            "mean_runtime_seconds": np.mean(budget_runtimes),
            "std_runtime_seconds": np.std(budget_runtimes),
            "mean_model_evaluations": np.mean(budget_evaluations),
            "std_model_evaluations": np.std(budget_evaluations),
            "mean_additivity_error": np.mean(budget_additivity_errors),
            "max_additivity_error": np.max(budget_additivity_errors),
            **metrics
        })

        print()
        print(f"Stability summary for nsamples={nsamples}:")
        print(
            f"  Mean pairwise Spearman: "
            f"{metrics['mean_pairwise_spearman']:.4f}"
        )
        print(
            f"  Mean pairwise MAE:      "
            f"{metrics['mean_pairwise_mae']:.6f}"
        )
        print(
            f"  Mean pairwise RMSE:     "
            f"{metrics['mean_pairwise_rmse']:.6f}"
        )
        print(
            f"  Mean top-10 overlap:    "
            f"{metrics['mean_top10_overlap']:.4f}"
        )

    return all_results, run_rows, summary_rows



def main():

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 70)
    print("KernelSHAP Multi-Seed Stability Experiment")
    print("=" * 70)

    print(f"Dataset:          {DATASET}")
    print(f"Sample index:     {SAMPLE_INDEX}")
    print(f"Background size:  {BACKGROUND_SIZE}")
    print(f"SHAP budgets:     {NSAMPLES_LIST}")
    print(f"Seeds:            {SEEDS}")
    print(f"Top-k:            {TOP_K}")
    print()

    setup = load_setup()

    results_by_key, run_rows, summary_rows = run_sample_stability(
        setup,
        SAMPLE_INDEX
    )

    all_results = {
        f"nsamples_{nsamples}_seed_{seed}": values
        for (nsamples, seed), values in results_by_key.items()
    }


    run_df = pd.DataFrame(run_rows)
    summary_df = pd.DataFrame(summary_rows)

    np.save(RAW_OUTPUT_FILE, all_results, allow_pickle=True)

    run_df.to_csv(RUNS_OUTPUT_FILE, index=False)
    summary_df.to_csv(SUMMARY_OUTPUT_FILE, index=False)


    print()
    print("=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)
    print()

    display_columns = [
        "nsamples",
        "mean_runtime_seconds",
        "mean_model_evaluations",
        "mean_additivity_error",
        "mean_pairwise_spearman",
        "mean_pairwise_mae",
        "mean_pairwise_rmse",
        "mean_top10_overlap"
    ]

    print(
        summary_df[display_columns].to_string(index=False)
    )

    print()
    print("Saved:")
    print(f"  {RAW_OUTPUT_FILE}")
    print(f"  {RUNS_OUTPUT_FILE}")
    print(f"  {SUMMARY_OUTPUT_FILE}")

    print()
    print("Experiment completed successfully.")


if __name__ == "__main__":
    main()
