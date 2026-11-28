import numpy as np
import torch
import shap
import pandas as pd

from scipy.stats import spearmanr

from data.torch_dataset import get_datasets
from models.cnn1d import CNN1D



DATASET = "ECG200"
SAMPLE_INDEX = 0

NSAMPLES_LIST = [500, 1000, 2000, 5000]

REFERENCE_NSAMPLES = 5000

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("Device:", DEVICE)



train_dataset, test_dataset = get_datasets(DATASET)

print("Dataset:", DATASET)
print("Test samples:", len(test_dataset))



model = CNN1D(
    num_classes=2
)

checkpoint = torch.load(
    f"models/saved/{DATASET}_cnn1d.pt",
    map_location=DEVICE
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.to(DEVICE)
model.eval()



x, y = test_dataset[SAMPLE_INDEX]

print("\nSelected sample:")
print("Input shape:", x.shape)
print("True label:", y.item())



with torch.no_grad():

    output = model(
        x.unsqueeze(0).to(DEVICE)
    )

    probabilities = torch.softmax(
        output,
        dim=1
    )

    prediction = torch.argmax(
        probabilities,
        dim=1
    ).item()


print("\nModel prediction:")
print("Predicted class:", prediction)
print(
    "Probabilities:",
    probabilities.cpu().numpy()
)



model_evaluation_counter = {
    "rows": 0
}


def predict(X):

    """
    SHAP gives:

        [samples, time_points]

    CNN expects:

        [samples, channels, time_points]
    """

    X = np.asarray(
        X,
        dtype=np.float32
    )

    model_evaluation_counter["rows"] += X.shape[0]

    X_tensor = torch.tensor(
        X,
        dtype=torch.float32
    ).unsqueeze(1)

    X_tensor = X_tensor.to(DEVICE)

    with torch.no_grad():

        logits = model(X_tensor)

        probabilities = torch.softmax(
            logits,
            dim=1
        )

    return probabilities.cpu().numpy()



background_size = min(
    20,
    len(train_dataset)
)

background = np.stack([
    train_dataset[i][0].numpy().squeeze(0)
    for i in range(background_size)
])


print("\nBackground shape:", background.shape)



X_explain = (
    x.numpy()
    .squeeze(0)
    .reshape(1, -1)
)

print(
    "Explanation input shape:",
    X_explain.shape
)



def run_kernelshap(nsamples):

    print("\n" + "=" * 70)
    print(f"Running KernelSHAP with nsamples = {nsamples}")
    print("=" * 70)

    model_evaluation_counter["rows"] = 0

    np.random.seed(42)

    explainer = shap.KernelExplainer(
        predict,
        background
    )

    import time

    start_time = time.perf_counter()

    shap_values = explainer.shap_values(
        X_explain,
        nsamples=nsamples,
        l1_reg="num_features(96)"
    )

    elapsed = time.perf_counter() - start_time


    shap_array = np.asarray(shap_values)


    if shap_array.ndim == 3:

        class_shap = shap_array[
            0,
            :,
            prediction
        ]

    else:
        raise ValueError(
            f"Unexpected SHAP shape: {shap_array.shape}"
        )


    expected_value = (
        explainer.expected_value[prediction]
    )

    shap_sum = class_shap.sum()

    reconstructed_output = (
        expected_value + shap_sum
    )

    actual_output = (
        probabilities[0, prediction].item()
    )

    additivity_error = abs(
        reconstructed_output - actual_output
    )


    print("Runtime:", elapsed, "seconds")
    print(
        "Model evaluations:",
        model_evaluation_counter["rows"]
    )

    print(
        "SHAP min:",
        class_shap.min()
    )

    print(
        "SHAP max:",
        class_shap.max()
    )

    print(
        "SHAP std:",
        class_shap.std()
    )

    print(
        "Non-zero:",
        np.count_nonzero(class_shap)
    )

    print(
        "Additivity error:",
        additivity_error
    )

    return {
        "nsamples": nsamples,
        "runtime_seconds": elapsed,
        "model_evaluations": model_evaluation_counter["rows"],
        "additivity_error": additivity_error,
        "shap_values": class_shap.copy()
    }



results = []

for nsamples in NSAMPLES_LIST:

    result = run_kernelshap(nsamples)

    results.append(result)



reference_result = None

for result in results:

    if result["nsamples"] == REFERENCE_NSAMPLES:

        reference_result = result
        break


if reference_result is None:

    raise ValueError(
        "Reference nsamples not found."
    )


reference_shap = (
    reference_result["shap_values"]
)



for result in results:

    current_shap = result["shap_values"]


    mae = np.mean(
        np.abs(
            current_shap - reference_shap
        )
    )


    rmse = np.sqrt(
        np.mean(
            (
                current_shap - reference_shap
            ) ** 2
        )
    )


    correlation, _ = spearmanr(
        current_shap,
        reference_shap
    )


    k = 10

    current_top_k = set(
        np.argsort(
            np.abs(current_shap)
        )[-k:]
    )

    reference_top_k = set(
        np.argsort(
            np.abs(reference_shap)
        )[-k:]
    )

    top_k_overlap = (
        len(
            current_top_k.intersection(
                reference_top_k
            )
        )
        / k
    )

    result["mae_vs_reference"] = mae
    result["rmse_vs_reference"] = rmse
    result["spearman_vs_reference"] = correlation
    result["top10_overlap"] = top_k_overlap



table_rows = []

for result in results:

    table_rows.append({
        "nsamples": result["nsamples"],
        "runtime_seconds": result["runtime_seconds"],
        "model_evaluations": result["model_evaluations"],
        "additivity_error": result["additivity_error"],
        "mae_vs_5000": result["mae_vs_reference"],
        "rmse_vs_5000": result["rmse_vs_reference"],
        "spearman_vs_5000": result["spearman_vs_reference"],
        "top10_overlap_vs_5000": result["top10_overlap"]
    })


results_df = pd.DataFrame(
    table_rows
)



print("\n")
print("=" * 90)
print("KERNELSHAP STABILITY RESULTS")
print("=" * 90)

print(
    results_df.to_string(
        index=False
    )
)

print("=" * 90)



results_df.to_csv(
    "results/kernelshap_stability_ecg200.csv",
    index=False
)

print(
    "\nSaved results to:"
)

print(
    "results/kernelshap_stability_ecg200.csv"
)



shap_matrix = np.stack([
    result["shap_values"]
    for result in results
])

np.save(
    "results/kernelshap_stability_ecg200.npy",
    shap_matrix
)

print(
    "Saved SHAP vectors to:"
)

print(
    "results/kernelshap_stability_ecg200.npy"
)

