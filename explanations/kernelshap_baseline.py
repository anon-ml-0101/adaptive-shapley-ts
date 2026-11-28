import numpy as np
import torch
import shap

from data.torch_dataset import get_datasets
from models.cnn1d import CNN1D



DATASET = "ECG200"
SAMPLE_INDEX = 0

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)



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



def predict(X):

    """
    SHAP gives us a numpy array with shape:

        [samples, time_points]

    Our CNN expects:

        [samples, channels, time_points]

    Therefore we add the channel dimension.
    """

    X = np.asarray(X, dtype=np.float32)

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



print("\nRunning KernelSHAP...")
print("This may take some time.")


explainer = shap.KernelExplainer(
    predict,
    background
)


shap_values = explainer.shap_values(
    X_explain,
    nsamples=1000,
    l1_reg="num_features(96)"
)



print("\nSHAP calculation finished.")

print(
    "SHAP output type:",
    type(shap_values)
)

print(
    "SHAP output shape:",
    np.array(shap_values).shape
)




sample_shap = shap_values[0]

class_shap = sample_shap[:, prediction]

print("\nSHAP statistics:")
print("Min:", class_shap.min())
print("Max:", class_shap.max())
print("Mean:", class_shap.mean())
print("Std:", class_shap.std())
print("Non-zero:", np.count_nonzero(class_shap))
print("Negative:", np.sum(class_shap < 0))
print("Positive:", np.sum(class_shap > 0))
print("Zero:", np.sum(class_shap == 0))

expected_value = explainer.expected_value[prediction]

shap_sum = class_shap.sum()

reconstructed_output = expected_value + shap_sum

actual_output = probabilities[0, prediction].item()

print("\n" + "=" * 60)
print("SHAP ADDITIVITY CHECK")
print("=" * 60)

print("Predicted class:", prediction)
print("Expected value:", expected_value)
print("Sum of SHAP values:", shap_sum)
print("Reconstructed output:", reconstructed_output)
print("Actual model output:", actual_output)

print(
    "Absolute error:",
    abs(reconstructed_output - actual_output)
)

print("=" * 60)

print("\nTop 10 positive contributions:")

positive_indices = np.argsort(class_shap)[-10:][::-1]

for idx in positive_indices:
    print(
        f"Time {idx:3d}: "
        f"SHAP = {class_shap[idx]:+.6f}"
    )


print("\nTop 10 negative contributions:")

negative_indices = np.argsort(class_shap)[:10]

for idx in negative_indices:
    print(
        f"Time {idx:3d}: "
        f"SHAP = {class_shap[idx]:+.6f}"
    )
