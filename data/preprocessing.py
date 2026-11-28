import numpy as np
import torch

from data.dataset_loader import load_ucr_dataset


def normalize_per_series(X):
    """
    Z-normalize each time series independently.

    Parameters
    ----------
    X : np.ndarray
        Shape: (n_samples, sequence_length)

    Returns
    -------
    X_norm : np.ndarray
        Same shape as X.
    """

    mean = X.mean(axis=1, keepdims=True)
    std = X.std(axis=1, keepdims=True)

    std = np.where(std == 0, 1.0, std)

    X_norm = (X - mean) / std

    return X_norm


def encode_labels(y):
    """
    Convert UCR labels {-1, +1} to {0, 1}.
    """

    return (y == 1).astype(np.int64)


def load_and_preprocess(name):
    """
    Load and preprocess a UCR dataset.
    """

    X_train, y_train, X_test, y_test = load_ucr_dataset(name)

    X_train = normalize_per_series(X_train)
    X_test = normalize_per_series(X_test)

    y_train = encode_labels(y_train)
    y_test = encode_labels(y_test)

    return X_train, y_train, X_test, y_test


if __name__ == "__main__":

    for dataset in ["ECG200", "Wafer", "FordA"]:

        X_train, y_train, X_test, y_test = load_and_preprocess(dataset)

        print(f"\nDataset: {dataset}")
        print("-" * 40)

        print("Train:", X_train.shape)
        print("Test: ", X_test.shape)

        print(
            "Train mean/std:",
            X_train.mean(),
            X_train.std()
        )

        print(
            "Test mean/std:",
            X_test.mean(),
            X_test.std()
        )

        print("Labels:", np.unique(y_train))

        sample = torch.tensor(
            X_train[:1],
            dtype=torch.float32
        ).unsqueeze(1)

        print("CNN input shape:", sample.shape)
