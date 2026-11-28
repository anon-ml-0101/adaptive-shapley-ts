from pathlib import Path
import numpy as np


DATA_DIR = Path("data/raw")


def load_ucr_dataset(name):
    """
    Load a UCR time-series classification dataset.

    Returns
    -------
    X_train : np.ndarray
        Shape: (n_train, sequence_length)
    y_train : np.ndarray
        Shape: (n_train,)
    X_test : np.ndarray
        Shape: (n_test, sequence_length)
    y_test : np.ndarray
        Shape: (n_test,)
    """

    dataset_dir = DATA_DIR / name

    train_file = dataset_dir / f"{name}_TRAIN.txt"
    test_file = dataset_dir / f"{name}_TEST.txt"

    if not train_file.exists():
        raise FileNotFoundError(train_file)

    if not test_file.exists():
        raise FileNotFoundError(test_file)

    train = np.loadtxt(train_file)
    test = np.loadtxt(test_file)

    y_train = train[:, 0]
    X_train = train[:, 1:]

    y_test = test[:, 0]
    X_test = test[:, 1:]

    return X_train, y_train, X_test, y_test


def print_dataset_info(name):
    X_train, y_train, X_test, y_test = load_ucr_dataset(name)

    print(f"\nDataset: {name}")
    print("-" * 40)

    print(f"Train shape: {X_train.shape}")
    print(f"Test shape:  {X_test.shape}")

    print(f"Sequence length: {X_train.shape[1]}")

    print(f"Classes: {np.unique(y_train)}")

    print("\nTrain class distribution:")
    for cls, count in zip(*np.unique(y_train, return_counts=True)):
        print(f"  Class {cls}: {count}")

    print("\nTest class distribution:")
    for cls, count in zip(*np.unique(y_test, return_counts=True)):
        print(f"  Class {cls}: {count}")


if __name__ == "__main__":

    for dataset in ["ECG200", "Wafer", "FordA"]:
        print_dataset_info(dataset)
