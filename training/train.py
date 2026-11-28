import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    confusion_matrix,
)
from torch.utils.data import DataLoader, random_split

from data.torch_dataset import get_datasets
from models.cnn1d import CNN1D



SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)



def evaluate(model, loader, device):

    model.eval()

    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for X, y in loader:

            X = X.to(device)
            y = y.to(device)

            logits = model(X)

            predictions = torch.argmax(
                logits,
                dim=1
            )

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_labels.extend(
                y.cpu().numpy()
            )

    y_true = np.array(all_labels)
    y_pred = np.array(all_predictions)

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    balanced_accuracy = balanced_accuracy_score(
        y_true,
        y_pred
    )

    macro_f1 = f1_score(
        y_true,
        y_pred,
        average="macro"
    )

    cm = confusion_matrix(
        y_true,
        y_pred
    )

    return (
        accuracy,
        balanced_accuracy,
        macro_f1,
        cm
    )



def calculate_class_weights(dataset):

    labels = np.array([
        dataset[i][1].item()
        for i in range(len(dataset))
    ])

    class_counts = np.bincount(labels)

    total = len(labels)
    num_classes = len(class_counts)

    weights = total / (
        num_classes * class_counts
    )

    return torch.tensor(
        weights,
        dtype=torch.float32
    )



def train(dataset_name):


    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print(f"Device: {device}")

    if device.type == "cuda":

        print(
            f"GPU: {torch.cuda.get_device_name(0)}"
        )


    full_train_dataset, test_dataset = \
        get_datasets(dataset_name)


    validation_size = max(
        1,
        int(0.2 * len(full_train_dataset))
    )

    train_size = (
        len(full_train_dataset)
        - validation_size
    )

    generator = torch.Generator().manual_seed(
        SEED
    )

    train_dataset, validation_dataset = \
        random_split(
            full_train_dataset,
            [train_size, validation_size],
            generator=generator
        )

    print(
        f"Training samples:   {len(train_dataset)}"
    )

    print(
        f"Validation samples: {len(validation_dataset)}"
    )

    print(
        f"Test samples:       {len(test_dataset)}"
    )


    train_loader = DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=True
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=256,
        shuffle=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=256,
        shuffle=False
    )


    model = CNN1D(
        num_classes=2
    ).to(device)


    class_weights = calculate_class_weights(
        train_dataset
    ).to(device)

    print(
        f"Class weights: {class_weights.cpu().numpy()}"
    )

    criterion = torch.nn.CrossEntropyLoss(
        weight=class_weights
    )


    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-3
    )


    epochs = 50

    best_validation_f1 = -float("inf")

    best_state = None

    start_time = time.time()

    for epoch in range(epochs):

        model.train()

        running_loss = 0.0

        for X, y in train_loader:

            X = X.to(device)
            y = y.to(device)

            optimizer.zero_grad()

            logits = model(X)

            loss = criterion(
                logits,
                y
            )

            loss.backward()

            optimizer.step()

            running_loss += (
                loss.item() * X.size(0)
            )

        epoch_loss = (
            running_loss /
            len(train_dataset)
        )

        (
            val_accuracy,
            val_balanced_accuracy,
            val_f1,
            _
        ) = evaluate(
            model,
            validation_loader,
            device
        )

        print(
            f"Epoch {epoch + 1:02d}/{epochs} "
            f"Loss: {epoch_loss:.4f} "
            f"Val Acc: {val_accuracy:.4f} "
            f"Val Bal Acc: {val_balanced_accuracy:.4f} "
            f"Val F1: {val_f1:.4f}"
        )


        if val_f1 > best_validation_f1:

            best_validation_f1 = val_f1

            best_state = {
                key: value.cpu().clone()
                for key, value
                in model.state_dict().items()
            }

    training_time = time.time() - start_time


    model.load_state_dict(
        best_state
    )

    model.to(device)


    (
        test_accuracy,
        test_balanced_accuracy,
        test_f1,
        cm
    ) = evaluate(
        model,
        test_loader,
        device
    )

    print("\nFinal TEST results")
    print("=" * 50)

    print(
        f"Dataset:            {dataset_name}"
    )

    print(
        f"Accuracy:            {test_accuracy:.4f}"
    )

    print(
        f"Balanced accuracy:   {test_balanced_accuracy:.4f}"
    )

    print(
        f"Macro F1:             {test_f1:.4f}"
    )

    print(
        f"Training time:       {training_time:.2f} sec"
    )

    print("\nConfusion matrix:")

    print(cm)


    output_dir = Path(
        "models/saved"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    model_path = (
        output_dir /
        f"{dataset_name}_cnn1d.pt"
    )

    torch.save(
        {
            "dataset": dataset_name,
            "model_state_dict": model.state_dict(),
            "seed": SEED,
            "test_accuracy": test_accuracy,
            "test_balanced_accuracy":
                test_balanced_accuracy,
            "test_macro_f1": test_f1,
        },
        model_path
    )

    print(
        f"\nBest model saved to: {model_path}"
    )



if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        required=True,
        choices=[
            "ECG200",
            "Wafer",
            "FordA"
        ]
    )

    args = parser.parse_args()

    train(args.dataset)
