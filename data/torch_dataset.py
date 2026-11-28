import torch
from torch.utils.data import Dataset

from data.preprocessing import load_and_preprocess


class TimeSeriesDataset(Dataset):

    def __init__(self, X, y):

        self.X = torch.tensor(
            X,
            dtype=torch.float32
        ).unsqueeze(1)

        self.y = torch.tensor(
            y,
            dtype=torch.long
        )

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):

        return self.X[index], self.y[index]


def get_datasets(name):

    X_train, y_train, X_test, y_test = \
        load_and_preprocess(name)

    train_dataset = TimeSeriesDataset(
        X_train,
        y_train
    )

    test_dataset = TimeSeriesDataset(
        X_test,
        y_test
    )

    return train_dataset, test_dataset


if __name__ == "__main__":

    for name in ["ECG200", "Wafer", "FordA"]:

        train_dataset, test_dataset = \
            get_datasets(name)

        x, y = train_dataset[0]

        print(f"\n{name}")
        print("-" * 30)
        print("Train samples:", len(train_dataset))
        print("Test samples:", len(test_dataset))
        print("Sample X:", x.shape)
        print("Sample y:", y.item())
