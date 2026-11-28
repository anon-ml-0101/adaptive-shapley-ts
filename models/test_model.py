import torch

from cnn1d import CNN1D


model = CNN1D()

for length in [96, 152, 500]:

    x = torch.randn(4, 1, length)

    output = model(x)

    print(
        f"Input: {x.shape} "
        f"Output: {output.shape}"
    )
