import torch
from torch import nn


class RealValuedANN(nn.Module):
    """
    Real-valued ANN in the paper: 3 conv layers + FC + sigmoid.
    Input: speckle image (1 x H_in x W_in)
    Output: reconstructed image (1 x H_out x W_out)
    """

    def __init__(self, in_size: int = 64, out_size: int | None = None, in_channels: int = 1):
        super().__init__()
        self.in_size = in_size
        self.out_size = out_size if out_size is not None else in_size
        self.in_channels = in_channels
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1),
            nn.Tanh(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.Tanh(),
            nn.Conv2d(64, 1, kernel_size=3, stride=1, padding=1),
            nn.Tanh(),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_size * in_size, self.out_size * self.out_size),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.fc(x)
        x = x.view(x.size(0), 1, self.out_size, self.out_size)
        return x
