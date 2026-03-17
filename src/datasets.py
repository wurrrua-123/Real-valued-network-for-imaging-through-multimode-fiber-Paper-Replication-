from pathlib import Path
from typing import Tuple

from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms


class PairedImageDataset(Dataset):
    """
    Paired speckle/target dataset.
    Expected structure:
      root/split/speckle/*.png
      root/split/target/*.png
    """

    def __init__(self, root: str, split: str, speckle_size: int = 64, target_size: int | None = None):
        self.root = Path(root)
        self.split = split
        self.speckle_dir = self.root / split / "speckle"
        self.target_dir = self.root / split / "target"
        self.speckle_size = speckle_size
        self.target_size = target_size if target_size is not None else speckle_size

        self.speckle_paths = sorted(self.speckle_dir.glob("*"))
        self.target_paths = sorted(self.target_dir.glob("*"))

        if len(self.speckle_paths) != len(self.target_paths):
            raise ValueError("Speckle and target counts do not match.")

        self.speckle_transform = transforms.Compose(
            [
                transforms.Grayscale(num_output_channels=1),
                transforms.Resize((self.speckle_size, self.speckle_size)),
                transforms.ToTensor(),
            ]
        )
        self.target_transform = transforms.Compose(
            [
                transforms.Grayscale(num_output_channels=1),
                transforms.Resize((self.target_size, self.target_size)),
                transforms.ToTensor(),
            ]
        )

    def __len__(self) -> int:
        return len(self.speckle_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        speckle_path = self.speckle_paths[idx]
        target_path = self.target_paths[idx]

        speckle_img = Image.open(speckle_path).convert("RGB")
        target_img = Image.open(target_path).convert("RGB")

        speckle = self.speckle_transform(speckle_img)
        target = self.target_transform(target_img)

        return speckle, target
