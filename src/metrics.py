from typing import Tuple
import numpy as np


def psnr(pred: np.ndarray, target: np.ndarray, data_range: float = 1.0) -> float:
    mse = np.mean((pred - target) ** 2)
    if mse == 0:
        return float("inf")
    return 10 * np.log10((data_range ** 2) / mse)


def ssim(pred: np.ndarray, target: np.ndarray, data_range: float = 1.0) -> float:
    try:
        from skimage.metrics import structural_similarity
    except ImportError as exc:
        raise RuntimeError(
            "scikit-image is required for SSIM. Install scikit-image or skip SSIM."
        ) from exc

    return structural_similarity(
        target, pred, data_range=data_range, gaussian_weights=True, sigma=1.5, use_sample_covariance=False
    )


def compute_metrics(pred: np.ndarray, target: np.ndarray) -> Tuple[float, float]:
    pred = np.clip(pred, 0.0, 1.0)
    target = np.clip(target, 0.0, 1.0)
    return psnr(pred, target), ssim(pred, target)
