import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import load_config, resolve_device
from datasets import PairedImageDataset
from metrics import compute_metrics
from models import RealValuedANN
from utils import ensure_dir, save_checkpoint, set_seed


def evaluate_metrics(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    psnr_list = []
    ssim_list = []
    with torch.no_grad():
        for speckle, target in loader:
            speckle = speckle.to(device)
            target = target.to(device)
            pred = model(speckle)
            pred_np = pred.detach().cpu().numpy()
            target_np = target.detach().cpu().numpy()
            for i in range(pred_np.shape[0]):
                p, s = compute_metrics(pred_np[i, 0], target_np[i, 0])
                psnr_list.append(p)
                ssim_list.append(s)

    psnr_mean = float(np.mean(psnr_list)) if psnr_list else 0.0
    ssim_mean = float(np.mean(ssim_list)) if ssim_list else 0.0
    return psnr_mean, ssim_mean


def write_log_header(path: Path) -> None:
    if path.exists():
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_psnr", "val_ssim"])


def append_log(path: Path, epoch: int, train_loss: float, val_psnr: float, val_ssim: float) -> None:
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([epoch, f"{train_loss:.6f}", f"{val_psnr:.4f}", f"{val_ssim:.4f}"])


def save_curves(path: Path, history: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = history["epoch"]
    loss = history["train_loss"]
    psnr = history["val_psnr"]
    ssim = history["val_ssim"]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].plot(epochs, loss, label="train_loss")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, psnr, label="val_psnr")
    axes[1].plot(epochs, ssim, label="val_ssim")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("metric")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)

    data_root = cfg["data"]["root"]
    model_cfg = cfg["model"]
    train_cfg = cfg["train"]

    set_seed(train_cfg.get("seed", 42))

    device = resolve_device(train_cfg.get("device", "auto"))

    in_size = int(model_cfg.get("in_size", 64))
    out_size = int(model_cfg.get("out_size", in_size))
    batch_size = int(train_cfg.get("batch_size", 16))
    epochs = int(train_cfg.get("epochs", 50))
    lr = float(train_cfg.get("lr", 1e-3))
    num_workers = int(train_cfg.get("num_workers", 2))
    log_every = int(train_cfg.get("log_every", 50))
    save_dir = ensure_dir(train_cfg.get("save_dir", "runs"))

    train_ds = PairedImageDataset(data_root, "train", speckle_size=in_size, target_size=out_size)
    test_ds = PairedImageDataset(data_root, "test", speckle_size=in_size, target_size=out_size)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    model = RealValuedANN(in_size=in_size, out_size=out_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    log_path = Path(save_dir) / "train_log.csv"
    curves_path = Path(save_dir) / "curves.png"
    write_log_header(log_path)

    best_psnr = -1.0
    history = {"epoch": [], "train_loss": [], "val_psnr": [], "val_ssim": []}

    for epoch in range(1, epochs + 1):
        model.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}")
        running_loss = 0.0
        for step, (speckle, target) in enumerate(pbar, start=1):
            speckle = speckle.to(device)
            target = target.to(device)

            pred = model(speckle)
            loss = criterion(pred, target)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            if step % log_every == 0:
                pbar.set_postfix({"loss": running_loss / step})

        train_loss = running_loss / max(len(train_loader), 1)
        val_psnr, val_ssim = evaluate_metrics(model, test_loader, device)

        ckpt_path = Path(save_dir) / "real_ann_last.pt"
        save_checkpoint(str(ckpt_path), model, optimizer, epoch, best_psnr)

        if val_psnr > best_psnr:
            best_psnr = val_psnr
            best_path = Path(save_dir) / "real_ann_best.pt"
            save_checkpoint(str(best_path), model, optimizer, epoch, best_psnr)

        append_log(log_path, epoch, train_loss, val_psnr, val_ssim)
        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["val_psnr"].append(val_psnr)
        history["val_ssim"].append(val_ssim)
        save_curves(curves_path, history)

        print(
            f"Epoch {epoch}: loss={train_loss:.6f}, val_psnr={val_psnr:.3f}, val_ssim={val_ssim:.3f}"
        )


if __name__ == "__main__":

    main()
