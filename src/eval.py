import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import load_config, resolve_device
from datasets import PairedImageDataset
from metrics import compute_metrics
from models import RealValuedANN


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)

    data_root = cfg["data"]["root"]
    model_cfg = cfg["model"]
    eval_cfg = cfg["eval"]

    device = resolve_device(eval_cfg.get("device", "auto"))

    in_size = int(model_cfg.get("in_size", 64))
    out_size = int(model_cfg.get("out_size", in_size))
    batch_size = int(eval_cfg.get("batch_size", 16))
    checkpoint = eval_cfg.get("checkpoint", "runs/real_ann_best.pt")

    dataset = PairedImageDataset(data_root, "test", speckle_size=in_size, target_size=out_size)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    model = RealValuedANN(in_size=in_size, out_size=out_size).to(device)
    ckpt = torch.load(checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    psnr_list = []
    ssim_list = []

    with torch.no_grad():
        for speckle, target in tqdm(loader, desc="Evaluating"):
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
    psnr_std = float(np.std(psnr_list)) if psnr_list else 0.0
    ssim_mean = float(np.mean(ssim_list)) if ssim_list else 0.0
    ssim_std = float(np.std(ssim_list)) if ssim_list else 0.0

    print(f"PSNR: {psnr_mean:.2f} ± {psnr_std:.2f}")
    print(f"SSIM: {ssim_mean:.2f} ± {ssim_std:.2f}")


if __name__ == "__main__":
    main()
