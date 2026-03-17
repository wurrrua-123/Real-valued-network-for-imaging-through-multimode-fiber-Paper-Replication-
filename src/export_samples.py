import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from config import load_config, resolve_device
from datasets import PairedImageDataset
from models import RealValuedANN


def resolve_path(path_str: str, base_dir: Path) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (base_dir / p)


def to_uint8(arr: np.ndarray) -> np.ndarray:
    arr = np.clip(arr * 255.0, 0.0, 255.0)
    return arr.astype(np.uint8)


def save_gray(arr: np.ndarray, path: Path) -> None:
    img = Image.fromarray(to_uint8(arr), mode="L")
    img.save(path)


def save_error_map(err: np.ndarray, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.cm as cm

    err = np.clip(err, 0.0, 1.0)
    colored = cm.viridis(err)[:, :, :3]
    img = Image.fromarray((colored * 255.0).astype(np.uint8), mode="RGB")
    img.save(path)


def text_size(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> tuple[int, int]:
    if hasattr(draw, "textbbox"):
        bbox = draw.textbbox((0, 0), text, font=font)
        return bbox[2] - bbox[0], bbox[3] - bbox[1]
    if hasattr(font, "getbbox"):
        bbox = font.getbbox(text)
        return bbox[2] - bbox[0], bbox[3] - bbox[1]
    if hasattr(font, "getsize"):
        return font.getsize(text)
    return 0, 0


def add_label(img: Image.Image, label: str, padding: int = 6) -> Image.Image:
    if img.mode != "RGB":
        img = img.convert("RGB")

    font = ImageFont.load_default()
    tmp = Image.new("RGB", (1, 1), color=(255, 255, 255))
    draw = ImageDraw.Draw(tmp)
    text_w, text_h = text_size(draw, label, font)
    new_w = max(img.width, text_w + padding * 2)
    new_h = img.height + text_h + padding * 2

    canvas = Image.new("RGB", (new_w, new_h), color=(255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    text_x = (new_w - text_w) // 2
    text_y = padding // 2
    draw.text((text_x, text_y), label, fill=(0, 0, 0), font=font)

    img_x = (new_w - img.width) // 2
    img_y = text_h + padding
    canvas.paste(img, (img_x, img_y))
    return canvas


def make_grid(images: list[Image.Image], labels: list[str], path: Path, padding: int = 6) -> None:
    labeled = [add_label(img, lbl, padding=padding) for img, lbl in zip(images, labels)]

    widths = [img.width for img in labeled]
    heights = [img.height for img in labeled]
    total_width = sum(widths) + padding * (len(labeled) - 1)
    max_height = max(heights)

    grid = Image.new("RGB", (total_width, max_height), color=(255, 255, 255))
    x = 0
    for img in labeled:
        y = (max_height - img.height) // 2
        grid.paste(img, (x, y))
        x += img.width + padding

    grid.save(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--out-dir", type=str, default="runs/samples")
    parser.add_argument("--num-samples", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-grid", action="store_true", default=True)
    parser.add_argument("--no-grid", action="store_true", help="Disable combined grid output")
    args = parser.parse_args()

    cfg = load_config(args.config)
    base_dir = Path(args.config).resolve().parent

    data_root = resolve_path(cfg["data"]["root"], base_dir)
    model_cfg = cfg["model"]
    eval_cfg = cfg["eval"]

    device = resolve_device(eval_cfg.get("device", "auto"))
    in_size = int(model_cfg.get("in_size", 64))
    out_size = int(model_cfg.get("out_size", in_size))
    checkpoint = resolve_path(eval_cfg.get("checkpoint", "runs/real_ann_best.pt"), base_dir)

    out_dir = resolve_path(args.out_dir, base_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = PairedImageDataset(str(data_root), "test", speckle_size=in_size, target_size=out_size)
    total = len(dataset)
    num_samples = min(args.num_samples, total)

    rng = np.random.default_rng(args.seed)
    indices = rng.choice(total, size=num_samples, replace=False)

    model = RealValuedANN(in_size=in_size, out_size=out_size).to(device)
    ckpt = torch.load(checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    save_grid = args.save_grid and not args.no_grid

    for idx in indices:
        speckle, target = dataset[idx]
        speckle = speckle.unsqueeze(0).to(device)
        target = target.unsqueeze(0).to(device)

        with torch.no_grad():
            pred = model(speckle)

        speckle_np = speckle[0, 0].detach().cpu().numpy()
        target_np = target[0, 0].detach().cpu().numpy()
        pred_np = pred[0, 0].detach().cpu().numpy()
        err_np = np.abs(pred_np - target_np)

        prefix = f"sample_{idx:06d}"
        speckle_path = out_dir / f"{prefix}_speckle.png"
        target_path = out_dir / f"{prefix}_target.png"
        pred_path = out_dir / f"{prefix}_pred.png"
        err_path = out_dir / f"{prefix}_error.png"
        grid_path = out_dir / f"{prefix}_grid.png"

        save_gray(speckle_np, speckle_path)
        save_gray(target_np, target_path)
        save_gray(pred_np, pred_path)
        save_error_map(err_np, err_path)

        if save_grid:
            images = [
                Image.open(speckle_path),
                Image.open(target_path),
                Image.open(pred_path),
                Image.open(err_path),
            ]
            labels = ["Speckle", "Target", "Prediction", "Error"]
            make_grid(images, labels, grid_path)

    print(f"Saved {num_samples} samples to {out_dir}")


if __name__ == "__main__":
    main()
