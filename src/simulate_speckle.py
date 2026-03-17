import argparse
from pathlib import Path
import numpy as np
from PIL import Image
from tqdm import tqdm


def load_gray_resize(path: Path, size: int) -> np.ndarray:
    img = Image.open(path).convert("L").resize((size, size), Image.LANCZOS)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return arr


def save_gray(arr: np.ndarray, path: Path) -> None:
    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr, mode="L")
    img.save(path)


def build_or_load_matrix(path: Path, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    if path.exists():
        data = np.load(path)
        return data["W_real"], data["W_imag"]

    rng = np.random.default_rng(seed)
    W_real = rng.uniform(0.0, 1.0, size=(n, n)).astype(np.float32)
    W_imag = rng.uniform(0.0, 1.0, size=(n, n)).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, W_real=W_real, W_imag=W_imag)
    return W_real, W_imag


def simulate_speckle(x: np.ndarray, W_real: np.ndarray, W_imag: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = x.size
    p = rng.normal(loc=1.0, scale=0.05, size=n).astype(np.float32)
    a = W_real @ x - W_imag @ p
    b = W_real @ p + W_imag @ x
    y = np.sqrt(a ** 2 + b ** 2)
    y = y / (np.max(y) + 1e-8)
    return y


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-root", type=str, required=True)
    parser.add_argument("--out-root", type=str, required=True)
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--train-ratio", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--matrix-path", type=str, default=None)
    args = parser.parse_args()

    image_root = Path(args.image_root)
    out_root = Path(args.out_root)
    paths = sorted([p for p in image_root.glob("*") if p.is_file()])
    if not paths:
        raise SystemExit("No images found under image-root.")

    rng = np.random.default_rng(args.seed)
    rng.shuffle(paths)

    split_idx = int(len(paths) * args.train_ratio)
    train_paths = paths[:split_idx]
    test_paths = paths[split_idx:]

    n = args.size * args.size
    matrix_path = Path(args.matrix_path) if args.matrix_path else out_root / f"matrix_{args.size}.npz"
    W_real, W_imag = build_or_load_matrix(matrix_path, n, args.seed)

    def process_subset(subset_paths: list[Path], split: str) -> None:
        speckle_dir = out_root / split / "speckle"
        target_dir = out_root / split / "target"
        speckle_dir.mkdir(parents=True, exist_ok=True)
        target_dir.mkdir(parents=True, exist_ok=True)

        for p in tqdm(subset_paths, desc=f"Simulating {split}"):
            x = load_gray_resize(p, args.size)
            y = simulate_speckle(x.flatten(), W_real, W_imag, rng)
            y_img = y.reshape(args.size, args.size)

            save_gray(y_img, speckle_dir / p.name)
            save_gray(x, target_dir / p.name)

    process_subset(train_paths, "train")
    if test_paths:
        process_subset(test_paths, "test")


if __name__ == "__main__":
    main()
