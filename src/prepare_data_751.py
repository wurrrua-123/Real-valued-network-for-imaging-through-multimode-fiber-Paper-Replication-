import argparse
from pathlib import Path

import h5py
import numpy as np
from PIL import Image
from tqdm import tqdm


def to_uint8(img: np.ndarray) -> np.ndarray:
    img = np.clip(img, 0.0, 255.0)
    return img.astype(np.uint8)


def save_pair(speckle: np.ndarray, target: np.ndarray, speckle_path: Path, target_path: Path, skip_existing: bool) -> bool:
    if skip_existing and speckle_path.exists() and target_path.exists():
        return False
    speckle_img = Image.fromarray(to_uint8(speckle), mode="L")
    target_img = Image.fromarray(to_uint8(target), mode="L")
    speckle_img.save(speckle_path)
    target_img.save(target_path)
    return True


def save_dataset(
    speckle_ds,
    target_ds,
    out_speckle_dir: Path,
    out_target_dir: Path,
    prefix: str,
    limit: int | None,
    skip_existing: bool,
) -> None:
    out_speckle_dir.mkdir(parents=True, exist_ok=True)
    out_target_dir.mkdir(parents=True, exist_ok=True)

    total = len(speckle_ds) if limit is None else min(limit, len(speckle_ds))
    if total == 0:
        return

    speckle_len = speckle_ds.shape[1]
    side = int(np.sqrt(speckle_len))
    if side * side != speckle_len:
        raise ValueError(f"Speckle length {speckle_len} is not a perfect square.")

    for idx in tqdm(range(total), desc=f"Saving {prefix}"):
        speckle = np.array(speckle_ds[idx], dtype=np.float32).reshape(side, side)
        target = np.array(target_ds[idx], dtype=np.float32)
        target = np.squeeze(target)

        # Scale to 0-255 for PNGs
        speckle = np.clip(speckle, 0.0, 255.0)
        target = np.clip(target * 255.0, 0.0, 255.0)

        name = f"{prefix}_{idx:06d}.png"
        save_pair(speckle, target, out_speckle_dir / name, out_target_dir / name, skip_existing)


def save_test_sets(
    test_orig_group,
    test_speckle_group,
    out_speckle_dir: Path,
    out_target_dir: Path,
    keys: list[str],
    per_key_limit: int | None,
    total_limit: int | None,
    skip_existing: bool,
) -> None:
    out_speckle_dir.mkdir(parents=True, exist_ok=True)
    out_target_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    for key in keys:
        orig_ds = test_orig_group[key]
        speckle_ds = test_speckle_group[key]
        total = len(speckle_ds)
        if per_key_limit is not None:
            total = min(total, per_key_limit)

        speckle_len = speckle_ds.shape[1]
        side = int(np.sqrt(speckle_len))
        if side * side != speckle_len:
            raise ValueError(f"Speckle length {speckle_len} is not a perfect square.")

        for idx in tqdm(range(total), desc=f"Saving {key}"):
            if total_limit is not None and saved >= total_limit:
                return

            speckle = np.array(speckle_ds[idx], dtype=np.float32).reshape(side, side)
            target = np.array(orig_ds[idx], dtype=np.float32)
            target = np.squeeze(target)

            speckle = np.clip(speckle, 0.0, 255.0)
            target = np.clip(target * 255.0, 0.0, 255.0)

            name = f"{key}_{idx:06d}.png"
            did_save = save_pair(
                speckle, target, out_speckle_dir / name, out_target_dir / name, skip_existing
            )
            if did_save:
                saved += 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--h5-path", type=str, required=True)
    parser.add_argument("--out-root", type=str, default="data/real")
    parser.add_argument("--train-limit", type=int, default=None)
    parser.add_argument("--test-limit", type=int, default=None, help="Per test set limit")
    parser.add_argument("--test-total-limit", type=int, default=None, help="Total test samples across all sets")
    parser.add_argument("--skip-existing", action="store_true", help="Skip saving if PNGs already exist")
    parser.add_argument(
        "--test-sets",
        type=str,
        default="",
        help="Comma-separated test set names (default: all in Testing/Original_images)",
    )
    args = parser.parse_args()

    out_root = Path(args.out_root)
    train_speckle_dir = out_root / "train" / "speckle"
    train_target_dir = out_root / "train" / "target"
    test_speckle_dir = out_root / "test" / "speckle"
    test_target_dir = out_root / "test" / "target"

    with h5py.File(args.h5_path, "r") as f:
        train_orig = f["Training/Original_images/ImageNet"]
        train_speckle = f["Training/Speckle_images/ImageNet"]

        save_dataset(
            train_speckle,
            train_orig,
            train_speckle_dir,
            train_target_dir,
            prefix="train",
            limit=args.train_limit,
            skip_existing=args.skip_existing,
        )

        test_orig_group = f["Testing/Original_images"]
        test_speckle_group = f["Testing/Speckle_images"]
        all_keys = sorted(test_orig_group.keys())
        if args.test_sets:
            requested = [k.strip() for k in args.test_sets.split(",") if k.strip()]
            keys = [k for k in requested if k in all_keys]
        else:
            keys = all_keys

        save_test_sets(
            test_orig_group,
            test_speckle_group,
            test_speckle_dir,
            test_target_dir,
            keys=keys,
            per_key_limit=args.test_limit,
            total_limit=args.test_total_limit,
            skip_existing=args.skip_existing,
        )


if __name__ == "__main__":
    main()
