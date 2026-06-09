from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from .dataset import DetectionSequenceDataset
from .losses import bce_dice_loss
from .model import ADSUNetLite


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ADS-DART-UNet on point-target FITS crops.")
    parser.add_argument("--manifest", default="output/raw_cal_point_targets_100/selected_pairs.csv")
    parser.add_argument("--val-manifest", default=None)
    parser.add_argument("--output-dir", default="output/adsunet")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--crop-size", type=int, default=128)
    parser.add_argument("--label-sigma", type=float, default=1.5)
    parser.add_argument(
        "--shift-augment-px",
        type=int,
        default=0,
        help="Randomly translate pre-cropped training patches by up to this many pixels.",
    )
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="Number of DataLoader worker processes for CPU-side image loading/prefetch.",
    )
    parser.add_argument("--seed", type=int, default=20260607)
    parser.add_argument("--smoke", action="store_true", help="Run a small one-epoch development check.")
    return parser.parse_args()


def split_indices(length: int, seed: int, smoke: bool) -> tuple[list[int], list[int]]:
    indices = list(range(length))
    rng = random.Random(seed)
    rng.shuffle(indices)
    if smoke:
        indices = indices[: min(24, len(indices))]
    val_count = max(1, int(round(len(indices) * 0.2)))
    return indices[val_count:], indices[:val_count]


def make_train_val_datasets(args: argparse.Namespace) -> tuple[DetectionSequenceDataset, DetectionSequenceDataset, int, int]:
    train_dataset = DetectionSequenceDataset(
        args.manifest,
        crop_size=args.crop_size,
        label_sigma=args.label_sigma,
        shift_augment_px=args.shift_augment_px,
    )
    if args.val_manifest:
        val_dataset = DetectionSequenceDataset(
            args.val_manifest,
            crop_size=args.crop_size,
            label_sigma=args.label_sigma,
            shift_augment_px=0,
        )
        if args.smoke:
            train_dataset = Subset(train_dataset, list(range(min(24, len(train_dataset)))))
            val_dataset = Subset(val_dataset, list(range(min(8, len(val_dataset)))))
        return train_dataset, val_dataset, len(train_dataset), len(val_dataset)

    train_idx, val_idx = split_indices(len(train_dataset), args.seed, args.smoke)
    return Subset(train_dataset, train_idx), Subset(train_dataset, val_idx), len(train_idx), len(val_idx)


def save_best_checkpoint(payload: dict, checkpoint_path: Path, epoch: int) -> Path:
    """Save a best checkpoint without relying on in-place overwrite on Windows."""
    output_dir = checkpoint_path.parent
    epoch_path = output_dir / f"{checkpoint_path.stem}_epoch{int(epoch):03d}{checkpoint_path.suffix}"
    torch.save(payload, epoch_path)
    alias_error = ""
    try:
        shutil.copy2(epoch_path, checkpoint_path)
    except OSError as exc:
        alias_error = str(exc)
    metadata = {
        "best_checkpoint": str(epoch_path),
        "compat_checkpoint": str(checkpoint_path),
        "compat_checkpoint_error": alias_error,
        "epoch": int(epoch),
    }
    (output_dir / "best_checkpoint.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return epoch_path


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_dataset, val_dataset, train_count, val_count = make_train_val_datasets(args)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
        prefetch_factor=2 if args.num_workers > 0 else None,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
        prefetch_factor=2 if args.num_workers > 0 else None,
    )

    model = ADSUNetLite(in_channels=3, base_channels=args.base_channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1.0e-4)

    history = []
    best_val = float("inf")
    checkpoint_path = output_dir / "adsunet_lite_best.pt"
    latest_checkpoint_path = checkpoint_path
    epochs = 1 if args.smoke else args.epochs

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        progress = tqdm(train_loader, desc=f"epoch {epoch}/{epochs} train", leave=False)
        for batch in progress:
            image = batch["image"].to(device=device, dtype=torch.float32)
            label = batch["label"].to(device=device, dtype=torch.float32)
            optimizer.zero_grad(set_to_none=True)
            logits = model(image)
            loss = bce_dice_loss(logits, label)
            loss.backward()
            optimizer.step()
            value = float(loss.detach().cpu())
            train_losses.append(value)
            progress.set_postfix(loss=f"{value:.4f}")

        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch in val_loader:
                image = batch["image"].to(device=device, dtype=torch.float32)
                label = batch["label"].to(device=device, dtype=torch.float32)
                val_losses.append(float(bce_dice_loss(model(image), label).cpu()))

        epoch_stats = {
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses)) if train_losses else float("nan"),
            "val_loss": float(np.mean(val_losses)) if val_losses else float("nan"),
            "device": str(device),
            "train_samples": train_count,
            "val_samples": val_count,
            "train_manifest": args.manifest,
            "val_manifest": args.val_manifest or "",
        }
        history.append(epoch_stats)
        print(json.dumps(epoch_stats, ensure_ascii=False))

        if epoch_stats["val_loss"] < best_val:
            best_val = epoch_stats["val_loss"]
            latest_checkpoint_path = save_best_checkpoint(
                {
                    "model_state": model.state_dict(),
                    "args": vars(args),
                    "history": history,
                    "best_val_loss": best_val,
                },
                checkpoint_path,
                epoch=epoch,
            )

    (output_dir / "training_history.json").write_text(
        json.dumps(history, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"checkpoint={latest_checkpoint_path}")


if __name__ == "__main__":
    main()
