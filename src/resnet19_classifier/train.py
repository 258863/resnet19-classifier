from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.cuda import amp
from torch.utils.data import DataLoader

from .checkpoint import save_checkpoint
from .data import build_datasets
from .model import resnet19_cnn


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train ResNet-19 on an ImageFolder dataset.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/resnet19"))
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-2)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--optimizer", choices=["SGD", "Adam", "AdamW"], default="AdamW")
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=2035)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--use-bcn", action="store_true")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--save-precision", choices=["fp32", "fp16", "fp8"], default="fp32")
    return parser.parse_args(argv)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def compute_accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    preds = torch.argmax(logits, dim=1)
    return (preds == targets).float().mean().item() * 100.0


def train_one_epoch(model, loader, criterion, optimizer, device, scaler=None):
    model.train()
    total_loss = 0.0
    total_acc = 0.0
    steps = 0

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        use_amp = scaler is not None

        if use_amp:
            with amp.autocast():
                logits = model(images)
                loss = criterion(logits, targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

        total_loss += loss.item()
        total_acc += compute_accuracy(logits.detach(), targets)
        steps += 1

    return total_loss / max(steps, 1), total_acc / max(steps, 1)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_acc = 0.0
    steps = 0

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, targets)
        total_loss += loss.item()
        total_acc += compute_accuracy(logits, targets)
        steps += 1

    return total_loss / max(steps, 1), total_acc / max(steps, 1)


def build_optimizer(args, model):
    if args.optimizer == "SGD":
        return torch.optim.SGD(
            model.parameters(),
            lr=args.learning_rate,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
        )
    if args.optimizer == "Adam":
        return torch.optim.Adam(
            model.parameters(),
            lr=args.learning_rate,
            weight_decay=args.weight_decay,
        )
    return torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )


def main(argv=None):
    args = parse_args(argv)
    if not args.data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {args.data_dir}")
    if not 0.0 < args.val_ratio < 1.0:
        raise ValueError("--val-ratio must be between 0 and 1.")

    set_seed(args.seed)
    device = get_device()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_ds, val_ds, class_to_idx, samples = build_datasets(
        args.data_dir, args.image_size, args.val_ratio, args.seed
    )
    idx_to_class = {value: key for key, value in class_to_idx.items()}
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    train_counter = Counter(samples[i][1] for i in train_ds.indices)
    val_counter = Counter(samples[i][1] for i in val_ds.indices)
    print(f"Device: {device}")
    print(f"Classes: {class_to_idx}")
    print(f"Train size: {len(train_ds)}, Val size: {len(val_ds)}")
    print("Train dist:", {idx_to_class[k]: v for k, v in sorted(train_counter.items())})
    print("Val dist:", {idx_to_class[k]: v for k, v in sorted(val_counter.items())})

    model = resnet19_cnn(num_classes=len(class_to_idx), use_bcn=args.use_bcn).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = build_optimizer(args, model)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = amp.GradScaler() if args.amp and device.type == "cuda" else None

    best_val_acc = -1.0
    best_ckpt_path = args.output_dir / "best.pth"
    history = []

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, scaler)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()
        lr = optimizer.param_groups[0]["lr"]
        metrics = {
            "epoch": epoch,
            "lr": lr,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
        }
        history.append(metrics)
        print(
            f"Epoch [{epoch:03d}/{args.epochs}] "
            f"lr={lr:.3e} train_loss={train_loss:.4f} train_acc={train_acc:.2f}% "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.2f}%"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(
                path=best_ckpt_path,
                model=model,
                class_to_idx=class_to_idx,
                args=vars(args),
                best_val_acc=best_val_acc,
                save_precision=args.save_precision,
            )

    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "best_val_acc": best_val_acc,
                "class_to_idx": class_to_idx,
                "history": history,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Best val acc: {best_val_acc:.2f}%")
    print(f"Saved best checkpoint: {best_ckpt_path}")
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()

