from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Subset
from torchvision import datasets, transforms


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def build_train_transform(image_size: int):
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.25, 0.25, 0.25)),
        ]
    )


def build_eval_transform(image_size: int):
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.25, 0.25, 0.25)),
        ]
    )


def build_datasets(data_dir: Path, image_size: int, val_ratio: float, seed: int):
    if len(datasets.ImageFolder(data_dir)) < 2:
        raise ValueError("Need at least 2 images in the dataset.")

    full_train = datasets.ImageFolder(data_dir, transform=build_train_transform(image_size))
    full_eval = datasets.ImageFolder(data_dir, transform=build_eval_transform(image_size))

    indices = list(range(len(full_train)))
    rng = np.random.default_rng(seed)
    rng.shuffle(indices)
    split = int(len(indices) * (1 - val_ratio))
    split = max(1, min(split, len(indices) - 1))
    train_indices = indices[:split]
    val_indices = indices[split:]

    return (
        Subset(full_train, train_indices),
        Subset(full_eval, val_indices),
        full_train.class_to_idx,
        full_train.samples,
    )


def collect_images(input_path: Path):
    if input_path.is_file():
        if input_path.suffix.lower() not in IMAGE_EXTS:
            raise ValueError(f"Unsupported file type: {input_path.suffix}")
        return [input_path]
    if not input_path.is_dir():
        raise FileNotFoundError(f"Input path not found: {input_path}")
    images = [path for path in input_path.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTS]
    if not images:
        raise ValueError(f"No image files found under: {input_path}")
    return sorted(images)


def load_image_tensor(path: Path, transform):
    image = Image.open(path).convert("RGB")
    return transform(image)

