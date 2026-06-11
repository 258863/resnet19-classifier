from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch


@dataclass
class CheckpointBundle:
    state_dict: dict[str, Any]
    class_to_idx: dict[str, int] | None
    args: dict[str, Any]
    best_val_acc: float | str | None
    save_precision: str
    fp8_scale_factors: dict[str, torch.Tensor] | None


def _normalize_state_dict_precision(bundle: CheckpointBundle) -> dict[str, Any]:
    state_dict = bundle.state_dict
    if bundle.save_precision == "fp16":
        return {
            key: value.to(torch.float32) if torch.is_tensor(value) and value.is_floating_point() else value
            for key, value in state_dict.items()
        }
    if bundle.save_precision == "fp8":
        scale_factors = bundle.fp8_scale_factors or {}
        restored = {}
        for key, value in state_dict.items():
            if key in scale_factors:
                restored[key] = value.to(torch.float32) * scale_factors[key]
            elif torch.is_tensor(value) and value.is_floating_point():
                restored[key] = value.to(torch.float32)
            else:
                restored[key] = value
        return restored
    return state_dict


def load_checkpoint(path: Path) -> CheckpointBundle:
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        bundle = CheckpointBundle(
            state_dict=checkpoint["model_state_dict"],
            class_to_idx=checkpoint.get("class_to_idx"),
            args=checkpoint.get("args", {}),
            best_val_acc=checkpoint.get("best_val_acc"),
            save_precision=checkpoint.get("save_precision", "fp32"),
            fp8_scale_factors=checkpoint.get("fp8_scale_factors"),
        )
    else:
        bundle = CheckpointBundle(
            state_dict=checkpoint,
            class_to_idx=None,
            args={},
            best_val_acc=None,
            save_precision="fp32",
            fp8_scale_factors=None,
        )

    bundle.state_dict = _normalize_state_dict_precision(bundle)
    return bundle


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    class_to_idx: dict[str, int],
    args: dict[str, Any],
    best_val_acc: float,
    save_precision: str = "fp32",
) -> None:
    state_dict = model.state_dict()
    fp8_scale_factors = None

    if save_precision == "fp16":
        state_dict = {
            key: value.to(torch.float16) if value.is_floating_point() else value
            for key, value in state_dict.items()
        }
    elif save_precision == "fp8":
        fp8_scale_factors = {}
        fp8_max = torch.finfo(torch.float8_e4m3fn).max
        quantized = {}
        for key, value in state_dict.items():
            if value.is_floating_point():
                abs_max = value.abs().max().clamp(min=1e-12)
                scale = abs_max / fp8_max
                fp8_scale_factors[key] = scale
                quantized[key] = (value / scale).to(torch.float8_e4m3fn)
            else:
                quantized[key] = value
        state_dict = quantized

    payload = {
        "model_state_dict": state_dict,
        "class_to_idx": class_to_idx,
        "args": args,
        "best_val_acc": best_val_acc,
        "save_precision": save_precision,
        "fp8_scale_factors": fp8_scale_factors,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)

