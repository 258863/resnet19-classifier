from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .checkpoint import load_checkpoint
from .model import resnet19_cnn


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Export a ResNet-19 checkpoint to ONNX.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--opset-version", type=int, default=17)
    parser.add_argument("--skip-validation", action="store_true")
    return parser.parse_args(argv)


def build_model(bundle, image_size_override=None):
    if bundle.class_to_idx is None:
        raise ValueError("Checkpoint has no class mapping, cannot infer num_classes for export.")

    num_classes = len(bundle.class_to_idx)
    use_bcn = bool(bundle.args.get("use_bcn", False))
    image_size = image_size_override or int(bundle.args.get("image_size", 128))
    idx_to_class = {value: key for key, value in bundle.class_to_idx.items()}

    model = resnet19_cnn(num_classes=num_classes, use_bcn=use_bcn)
    model.load_state_dict(bundle.state_dict, strict=True)
    model.eval()
    return model, image_size, idx_to_class


def validate_onnx(onnx_path: Path, model: torch.nn.Module, image_size: int):
    import numpy as np
    import onnx
    import onnxruntime as ort

    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)
    session = ort.InferenceSession(str(onnx_path))
    input_array = np.random.randn(1, 3, image_size, image_size).astype(np.float32)
    ort_out = session.run(None, {"images": input_array})[0]
    with torch.no_grad():
        pt_out = model(torch.from_numpy(input_array)).numpy()
    return float(np.max(np.abs(ort_out - pt_out)))


def main(argv=None):
    args = parse_args(argv)
    bundle = load_checkpoint(args.checkpoint)
    model, image_size, idx_to_class = build_model(bundle, args.image_size)

    dummy = torch.randn(1, 3, image_size, image_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        str(args.output),
        input_names=["images"],
        output_names=["logits"],
        dynamic_axes={"images": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=args.opset_version,
    )
    print(f"ONNX exported: {args.output}")

    meta = {
        "num_classes": len(bundle.class_to_idx),
        "class_to_idx": bundle.class_to_idx,
        "idx_to_class": idx_to_class,
        "image_size": image_size,
        "use_bcn": bool(bundle.args.get("use_bcn", False)),
        "best_val_acc": bundle.best_val_acc,
        "normalize_mean": [0.5, 0.5, 0.5],
        "normalize_std": [0.25, 0.25, 0.25],
    }
    meta_path = args.output.with_suffix(".json")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Metadata saved: {meta_path}")

    if args.skip_validation:
        return

    try:
        max_diff = validate_onnx(args.output, model, image_size)
        print(f"ORT vs PyTorch max diff: {max_diff:.6f}")
        if max_diff < 1e-4:
            print("Numerical consistency: PASS")
        else:
            print("Numerical consistency: WARN")
    except ImportError:
        print("onnx or onnxruntime not installed, skipping validation.")


if __name__ == "__main__":
    main()

