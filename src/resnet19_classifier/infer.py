from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch
from torchvision import transforms

from .checkpoint import load_checkpoint
from .data import build_eval_transform, collect_images, load_image_tensor
from .model import resnet19_cnn


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run inference with a ResNet-19 checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument("--num-classes", type=int, default=None)
    parser.add_argument("--use-bcn", action="store_true")
    parser.add_argument("--output-csv", type=Path, default=None)
    return parser.parse_args(argv)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_model_and_classes(bundle, args):
    if bundle.class_to_idx is not None:
        num_classes = len(bundle.class_to_idx)
        idx_to_class = {idx: cls_name for cls_name, idx in bundle.class_to_idx.items()}
    else:
        if args.num_classes is None:
            raise ValueError("Checkpoint has no class mapping. Please provide --num-classes.")
        num_classes = args.num_classes
        idx_to_class = {i: str(i) for i in range(num_classes)}

    use_bcn = bool(bundle.args.get("use_bcn", args.use_bcn))
    model = resnet19_cnn(num_classes=num_classes, use_bcn=use_bcn)
    model.load_state_dict(bundle.state_dict, strict=True)
    return model, idx_to_class


@torch.no_grad()
def run_inference(model, image_paths, transform, idx_to_class, device, batch_size, topk):
    model.eval()
    topk = max(1, min(topk, len(idx_to_class)))
    results = []

    for index in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[index : index + batch_size]
        batch = torch.stack([load_image_tensor(path, transform) for path in batch_paths]).to(device)
        logits = model(batch)
        probs = torch.softmax(logits, dim=1)
        top_probs, top_indices = torch.topk(probs, k=topk, dim=1)
        for row, img_path in enumerate(batch_paths):
            predictions = []
            for rank in range(topk):
                class_idx = int(top_indices[row, rank].item())
                predictions.append((idx_to_class.get(class_idx, str(class_idx)), float(top_probs[row, rank].item())))
            results.append((img_path, predictions))
    return results


def print_results(results):
    for img_path, preds in results:
        pred_text = " | ".join(f"{name}:{prob:.4f}" for name, prob in preds)
        print(f"{img_path}\t{pred_text}")


def write_csv(csv_path: Path, results):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image_path", "rank", "class_name", "probability"])
        for img_path, preds in results:
            for rank, (name, prob) in enumerate(preds, start=1):
                writer.writerow([str(img_path), rank, name, f"{prob:.6f}"])


def main(argv=None):
    args = parse_args(argv)
    bundle = load_checkpoint(args.checkpoint)
    if args.image_size == 128 and "image_size" in bundle.args:
        args.image_size = int(bundle.args["image_size"])

    device = get_device()
    model, idx_to_class = resolve_model_and_classes(bundle, args)
    model.to(device)

    transform = build_eval_transform(args.image_size)
    image_paths = collect_images(args.input)
    results = run_inference(
        model=model,
        image_paths=image_paths,
        transform=transform,
        idx_to_class=idx_to_class,
        device=device,
        batch_size=args.batch_size,
        topk=args.topk,
    )
    print_results(results)

    if args.output_csv is not None:
        write_csv(args.output_csv, results)
        print(f"Saved CSV: {args.output_csv}")


if __name__ == "__main__":
    main()

