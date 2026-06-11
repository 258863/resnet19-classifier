from pathlib import Path

import torch

from resnet19_classifier.checkpoint import load_checkpoint, save_checkpoint
from resnet19_classifier.model import resnet19_cnn


def test_fp16_checkpoint_roundtrip(tmp_path: Path):
    model = resnet19_cnn(num_classes=3, use_bcn=False)
    checkpoint_path = tmp_path / "best.pth"
    save_checkpoint(
        path=checkpoint_path,
        model=model,
        class_to_idx={"a": 0, "b": 1, "c": 2},
        args={"image_size": 128},
        best_val_acc=88.5,
        save_precision="fp16",
    )

    bundle = load_checkpoint(checkpoint_path)
    assert bundle.class_to_idx == {"a": 0, "b": 1, "c": 2}
    assert bundle.save_precision == "fp16"
    assert all(
        not value.is_floating_point() or value.dtype == torch.float32
        for value in bundle.state_dict.values()
        if torch.is_tensor(value)
    )

