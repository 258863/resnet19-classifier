# resnet19-classifier

`resnet19-classifier` is a small Python package for local image classification workflows built around a ResNet-19 model. It supports three things out of the box:

- training from a `torchvision.datasets.ImageFolder` dataset,
- running inference on an image or a directory,
- exporting trained checkpoints to ONNX.

The package keeps the workflow simple and does not include the older CIFAR experiment scripts or TensorRT tooling from the source workspace.

It is tested here with Python 3.10.

## Install

```bash
pip install -e .
```

Optional ONNX validation extras:

```bash
pip install -e .[onnx]
```

## Dataset layout

Your data directory should follow `ImageFolder` layout:

```text
data/
  cat/
    001.jpg
    002.jpg
  dog/
    001.jpg
```

## Commands

### Train

```bash
python -m resnet19_classifier train \
  --data-dir data \
  --output-dir runs/demo \
  --epochs 120 \
  --batch-size 64 \
  --use-bcn
```

Outputs:

- `runs/demo/best.pth`
- `runs/demo/summary.json`

### Infer

```bash
python -m resnet19_classifier infer \
  --checkpoint runs/demo/best.pth \
  --input testdata \
  --topk 3 \
  --output-csv runs/demo/preds.csv
```

### Export ONNX

```bash
python -m resnet19_classifier export-onnx \
  --checkpoint runs/demo/best.pth \
  --output runs/demo/model.onnx
```

This command also writes a JSON sidecar with class mapping and normalization metadata.

## Checkpoint precision

Training can save checkpoints as:

- `fp32`
- `fp16`
- `fp8`

Inference and export automatically restore saved floating tensors back to `fp32` before loading the model.

## Notes

- `--amp` only enables mixed precision on CUDA.
- ONNX validation is skipped automatically if `onnx` or `onnxruntime` is not installed.
- This project is aimed at local image-folder classification rather than benchmark-heavy deployment workflows.
