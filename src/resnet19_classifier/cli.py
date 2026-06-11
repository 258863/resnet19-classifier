from __future__ import annotations

import argparse
import sys

from . import __version__
from .export import main as export_main
from .infer import main as infer_main
from .train import main as train_main


def build_parser():
    parser = argparse.ArgumentParser(
        prog="resnet19-classifier",
        description="ResNet-19 image classifier toolkit.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", metavar="{train,infer,export-onnx}")
    subparsers.add_parser("train", help="Train on an ImageFolder dataset.")
    subparsers.add_parser("infer", help="Run inference from a checkpoint.")
    subparsers.add_parser("export-onnx", help="Export a checkpoint to ONNX.")
    return parser


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv:
        command = argv[0]
        remaining = argv[1:]
        if command == "train":
            train_main(remaining)
            return
        if command == "infer":
            infer_main(remaining)
            return
        if command == "export-onnx":
            export_main(remaining)
            return

    build_parser().print_help()


if __name__ == "__main__":
    main()
