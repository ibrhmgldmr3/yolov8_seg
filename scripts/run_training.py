"""Train entry point — wrapper around src.train.trainer."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.train.trainer import train
import argparse

if __name__ == "__main__":
    default_config = "configs/train_central.yaml"
    parser = argparse.ArgumentParser(description="Train YOLOv8 model")
    parser.add_argument(
        "--config",
        default=default_config,
        help=f"Training config YAML (default: {default_config})",
    )
    parser.add_argument("--epochs", type=int, help="Override epochs")
    parser.add_argument("--imgsz", type=int, help="Override image size")
    parser.add_argument("--batch", type=int, help="Override batch size")
    parser.add_argument("--device", help="Override device (cpu, 0, 0,1, cuda)")
    parser.add_argument("--name", help="Experiment name")
    parser.add_argument("--dataset-version", help="Dataset version tag")
    args = parser.parse_args()

    overrides = {}
    if args.epochs: overrides["epochs"] = args.epochs
    if args.imgsz: overrides["imgsz"] = args.imgsz
    if args.batch: overrides["batch"] = args.batch
    if args.device is not None: overrides["device"] = args.device

    train(
        config_path=args.config,
        overrides=overrides or None,
        experiment_name=args.name,
        dataset_version=args.dataset_version,
    )
