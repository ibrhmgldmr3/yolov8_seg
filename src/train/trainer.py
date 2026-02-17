"""
Unified training module for YOLOv8 detection and segmentation.
"""

import os
import uuid
import subprocess
from pathlib import Path
from datetime import datetime
from typing import Dict, Optional

import yaml
import torch
from ultralytics import YOLO
from rich.console import Console

from .experiment import ExperimentTracker

console = Console()


def train(
    config_path: str,
    overrides: Dict = None,
    experiment_name: str = None,
    dataset_version: str = None,
) -> Dict:
    """
    Train a YOLOv8 model using a YAML config file.

    Args:
        config_path: Path to training config YAML
        overrides: Dict of override params (e.g., {"epochs": 5})
        experiment_name: Custom experiment name (auto-generated if None)
        dataset_version: Dataset version tag for tracking

    Returns:
        Dictionary with training results and paths
    """
    # Load config
    with open(config_path) as f:
        config = yaml.safe_load(f)

    # Apply overrides
    if overrides:
        config.update(overrides)

    # Normalize device and fallback safely when CUDA is unavailable.
    if "device" in config:
        config["device"] = _resolve_device(config["device"])

    # Extract model and training params
    model_name = config.pop("model", "yolov8s.pt")
    task = config.pop("task", "detect")
    data = config.get("data", "datasets/v1/data.yaml")

    # Generate run ID
    run_id = experiment_name or f"{task}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"

    console.print(f"\n[bold cyan]{'='*60}[/bold cyan]")
    console.print(f"[bold cyan]  Training: {model_name} ({task})[/bold cyan]")
    console.print(f"[bold cyan]  Run ID: {run_id}[/bold cyan]")
    console.print(f"[bold cyan]{'='*60}[/bold cyan]\n")

    # Log config
    console.print("[cyan]Configuration:[/cyan]")
    for key, value in sorted(config.items()):
        console.print(f"  {key}: {value}")

    # Initialize experiment tracker
    tracker = ExperimentTracker(
        run_id=run_id,
        config=config,
        model_name=model_name,
        task=task,
        dataset_version=dataset_version or _detect_dataset_version(data),
    )

    # Load model
    console.print(f"\n[cyan]Loading model: {model_name}[/cyan]")
    model = YOLO(model_name)

    # Extract YOLO train params from config
    train_params = _extract_train_params(config)

    # Train
    console.print(f"[cyan]Starting training...[/cyan]\n")
    try:
        results = model.train(**train_params)

        # Resolve actual save directory from trainer (more reliable than config params)
        save_dir = Path(model.trainer.save_dir) if hasattr(model, "trainer") and hasattr(model.trainer, "save_dir") else None
        if save_dir is None:
            # Fallback to config-based path construction
            save_dir = Path(train_params.get("project", "outputs")) / train_params.get("name", "run")

        # Collect results
        result_dict = {
            "run_id": run_id,
            "model": model_name,
            "task": task,
            "status": "completed",
            "weights_dir": str(save_dir / "weights"),
            "best_weights": str(save_dir / "weights" / "best.pt"),
            "last_weights": str(save_dir / "weights" / "last.pt"),
            "results_dir": str(save_dir),
        }

        # Extract metrics from results
        if hasattr(results, "results_dict"):
            result_dict["metrics"] = results.results_dict
        elif hasattr(results, "box"):
            result_dict["metrics"] = {
                "mAP50": getattr(results.box, "map50", None),
                "mAP50-95": getattr(results.box, "map", None),
                "precision": getattr(results.box, "mp", None),
                "recall": getattr(results.box, "mr", None),
            }

        if task == "segment" and hasattr(results, "seg"):
            result_dict["seg_metrics"] = {
                "mask_mAP50": getattr(results.seg, "map50", None),
                "mask_mAP50-95": getattr(results.seg, "map", None),
            }

        # Log to tracker
        tracker.log_results(result_dict)
        tracker.save()

        console.print(f"\n[bold green]Training completed![/bold green]")
        console.print(f"  Best weights: {result_dict['best_weights']}")

        if "metrics" in result_dict and result_dict["metrics"]:
            console.print(f"  mAP@0.5:0.95 = {result_dict['metrics'].get('mAP50-95', 'N/A')}")

        return result_dict

    except Exception as e:
        tracker.log_error(str(e))
        tracker.save()
        console.print(f"[red]✗ Training failed: {e}[/red]")
        raise


def train_from_dict(params: Dict) -> Dict:
    """
    Train directly from a parameter dictionary (used by HPO).

    Args:
        params: Dict with all training parameters including 'model' and 'task'

    Returns:
        Training results dict
    """
    model_name = params.pop("model", "yolov8s.pt")
    task = params.pop("task", "detect")
    run_id = params.pop("run_id", f"{task}_{uuid.uuid4().hex[:8]}")
    if "device" in params:
        params["device"] = _resolve_device(params["device"])

    model = YOLO(model_name)
    train_params = _extract_train_params(params)

    results = model.train(**train_params)

    result_dict = {
        "run_id": run_id,
        "model": model_name,
        "task": task,
        "status": "completed",
    }

    if hasattr(results, "results_dict"):
        result_dict["metrics"] = results.results_dict

    return result_dict


def _extract_train_params(config: Dict) -> Dict:
    """Extract valid YOLO training parameters from config dict."""
    valid_params = {
        "data", "epochs", "imgsz", "batch", "optimizer",
        "lr0", "lrf", "momentum", "weight_decay",
        "warmup_epochs", "warmup_momentum",
        "seed", "augment", "mosaic", "mixup",
        "hsv_h", "hsv_s", "hsv_v",
        "translate", "scale", "fliplr", "flipud",
        "project", "name", "exist_ok",
        "patience", "save_period",
        "device", "workers", "cos_lr", "close_mosaic",
        "cls", "box", "dfl",
        "overlap_mask", "mask_ratio",
        "verbose", "val", "plots",
    }

    return {k: v for k, v in config.items() if k in valid_params}


def _is_cuda_request(device) -> bool:
    """Return True if the device value implies CUDA/GPU usage."""
    if isinstance(device, int):
        return True
    if not isinstance(device, str):
        return False
    value = device.strip().lower()
    if value in {"cuda", "gpu"} or value.startswith("cuda:"):
        return True
    return value.replace(",", "").isdigit()


def _resolve_device(device):
    """
    Resolve device string for ultralytics and fallback to CPU if CUDA is unavailable.
    """
    if device is None:
        return device

    if isinstance(device, str):
        value = device.strip()
        if value == "":
            return device
        lowered = value.lower()
        if lowered == "cpu":
            return "cpu"
        if lowered in {"cuda", "gpu"}:
            if torch.cuda.is_available():
                return 0
            console.print("[yellow]CUDA requested but unavailable, falling back to CPU.[/yellow]")
            return "cpu"

    if _is_cuda_request(device) and not torch.cuda.is_available():
        console.print("[yellow]CUDA device requested but unavailable, falling back to CPU.[/yellow]")
        return "cpu"

    return device


def _detect_dataset_version(data_yaml: str) -> str:
    """Try to detect dataset version from path."""
    parts = Path(data_yaml).parts
    for i, part in enumerate(parts):
        if part == "datasets" and i + 1 < len(parts):
            return parts[i + 1]
    return "unknown"


def _get_git_commit() -> Optional[str]:
    """Get current git commit hash."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:
        pass
    return None


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train YOLOv8 model")
    parser.add_argument("--config", required=True, help="Path to training config YAML")
    parser.add_argument("--epochs", type=int, help="Override epochs")
    parser.add_argument("--imgsz", type=int, help="Override image size")
    parser.add_argument("--batch", type=int, help="Override batch size")
    parser.add_argument("--name", help="Experiment name")
    parser.add_argument("--dataset-version", help="Dataset version tag")
    args = parser.parse_args()

    overrides = {}
    if args.epochs:
        overrides["epochs"] = args.epochs
    if args.imgsz:
        overrides["imgsz"] = args.imgsz
    if args.batch:
        overrides["batch"] = args.batch

    train(
        config_path=args.config,
        overrides=overrides or None,
        experiment_name=args.name,
        dataset_version=args.dataset_version,
    )
