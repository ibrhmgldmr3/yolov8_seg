"""
INT8 quantization — calibration dataset preparation and INT8 TensorRT export.
"""

import os
import random
import shutil
from pathlib import Path
from typing import Dict, List

import yaml
from ultralytics import YOLO
from rich.console import Console

console = Console()


def prepare_calibration_set(
    data_yaml: str,
    n_samples: int = 300,
    output_dir: str = "data/calibration",
    seed: int = 42,
) -> str:
    """
    Prepare a calibration dataset for INT8 quantization.

    Selects a representative subset of training images that covers
    the domain distribution.

    Args:
        data_yaml: Path to data.yaml
        n_samples: Number of calibration images
        output_dir: Output directory for calibration images
        seed: Random seed

    Returns:
        Path to calibration directory
    """
    with open(data_yaml) as f:
        config = yaml.safe_load(f)

    base_path = Path(config["path"])
    train_img_dir = base_path / config.get("train", "train/images")

    if not train_img_dir.exists():
        raise FileNotFoundError(f"Training images not found: {train_img_dir}")

    # Collect all training images
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    all_images = sorted([
        f for f in train_img_dir.iterdir() if f.suffix.lower() in image_extensions
    ])

    # Sample
    random.seed(seed)
    n_samples = min(n_samples, len(all_images))
    selected = random.sample(all_images, n_samples)

    # Copy to calibration dir
    os.makedirs(output_dir, exist_ok=True)
    for img in selected:
        shutil.copy2(img, os.path.join(output_dir, img.name))

    console.print(f"[green]Calibration set: {n_samples} images in {output_dir}[/green]")

    return output_dir


def export_int8(
    model_path: str,
    data_yaml: str,
    imgsz: int = 640,
    workspace: int = 4,
    output_dir: str = "exports",
    calib_samples: int = 300,
) -> str:
    """
    Export YOLOv8 model to INT8 TensorRT engine.

    Args:
        model_path: Path to .pt model
        data_yaml: Path to data.yaml (used for calibration)
        imgsz: Input image size
        workspace: TensorRT workspace in GB
        output_dir: Output directory
        calib_samples: Number of calibration samples

    Returns:
        Path to INT8 .engine file
    """
    os.makedirs(output_dir, exist_ok=True)

    console.print(f"\n[bold cyan]INT8 Quantization Export[/bold cyan]")
    console.print(f"  Model: {model_path}")
    console.print(f"  Calibration samples: {calib_samples}")

    # Prepare calibration data
    calib_dir = prepare_calibration_set(
        data_yaml=data_yaml,
        n_samples=calib_samples,
        output_dir=os.path.join(output_dir, "calibration"),
    )

    # Export with INT8
    model = YOLO(model_path)
    engine_path = model.export(
        format="engine",
        imgsz=imgsz,
        half=False,  # INT8: not half, use int8 flag
        int8=True,
        data=data_yaml,
        workspace=workspace,
    )

    # Move to output dir
    engine_file = Path(engine_path)
    dest = Path(output_dir) / f"{engine_file.stem}_int8{engine_file.suffix}"
    if str(engine_file.resolve()) != str(dest.resolve()):
        shutil.copy2(engine_file, dest)
        engine_path = str(dest)

    size_mb = os.path.getsize(engine_path) / (1024 * 1024)
    console.print(f"\n[green]INT8 engine: {engine_path} ({size_mb:.1f} MB)[/green]")

    return engine_path


def validate_int8(
    int8_path: str,
    pt_path: str,
    data_yaml: str,
    imgsz: int = 640,
    split: str = "val",
) -> Dict:
    """
    Validate INT8 model mAP per class to detect severe degradation.

    Args:
        int8_path: INT8 engine path
        pt_path: Original PT model path
        data_yaml: Data config
        imgsz: Image size
        split: Validation split

    Returns:
        Per-class mAP comparison
    """
    console.print(f"\n[bold cyan]INT8 Validation[/bold cyan]")

    # Load class names
    with open(data_yaml) as f:
        config = yaml.safe_load(f)
    class_names = config.get("names", [])

    # PT baseline
    pt_model = YOLO(pt_path)
    pt_results = pt_model.val(data=data_yaml, split=split, imgsz=imgsz, verbose=False)

    # INT8
    int8_model = YOLO(int8_path)
    int8_results = int8_model.val(data=data_yaml, split=split, imgsz=imgsz, verbose=False)

    # Overall
    pt_map = pt_results.box.map
    int8_map = int8_results.box.map
    overall_delta = int8_map - pt_map

    console.print(f"  Overall mAP: PT={pt_map:.4f} INT8={int8_map:.4f} delta={overall_delta:.4f}")

    # Per-class comparison
    per_class = []
    if hasattr(pt_results.box, "ap50") and hasattr(int8_results.box, "ap50"):
        for i in range(len(class_names)):
            pt_ap = float(pt_results.box.ap50[i]) if i < len(pt_results.box.ap50) else 0
            int8_ap = float(int8_results.box.ap50[i]) if i < len(int8_results.box.ap50) else 0
            delta = int8_ap - pt_ap
            per_class.append({
                "class": class_names[i] if i < len(class_names) else f"class_{i}",
                "pt_ap50": pt_ap,
                "int8_ap50": int8_ap,
                "delta": delta,
                "severe": delta < -0.05,
            })
            status = "[red]WARNING" if delta < -0.05 else "[green]OK"
            console.print(
                f"  {status} {class_names[i] if i < len(class_names) else i}: "
                f"PT={pt_ap:.3f} INT8={int8_ap:.3f} ({delta:+.3f})[/]"
            )

    return {
        "overall_pt_map": float(pt_map),
        "overall_int8_map": float(int8_map),
        "overall_delta": float(overall_delta),
        "per_class": per_class,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action")

    cal = sub.add_parser("calibrate")
    cal.add_argument("--data", required=True)
    cal.add_argument("--samples", type=int, default=300)
    cal.add_argument("--output", default="data/calibration")

    exp = sub.add_parser("export")
    exp.add_argument("--model", required=True)
    exp.add_argument("--data", required=True)
    exp.add_argument("--imgsz", type=int, default=640)
    exp.add_argument("--output", default="exports")

    val = sub.add_parser("validate")
    val.add_argument("--int8", required=True)
    val.add_argument("--pt", required=True)
    val.add_argument("--data", required=True)

    args = parser.parse_args()
    if args.action == "calibrate":
        prepare_calibration_set(args.data, args.samples, args.output)
    elif args.action == "export":
        export_int8(args.model, args.data, args.imgsz, output_dir=args.output)
    elif args.action == "validate":
        validate_int8(getattr(args, "int8"), args.pt, args.data)
