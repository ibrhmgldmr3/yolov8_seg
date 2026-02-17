"""
ONNX export and validation for YOLOv8 models.
"""

import os
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from ultralytics import YOLO
from rich.console import Console

console = Console()


def export_onnx(
    model_path: str,
    imgsz: int = 640,
    simplify: bool = True,
    dynamic: bool = False,
    half: bool = False,
    output_dir: str = "exports",
) -> str:
    """
    Export YOLOv8 model to ONNX format.

    Args:
        model_path: Path to .pt model weights
        imgsz: Input image size
        simplify: Simplify ONNX graph
        dynamic: Enable dynamic batch size
        half: FP16 export
        output_dir: Output directory

    Returns:
        Path to exported .onnx file
    """
    os.makedirs(output_dir, exist_ok=True)

    console.print(f"\n[bold cyan]ONNX Export[/bold cyan]")
    console.print(f"  Model: {model_path}")
    console.print(f"  ImgSz: {imgsz} | Simplify: {simplify} | Dynamic: {dynamic} | FP16: {half}")

    model = YOLO(model_path)
    onnx_path = model.export(
        format="onnx",
        imgsz=imgsz,
        simplify=simplify,
        dynamic=dynamic,
        half=half,
    )

    # Move to output dir
    onnx_file = Path(onnx_path)
    dest = Path(output_dir) / onnx_file.name
    if str(onnx_file.resolve()) != str(dest.resolve()):
        import shutil
        shutil.copy2(onnx_file, dest)
        onnx_path = str(dest)

    # Get file size
    size_mb = os.path.getsize(onnx_path) / (1024 * 1024)

    console.print(f"\n[green]ONNX exported: {onnx_path} ({size_mb:.1f} MB)[/green]")

    return onnx_path


def validate_onnx(
    onnx_path: str,
    pt_path: str,
    data_yaml: str,
    imgsz: int = 640,
    split: str = "val",
    device: str = "",
) -> Dict:
    """
    Validate ONNX model by comparing mAP against original PyTorch model.

    Args:
        onnx_path: Path to .onnx model
        pt_path: Path to original .pt model
        data_yaml: Data config
        imgsz: Image size
        split: Validation split
        device: Device

    Returns:
        Validation results with mAP comparison
    """
    console.print(f"\n[bold cyan]ONNX Validation[/bold cyan]")

    # Validate PyTorch model
    console.print("[cyan]Evaluating PyTorch model...[/cyan]")
    pt_model = YOLO(pt_path)
    pt_results = pt_model.val(data=data_yaml, split=split, imgsz=imgsz, device=device, verbose=False)
    pt_map = pt_results.box.map if hasattr(pt_results, "box") else 0

    # Validate ONNX model
    console.print("[cyan]Evaluating ONNX model...[/cyan]")
    onnx_model = YOLO(onnx_path)
    onnx_results = onnx_model.val(data=data_yaml, split=split, imgsz=imgsz, verbose=False)
    onnx_map = onnx_results.box.map if hasattr(onnx_results, "box") else 0

    # Compare
    delta = onnx_map - pt_map
    validation = {
        "pt_model": pt_path,
        "onnx_model": onnx_path,
        "pt_mAP50-95": float(pt_map),
        "onnx_mAP50-95": float(onnx_map),
        "mAP_delta": float(delta),
        "acceptable": abs(delta) < 0.01,  # <1% drop is acceptable
    }

    if validation["acceptable"]:
        console.print(f"[green]ONNX validation passed! mAP delta: {delta:.4f}[/green]")
    else:
        console.print(f"[yellow]ONNX validation: mAP drop = {delta:.4f}[/yellow]")

    console.print(f"  PT mAP@0.5:0.95:   {pt_map:.4f}")
    console.print(f"  ONNX mAP@0.5:0.95: {onnx_map:.4f}")

    return validation


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="ONNX export/validate")
    sub = parser.add_subparsers(dest="action")

    exp = sub.add_parser("export")
    exp.add_argument("--model", required=True)
    exp.add_argument("--imgsz", type=int, default=640)
    exp.add_argument("--simplify", action="store_true", default=True)
    exp.add_argument("--dynamic", action="store_true")
    exp.add_argument("--half", action="store_true")
    exp.add_argument("--output", default="exports")

    val = sub.add_parser("validate")
    val.add_argument("--onnx", required=True)
    val.add_argument("--pt", required=True)
    val.add_argument("--data", required=True)
    val.add_argument("--imgsz", type=int, default=640)

    args = parser.parse_args()
    if args.action == "export":
        export_onnx(args.model, args.imgsz, args.simplify, args.dynamic, args.half, args.output)
    elif args.action == "validate":
        validate_onnx(args.onnx, args.pt, args.data, args.imgsz)
