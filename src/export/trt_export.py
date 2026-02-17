"""
TensorRT export for YOLOv8 — FP16 and INT8 engine generation.
"""

import os
from pathlib import Path
from typing import Dict, Optional

from ultralytics import YOLO
from rich.console import Console

console = Console()


def export_tensorrt(
    model_path: str,
    imgsz: int = 640,
    precision: str = "fp16",
    workspace: int = 4,
    output_dir: str = "exports",
    device: int = 0,
) -> str:
    """
    Export YOLOv8 model to TensorRT engine.

    Args:
        model_path: Path to .pt model weights
        imgsz: Input image size
        precision: 'fp16' or 'fp32' (for INT8 use export_int8 in quantize.py)
        workspace: TensorRT workspace size in GB
        output_dir: Output directory
        device: GPU device ID

    Returns:
        Path to exported .engine file
    """
    os.makedirs(output_dir, exist_ok=True)

    console.print(f"\n[bold cyan]TensorRT Export[/bold cyan]")
    console.print(f"  Model: {model_path}")
    console.print(f"  Precision: {precision.upper()}")
    console.print(f"  ImgSz: {imgsz} | Workspace: {workspace}GB")

    model = YOLO(model_path)

    half = precision.lower() == "fp16"

    engine_path = model.export(
        format="engine",
        imgsz=imgsz,
        half=half,
        device=device,
        workspace=workspace,
    )

    # Move to output dir
    engine_file = Path(engine_path)
    dest = Path(output_dir) / engine_file.name
    if str(engine_file.resolve()) != str(dest.resolve()):
        import shutil
        shutil.copy2(engine_file, dest)
        engine_path = str(dest)

    size_mb = os.path.getsize(engine_path) / (1024 * 1024)
    console.print(f"\n[green]TensorRT engine: {engine_path} ({size_mb:.1f} MB)[/green]")

    return engine_path


def validate_tensorrt(
    engine_path: str,
    pt_path: str,
    data_yaml: str,
    imgsz: int = 640,
    split: str = "val",
) -> Dict:
    """
    Validate TensorRT engine against PyTorch model.

    Args:
        engine_path: Path to .engine file
        pt_path: Path to original .pt model
        data_yaml: Data config
        imgsz: Image size
        split: Validation split

    Returns:
        Validation results with mAP comparison
    """
    console.print(f"\n[bold cyan]TensorRT Validation[/bold cyan]")

    # PT baseline
    console.print("[cyan]Evaluating PyTorch model...[/cyan]")
    pt_model = YOLO(pt_path)
    pt_results = pt_model.val(data=data_yaml, split=split, imgsz=imgsz, verbose=False)
    pt_map = pt_results.box.map if hasattr(pt_results, "box") else 0

    # TRT
    console.print("[cyan]Evaluating TensorRT engine...[/cyan]")
    trt_model = YOLO(engine_path)
    trt_results = trt_model.val(data=data_yaml, split=split, imgsz=imgsz, verbose=False)
    trt_map = trt_results.box.map if hasattr(trt_results, "box") else 0

    delta = trt_map - pt_map
    validation = {
        "pt_model": pt_path,
        "trt_engine": engine_path,
        "pt_mAP50-95": float(pt_map),
        "trt_mAP50-95": float(trt_map),
        "mAP_delta": float(delta),
        "acceptable": abs(delta) < 0.02,
    }

    status = "[green]Passed" if validation["acceptable"] else "[yellow]Degraded"
    console.print(f"{status} — mAP delta: {delta:.4f}[/]")

    return validation


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="TensorRT export")
    sub = parser.add_subparsers(dest="action")

    exp = sub.add_parser("export")
    exp.add_argument("--model", required=True)
    exp.add_argument("--imgsz", type=int, default=640)
    exp.add_argument("--precision", default="fp16", choices=["fp16", "fp32"])
    exp.add_argument("--workspace", type=int, default=4)
    exp.add_argument("--output", default="exports")

    val = sub.add_parser("validate")
    val.add_argument("--engine", required=True)
    val.add_argument("--pt", required=True)
    val.add_argument("--data", required=True)

    args = parser.parse_args()
    if args.action == "export":
        export_tensorrt(args.model, args.imgsz, args.precision, args.workspace, args.output)
    elif args.action == "validate":
        validate_tensorrt(args.engine, args.pt, args.data)
