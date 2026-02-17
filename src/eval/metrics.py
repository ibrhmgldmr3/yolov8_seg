"""
Offline evaluation metrics — mAP, per-class AP, size breakdown, markdown report.
"""

import os
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional

import yaml
import numpy as np
from ultralytics import YOLO
from rich.console import Console
from rich.table import Table

console = Console()


def evaluate_model(
    model_path: str,
    data_yaml: str,
    split: str = "test",
    imgsz: int = 640,
    conf: float = 0.001,
    iou: float = 0.6,
    output_dir: str = "reports/evaluation",
    device: str = "",
) -> Dict:
    """
    Evaluate a YOLOv8 model and generate a detailed metrics report.

    Args:
        model_path: Path to model weights (.pt, .onnx, .engine)
        data_yaml: Path to data.yaml
        split: Dataset split to evaluate on ('val' or 'test')
        imgsz: Image size for evaluation
        conf: Confidence threshold
        iou: IoU threshold for NMS
        output_dir: Directory to save report
        device: Device ('', 'cpu', '0', etc.)

    Returns:
        Evaluation results dictionary
    """
    os.makedirs(output_dir, exist_ok=True)

    console.print(f"\n[bold cyan]{'='*60}[/bold cyan]")
    console.print(f"[bold cyan]  Evaluation: {Path(model_path).name}[/bold cyan]")
    console.print(f"[bold cyan]  Split: {split} | ImgSz: {imgsz}[/bold cyan]")
    console.print(f"[bold cyan]{'='*60}[/bold cyan]\n")

    # Load model
    model = YOLO(model_path)

    # Run validation
    results = model.val(
        data=data_yaml,
        split=split,
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        device=device,
        plots=True,
        save_json=True,
    )

    # Extract metrics
    report = _extract_metrics(results, model_path, data_yaml, split)

    # Load class names
    with open(data_yaml) as f:
        data_config = yaml.safe_load(f)
    class_names = data_config.get("names", [])
    report["class_names"] = class_names

    # Per-class breakdown
    if hasattr(results, "box") and hasattr(results.box, "ap_class_index"):
        per_class = _extract_per_class_metrics(results, class_names)
        report["per_class"] = per_class

    # Print results table
    _print_results_table(report, class_names)

    # Generate markdown report
    md_report = _generate_markdown_report(report)
    md_path = os.path.join(output_dir, "evaluation_report.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_report)

    # Save JSON report
    json_path = os.path.join(output_dir, "evaluation_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)

    console.print(f"\n[green]Evaluation report: {md_path}[/green]")
    console.print(f"[green]JSON results: {json_path}[/green]")

    return report


def _extract_metrics(results, model_path: str, data_yaml: str, split: str) -> Dict:
    """Extract metrics from YOLO validation results."""
    report = {
        "model": model_path,
        "data": data_yaml,
        "split": split,
        "timestamp": datetime.now().isoformat(),
        "detection": {},
        "segmentation": {},
    }

    # Detection metrics
    if hasattr(results, "box"):
        box = results.box
        report["detection"] = {
            "mAP50": float(box.map50) if hasattr(box, "map50") else None,
            "mAP50-95": float(box.map) if hasattr(box, "map") else None,
            "precision": float(box.mp) if hasattr(box, "mp") else None,
            "recall": float(box.mr) if hasattr(box, "mr") else None,
        }

    # Segmentation metrics
    if hasattr(results, "seg"):
        seg = results.seg
        report["segmentation"] = {
            "mask_mAP50": float(seg.map50) if hasattr(seg, "map50") else None,
            "mask_mAP50-95": float(seg.map) if hasattr(seg, "map") else None,
            "mask_precision": float(seg.mp) if hasattr(seg, "mp") else None,
            "mask_recall": float(seg.mr) if hasattr(seg, "mr") else None,
        }

    # Speed metrics
    if hasattr(results, "speed"):
        report["speed"] = results.speed

    return report


def _extract_per_class_metrics(results, class_names: list) -> List[Dict]:
    """Extract per-class AP metrics."""
    per_class = []
    box = results.box

    if hasattr(box, "ap50") and hasattr(box, "ap"):
        ap50 = box.ap50
        ap = box.ap

        for i in range(len(ap50)):
            cls_name = class_names[i] if i < len(class_names) else f"class_{i}"
            per_class.append({
                "class_id": i,
                "class_name": cls_name,
                "AP50": float(ap50[i]) if i < len(ap50) else None,
                "AP50-95": float(np.mean(ap[i])) if i < len(ap) else None,
            })

    return per_class


def _print_results_table(report: Dict, class_names: list):
    """Print evaluation results in a rich table."""
    # Overall metrics
    det = report.get("detection", {})
    seg = report.get("segmentation", {})

    table = Table(title="Overall Metrics")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right")

    if det.get("mAP50") is not None:
        table.add_row("Det mAP@0.5", f"{det['mAP50']:.4f}")
    if det.get("mAP50-95") is not None:
        table.add_row("Det mAP@0.5:0.95", f"{det['mAP50-95']:.4f}")
    if det.get("precision") is not None:
        table.add_row("Det Precision", f"{det['precision']:.4f}")
    if det.get("recall") is not None:
        table.add_row("Det Recall", f"{det['recall']:.4f}")

    if seg.get("mask_mAP50") is not None:
        table.add_row("Seg mask mAP@0.5", f"{seg['mask_mAP50']:.4f}")
    if seg.get("mask_mAP50-95") is not None:
        table.add_row("Seg mask mAP@0.5:0.95", f"{seg['mask_mAP50-95']:.4f}")

    console.print(table)

    # Per-class metrics
    if report.get("per_class"):
        cls_table = Table(title="Per-Class AP")
        cls_table.add_column("Class", style="cyan")
        cls_table.add_column("AP@0.5", justify="right")
        cls_table.add_column("AP@0.5:0.95", justify="right")

        for cls in report["per_class"]:
            ap50 = f"{cls['AP50']:.4f}" if cls.get("AP50") is not None else "N/A"
            ap = f"{cls['AP50-95']:.4f}" if cls.get("AP50-95") is not None else "N/A"
            cls_table.add_row(cls["class_name"], ap50, ap)

        console.print(cls_table)


def _generate_markdown_report(report: Dict) -> str:
    """Generate a markdown evaluation report."""
    lines = [
        "# Model Evaluation Report",
        "",
        f"**Model:** `{report['model']}`",
        f"**Data:** `{report['data']}`",
        f"**Split:** {report['split']}",
        f"**Date:** {report['timestamp'][:19]}",
        "",
        "## Detection Metrics",
        "",
        "| Metric | Value |",
        "|--------|-------|",
    ]

    det = report.get("detection", {})
    for key, val in det.items():
        if val is not None:
            lines.append(f"| {key} | {val:.4f} |")

    seg = report.get("segmentation", {})
    if any(v is not None for v in seg.values()):
        lines.extend([
            "",
            "## Segmentation Metrics",
            "",
            "| Metric | Value |",
            "|--------|-------|",
        ])
        for key, val in seg.items():
            if val is not None:
                lines.append(f"| {key} | {val:.4f} |")

    if report.get("per_class"):
        lines.extend([
            "",
            "## Per-Class AP",
            "",
            "| Class | AP@0.5 | AP@0.5:0.95 |",
            "|-------|--------|-------------|",
        ])
        for cls in report["per_class"]:
            ap50 = f"{cls['AP50']:.4f}" if cls.get("AP50") is not None else "N/A"
            ap = f"{cls['AP50-95']:.4f}" if cls.get("AP50-95") is not None else "N/A"
            lines.append(f"| {cls['class_name']} | {ap50} | {ap} |")

    if report.get("speed"):
        lines.extend([
            "",
            "## Speed",
            "",
            "| Stage | Time (ms) |",
            "|-------|-----------|",
        ])
        for stage, t in report["speed"].items():
            lines.append(f"| {stage} | {t:.1f} |")

    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate YOLOv8 model")
    parser.add_argument("--model", required=True, help="Model weights path")
    parser.add_argument("--data", required=True, help="data.yaml path")
    parser.add_argument("--split", default="test")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--output", default="reports/evaluation")
    parser.add_argument("--device", default="")
    args = parser.parse_args()

    evaluate_model(
        model_path=args.model,
        data_yaml=args.data,
        split=args.split,
        imgsz=args.imgsz,
        output_dir=args.output,
        device=args.device,
    )
