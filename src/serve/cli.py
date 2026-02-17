"""
CLI inference tool — single image, directory, or video inference.
"""

import os
import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from ultralytics import YOLO
from rich.console import Console

console = Console()


def run_inference(
    model_path: str,
    source: str,
    conf: float = 0.25,
    iou: float = 0.45,
    imgsz: int = 640,
    output_dir: str = "outputs/inference",
    device: str = "",
    save: bool = True,
    show: bool = False,
    classes: list = None,
) -> dict:
    """
    Run inference on image, directory, or video.

    Args:
        model_path: Path to model weights
        source: Image path, directory path, or video path
        conf: Confidence threshold
        iou: IoU threshold for NMS
        imgsz: Input image size
        output_dir: Where to save results
        device: Device
        save: Save annotated outputs
        show: Display results (requires display)
        classes: List of class indices to filter

    Returns:
        Inference summary dict
    """
    os.makedirs(output_dir, exist_ok=True)

    console.print(f"\n[bold cyan]CLI Inference[/bold cyan]")
    console.print(f"  Model: {model_path}")
    console.print(f"  Source: {source}")
    console.print(f"  Conf: {conf} | IoU: {iou} | ImgSz: {imgsz}")

    model = YOLO(model_path)

    # Run prediction
    results = model.predict(
        source=source,
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        device=device or None,
        save=save,
        show=show,
        classes=classes,
        project=output_dir,
        name="predict",
        exist_ok=True,
    )

    # Summary
    total_detections = 0
    total_images = 0
    all_classes = set()
    total_time = 0

    for r in results:
        total_images += 1
        if r.boxes is not None:
            total_detections += len(r.boxes)
            for cls in r.boxes.cls:
                all_classes.add(int(cls.cpu()))
        if hasattr(r, "speed"):
            total_time += sum(r.speed.values())

    summary = {
        "model": model_path,
        "source": source,
        "total_images": total_images,
        "total_detections": total_detections,
        "unique_classes": len(all_classes),
        "classes_detected": sorted(list(all_classes)),
        "avg_time_ms": total_time / total_images if total_images > 0 else 0,
    }

    console.print(f"\n[green]Processed {total_images} images[/green]")
    console.print(f"  Total detections: {total_detections}")
    console.print(f"  Unique classes: {len(all_classes)}")
    if save:
        console.print(f"  Saved to: {output_dir}/predict/")

    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="YOLOv8 CLI Inference")
    parser.add_argument("--model", required=True, help="Model weights path")
    parser.add_argument("--source", required=True, help="Image/dir/video path")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--output", default="outputs/inference")
    parser.add_argument("--device", default="")
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--classes", nargs="+", type=int, default=None)
    args = parser.parse_args()

    run_inference(
        model_path=args.model,
        source=args.source,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        output_dir=args.output,
        device=args.device,
        save=not args.no_save,
        show=args.show,
        classes=args.classes,
    )
