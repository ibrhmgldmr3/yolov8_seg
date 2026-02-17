"""
Error analysis — FP/FN gallery, low-IoU detections, and failure categorization.
"""

import os
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml
from ultralytics import YOLO
from rich.console import Console
from rich.progress import track

console = Console()


def generate_error_gallery(
    model_path: str,
    data_yaml: str,
    output_dir: str = "reports/error_analysis",
    split: str = "val",
    conf: float = 0.25,
    iou_threshold: float = 0.5,
    max_examples: int = 100,
    device: str = "",
) -> Dict:
    """
    Generate an error analysis gallery: FP, FN, low-IoU predictions.

    Args:
        model_path: Path to model weights
        data_yaml: Path to data.yaml
        output_dir: Output directory
        split: Dataset split to analyze
        conf: Confidence threshold
        iou_threshold: IoU threshold for matching predictions to ground truth
        max_examples: Maximum number of error examples per category
        device: Device

    Returns:
        Error analysis results dict
    """
    os.makedirs(output_dir, exist_ok=True)
    for subdir in ["false_positives", "false_negatives", "low_iou", "summary"]:
        os.makedirs(os.path.join(output_dir, subdir), exist_ok=True)

    # Load config
    with open(data_yaml) as f:
        config = yaml.safe_load(f)

    base_path = Path(config["path"])
    class_names = config.get("names", [])

    # Find images
    split_key = split if split in config else ("valid" if "valid" in config else split)
    img_dir_rel = config.get(split_key, f"{split}/images")
    img_dir = base_path / img_dir_rel
    lbl_dir = base_path / img_dir_rel.replace("images", "labels")

    if not img_dir.exists():
        console.print(f"[red]Image directory not found: {img_dir}[/red]")
        return {}

    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    image_files = sorted([
        f for f in img_dir.iterdir() if f.suffix.lower() in image_extensions
    ])

    console.print(f"\n[bold cyan]Error Analysis[/bold cyan]")
    console.print(f"  Model: {Path(model_path).name}")
    console.print(f"  Images: {len(image_files)} ({split})")
    console.print(f"  Conf: {conf} | IoU threshold: {iou_threshold}")

    # Load model
    model = YOLO(model_path)

    # Analyze each image
    analysis = {
        "false_positives": [],
        "false_negatives": [],
        "low_iou": [],
        "per_class_errors": {},
        "error_categories": {
            "small_object": 0,
            "occluded": 0,
            "similar_class": 0,
            "background_confusion": 0,
            "other": 0,
        },
    }

    fp_count = 0
    fn_count = 0
    low_iou_count = 0

    for img_file in track(image_files, description="Analyzing..."):
        # Get ground truth
        label_file = lbl_dir / (img_file.stem + ".txt")
        gt_boxes = _load_labels(label_file) if label_file.exists() else []

        # Get predictions
        results = model.predict(str(img_file), conf=conf, verbose=False, device=device or None)
        pred_boxes = _extract_predictions(results[0]) if results else []

        # Match predictions to GT
        matches, fps, fns, low_ious = _match_boxes(
            pred_boxes, gt_boxes, iou_threshold
        )

        # Save FP examples
        if fps and fp_count < max_examples:
            for fp in fps:
                img = cv2.imread(str(img_file))
                img_annotated = _draw_error(img, fp, "FP", class_names)
                save_path = os.path.join(
                    output_dir, "false_positives", f"fp_{fp_count:04d}_{img_file.stem}.jpg"
                )
                cv2.imwrite(save_path, img_annotated)
                analysis["false_positives"].append({
                    "image": img_file.name,
                    "class": class_names[fp["class"]] if fp["class"] < len(class_names) else str(fp["class"]),
                    "confidence": fp.get("conf", 0),
                    "bbox_area": fp.get("area", 0),
                })
                fp_count += 1

        # Save FN examples
        if fns and fn_count < max_examples:
            for fn in fns:
                img = cv2.imread(str(img_file))
                img_annotated = _draw_error(img, fn, "FN", class_names)
                save_path = os.path.join(
                    output_dir, "false_negatives", f"fn_{fn_count:04d}_{img_file.stem}.jpg"
                )
                cv2.imwrite(save_path, img_annotated)
                analysis["false_negatives"].append({
                    "image": img_file.name,
                    "class": class_names[fn["class"]] if fn["class"] < len(class_names) else str(fn["class"]),
                    "bbox_area": fn.get("area", 0),
                })
                fn_count += 1

        # Save low-IoU examples
        if low_ious and low_iou_count < max_examples:
            for li in low_ious:
                img = cv2.imread(str(img_file))
                img_annotated = _draw_low_iou(img, li, class_names)
                save_path = os.path.join(
                    output_dir, "low_iou", f"liou_{low_iou_count:04d}_{img_file.stem}.jpg"
                )
                cv2.imwrite(save_path, img_annotated)
                analysis["low_iou"].append({
                    "image": img_file.name,
                    "class": class_names[li["gt"]["class"]] if li["gt"]["class"] < len(class_names) else str(li["gt"]["class"]),
                    "iou": li["iou"],
                })
                low_iou_count += 1

        # Per-class error tracking
        for fp in fps:
            cls = str(fp["class"])
            if cls not in analysis["per_class_errors"]:
                analysis["per_class_errors"][cls] = {"fp": 0, "fn": 0}
            analysis["per_class_errors"][cls]["fp"] += 1

        for fn in fns:
            cls = str(fn["class"])
            if cls not in analysis["per_class_errors"]:
                analysis["per_class_errors"][cls] = {"fp": 0, "fn": 0}
            analysis["per_class_errors"][cls]["fn"] += 1

    # Summary
    summary = {
        "total_false_positives": len(analysis["false_positives"]),
        "total_false_negatives": len(analysis["false_negatives"]),
        "total_low_iou": len(analysis["low_iou"]),
        "per_class_errors": analysis["per_class_errors"],
    }

    # Print summary
    console.print(f"\n[bold]Error Analysis Summary[/bold]")
    console.print(f"  False Positives: {summary['total_false_positives']}")
    console.print(f"  False Negatives: {summary['total_false_negatives']}")
    console.print(f"  Low-IoU: {summary['total_low_iou']}")

    # Save summary
    summary_path = os.path.join(output_dir, "error_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)

    # Generate markdown report
    md_report = _generate_error_report(summary, class_names, output_dir)
    md_path = os.path.join(output_dir, "error_report.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_report)

    console.print(f"\n[green]Error gallery: {output_dir}[/green]")
    console.print(f"[green]Error report: {md_path}[/green]")

    return summary


def _load_labels(label_file: Path) -> List[Dict]:
    """Load YOLO format labels."""
    boxes = []
    with open(label_file) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                cls = int(parts[0])
                x, y, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
                boxes.append({
                    "class": cls,
                    "bbox": [x, y, w, h],  # normalized xywh
                    "area": w * h,
                })
    return boxes


def _extract_predictions(result) -> List[Dict]:
    """Extract prediction boxes from YOLO results."""
    preds = []
    if result.boxes is not None:
        for box in result.boxes:
            xyxy = box.xyxyn[0].cpu().numpy()
            x1, y1, x2, y2 = xyxy
            preds.append({
                "class": int(box.cls[0].cpu()),
                "conf": float(box.conf[0].cpu()),
                "bbox": [
                    (x1 + x2) / 2, (y1 + y2) / 2,
                    x2 - x1, y2 - y1
                ],
                "xyxy": [float(x1), float(y1), float(x2), float(y2)],
                "area": float((x2 - x1) * (y2 - y1)),
            })
    return preds


def _match_boxes(
    preds: List[Dict], gts: List[Dict], iou_threshold: float
) -> Tuple[List, List, List, List]:
    """Match predictions to GT boxes and identify FP/FN/low-IoU."""
    matches = []
    fps = []
    low_ious = []

    gt_matched = [False] * len(gts)

    for pred in preds:
        best_iou = 0
        best_gt_idx = -1

        for j, gt in enumerate(gts):
            if gt_matched[j]:
                continue
            iou = _compute_iou(pred["bbox"], gt["bbox"])
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = j

        if best_iou >= iou_threshold and best_gt_idx >= 0:
            gt_matched[best_gt_idx] = True
            matches.append({"pred": pred, "gt": gts[best_gt_idx], "iou": best_iou})
        elif best_iou > 0.1 and best_gt_idx >= 0:
            # Low IoU match
            low_ious.append({"pred": pred, "gt": gts[best_gt_idx], "iou": best_iou})
            gt_matched[best_gt_idx] = True
        else:
            fps.append(pred)

    # Unmatched GT = false negatives
    fns = [gts[i] for i in range(len(gts)) if not gt_matched[i]]

    return matches, fps, fns, low_ious


def _compute_iou(box1: List[float], box2: List[float]) -> float:
    """Compute IoU between two normalized xywh boxes."""
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2

    # Convert to xyxy
    ax1, ay1, ax2, ay2 = x1 - w1/2, y1 - h1/2, x1 + w1/2, y1 + h1/2
    bx1, by1, bx2, by2 = x2 - w2/2, y2 - h2/2, x2 + w2/2, y2 + h2/2

    # Intersection
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area1 = w1 * h1
    area2 = w2 * h2
    union = area1 + area2 - inter

    return inter / (union + 1e-6)


def _draw_error(img: np.ndarray, box: Dict, error_type: str, class_names: list) -> np.ndarray:
    """Draw an error annotation on an image."""
    h, w = img.shape[:2]
    bbox = box["bbox"]
    x1 = int((bbox[0] - bbox[2]/2) * w)
    y1 = int((bbox[1] - bbox[3]/2) * h)
    x2 = int((bbox[0] + bbox[2]/2) * w)
    y2 = int((bbox[1] + bbox[3]/2) * h)

    color = (0, 0, 255) if error_type == "FP" else (255, 0, 0)  # Red for FP, Blue for FN
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

    cls = box["class"]
    cls_name = class_names[cls] if cls < len(class_names) else str(cls)
    label = f"{error_type}: {cls_name}"
    if "conf" in box:
        label += f" ({box['conf']:.2f})"

    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    cv2.rectangle(img, (x1, y1 - th - 10), (x1 + tw, y1), color, -1)
    cv2.putText(img, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

    return img


def _draw_low_iou(img: np.ndarray, match: Dict, class_names: list) -> np.ndarray:
    """Draw a low-IoU match with both GT and prediction."""
    h, w = img.shape[:2]

    # Draw GT (green)
    gt = match["gt"]["bbox"]
    gx1 = int((gt[0] - gt[2]/2) * w)
    gy1 = int((gt[1] - gt[3]/2) * h)
    gx2 = int((gt[0] + gt[2]/2) * w)
    gy2 = int((gt[1] + gt[3]/2) * h)
    cv2.rectangle(img, (gx1, gy1), (gx2, gy2), (0, 255, 0), 2)
    cv2.putText(img, "GT", (gx1, gy1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    # Draw prediction (orange)
    pred = match["pred"]["bbox"]
    px1 = int((pred[0] - pred[2]/2) * w)
    py1 = int((pred[1] - pred[3]/2) * h)
    px2 = int((pred[0] + pred[2]/2) * w)
    py2 = int((pred[1] + pred[3]/2) * h)
    cv2.rectangle(img, (px1, py1), (px2, py2), (0, 165, 255), 2)
    cv2.putText(
        img, f"Pred IoU={match['iou']:.2f}",
        (px1, py1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1
    )

    return img


def _generate_error_report(summary: Dict, class_names: list, output_dir: str) -> str:
    """Generate a markdown error report."""
    lines = [
        "# Error Analysis Report",
        "",
        "## Summary",
        "",
        f"- **False Positives:** {summary['total_false_positives']}",
        f"- **False Negatives:** {summary['total_false_negatives']}",
        f"- **Low-IoU Detections:** {summary['total_low_iou']}",
        "",
    ]

    if summary.get("per_class_errors"):
        lines.extend([
            "## Per-Class Errors",
            "",
            "| Class | FP | FN |",
            "|-------|----|----|",
        ])
        for cls_id, errors in sorted(summary["per_class_errors"].items()):
            cls_name = class_names[int(cls_id)] if int(cls_id) < len(class_names) else cls_id
            lines.append(f"| {cls_name} | {errors['fp']} | {errors['fn']} |")

    lines.extend([
        "",
        "## Error Galleries",
        "",
        f"- False Positives: `{output_dir}/false_positives/`",
        f"- False Negatives: `{output_dir}/false_negatives/`",
        f"- Low-IoU: `{output_dir}/low_iou/`",
        "",
    ])

    return "\n".join(lines)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Error analysis for YOLOv8")
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--max-examples", type=int, default=100)
    parser.add_argument("--output", default="reports/error_analysis")
    parser.add_argument("--device", default="")
    args = parser.parse_args()

    generate_error_gallery(
        model_path=args.model,
        data_yaml=args.data,
        output_dir=args.output,
        split=args.split,
        conf=args.conf,
        iou_threshold=args.iou,
        max_examples=args.max_examples,
        device=args.device,
    )
