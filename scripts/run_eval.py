"""Evaluation entry point — wrapper around src.eval.metrics."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.eval.metrics import evaluate_model
from src.eval.error_analysis import generate_error_gallery
import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate YOLOv8 model")
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--output", default="reports/evaluation")
    parser.add_argument("--device", default="")
    parser.add_argument("--error-analysis", action="store_true", help="Run error analysis too")
    args = parser.parse_args()

    evaluate_model(
        model_path=args.model,
        data_yaml=args.data,
        split=args.split,
        imgsz=args.imgsz,
        output_dir=args.output,
        device=args.device,
    )

    if args.error_analysis:
        generate_error_gallery(
            model_path=args.model,
            data_yaml=args.data,
            split=args.split,
            output_dir=args.output + "/error_analysis",
            device=args.device,
        )
