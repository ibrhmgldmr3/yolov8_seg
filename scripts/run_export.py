"""Export entry point — ONNX / TensorRT export."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export YOLOv8 model")
    parser.add_argument("--model", required=True)
    parser.add_argument("--format", choices=["onnx", "tensorrt"], default="onnx")
    parser.add_argument("--precision", choices=["fp16", "fp32", "int8"], default="fp16")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--output", default="exports")
    parser.add_argument("--data", help="data.yaml (required for INT8)")
    parser.add_argument("--calib-samples", type=int, default=300)
    args = parser.parse_args()

    if args.format == "onnx":
        from src.export.onnx_export import export_onnx
        export_onnx(args.model, args.imgsz, output_dir=args.output)
    elif args.format == "tensorrt":
        if args.precision == "int8":
            from src.export.quantize import export_int8
            if not args.data:
                print("ERROR: --data required for INT8 export")
                sys.exit(1)
            export_int8(args.model, args.data, args.imgsz, output_dir=args.output, calib_samples=args.calib_samples)
        else:
            from src.export.trt_export import export_tensorrt
            export_tensorrt(args.model, args.imgsz, args.precision, output_dir=args.output)
