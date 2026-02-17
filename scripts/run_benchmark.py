"""Benchmark entry point — latency/FPS benchmarking."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.eval.benchmark import benchmark_latency, compare_benchmarks
import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark YOLOv8 model")
    parser.add_argument("--model", required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--n-frames", type=int, default=1000)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--device", default="")
    parser.add_argument("--output", default="reports/benchmark")
    parser.add_argument("--compare", nargs="*", help="Compare with other benchmark JSON files")
    args = parser.parse_args()

    result = benchmark_latency(
        model_path=args.model,
        imgsz=args.imgsz,
        n_frames=args.n_frames,
        warmup=args.warmup,
        device=args.device,
        output_dir=args.output,
    )

    if args.compare:
        compare_benchmarks(args.compare, args.output)
