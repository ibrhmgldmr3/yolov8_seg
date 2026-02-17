"""
Latency / FPS benchmarking — p50/p95/p99 latency with full pipeline timing.
"""

import os
import json
import time
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np
import torch
from rich.console import Console
from rich.table import Table

console = Console()


def benchmark_latency(
    model_path: str,
    imgsz: int = 640,
    n_frames: int = 1000,
    warmup: int = 50,
    device: str = "",
    batch_size: int = 1,
    output_dir: str = "reports/benchmark",
) -> Dict:
    """
    Benchmark model latency with full pipeline (preprocess + inference + postprocess).

    Args:
        model_path: Path to model (.pt, .onnx, .engine)
        imgsz: Input image size
        n_frames: Number of frames to benchmark
        warmup: Number of warmup frames
        device: Device specification
        batch_size: Batch size (typically 1 for edge)
        output_dir: Output directory for report

    Returns:
        Benchmark results dictionary
    """
    os.makedirs(output_dir, exist_ok=True)
    model_ext = Path(model_path).suffix.lower()

    console.print(f"\n[bold cyan]{'='*60}[/bold cyan]")
    console.print(f"[bold cyan]  Benchmark: {Path(model_path).name}[/bold cyan]")
    console.print(f"[bold cyan]  Frames: {n_frames} | Warmup: {warmup}[/bold cyan]")
    console.print(f"[bold cyan]  ImgSz: {imgsz} | Batch: {batch_size}[/bold cyan]")
    console.print(f"[bold cyan]{'='*60}[/bold cyan]\n")

    # Get system info
    system_info = _get_system_info(device)
    console.print(f"[cyan]Device: {system_info.get('device_name', 'unknown')}[/cyan]")

    # Generate dummy input
    dummy_input = np.random.randint(0, 255, (imgsz, imgsz, 3), dtype=np.uint8)

    # Benchmark based on model format
    if model_ext in [".pt", ".pth"]:
        timings = _benchmark_ultralytics(model_path, dummy_input, n_frames, warmup, device)
    elif model_ext == ".onnx":
        timings = _benchmark_onnx(model_path, dummy_input, n_frames, warmup)
    elif model_ext in [".engine", ".trt"]:
        timings = _benchmark_trt(model_path, dummy_input, n_frames, warmup)
    else:
        # Try ultralytics as fallback
        timings = _benchmark_ultralytics(model_path, dummy_input, n_frames, warmup, device)

    # Calculate statistics
    latencies = np.array(timings["total_ms"])
    stats = {
        "model": model_path,
        "format": model_ext,
        "imgsz": imgsz,
        "batch_size": batch_size,
        "n_frames": n_frames,
        "system_info": system_info,
        "timestamp": datetime.now().isoformat(),
        "latency_ms": {
            "mean": float(np.mean(latencies)),
            "std": float(np.std(latencies)),
            "min": float(np.min(latencies)),
            "max": float(np.max(latencies)),
            "p50": float(np.percentile(latencies, 50)),
            "p90": float(np.percentile(latencies, 90)),
            "p95": float(np.percentile(latencies, 95)),
            "p99": float(np.percentile(latencies, 99)),
        },
        "fps": float(1000.0 / np.mean(latencies)),
    }

    # Add per-stage breakdown if available
    for stage in ["preprocess_ms", "inference_ms", "postprocess_ms"]:
        if stage in timings and timings[stage]:
            stage_arr = np.array(timings[stage])
            stats[f"{stage}_stats"] = {
                "mean": float(np.mean(stage_arr)),
                "p50": float(np.percentile(stage_arr, 50)),
                "p95": float(np.percentile(stage_arr, 95)),
            }

    # Print results
    _print_benchmark_table(stats)

    # Save report
    json_path = os.path.join(output_dir, f"benchmark_{Path(model_path).stem}.json")
    with open(json_path, "w") as f:
        json.dump(stats, f, indent=2, default=str)

    console.print(f"\n[green]Benchmark report: {json_path}[/green]")

    return stats


def _benchmark_ultralytics(
    model_path: str, dummy_input: np.ndarray, n_frames: int, warmup: int, device: str
) -> Dict:
    """Benchmark using ultralytics YOLO."""
    from ultralytics import YOLO

    model = YOLO(model_path)

    timings = {"total_ms": [], "preprocess_ms": [], "inference_ms": [], "postprocess_ms": []}

    console.print("[cyan]Running warmup...[/cyan]")
    for _ in range(warmup):
        model.predict(dummy_input, verbose=False, device=device or None)

    console.print("[cyan]Benchmarking...[/cyan]")
    for i in range(n_frames):
        start = time.perf_counter()
        results = model.predict(dummy_input, verbose=False, device=device or None)
        end = time.perf_counter()

        total_ms = (end - start) * 1000
        timings["total_ms"].append(total_ms)

        # Try to extract per-stage timings from results
        if results and hasattr(results[0], "speed"):
            speed = results[0].speed
            if "preprocess" in speed:
                timings["preprocess_ms"].append(speed["preprocess"])
            if "inference" in speed:
                timings["inference_ms"].append(speed["inference"])
            if "postprocess" in speed:
                timings["postprocess_ms"].append(speed["postprocess"])

        if (i + 1) % 100 == 0:
            avg = np.mean(timings["total_ms"][-100:])
            console.print(f"  [{i+1}/{n_frames}] avg: {avg:.1f} ms ({1000/avg:.1f} FPS)")

    return timings


def _benchmark_onnx(
    model_path: str, dummy_input: np.ndarray, n_frames: int, warmup: int
) -> Dict:
    """Benchmark using ONNX Runtime."""
    try:
        import onnxruntime as ort
    except ImportError:
        console.print("[red]onnxruntime not installed[/red]")
        raise

    # Create session
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    sess = ort.InferenceSession(model_path, providers=providers)
    input_name = sess.get_inputs()[0].name
    input_shape = sess.get_inputs()[0].shape

    # Prepare input
    from PIL import Image
    import cv2

    h, w = input_shape[2], input_shape[3]
    img = cv2.resize(dummy_input, (w, h))
    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))
    img = np.expand_dims(img, axis=0)

    timings = {"total_ms": [], "preprocess_ms": [], "inference_ms": [], "postprocess_ms": []}

    console.print("[cyan]Running warmup (ONNX)...[/cyan]")
    for _ in range(warmup):
        sess.run(None, {input_name: img})

    console.print("[cyan]Benchmarking (ONNX)...[/cyan]")
    for i in range(n_frames):
        # Preprocess
        t0 = time.perf_counter()
        input_data = img.copy()
        t1 = time.perf_counter()

        # Inference
        outputs = sess.run(None, {input_name: input_data})
        t2 = time.perf_counter()

        # Postprocess (minimal)
        _ = outputs[0]
        t3 = time.perf_counter()

        timings["preprocess_ms"].append((t1 - t0) * 1000)
        timings["inference_ms"].append((t2 - t1) * 1000)
        timings["postprocess_ms"].append((t3 - t2) * 1000)
        timings["total_ms"].append((t3 - t0) * 1000)

        if (i + 1) % 100 == 0:
            avg = np.mean(timings["total_ms"][-100:])
            console.print(f"  [{i+1}/{n_frames}] avg: {avg:.1f} ms ({1000/avg:.1f} FPS)")

    return timings


def _benchmark_trt(
    model_path: str, dummy_input: np.ndarray, n_frames: int, warmup: int
) -> Dict:
    """Benchmark using TensorRT (through ultralytics)."""
    # TensorRT is best benchmarked through ultralytics which handles the engine loading
    return _benchmark_ultralytics(model_path, dummy_input, n_frames, warmup, "0")


def _get_system_info(device: str) -> Dict:
    """Get system hardware information."""
    import platform
    info = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
    }

    try:
        import psutil
        info["ram_gb"] = round(psutil.virtual_memory().total / (1024**3), 1)
        info["cpu_count"] = psutil.cpu_count()
    except ImportError:
        pass

    if torch.cuda.is_available():
        info["cuda"] = True

        device_idx = 0
        if device:
            if device.isdigit():
                device_idx = int(device)
            elif device.startswith("cuda:"):
                _, _, idx = device.partition(":")
                if idx.isdigit():
                    device_idx = int(idx)

        try:
            props = torch.cuda.get_device_properties(device_idx)
            total_mem = getattr(props, "total_memory", None)
            if total_mem is None:
                total_mem = getattr(props, "total_mem", None)

            info["device_name"] = torch.cuda.get_device_name(device_idx)
            if total_mem is not None:
                info["vram_gb"] = round(total_mem / (1024**3), 1)
            info["cuda_version"] = torch.version.cuda
            info["cuda_device_index"] = device_idx
        except Exception as e:
            info["device_name"] = "CUDA (device query failed)"
            info["cuda_error"] = str(e)
    else:
        info["cuda"] = False
        info["device_name"] = "CPU"

    return info


def _print_benchmark_table(stats: Dict):
    """Print benchmark results as a rich table."""
    table = Table(title="Benchmark Results")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right")

    lat = stats["latency_ms"]
    table.add_row("Model", Path(stats["model"]).name)
    table.add_row("Format", stats["format"])
    table.add_row("Device", stats["system_info"].get("device_name", "?"))
    table.add_row("Image Size", str(stats["imgsz"]))
    table.add_row("Frames", str(stats["n_frames"]))
    table.add_row("", "")
    table.add_row("Mean Latency", f"{lat['mean']:.2f} ms")
    table.add_row("Std", f"{lat['std']:.2f} ms")
    table.add_row("p50 (Median)", f"{lat['p50']:.2f} ms")
    table.add_row("p90", f"{lat['p90']:.2f} ms")
    table.add_row("p95", f"{lat['p95']:.2f} ms")
    table.add_row("p99", f"{lat['p99']:.2f} ms")
    table.add_row("", "")
    table.add_row("[bold]FPS[/bold]", f"[bold]{stats['fps']:.1f}[/bold]")

    console.print(table)

    # Per-stage breakdown
    stages = ["preprocess_ms_stats", "inference_ms_stats", "postprocess_ms_stats"]
    if any(s in stats for s in stages):
        stage_table = Table(title="Per-Stage Breakdown")
        stage_table.add_column("Stage", style="cyan")
        stage_table.add_column("Mean (ms)", justify="right")
        stage_table.add_column("p50 (ms)", justify="right")
        stage_table.add_column("p95 (ms)", justify="right")

        for stage_key in stages:
            if stage_key in stats:
                s = stats[stage_key]
                name = stage_key.replace("_ms_stats", "").replace("_", " ").title()
                stage_table.add_row(
                    name,
                    f"{s['mean']:.2f}",
                    f"{s['p50']:.2f}",
                    f"{s['p95']:.2f}",
                )

        console.print(stage_table)


def compare_benchmarks(
    benchmark_paths: List[str],
    output_dir: str = "reports/benchmark",
) -> Dict:
    """Compare multiple benchmark results."""
    results = []
    for path in benchmark_paths:
        with open(path) as f:
            results.append(json.load(f))

    table = Table(title="Benchmark Comparison")
    table.add_column("Model", style="cyan")
    table.add_column("Format")
    table.add_column("p50 (ms)", justify="right")
    table.add_column("p95 (ms)", justify="right")
    table.add_column("FPS", justify="right")

    for r in results:
        table.add_row(
            Path(r["model"]).stem,
            r["format"],
            f"{r['latency_ms']['p50']:.2f}",
            f"{r['latency_ms']['p95']:.2f}",
            f"{r['fps']:.1f}",
        )

    console.print(table)

    return {"benchmarks": results}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Benchmark YOLOv8 model")
    parser.add_argument("--model", required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--n-frames", type=int, default=1000)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--device", default="")
    parser.add_argument("--output", default="reports/benchmark")
    args = parser.parse_args()

    benchmark_latency(
        model_path=args.model,
        imgsz=args.imgsz,
        n_frames=args.n_frames,
        warmup=args.warmup,
        device=args.device,
        output_dir=args.output,
    )
