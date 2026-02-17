"""
Full pipeline orchestrator — runs all phases sequentially with quality gates.
"""

import os
import sys
import json
import argparse
from pathlib import Path

from rich.console import Console
from rich.panel import Panel

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

console = Console()
DEFAULT_TRAIN_CONFIG = "configs/train_central.yaml"


def _resolve_data_yaml(data_arg: str | None) -> str | None:
    """Resolve --data argument to a data.yaml path if a directory was provided."""
    if not data_arg:
        return data_arg
    path = Path(data_arg)
    if path.is_dir():
        candidate = path / "data.yaml"
        if candidate.exists():
            return str(candidate)
    return data_arg


def run_pipeline(args):
    """Run the specified pipeline phase."""
    phase = args.phase

    if phase == "download":
        _run_download(args)
    elif phase == "data_quality":
        _run_data_quality(args)
    elif phase == "train":
        _run_training(args)
    elif phase == "hpo":
        _run_hpo(args)
    elif phase == "evaluate":
        _run_evaluation(args)
    elif phase == "export":
        _run_export(args)
    elif phase == "benchmark":
        _run_benchmark(args)
    elif phase == "serve":
        _run_serve(args)
    elif phase == "full":
        _run_full_pipeline(args)
    else:
        console.print(f"[red]Unknown phase: {phase}[/red]")
        sys.exit(1)


def _run_download(args):
    """Phase 1: Download dataset."""
    from src.data.download import download_from_roboflow, import_local_dataset

    if hasattr(args, "api_key") and args.api_key:
        download_from_roboflow(
            api_key=args.api_key,
            workspace=args.workspace,
            project=args.project,
            version=getattr(args, "version", 1),
            fmt=getattr(args, "format", "yolov8"),
            dataset_version_tag=getattr(args, "tag", "v1"),
        )
    elif hasattr(args, "local_dir") and args.local_dir:
        import_local_dataset(
            source_dir=args.local_dir,
            dataset_version_tag=getattr(args, "tag", "v1"),
        )
    else:
        console.print("[yellow]Specify --api-key or --local-dir[/yellow]")


def _run_data_quality(args):
    """Phase 1: Data quality check."""
    from src.data.quality import run_quality_check

    data_yaml = _resolve_data_yaml(args.data)
    run_quality_check(
        data_yaml=data_yaml,
        output_dir=args.output or "reports/data_quality",
    )


def _run_training(args):
    """Phase 2: Train model."""
    from src.train.trainer import train

    config_path = args.config or DEFAULT_TRAIN_CONFIG
    overrides = {}
    if hasattr(args, "epochs") and args.epochs:
        overrides["epochs"] = args.epochs
    if hasattr(args, "imgsz") and args.imgsz:
        overrides["imgsz"] = args.imgsz
    if hasattr(args, "batch") and args.batch:
        overrides["batch"] = args.batch
    if hasattr(args, "device") and args.device:
        overrides["device"] = args.device
    if hasattr(args, "workers") and args.workers is not None:
        overrides["workers"] = args.workers

    train(
        config_path=config_path,
        overrides=overrides or None,
        experiment_name=getattr(args, "name", None),
        dataset_version=getattr(args, "dataset_version", None),
    )


def _run_hpo(args):
    """Phase 3: Hyperparameter optimization."""
    from src.hpo.optimize import run_hpo

    run_hpo(
        config_path=args.config,
        task=getattr(args, "task", "detect"),
        output_dir=args.output or "outputs/hpo",
    )


def _run_evaluation(args):
    """Phase 4: Evaluate model."""
    from src.eval.metrics import evaluate_model

    data_yaml = _resolve_data_yaml(args.data)
    evaluate_model(
        model_path=args.model,
        data_yaml=data_yaml,
        split=getattr(args, "split", "test"),
        output_dir=args.output or "reports/evaluation",
        device=getattr(args, "device", ""),
    )


def _run_export(args):
    """Phase 5: Export model."""
    fmt = getattr(args, "format", "onnx")
    data_yaml = _resolve_data_yaml(args.data)

    if fmt == "onnx":
        from src.export.onnx_export import export_onnx
        export_onnx(
            model_path=args.model,
            imgsz=getattr(args, "imgsz", 640),
            output_dir=args.output or "exports",
        )
    elif fmt == "tensorrt":
        precision = getattr(args, "precision", "fp16")
        if precision == "int8":
            from src.export.quantize import export_int8
            export_int8(
                model_path=args.model,
                data_yaml=data_yaml,
                imgsz=getattr(args, "imgsz", 640),
                output_dir=args.output or "exports",
            )
        else:
            from src.export.trt_export import export_tensorrt
            export_tensorrt(
                model_path=args.model,
                imgsz=getattr(args, "imgsz", 640),
                precision=precision,
                output_dir=args.output or "exports",
            )


def _run_benchmark(args):
    """Phase 5: Benchmark model."""
    from src.eval.benchmark import benchmark_latency

    benchmark_latency(
        model_path=args.model,
        imgsz=getattr(args, "imgsz", 640),
        n_frames=getattr(args, "n_frames", 1000),
        device=getattr(args, "device", ""),
        output_dir=args.output or "reports/benchmark",
    )


def _run_serve(args):
    """Phase 6: Start inference server."""
    from src.serve.api import run_server

    run_server(
        model_path=args.model,
        host=getattr(args, "host", "0.0.0.0"),
        port=getattr(args, "port", 8000),
    )


def _find_existing_weights(config_path: str, overrides: dict = None) -> str | None:
    """Check if a previously trained best.pt exists for the given config."""
    import yaml as _yaml
    with open(config_path) as f:
        cfg = _yaml.safe_load(f)
    if overrides:
        cfg.update(overrides)
    project = cfg.get("project", "outputs")
    name = cfg.get("name", "run")
    best_pt = Path(project) / name / "weights" / "best.pt"
    if best_pt.exists():
        return str(best_pt)
    return None


def _run_full_pipeline(args):
    """Run full pipeline with quality gates."""
    console.print(Panel("[bold cyan]Full Pipeline Execution[/bold cyan]", expand=False))
    config_path = args.config or DEFAULT_TRAIN_CONFIG
    data_yaml = _resolve_data_yaml(args.data)
    retrain = getattr(args, "retrain", False)

    # Quality gate thresholds
    min_map = getattr(args, "min_map", 0.3)
    min_fps = getattr(args, "min_fps", 15)

    # Phase 1: Data quality
    console.print("\n[bold]Phase 1: Data Quality[/bold]")
    _run_data_quality(args)

    # Phase 2: Training
    console.print("\n[bold]Phase 2: Training[/bold]")
    overrides = {}
    if hasattr(args, "epochs") and args.epochs:
        overrides["epochs"] = args.epochs
    if hasattr(args, "imgsz") and args.imgsz:
        overrides["imgsz"] = args.imgsz
    if hasattr(args, "batch") and args.batch:
        overrides["batch"] = args.batch
    if hasattr(args, "device") and args.device:
        overrides["device"] = args.device
    if hasattr(args, "workers") and args.workers is not None:
        overrides["workers"] = args.workers

    existing_weights = _find_existing_weights(config_path, overrides or None)

    if existing_weights and not retrain:
        console.print(f"[green] Önceden eğitilmiş model bulundu: {existing_weights}[/green]")
        console.print("[yellow]  Yeniden eğitmek için --retrain bayrağını kullanın.[/yellow]")
        result = {
            "best_weights": existing_weights,
            "status": "skipped",
        }
    else:
        if retrain and existing_weights:
            console.print(f"[yellow]⟳ --retrain belirtildi, model yeniden eğitiliyor...[/yellow]")
        from src.train.trainer import train
        result = train(
            config_path=config_path,
            overrides=overrides or None,
            experiment_name=getattr(args, "name", None),
            dataset_version=getattr(args, "dataset_version", None),
        )

    # Quality gate: mAP check (only when training actually ran)
    metrics = result.get("metrics", {})
    map_val = metrics.get("mAP50-95", metrics.get("metrics/mAP50-95(B)", 0))
    if metrics and isinstance(map_val, (int, float)) and map_val < min_map:
        console.print(f"[red] QUALITY GATE FAILED: mAP={map_val:.4f} < {min_map}[/red]")
        console.print("[yellow]Pipeline stopped. Review model and data.[/yellow]")
        return

    if metrics and isinstance(map_val, (int, float)):
        console.print(f"[green]Quality gate passed: mAP={map_val:.4f} >= {min_map}[/green]")

    # Phase 4: Evaluation
    console.print("\n[bold]Phase 4: Evaluation[/bold]")
    from src.eval.metrics import evaluate_model
    evaluate_model(
        model_path=result["best_weights"],
        data_yaml=data_yaml,
        split="test",
    )

    # Phase 5: Export
    console.print("\n[bold]Phase 5: Export[/bold]")
    from src.export.onnx_export import export_onnx
    onnx_path = export_onnx(model_path=result["best_weights"])

    # Phase 5: Benchmark
    console.print("\n[bold]Phase 5: Benchmark[/bold]")
    from src.eval.benchmark import benchmark_latency
    bench = benchmark_latency(model_path=onnx_path, n_frames=500)

    # Quality gate: FPS check
    fps = bench.get("fps", 0)
    if fps < min_fps:
        console.print(f"[yellow]FPS WARNING: {fps:.1f} < {min_fps}[/yellow]")

    console.print(f"\n[bold green]Pipeline completed![/bold green]")
    console.print(f"  Best weights: {result['best_weights']}")
    console.print(f"  ONNX: {onnx_path}")
    console.print(f"  mAP@0.5:0.95: {map_val:.4f}")
    console.print(f"  FPS (ONNX): {fps:.1f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLOv8 Pipeline Orchestrator")
    parser.add_argument(
        "--phase",
        required=True,
        choices=[
            "download", "data_quality", "train", "hpo",
            "evaluate", "export", "benchmark", "serve", "full",
        ],
    )
    parser.add_argument(
        "--config",
        help=(
            "Training/HPO config path. For train/full phases, defaults to "
            f"{DEFAULT_TRAIN_CONFIG} when omitted."
        ),
    )
    parser.add_argument("--data", help="data.yaml path")
    parser.add_argument("--model", help="Model weights path")
    parser.add_argument("--output", help="Output directory")
    parser.add_argument("--device", default="")
    parser.add_argument("--format", choices=["onnx", "tensorrt"], default="onnx")
    parser.add_argument("--precision", choices=["fp16", "fp32", "int8"], default="fp16")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--n-frames", type=int, default=1000)
    parser.add_argument("--split", default="test")
    parser.add_argument("--task", choices=["detect", "segment"], default="detect")
    parser.add_argument("--name", help="Experiment name")
    parser.add_argument("--dataset-version", help="Dataset version tag")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)

    # Download args
    parser.add_argument("--api-key")
    parser.add_argument("--workspace")
    parser.add_argument("--project")
    parser.add_argument("--version", type=int, default=1)
    parser.add_argument("--local-dir")
    parser.add_argument("--tag", default="v1")

    # Quality gates
    parser.add_argument("--min-map", type=float, default=0.3)
    parser.add_argument("--min-fps", type=float, default=15)

    # Retraining control
    parser.add_argument(
        "--retrain", action="store_true",
        help="Force retraining even if a previously trained model exists.",
    )

    args = parser.parse_args()
    run_pipeline(args)
