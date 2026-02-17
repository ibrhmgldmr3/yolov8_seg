"""
Optuna HPO module — hyperparameter search with pruning and best-config export.
"""

import os
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, Optional

import yaml
import optuna
from optuna.pruners import MedianPruner, SuccessiveHalvingPruner
from ultralytics import YOLO
from rich.console import Console
from rich.table import Table

console = Console()


def run_hpo(
    config_path: str,
    task: str = "detect",
    output_dir: str = "outputs/hpo",
) -> Dict:
    """
    Run Optuna HPO for YOLOv8.

    Args:
        config_path: Path to HPO config YAML
        task: 'detect' or 'segment'
        output_dir: Directory to save HPO results

    Returns:
        Dict with best params, study results, and top-k configs
    """
    with open(config_path) as f:
        config = yaml.safe_load(f)

    os.makedirs(output_dir, exist_ok=True)

    # Study setup
    study_name = config.get("study_name", "yolov8_hpo")
    n_trials = config.get("n_trials", 50)
    timeout = config.get("timeout", 14400)
    direction = config.get("direction", "maximize")
    hpo_epochs = config.get("hpo_epochs", 30)
    top_k = config.get("top_k", 3)
    search_space = config.get("search_space", {})
    base_config = config.get("base", {})

    # Create pruner
    pruner_type = config.get("pruner", "MedianPruner")
    if pruner_type == "MedianPruner":
        pruner = MedianPruner(
            n_startup_trials=config.get("pruner_startup_trials", 5),
            n_warmup_steps=config.get("pruner_warmup_steps", 10),
        )
    elif pruner_type == "SuccessiveHalving":
        pruner = SuccessiveHalvingPruner()
    else:
        pruner = MedianPruner()

    # Storage (SQLite for persistence)
    storage_path = os.path.join(output_dir, f"{study_name}.db")
    storage = f"sqlite:///{storage_path}"

    console.print(f"\n[bold cyan]{'='*60}[/bold cyan]")
    console.print(f"[bold cyan]  Optuna HPO: {study_name}[/bold cyan]")
    console.print(f"[bold cyan]  Trials: {n_trials} | Timeout: {timeout}s[/bold cyan]")
    console.print(f"[bold cyan]  HPO epochs: {hpo_epochs}[/bold cyan]")
    console.print(f"[bold cyan]{'='*60}[/bold cyan]\n")

    # Create study
    study = optuna.create_study(
        study_name=study_name,
        direction=direction,
        pruner=pruner,
        storage=storage,
        load_if_exists=True,
    )

    # Define objective
    def objective(trial: optuna.Trial) -> float:
        return _objective(
            trial=trial,
            base_config=base_config,
            search_space=search_space,
            hpo_epochs=hpo_epochs,
            task=task,
            output_dir=output_dir,
        )

    # Run optimization
    study.optimize(
        objective,
        n_trials=n_trials,
        timeout=timeout,
        show_progress_bar=True,
    )

    # Get results
    console.print(f"\n[bold green]HPO completed![/bold green]")
    console.print(f"  Best trial: {study.best_trial.number}")
    console.print(f"  Best value: {study.best_value:.4f}")
    console.print(f"  Best params: {json.dumps(study.best_params, indent=2)}")

    # Get top-k trials
    top_trials = sorted(
        study.trials,
        key=lambda t: t.value if t.value is not None else -1,
        reverse=(direction == "maximize"),
    )[:top_k]

    # Print top-k table
    table = Table(title=f"Top-{top_k} Trials")
    table.add_column("Trial", justify="right")
    table.add_column("Value", justify="right")
    for param_name in search_space.keys():
        table.add_column(param_name, justify="right")

    for trial in top_trials:
        if trial.value is not None:
            row = [str(trial.number), f"{trial.value:.4f}"]
            for param_name in search_space.keys():
                val = trial.params.get(param_name, "N/A")
                if isinstance(val, float):
                    val = f"{val:.5f}"
                row.append(str(val))
            table.add_row(*row)

    console.print(table)

    # Export best configs
    configs_dir = os.path.join(output_dir, "best_configs")
    os.makedirs(configs_dir, exist_ok=True)

    exported_configs = []
    for i, trial in enumerate(top_trials):
        if trial.value is None:
            continue
        config_dict = _build_full_config(base_config, trial.params, task)
        config_path_out = os.path.join(configs_dir, f"top_{i+1}_trial_{trial.number}.yaml")
        with open(config_path_out, "w") as f:
            yaml.dump(config_dict, f, default_flow_style=False)
        exported_configs.append(config_path_out)
        console.print(f"  Exported config: {config_path_out}")

    # Save study summary
    summary = {
        "study_name": study_name,
        "n_trials_completed": len([t for t in study.trials if t.value is not None]),
        "n_trials_pruned": len([t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]),
        "best_trial": study.best_trial.number,
        "best_value": study.best_value,
        "best_params": study.best_params,
        "top_k_configs": exported_configs,
        "completed_at": datetime.now().isoformat(),
    }

    summary_path = os.path.join(output_dir, "hpo_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    return summary


def _objective(
    trial: optuna.Trial,
    base_config: Dict,
    search_space: Dict,
    hpo_epochs: int,
    task: str,
    output_dir: str,
) -> float:
    """Optuna objective function."""
    # Sample hyperparameters
    params = {}
    for name, space in search_space.items():
        space_type = space.get("type", "uniform")
        if space_type == "uniform":
            params[name] = trial.suggest_float(name, space["low"], space["high"])
        elif space_type == "log_uniform":
            params[name] = trial.suggest_float(name, space["low"], space["high"], log=True)
        elif space_type == "int":
            params[name] = trial.suggest_int(name, space["low"], space["high"])
        elif space_type == "categorical":
            params[name] = trial.suggest_categorical(name, space["choices"])

    # Build training config
    train_config = _build_full_config(base_config, params, task)
    train_config["epochs"] = hpo_epochs
    train_config["project"] = os.path.join(output_dir, "trials")
    train_config["name"] = f"trial_{trial.number}"
    train_config["exist_ok"] = True
    train_config["verbose"] = False
    train_config["plots"] = False

    # Extract model and train
    model_name = train_config.pop("model", "yolov8s.pt")
    model = YOLO(model_name)

    try:
        results = model.train(**train_config)

        # Extract mAP
        if hasattr(results, "box"):
            map_val = results.box.map  # mAP@0.5:0.95
        elif hasattr(results, "results_dict"):
            map_val = results.results_dict.get("metrics/mAP50-95(B)", 0.0)
        else:
            map_val = 0.0

        # Report intermediate value for pruning
        trial.report(map_val, step=hpo_epochs)
        if trial.should_prune():
            raise optuna.TrialPruned()

        return map_val

    except optuna.TrialPruned:
        raise
    except Exception as e:
        console.print(f"[yellow]Trial {trial.number} failed: {e}[/yellow]")
        return 0.0


def _build_full_config(base_config: Dict, params: Dict, task: str) -> Dict:
    """Build full training config from base + HPO params."""
    config = dict(base_config)
    config["task"] = task
    config.update(params)
    return config


def retrain_best(
    hpo_output_dir: str,
    final_epochs: int = 150,
    seed: int = 42,
    top_k: int = None,
) -> list:
    """
    Retrain top-k HPO configs with full epoch budget.

    Args:
        hpo_output_dir: HPO output directory
        final_epochs: Full training epochs
        seed: Random seed
        top_k: Number of configs to retrain (if None, uses all found configs)

    Returns:
        List of result dicts
    """
    configs_dir = os.path.join(hpo_output_dir, "best_configs")
    if not os.path.exists(configs_dir):
        raise FileNotFoundError(f"Best configs not found: {configs_dir}")

    config_files = sorted(Path(configs_dir).glob("*.yaml"))
    if top_k:
        config_files = config_files[:top_k]

    console.print(f"\n[cyan]Retraining {len(config_files)} configs with {final_epochs} epochs[/cyan]")

    results = []
    for config_file in config_files:
        with open(config_file) as f:
            config = yaml.safe_load(f)

        config["epochs"] = final_epochs
        config["seed"] = seed
        config["project"] = os.path.join(hpo_output_dir, "final_runs")
        config["name"] = config_file.stem
        config["exist_ok"] = True
        config["patience"] = 30
        config["plots"] = True

        model_name = config.pop("model", "yolov8s.pt")
        task = config.pop("task", "detect")

        console.print(f"\n[cyan]Training: {config_file.name}[/cyan]")
        model = YOLO(model_name)
        result = model.train(**config)

        result_dict = {
            "config": str(config_file),
            "model": model_name,
            "epochs": final_epochs,
        }

        if hasattr(result, "box"):
            result_dict["mAP50-95"] = result.box.map
            result_dict["mAP50"] = result.box.map50

        results.append(result_dict)
        console.print(f"  mAP@0.5:0.95 = {result_dict.get('mAP50-95', 'N/A')}")

    # Save results
    results_path = os.path.join(hpo_output_dir, "final_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    console.print(f"\n[green]Final results saved: {results_path}[/green]")
    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Optuna HPO for YOLOv8")
    sub = parser.add_subparsers(dest="action")

    # Run HPO
    run_parser = sub.add_parser("run")
    run_parser.add_argument("--config", required=True, help="HPO config YAML")
    run_parser.add_argument("--task", default="detect", choices=["detect", "segment"])
    run_parser.add_argument("--output", default="outputs/hpo")

    # Retrain best
    retrain_parser = sub.add_parser("retrain")
    retrain_parser.add_argument("--hpo-dir", required=True)
    retrain_parser.add_argument("--epochs", type=int, default=150)
    retrain_parser.add_argument("--seed", type=int, default=42)
    retrain_parser.add_argument("--top-k", type=int, default=None)

    args = parser.parse_args()
    if args.action == "run":
        run_hpo(args.config, args.task, args.output)
    elif args.action == "retrain":
        retrain_best(args.hpo_dir, args.epochs, args.seed, args.top_k)
