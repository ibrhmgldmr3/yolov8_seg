"""
Experiment tracking — logs run metadata, config, metrics, and commit hashes.
"""

import os
import json
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

from rich.console import Console
from rich.table import Table

console = Console()


class ExperimentTracker:
    """Track experiment metadata, config, and results."""

    def __init__(
        self,
        run_id: str,
        config: Dict,
        model_name: str,
        task: str,
        dataset_version: str = "unknown",
        output_dir: str = "outputs",
    ):
        self.run_id = run_id
        self.created_at = datetime.now().isoformat()
        self.model_name = model_name
        self.task = task
        self.dataset_version = dataset_version
        self.config = config
        self.results = {}
        self.errors = []
        self.git_commit = self._get_git_commit()

        # Save path
        self.output_dir = Path(output_dir) / run_id
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.meta_path = self.output_dir / "experiment.json"

    def log_results(self, results: Dict):
        """Log training results."""
        self.results.update(results)

    def log_error(self, error: str):
        """Log an error."""
        self.errors.append({
            "timestamp": datetime.now().isoformat(),
            "error": error,
        })

    def save(self):
        """Save experiment metadata to JSON."""
        metadata = {
            "run_id": self.run_id,
            "created_at": self.created_at,
            "model_name": self.model_name,
            "task": self.task,
            "dataset_version": self.dataset_version,
            "git_commit": self.git_commit,
            "seed": self.config.get("seed", None),
            "config": self.config,
            "results": self.results,
            "errors": self.errors,
        }

        with open(self.meta_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False, default=str)

        console.print(f"[green]Experiment saved: {self.meta_path}[/green]")

    @staticmethod
    def _get_git_commit() -> Optional[str]:
        """Get current git commit hash."""
        try:
            result = subprocess.run(
                ["git", "rev-parse", "--short", "HEAD"],
                capture_output=True, text=True, timeout=5,
            )
            if result.returncode == 0:
                return result.stdout.strip()
        except Exception:
            pass
        return None

    @staticmethod
    def load(experiment_path: str) -> Dict:
        """Load an experiment from its JSON file."""
        with open(experiment_path) as f:
            return json.load(f)


def list_experiments(output_dir: str = "outputs") -> list:
    """List all tracked experiments."""
    output_path = Path(output_dir)
    if not output_path.exists():
        console.print("[yellow]No experiments found[/yellow]")
        return []

    experiments = []
    for exp_dir in sorted(output_path.iterdir()):
        meta_path = exp_dir / "experiment.json"
        if meta_path.exists():
            with open(meta_path) as f:
                experiments.append(json.load(f))

    if not experiments:
        console.print("[yellow]No experiments found[/yellow]")
        return experiments

    # Print table
    table = Table(title="Experiments")
    table.add_column("Run ID", style="cyan", max_width=30)
    table.add_column("Model")
    table.add_column("Task")
    table.add_column("Dataset")
    table.add_column("mAP@0.5:0.95", justify="right")
    table.add_column("Status")
    table.add_column("Created")

    for exp in experiments:
        metrics = exp.get("results", {}).get("metrics", {})
        map_val = metrics.get("mAP50-95", metrics.get("metrics/mAP50-95(B)", "N/A"))
        if isinstance(map_val, float):
            map_val = f"{map_val:.4f}"

        status = exp.get("results", {}).get("status", "unknown")
        status_style = "green" if status == "completed" else "red"

        table.add_row(
            exp.get("run_id", "?"),
            exp.get("model_name", "?"),
            exp.get("task", "?"),
            exp.get("dataset_version", "?"),
            str(map_val),
            f"[{status_style}]{status}[/{status_style}]",
            exp.get("created_at", "?")[:19],
        )

    console.print(table)
    return experiments


def compare_experiments(run_ids: list, output_dir: str = "outputs") -> Dict:
    """Compare metrics across experiments."""
    experiments = []
    for run_id in run_ids:
        meta_path = Path(output_dir) / run_id / "experiment.json"
        if meta_path.exists():
            with open(meta_path) as f:
                experiments.append(json.load(f))
        else:
            console.print(f"[yellow]Experiment not found: {run_id}[/yellow]")

    if len(experiments) < 2:
        console.print("[red]Need at least 2 experiments to compare[/red]")
        return {}

    # Comparison table
    table = Table(title="Experiment Comparison")
    table.add_column("Metric")
    for exp in experiments:
        table.add_column(exp["run_id"][:20], justify="right")

    # Collect all metrics keys
    all_keys = set()
    for exp in experiments:
        metrics = exp.get("results", {}).get("metrics", {})
        all_keys.update(metrics.keys())

    for key in sorted(all_keys):
        row = [key]
        values = []
        for exp in experiments:
            val = exp.get("results", {}).get("metrics", {}).get(key, "N/A")
            if isinstance(val, float):
                val = f"{val:.4f}"
            values.append(str(val))
        row.extend(values)
        table.add_row(*row)

    console.print(table)

    return {
        "experiments": [e["run_id"] for e in experiments],
        "metrics": {
            key: [
                exp.get("results", {}).get("metrics", {}).get(key)
                for exp in experiments
            ]
            for key in all_keys
        },
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Experiment tracker")
    sub = parser.add_subparsers(dest="action")

    sub.add_parser("list")

    cmp = sub.add_parser("compare")
    cmp.add_argument("--runs", nargs="+", required=True)

    args = parser.parse_args()
    if args.action == "list":
        list_experiments()
    elif args.action == "compare":
        compare_experiments(args.runs)
