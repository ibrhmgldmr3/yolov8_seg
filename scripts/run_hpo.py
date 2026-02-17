"""HPO entry point — wrapper around src.hpo.optimize."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.hpo.optimize import run_hpo, retrain_best
import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Optuna HPO for YOLOv8")
    sub = parser.add_subparsers(dest="action")

    run_parser = sub.add_parser("run")
    run_parser.add_argument("--config", required=True)
    run_parser.add_argument("--task", default="detect", choices=["detect", "segment"])
    run_parser.add_argument("--output", default="outputs/hpo")

    retrain_parser = sub.add_parser("retrain")
    retrain_parser.add_argument("--hpo-dir", required=True)
    retrain_parser.add_argument("--epochs", type=int, default=150)
    retrain_parser.add_argument("--seed", type=int, default=42)
    retrain_parser.add_argument("--top-k", type=int, default=3)

    args = parser.parse_args()

    if args.action == "run" or args.action is None:
        if not hasattr(args, "config"):
            parser.parse_args(["run", "--help"])
        run_hpo(args.config, getattr(args, "task", "detect"), getattr(args, "output", "outputs/hpo"))
    elif args.action == "retrain":
        retrain_best(args.hpo_dir, args.epochs, args.seed, args.top_k)
