"""Web UI entry point for YOLOv8 model testing."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.serve.web_ui import launch_ui
import argparse


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Launch YOLOv8 Gradio UI")
    parser.add_argument("--model", required=True, help="Model weights path")
    parser.add_argument("--device", default="", help="Device id, e.g. '0' or 'cpu'")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="Create a public share link")
    args = parser.parse_args()

    launch_ui(
        model_path=args.model,
        device=args.device,
        host=args.host,
        port=args.port,
        share=args.share,
    )
