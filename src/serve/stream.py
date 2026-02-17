"""
Video stream / camera inference with real-time overlay.
"""

import os
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from ultralytics import YOLO
from rich.console import Console

console = Console()


def run_stream(
    model_path: str,
    source: str = "0",
    conf: float = 0.25,
    iou: float = 0.45,
    imgsz: int = 640,
    device: str = "",
    output_path: Optional[str] = None,
    max_frames: Optional[int] = None,
    show: bool = True,
) -> dict:
    """
    Run real-time inference on a video stream or camera.

    Args:
        model_path: Path to model weights
        source: Camera index ('0'), RTSP URL, or video file path
        conf: Confidence threshold
        iou: IoU threshold
        imgsz: Input image size
        device: Device
        output_path: Optional output video path for recording
        max_frames: Optional max frames to process
        show: Show live window

    Returns:
        Stream summary dict
    """
    console.print(f"\n[bold cyan]Video Stream Inference[/bold cyan]")
    console.print(f"  Model: {model_path}")
    console.print(f"  Source: {source}")

    model = YOLO(model_path)

    # Open video source
    try:
        src = int(source)  # Camera index
    except ValueError:
        src = source  # File path or URL

    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        console.print(f"[red]Error: Cannot open video source: {source}[/red]")
        return {"error": "Cannot open source"}

    # Get video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_orig = cap.get(cv2.CAP_PROP_FPS) or 30

    console.print(f"  Resolution: {width}x{height}")
    console.print(f"  Original FPS: {fps_orig:.1f}")

    # Setup writer
    writer = None
    if output_path:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, fps_orig, (width, height))

    frame_count = 0
    total_time = 0
    fps_list = []

    console.print("[cyan]Running... Press 'q' to quit[/cyan]")

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            if max_frames and frame_count >= max_frames:
                break

            # Inference
            start = time.perf_counter()
            results = model.predict(
                frame, conf=conf, iou=iou, imgsz=imgsz,
                verbose=False, device=device or None
            )
            end = time.perf_counter()

            inference_ms = (end - start) * 1000
            total_time += inference_ms
            current_fps = 1000 / inference_ms if inference_ms > 0 else 0
            fps_list.append(current_fps)

            # Annotate
            annotated = results[0].plot()

            # Add FPS overlay
            n_detections = len(results[0].boxes) if results[0].boxes is not None else 0
            overlay_text = f"FPS: {current_fps:.1f} | Detections: {n_detections}"
            cv2.putText(
                annotated, overlay_text, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2, cv2.LINE_AA,
            )

            # Latency bar
            latency_text = f"Latency: {inference_ms:.1f}ms"
            cv2.putText(
                annotated, latency_text, (10, 65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2, cv2.LINE_AA,
            )

            # Save frame
            if writer:
                writer.write(annotated)

            # Display
            if show:
                cv2.imshow("YOLOv8 Stream", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            frame_count += 1

            # Print periodic stats
            if frame_count % 100 == 0:
                avg_fps = np.mean(fps_list[-100:])
                console.print(f"  [{frame_count}] avg FPS: {avg_fps:.1f}")

    except KeyboardInterrupt:
        console.print("\n[yellow]Stopped by user[/yellow]")
    finally:
        cap.release()
        if writer:
            writer.release()
        if show:
            cv2.destroyAllWindows()

    # Summary
    summary = {
        "model": model_path,
        "source": source,
        "frames_processed": frame_count,
        "total_time_ms": total_time,
        "avg_fps": float(np.mean(fps_list)) if fps_list else 0,
        "min_fps": float(np.min(fps_list)) if fps_list else 0,
        "max_fps": float(np.max(fps_list)) if fps_list else 0,
        "p50_fps": float(np.percentile(fps_list, 50)) if fps_list else 0,
        "output_path": output_path,
    }

    console.print(f"\n[green]Stream completed: {frame_count} frames[/green]")
    console.print(f"  Avg FPS: {summary['avg_fps']:.1f}")
    console.print(f"  p50 FPS: {summary['p50_fps']:.1f}")

    if output_path:
        console.print(f"  Recorded: {output_path}")

    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="YOLOv8 Video Stream Inference")
    parser.add_argument("--model", required=True, help="Model weights path")
    parser.add_argument("--source", default="0", help="Camera index, RTSP URL, or video file")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="")
    parser.add_argument("--output", default=None, help="Output video path")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    run_stream(
        model_path=args.model,
        source=args.source,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        device=args.device,
        output_path=args.output,
        max_frames=args.max_frames,
        show=not args.no_show,
    )
