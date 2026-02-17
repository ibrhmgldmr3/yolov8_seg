"""
Gradio web UI for YOLOv8 model testing.

Features:
- Image upload
- Webcam snapshot
- Video upload
- Webcam video recording
"""

from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO


def _normalize_video_input(video: Any) -> Optional[str]:
    """Return a video file path from different Gradio video payload formats."""
    if video is None:
        return None
    if isinstance(video, str):
        return video
    if isinstance(video, dict):
        if isinstance(video.get("path"), str):
            return video["path"]
        if isinstance(video.get("name"), str):
            return video["name"]
    if isinstance(video, (tuple, list)) and video:
        if isinstance(video[0], str):
            return video[0]
    return None


class ModelTesterUI:
    """Simple model tester wrapper around a single YOLO model instance."""

    def __init__(self, model_path: str, device: str = "") -> None:
        self.model_path = model_path
        self.device = device
        self.model = YOLO(model_path)

    def predict_image(
        self,
        image_rgb: Optional[np.ndarray],
        conf: float,
        iou: float,
        imgsz: int,
    ) -> Tuple[Optional[np.ndarray], str]:
        if image_rgb is None:
            return None, "Input image is empty."

        start = time.perf_counter()
        # Gradio image is RGB; YOLO/OpenCV plotting path uses BGR arrays.
        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        results = self.model.predict(
            source=image_bgr,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            verbose=False,
            device=self.device or None,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000

        annotated_bgr = results[0].plot()
        annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

        boxes = results[0].boxes
        n = int(len(boxes)) if boxes is not None else 0
        class_names = []
        if boxes is not None:
            for cls_idx in boxes.cls.tolist():
                class_id = int(cls_idx)
                class_names.append(self.model.names.get(class_id, str(class_id)))
        unique_classes = sorted(set(class_names))

        summary = (
            f"Detections: {n}\n"
            f"Classes: {', '.join(unique_classes) if unique_classes else '-'}\n"
            f"Latency: {elapsed_ms:.1f} ms"
        )
        return annotated_rgb, summary

    def predict_video(
        self,
        video: Any,
        conf: float,
        iou: float,
        imgsz: int,
        max_frames: int,
    ) -> Tuple[Optional[str], str]:
        video_path = _normalize_video_input(video)
        if not video_path or not os.path.exists(video_path):
            return None, "Video input is empty or invalid."

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None, "Could not open input video."

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps is None or fps <= 0:
            fps = 25.0

        out_dir = tempfile.mkdtemp(prefix="yolov8_ui_")
        out_path = str(Path(out_dir) / "annotated.mp4")
        writer = cv2.VideoWriter(
            out_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )

        frame_idx = 0
        per_frame_ms = []
        total_det = 0

        try:
            while cap.isOpened():
                ok, frame = cap.read()
                if not ok:
                    break
                if max_frames > 0 and frame_idx >= max_frames:
                    break

                t0 = time.perf_counter()
                results = self.model.predict(
                    source=frame,
                    conf=conf,
                    iou=iou,
                    imgsz=imgsz,
                    verbose=False,
                    device=self.device or None,
                )
                infer_ms = (time.perf_counter() - t0) * 1000
                per_frame_ms.append(infer_ms)

                boxes = results[0].boxes
                n = int(len(boxes)) if boxes is not None else 0
                total_det += n

                annotated = results[0].plot()
                cv2.putText(
                    annotated,
                    f"Det: {n} | {infer_ms:.1f} ms",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )
                writer.write(annotated)
                frame_idx += 1
        finally:
            cap.release()
            writer.release()

        if frame_idx == 0:
            return None, "No frame was processed."

        avg_ms = float(np.mean(per_frame_ms)) if per_frame_ms else 0.0
        avg_fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0
        summary = (
            f"Frames: {frame_idx}\n"
            f"Total detections: {total_det}\n"
            f"Avg latency: {avg_ms:.1f} ms\n"
            f"Avg FPS: {avg_fps:.1f}\n"
            f"Output: {out_path}"
        )
        return out_path, summary


def build_demo(model_path: str, device: str = ""):
    import gradio as gr

    tester = ModelTesterUI(model_path=model_path, device=device)

    with gr.Blocks(title="YOLOv8 Model Tester") as demo:
        gr.Markdown(
            "## YOLOv8 Model Tester\n"
            f"Model: `{model_path}`\n\n"
            "Test with image/video upload or webcam input."
        )

        with gr.Tab("Image + Webcam"):
            image_in = gr.Image(
                type="numpy",
                sources=["upload", "webcam"],
                label="Input Image",
            )
            with gr.Row():
                conf = gr.Slider(0.05, 0.95, value=0.25, step=0.05, label="Confidence")
                iou = gr.Slider(0.05, 0.95, value=0.45, step=0.05, label="IoU")
                imgsz = gr.Slider(320, 1280, value=640, step=32, label="Image Size")
            btn_img = gr.Button("Run Image Inference", variant="primary")
            image_out = gr.Image(type="numpy", label="Annotated Output")
            text_out = gr.Textbox(label="Summary", lines=5)
            btn_img.click(
                fn=tester.predict_image,
                inputs=[image_in, conf, iou, imgsz],
                outputs=[image_out, text_out],
            )

        with gr.Tab("Video + Webcam"):
            video_in = gr.Video(
                sources=["upload", "webcam"],
                label="Input Video",
            )
            with gr.Row():
                conf_v = gr.Slider(0.05, 0.95, value=0.25, step=0.05, label="Confidence")
                iou_v = gr.Slider(0.05, 0.95, value=0.45, step=0.05, label="IoU")
                imgsz_v = gr.Slider(320, 1280, value=640, step=32, label="Image Size")
                max_frames = gr.Slider(0, 5000, value=0, step=10, label="Max Frames (0=all)")
            btn_vid = gr.Button("Run Video Inference", variant="primary")
            video_out = gr.Video(label="Annotated Video")
            text_out_v = gr.Textbox(label="Summary", lines=6)
            btn_vid.click(
                fn=tester.predict_video,
                inputs=[video_in, conf_v, iou_v, imgsz_v, max_frames],
                outputs=[video_out, text_out_v],
            )

    return demo


def launch_ui(
    model_path: str,
    device: str = "",
    host: str = "127.0.0.1",
    port: int = 7860,
    share: bool = False,
) -> None:
    demo = build_demo(model_path=model_path, device=device)
    demo.launch(server_name=host, server_port=port, share=share)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="YOLOv8 Gradio UI")
    parser.add_argument("--model", required=True, help="Model weights path")
    parser.add_argument("--device", default="", help="Device id, e.g. '0' or 'cpu'")
    parser.add_argument("--host", default="127.0.0.1", help="Host")
    parser.add_argument("--port", type=int, default=7860, help="Port")
    parser.add_argument("--share", action="store_true", help="Create public share link")
    args = parser.parse_args()

    launch_ui(
        model_path=args.model,
        device=args.device,
        host=args.host,
        port=args.port,
        share=args.share,
    )
