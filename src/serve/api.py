"""
FastAPI REST API for YOLOv8 inference.
"""

import io
import os
import time
import logging
from pathlib import Path
from typing import Optional, List

import cv2
import numpy as np
from PIL import Image

from ultralytics import YOLO

logger = logging.getLogger(__name__)

# Global model instance
_model = None
_model_path = None


def get_model(model_path: str = None) -> YOLO:
    """Get or load the YOLO model (singleton)."""
    global _model, _model_path
    if _model is None or (model_path and model_path != _model_path):
        _model_path = model_path or os.environ.get("MODEL_PATH", "best.pt")
        _model = YOLO(_model_path)
        logger.info(f"Loaded model: {_model_path}")
    return _model


def create_app(model_path: str = None):
    """Create FastAPI application."""
    from fastapi import FastAPI, File, UploadFile, Query
    from fastapi.responses import JSONResponse, StreamingResponse

    app = FastAPI(
        title="YOLOv8 Inference API",
        description="Object detection and segmentation API powered by YOLOv8",
        version="1.0.0",
    )

    # Load model on startup
    @app.on_event("startup")
    async def startup():
        get_model(model_path)
        logger.info("Model loaded and ready")

    @app.get("/health")
    async def health():
        """Health check endpoint."""
        return {"status": "healthy", "model": _model_path}

    @app.get("/model/info")
    async def model_info():
        """Get model information."""
        model = get_model()
        info = {
            "model_path": _model_path,
            "task": model.task if hasattr(model, "task") else "unknown",
            "names": model.names if hasattr(model, "names") else {},
        }
        return info

    @app.post("/predict")
    async def predict(
        image: UploadFile = File(...),
        conf: float = Query(0.25, ge=0.0, le=1.0),
        iou: float = Query(0.45, ge=0.0, le=1.0),
        imgsz: int = Query(640, ge=32),
    ):
        """
        Run inference on an uploaded image.

        Returns JSON with detections and timing info.
        """
        start_time = time.perf_counter()

        # Read image
        contents = await image.read()
        img_array = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

        if img is None:
            return JSONResponse(
                status_code=400,
                content={"error": "Invalid image file"},
            )

        # Run inference
        model = get_model()
        results = model.predict(
            img, conf=conf, iou=iou, imgsz=imgsz, verbose=False
        )

        end_time = time.perf_counter()
        inference_time = (end_time - start_time) * 1000

        # Parse results
        detections = []
        if results and results[0].boxes is not None:
            for box in results[0].boxes:
                xyxy = box.xyxy[0].cpu().tolist()
                detection = {
                    "class_id": int(box.cls[0].cpu()),
                    "class_name": model.names.get(int(box.cls[0].cpu()), "unknown"),
                    "confidence": float(box.conf[0].cpu()),
                    "bbox": {
                        "x1": xyxy[0],
                        "y1": xyxy[1],
                        "x2": xyxy[2],
                        "y2": xyxy[3],
                    },
                }
                detections.append(detection)

        # Include mask data if segmentation
        if results and results[0].masks is not None:
            for i, mask in enumerate(results[0].masks):
                if i < len(detections):
                    # Convert mask to polygon points
                    if hasattr(mask, "xyn") and mask.xyn is not None:
                        points = mask.xyn[0].tolist() if len(mask.xyn) > 0 else []
                        detections[i]["mask_polygon"] = points

        response = {
            "detections": detections,
            "count": len(detections),
            "image_size": {"width": img.shape[1], "height": img.shape[0]},
            "inference_time_ms": round(inference_time, 2),
            "fps": round(1000 / inference_time, 1) if inference_time > 0 else 0,
        }

        logger.info(
            f"Inference: {len(detections)} detections in {inference_time:.1f}ms"
        )

        return response

    @app.post("/predict/annotated")
    async def predict_annotated(
        image: UploadFile = File(...),
        conf: float = Query(0.25, ge=0.0, le=1.0),
        iou: float = Query(0.45, ge=0.0, le=1.0),
        imgsz: int = Query(640, ge=32),
    ):
        """
        Run inference and return annotated image.
        """
        # Read image
        contents = await image.read()
        img_array = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

        if img is None:
            return JSONResponse(
                status_code=400,
                content={"error": "Invalid image file"},
            )

        # Run inference
        model = get_model()
        results = model.predict(
            img, conf=conf, iou=iou, imgsz=imgsz, verbose=False
        )

        # Get annotated image
        annotated = results[0].plot()

        # Convert to JPEG
        _, buffer = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 90])
        return StreamingResponse(
            io.BytesIO(buffer.tobytes()),
            media_type="image/jpeg",
            headers={"X-Detections": str(len(results[0].boxes) if results[0].boxes is not None else 0)},
        )

    return app


def run_server(
    model_path: str = "best.pt",
    host: str = "0.0.0.0",
    port: int = 8000,
    workers: int = 1,
):
    """Run the API server."""
    import uvicorn

    os.environ["MODEL_PATH"] = model_path
    app = create_app(model_path)
    uvicorn.run(app, host=host, port=port, workers=workers)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="YOLOv8 REST API Server")
    parser.add_argument("--model", default="best.pt", help="Model weights path")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    run_server(args.model, args.host, args.port, args.workers)
