"""
Person Detector
Uses YOLOv8 to detect persons in frames.
Returns normalized bounding boxes [x1,y1,x2,y2] in [0..1] range.
GPU accelerated via CUDA.
"""

import logging
from pathlib import Path

import cv2
import numpy as np
import torch

logger = logging.getLogger("EntranceMonitor.Detector")


class PersonDetector:
    """
    YOLOv8-based person detector.
    Only returns class=0 (person) detections.
    All bounding boxes returned as normalized coordinates [0..1].
    """

    COCO_PERSON_CLASS = 0

    def __init__(self, settings):
        self.settings  = settings
        self.device    = self._get_device()
        self.model     = self._load_model()
        logger.info(f"Person detector ready | Device: {self.device}")

    def _get_device(self) -> str:
        if self.settings.USE_GPU and torch.cuda.is_available():
            return f"cuda:{self.settings.GPU_DEVICE_ID}"
        return "cpu"

    def _load_model(self):
        """Load YOLOv8 model, downloading if not cached."""
        try:
            from ultralytics import YOLO
        except ImportError:
            raise ImportError(
                "ultralytics not installed. Run: pip install ultralytics"
            )

        model_name = self.settings.PERSON_DETECTION_MODEL
        model_path = Path("models") / model_name

        if not model_path.exists():
            logger.info(f"Downloading model: {model_name}...")

        model = YOLO(str(model_path) if model_path.exists() else model_name)
        model.to(self.device)

        # Warm up model
        logger.info("Warming up detector...")
        dummy = np.zeros((640, 640, 3), dtype=np.uint8)
        model(dummy, verbose=False)

        logger.info(f"Detector loaded: {model_name}")
        return model

    def detect(self, frame: np.ndarray) -> list:
        """
        Run person detection on a frame.

        Args:
            frame: BGR numpy array (H, W, 3)

        Returns:
            List of dicts:
            [{
                "bbox":       [x1, y1, x2, y2],  # normalized [0..1]
                "confidence": float,
                "class_id":   0
            }, ...]
        """
        h, w = frame.shape[:2]

        try:
            results = self.model(
                frame,
                conf    = self.settings.DETECTION_CONFIDENCE,
                iou     = self.settings.DETECTION_IOU,
                classes = [self.COCO_PERSON_CLASS],
                verbose = False,
                device  = self.device
            )
        except Exception as e:
            logger.error(f"Detection error: {e}")
            return []

        detections = []

        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue

            for box in boxes:
                # Get pixel coordinates
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf  = float(box.conf[0].cpu())
                cls   = int(box.cls[0].cpu())

                if cls != self.COCO_PERSON_CLASS:
                    continue

                # Normalize to [0..1]
                x1_n = max(0.0, min(1.0, x1 / w))
                y1_n = max(0.0, min(1.0, y1 / h))
                x2_n = max(0.0, min(1.0, x2 / w))
                y2_n = max(0.0, min(1.0, y2 / h))

                # Filter tiny detections
                box_w = (x2_n - x1_n) * w
                box_h = (y2_n - y1_n) * h
                if box_w < 20 or box_h < 40:
                    continue

                detections.append({
                    "bbox":       [x1_n, y1_n, x2_n, y2_n],
                    "confidence": conf,
                    "class_id":   cls,
                    "pixel_bbox": [int(x1), int(y1), int(x2), int(y2)]
                })

        return detections
