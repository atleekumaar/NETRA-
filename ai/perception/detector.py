import time
import numpy as np
import torch

from ultralytics import YOLO

from ai.interfaces.schemas import (
    PerceptionResult,
    DetectedObject,
    BoundingBox,
)


class NetraDetector:
    """
    NETRA Object Detection Engine

    Responsibilities:
    - Load YOLO model
    - Select CUDA / CPU automatically
    - Perform object detection
    - Convert YOLO output into NETRA schemas
    - Measure inference latency
    """

    def __init__(
        self,
        model_weight: str = "models/yolov8n.pt",
        conf_thresh: float = 0.45,
        iou_thresh: float = 0.50,
    ):
        # -----------------------------------------------------
        # Configuration
        # -----------------------------------------------------

        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh

        # -----------------------------------------------------
        # Device Selection
        # -----------------------------------------------------

        self.device = (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        print(
            f"[NETRA AI] Using Device: {self.device}"
        )

        # -----------------------------------------------------
        # Model Loading
        # -----------------------------------------------------

        print(
            f"[NETRA AI] Loading model: {model_weight}"
        )

        self.model = YOLO(model_weight)

        print(
            "[NETRA AI] Model loaded successfully."
        )

        # -----------------------------------------------------
        # GPU Warmup
        # -----------------------------------------------------

        if self.device == "cuda":

            print(
                "[NETRA AI] Warming up GPU..."
            )

            dummy_frame = np.zeros(
                (640, 640, 3),
                dtype=np.uint8,
            )

            self.infer(
                dummy_frame,
                frame_id="warmup",
            )

            print(
                "[NETRA AI] GPU warmup complete."
            )

    # =========================================================
    # INFERENCE
    # =========================================================

    def infer(
        self,
        frame: np.ndarray,
        frame_id: str = "camera_optical_frame",
    ) -> PerceptionResult:

        start_time = time.perf_counter()

        # -----------------------------------------------------
        # YOLO INFERENCE
        # -----------------------------------------------------

        results = self.model.predict(
            source=frame,
            conf=self.conf_thresh,
            iou=self.iou_thresh,
            device=self.device,
            verbose=False,
        )

        result = results[0]

        # -----------------------------------------------------
        # DETECTION LIST
        # -----------------------------------------------------

        detected_objects = []

        # -----------------------------------------------------
        # PROCESS EACH DETECTION
        # -----------------------------------------------------

        for box in result.boxes:

            # Bounding box coordinates
            coords = box.xyxy[0].tolist()

            xmin = round(float(coords[0]), 2)
            ymin = round(float(coords[1]), 2)
            xmax = round(float(coords[2]), 2)
            ymax = round(float(coords[3]), 2)

            # Class ID
            cls_id = int(
                box.cls[0].item()
            )

            # Confidence
            confidence = float(
                box.conf[0].item()
            )

            confidence = round(
                confidence,
                4,
            )

            # Class label
            label = self.model.names[cls_id]

            # -------------------------------------------------
            # CREATE NETRA OBJECT
            # -------------------------------------------------

            detected_object = DetectedObject(
                id=None,
                class_id=cls_id,
                label=label,
                confidence=confidence,
                bbox=BoundingBox(
                    xmin=xmin,
                    ymin=ymin,
                    xmax=xmax,
                    ymax=ymax,
                ),
            )

            detected_objects.append(
                detected_object
            )

        # -----------------------------------------------------
        # LATENCY
        # -----------------------------------------------------

        latency_ms = (
            time.perf_counter()
            - start_time
        ) * 1000.0

        latency_ms = round(
            latency_ms,
            2,
        )

        # -----------------------------------------------------
        # NETRA PERCEPTION RESULT
        # -----------------------------------------------------

        return PerceptionResult(
            frame_id=frame_id,
            latency_ms=latency_ms,
            objects=detected_objects,
        )