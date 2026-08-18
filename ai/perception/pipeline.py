import time
from typing import Optional

import cv2
import numpy as np

from ai.perception.camera import NETRACamera
from ai.perception.detector import NetraDetector


class NetraVisionPipeline:
    """
    NETRA Vision Pipeline v0.1

    Pipeline:

        Camera
           ↓
        Frame
           ↓
        Detector
           ↓
        PerceptionResult

    Responsibilities:
    - Manage camera
    - Capture frames
    - Run object detection
    - Return structured perception results
    """

    def __init__(
        self,
        camera_id: int = 0,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        model_weight: str = "models/yolov8n.pt",
        conf_thresh: float = 0.45,
        iou_thresh: float = 0.50,
    ):

        # =====================================================
        # CAMERA
        # =====================================================

        self.camera = NETRACamera(
            camera_id=camera_id,
            width=width,
            height=height,
            fps=fps,
        )

        # =====================================================
        # DETECTOR
        # =====================================================

        self.detector = NetraDetector(
            model_weight=model_weight,
            conf_thresh=conf_thresh,
            iou_thresh=iou_thresh,
        )

        # =====================================================
        # STATE
        # =====================================================

        self.running = False
        self.frame_count = 0

    # =========================================================
    # START
    # =========================================================

    def start(self):
        """
        Start the camera and vision pipeline.
        """

        if self.running:
            print(
                "[NETRA Pipeline] "
                "Pipeline already running."
            )
            return

        print(
            "[NETRA Pipeline] Starting..."
        )

        self.camera.open()

        self.running = True
        self.frame_count = 0

        print(
            "[NETRA Pipeline] Started successfully."
        )

    # =========================================================
    # PROCESS ONE FRAME
    # =========================================================

    def process(self):
        """
        Capture and process one camera frame.

        Returns:
            frame
            perception_result
        """

        if not self.running:

            raise RuntimeError(
                "[NETRA Pipeline] "
                "Pipeline is not running."
            )

        # -----------------------------------------------------
        # CAPTURE
        # -----------------------------------------------------

        frame = self.camera.read()

        # -----------------------------------------------------
        # DETECTION
        # -----------------------------------------------------

        perception_result = self.detector.infer(
            frame,
            frame_id="camera_optical_frame",
        )

        self.frame_count += 1

        return frame, perception_result

    # =========================================================
    # ANNOTATE FRAME
    # =========================================================

    def annotate(
        self,
        frame: np.ndarray,
        perception_result,
    ) -> np.ndarray:
        """
        Draw NETRA detections and system information
        on the frame.
        """

        annotated = frame.copy()

        # -----------------------------------------------------
        # DRAW OBJECTS
        # -----------------------------------------------------

        for obj in perception_result.objects:

            bbox = obj.bbox

            x1 = int(bbox.xmin)
            y1 = int(bbox.ymin)
            x2 = int(bbox.xmax)
            y2 = int(bbox.ymax)

            label = (
                f"{obj.label} "
                f"{obj.confidence:.2f}"
            )

            # Bounding box
            cv2.rectangle(
                annotated,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2,
            )

            # Label background
            label_y1 = max(
                0,
                y1 - 28,
            )

            cv2.rectangle(
                annotated,
                (x1, label_y1),
                (x1 + 170, y1),
                (0, 255, 0),
                -1,
            )

            # Label
            cv2.putText(
                annotated,
                label,
                (x1 + 5, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 0),
                2,
            )

        # -----------------------------------------------------
        # SYSTEM INFORMATION
        # -----------------------------------------------------

        object_count = len(
            perception_result.objects
        )

        camera_fps = self.camera.get_fps()

        cv2.putText(
            annotated,
            "NETRA VISION v0.1",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )

        cv2.putText(
            annotated,
            f"Device: {self.detector.device}",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )

        cv2.putText(
            annotated,
            f"Objects: {object_count}",
            (20, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )

        cv2.putText(
            annotated,
            f"Camera FPS: {camera_fps:.1f}",
            (20, 130),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )

        cv2.putText(
            annotated,
            f"Inference: "
            f"{perception_result.latency_ms:.1f} ms",
            (20, 160),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )

        cv2.putText(
            annotated,
            "Press Q or ESC to exit",
            (20, 195),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )

        return annotated

    # =========================================================
    # STOP
    # =========================================================

    def stop(self):
        """
        Stop the camera and release resources.
        """

        if not self.running:
            return

        print(
            "[NETRA Pipeline] Stopping..."
        )

        self.camera.release()

        self.running = False

        print(
            "[NETRA Pipeline] Stopped."
        )

    # =========================================================
    # CONTEXT MANAGER
    # =========================================================

    def __enter__(self):

        self.start()

        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ):

        self.stop()