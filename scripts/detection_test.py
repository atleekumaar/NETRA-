import cv2
import time

from ai.perception.camera import NETRACamera
from ai.perception.detector import NetraDetector


WINDOW_NAME = "NETRA Day 6 - Detection"


def main():

    print("=" * 70)
    print("           NETRA DAY 6 - DETECTION TEST")
    print("=" * 70)

    # =========================================================
    # 1. CAMERA
    # =========================================================

    camera = NETRACamera(
        camera_id=0,
        width=640,
        height=480,
        fps=30,
    )

    # =========================================================
    # 2. DETECTOR
    # =========================================================

    detector = NetraDetector(
        model_weight="models/yolov8n.pt",
        conf_thresh=0.45,
        iou_thresh=0.50,
    )

    try:

        # =====================================================
        # 3. OPEN CAMERA
        # =====================================================

        camera.open()

        print()

        if not camera.is_opened():
            raise RuntimeError(
                "[NETRA ERROR] Camera failed to open."
            )

        # =====================================================
        # 4. CAMERA INFORMATION
        # =====================================================

        resolution = camera.get_resolution()

        if resolution is not None:
            width, height = resolution
        else:
            width, height = 640, 480

        print(
            f"[NETRA] Camera Resolution: "
            f"{width}x{height}"
        )

        print(
            f"[NETRA] Detector Device: "
            f"{detector.device}"
        )

        print(
            "[NETRA] Detection pipeline started."
        )

        print(
            "[NETRA] Click the camera window and press Q to exit."
        )

        print(
            "[NETRA] ESC also exits."
        )

        print()

        # =====================================================
        # 5. CREATE WINDOW
        # =====================================================

        cv2.namedWindow(
            WINDOW_NAME,
            cv2.WINDOW_NORMAL
        )

        cv2.resizeWindow(
            WINDOW_NAME,
            960,
            720
        )

        # =====================================================
        # 6. MAIN LOOP
        # =====================================================

        while True:

            # -------------------------------------------------
            # CAPTURE FRAME
            # -------------------------------------------------

            frame = camera.read()

            if frame is None:
                print(
                    "[NETRA ERROR] Empty camera frame."
                )
                break

            # -------------------------------------------------
            # RUN DETECTION
            # -------------------------------------------------

            perception_result = detector.infer(
                frame,
                frame_id="camera_optical_frame"
            )

            # -------------------------------------------------
            # COPY FRAME FOR DISPLAY
            # -------------------------------------------------

            annotated_frame = frame.copy()

            # -------------------------------------------------
            # OBJECT COUNT
            # -------------------------------------------------

            object_count = len(
                perception_result.objects
            )

            # -------------------------------------------------
            # DRAW DETECTIONS
            # -------------------------------------------------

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
                    annotated_frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                # Label background
                label_y1 = max(
                    0,
                    y1 - 28
                )

                label_y2 = y1

                cv2.rectangle(
                    annotated_frame,
                    (x1, label_y1),
                    (x1 + 170, label_y2),
                    (0, 255, 0),
                    -1
                )

                # Label
                cv2.putText(
                    annotated_frame,
                    label,
                    (x1 + 5, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 0, 0),
                    2
                )

            # -------------------------------------------------
            # CAMERA FPS
            # -------------------------------------------------

            camera_fps = camera.get_fps()

            # -------------------------------------------------
            # INFERENCE LATENCY
            # -------------------------------------------------

            inference_latency = (
                perception_result.latency_ms
            )

            # -------------------------------------------------
            # NETRA INFORMATION
            # -------------------------------------------------

            cv2.putText(
                annotated_frame,
                "NETRA PERCEPTION",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.putText(
                annotated_frame,
                f"Device: {detector.device}",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            cv2.putText(
                annotated_frame,
                f"Objects: {object_count}",
                (20, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            cv2.putText(
                annotated_frame,
                f"Camera FPS: {camera_fps:.1f}",
                (20, 130),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            cv2.putText(
                annotated_frame,
                f"Inference: {inference_latency:.1f} ms",
                (20, 160),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            cv2.putText(
                annotated_frame,
                "Press Q or ESC to exit",
                (20, 195),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            # -------------------------------------------------
            # SHOW FRAME
            # -------------------------------------------------

            cv2.imshow(
                WINDOW_NAME,
                annotated_frame
            )

            # =================================================
            # KEYBOARD INPUT
            # =================================================

            key = cv2.waitKey(1)

            # No key pressed
            if key == -1:
                continue

            # Convert to unsigned byte
            key = key & 0xFF

            # -------------------------------------------------
            # Q / q
            # -------------------------------------------------

            if key == ord("q") or key == ord("Q"):

                print()
                print(
                    "[NETRA] Q pressed."
                )

                print(
                    "[NETRA] Shutting down..."
                )

                break

            # -------------------------------------------------
            # ESC
            # -------------------------------------------------

            if key == 27:

                print()
                print(
                    "[NETRA] ESC pressed."
                )

                print(
                    "[NETRA] Shutting down..."
                )

                break

            # -------------------------------------------------
            # WINDOW CLOSED
            # -------------------------------------------------

            try:

                window_visible = cv2.getWindowProperty(
                    WINDOW_NAME,
                    cv2.WND_PROP_VISIBLE
                )

                if window_visible < 1:

                    print()
                    print(
                        "[NETRA] Camera window closed."
                    )

                    break

            except cv2.error:

                break

    # =========================================================
    # CTRL + C
    # =========================================================

    except KeyboardInterrupt:

        print()
        print(
            "[NETRA] Ctrl+C detected."
        )

        print(
            "[NETRA] Shutting down..."
        )

    # =========================================================
    # OTHER ERRORS
    # =========================================================

    except Exception as error:

        print()
        print(
            f"[NETRA ERROR] {error}"
        )

    # =========================================================
    # ALWAYS CLEANUP
    # =========================================================

    finally:

        print()
        print(
            "[NETRA] Releasing camera..."
        )

        camera.release()

        cv2.destroyAllWindows()

        # Give OpenCV time to destroy windows
        cv2.waitKey(1)

        print(
            "[NETRA] Camera released."
        )

        print(
            "[NETRA] All OpenCV windows closed."
        )

        print(
            "[NETRA] Day 6 Detection Test Finished."
        )

        print("=" * 70)


# =============================================================
# ENTRY POINT
# =============================================================

if __name__ == "__main__":
    main()