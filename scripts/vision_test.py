import cv2

from ai.perception.pipeline import NetraVisionPipeline


WINDOW_NAME = "NETRA Vision v0.1"


def main():

    print("=" * 70)
    print("             NETRA DAY 7 - VISION TEST")
    print("=" * 70)

    # =========================================================
    # CREATE PIPELINE
    # =========================================================

    pipeline = NetraVisionPipeline(
        camera_id=0,
        width=640,
        height=480,
        fps=30,
        model_weight="models/yolov8n.pt",
        conf_thresh=0.45,
        iou_thresh=0.50,
    )

    try:

        # =====================================================
        # START PIPELINE
        # =====================================================

        pipeline.start()

        print()
        print(
            "[NETRA] Vision Pipeline is running."
        )

        print(
            "[NETRA] Click the camera window."
        )

        print(
            "[NETRA] Press Q or ESC to exit."
        )

        print()

        # =====================================================
        # CREATE WINDOW
        # =====================================================

        cv2.namedWindow(
            WINDOW_NAME,
            cv2.WINDOW_NORMAL,
        )

        cv2.resizeWindow(
            WINDOW_NAME,
            960,
            720,
        )

        # =====================================================
        # MAIN LOOP
        # =====================================================

        while True:

            # -------------------------------------------------
            # PROCESS
            # -------------------------------------------------

            frame, perception_result = (
                pipeline.process()
            )

            # -------------------------------------------------
            # ANNOTATE
            # -------------------------------------------------

            annotated_frame = pipeline.annotate(
                frame,
                perception_result,
            )

            # -------------------------------------------------
            # DISPLAY
            # -------------------------------------------------

            cv2.imshow(
                WINDOW_NAME,
                annotated_frame,
            )

            # -------------------------------------------------
            # TERMINAL OUTPUT
            # -------------------------------------------------

            object_count = len(
                perception_result.objects
            )

            print(
                f"\r[NETRA] "
                f"Frame: {pipeline.frame_count} | "
                f"Objects: {object_count} | "
                f"Inference: "
                f"{perception_result.latency_ms:.2f} ms",
                end="",
                flush=True,
            )

            # -------------------------------------------------
            # KEYBOARD
            # -------------------------------------------------

            key = cv2.waitKey(1)

            if key != -1:

                key = key & 0xFF

                # Q
                if key == ord("q") or key == ord("Q"):

                    print()
                    print(
                        "[NETRA] Q pressed."
                    )

                    break

                # ESC
                if key == 27:

                    print()
                    print(
                        "[NETRA] ESC pressed."
                    )

                    break

            # -------------------------------------------------
            # WINDOW CLOSE DETECTION
            # -------------------------------------------------

            try:

                visible = cv2.getWindowProperty(
                    WINDOW_NAME,
                    cv2.WND_PROP_VISIBLE,
                )

                if visible < 1:

                    print()
                    print(
                        "[NETRA] Window closed."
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

    # =========================================================
    # ERROR
    # =========================================================

    except Exception as error:

        print()
        print(
            f"[NETRA ERROR] {error}"
        )

        raise

    # =========================================================
    # CLEANUP
    # =========================================================

    finally:

        print()
        print(
            "[NETRA] Stopping vision pipeline..."
        )

        pipeline.stop()

        cv2.destroyAllWindows()

        cv2.waitKey(1)

        print(
            "[NETRA] Vision pipeline stopped."
        )

        print(
            "[NETRA] Day 7 test finished."
        )

        print("=" * 70)


if __name__ == "__main__":
    main()