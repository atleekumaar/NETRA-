import cv2
import time

from ai.perception.camera import NETRACamera


def main():

    print("=" * 60)
    print("        NETRA DAY 5 - CAMERA TEST")
    print("=" * 60)

    camera = NETRACamera(
        camera_id=0,
        width=640,
        height=480,
        fps=30,
    )

    try:

        # -----------------------------------------------------
        # STEP 1 - OPEN CAMERA
        # -----------------------------------------------------

        camera.open()

        print()

        # -----------------------------------------------------
        # STEP 2 - VERIFY CAMERA
        # -----------------------------------------------------

        if not camera.is_opened():

            print(
                "[NETRA ERROR] Camera is not opened"
            )

            return

        print(
            "[NETRA] Camera status: OK"
        )

        # -----------------------------------------------------
        # STEP 3 - GET RESOLUTION
        # -----------------------------------------------------

        resolution = camera.get_resolution()

        if resolution:

            width, height = resolution

            print(
                f"[NETRA] Resolution: "
                f"{width}x{height}"
            )

        print()

        # -----------------------------------------------------
        # STEP 4 - START CAMERA LOOP
        # -----------------------------------------------------

        print(
            "[NETRA] Starting live camera..."
        )

        print(
            "[NETRA] Press Q to exit"
        )

        print()

        last_display_time = time.perf_counter()

        while True:

            # Capture frame
            frame = camera.read()

            # Get FPS
            fps = camera.get_fps()

            # -------------------------------------------------
            # DISPLAY INFORMATION
            # -------------------------------------------------

            cv2.putText(
                frame,
                "NETRA CAMERA",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )

            cv2.putText(
                frame,
                f"Resolution: {width}x{height}",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (20, 105),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

            cv2.putText(
                frame,
                "Press Q to exit",
                (20, 140),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

            # -------------------------------------------------
            # SHOW FRAME
            # -------------------------------------------------

            cv2.imshow(
                "NETRA Day 5 - Camera",
                frame
            )

            # -------------------------------------------------
            # KEYBOARD INPUT
            # -------------------------------------------------

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):

                print(
                    "\n[NETRA] Q pressed."
                )

                break

            # -------------------------------------------------
            # ESC ALSO EXITS
            # -------------------------------------------------

            if key == 27:

                print(
                    "\n[NETRA] ESC pressed."
                )

                break

    except KeyboardInterrupt:

        print(
            "\n[NETRA] Keyboard interrupt received."
        )

    except Exception as e:

        print(
            f"\n[NETRA ERROR] {e}"
        )

    finally:

        # -----------------------------------------------------
        # ALWAYS RELEASE CAMERA
        # -----------------------------------------------------

        camera.release()

        print(
            "[NETRA] Day 5 Camera Test Finished."
        )

        print("=" * 60)


if __name__ == "__main__":
    main()