import cv2
import time


class NETRACamera:
    """
    NETRA Camera Interface

    Responsibilities:
    - Open camera
    - Configure resolution
    - Capture frames
    - Measure camera FPS
    - Release camera safely
    """

    def __init__(
        self,
        camera_id: int = 0,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
    ):
        self.camera_id = camera_id
        self.width = width
        self.height = height
        self.target_fps = fps

        self.cap = None

        self.frame_count = 0
        self.start_time = None
        self.current_fps = 0.0

    # ---------------------------------------------------------
    # OPEN CAMERA
    # ---------------------------------------------------------

    def open(self):
        """
        Open the selected camera and configure it.
        """

        print(
            f"[NETRA Camera] Opening camera {self.camera_id}..."
        )

        self.cap = cv2.VideoCapture(self.camera_id)

        if not self.cap.isOpened():
            self.cap = None

            raise RuntimeError(
                f"[NETRA Camera] Unable to open camera "
                f"{self.camera_id}"
            )

        # Set resolution
        self.cap.set(
            cv2.CAP_PROP_FRAME_WIDTH,
            self.width
        )

        self.cap.set(
            cv2.CAP_PROP_FRAME_HEIGHT,
            self.height
        )

        # Request FPS
        self.cap.set(
            cv2.CAP_PROP_FPS,
            self.target_fps
        )

        # Read actual camera properties
        actual_width = int(
            self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        actual_height = int(
            self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        actual_fps = self.cap.get(
            cv2.CAP_PROP_FPS
        )

        print(
            f"[NETRA Camera] Camera {self.camera_id} "
            f"opened successfully"
        )

        print(
            f"[NETRA Camera] Resolution: "
            f"{actual_width}x{actual_height}"
        )

        print(
            f"[NETRA Camera] Requested FPS: "
            f"{self.target_fps}"
        )

        print(
            f"[NETRA Camera] Reported FPS: "
            f"{actual_fps:.1f}"
        )

        self.start_time = time.perf_counter()
        self.frame_count = 0

    # ---------------------------------------------------------
    # READ FRAME
    # ---------------------------------------------------------

    def read(self):
        """
        Capture one frame from the camera.

        Returns:
            frame: OpenCV BGR image
        """

        if self.cap is None:
            raise RuntimeError(
                "[NETRA Camera] Camera is not opened"
            )

        ret, frame = self.cap.read()

        if not ret or frame is None:
            raise RuntimeError(
                "[NETRA Camera] Failed to capture frame"
            )

        self.frame_count += 1

        self._update_fps()

        return frame

    # ---------------------------------------------------------
    # FPS
    # ---------------------------------------------------------

    def _update_fps(self):
        """
        Calculate actual camera capture FPS.
        """

        if self.start_time is None:
            return

        elapsed = (
            time.perf_counter()
            - self.start_time
        )

        if elapsed > 0:
            self.current_fps = (
                self.frame_count / elapsed
            )

    def get_fps(self) -> float:
        """
        Return current measured FPS.
        """

        return self.current_fps

    # ---------------------------------------------------------
    # CAMERA INFORMATION
    # ---------------------------------------------------------

    def get_resolution(self):
        """
        Return actual camera resolution.
        """

        if self.cap is None:
            return None

        width = int(
            self.cap.get(
                cv2.CAP_PROP_FRAME_WIDTH
            )
        )

        height = int(
            self.cap.get(
                cv2.CAP_PROP_FRAME_HEIGHT
            )
        )

        return width, height

    # ---------------------------------------------------------
    # STATUS
    # ---------------------------------------------------------

    def is_opened(self) -> bool:
        """
        Check whether camera is currently open.
        """

        return (
            self.cap is not None
            and self.cap.isOpened()
        )

    # ---------------------------------------------------------
    # RELEASE
    # ---------------------------------------------------------

    def release(self):
        """
        Release camera resources safely.
        """

        if self.cap is not None:

            self.cap.release()
            self.cap = None

        cv2.destroyAllWindows()

        print(
            "[NETRA Camera] Camera released"
        )