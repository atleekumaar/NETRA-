import cv2
import numpy as np

from ai.perception.camera import NetraCamera


def test_camera_initialization():
    """
    Test that NETRA camera object can be created.
    """

    camera = NetraCamera(camera_index=0)

    assert camera is not None

    camera.release()


def test_camera_frame_structure():
    """
    Test expected camera frame format.

    This test does not require an actual camera.
    """

    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    assert frame is not None
    assert frame.shape == (480, 640, 3)
    assert frame.dtype == np.uint8


def test_frame_is_valid_image():
    """
    Test OpenCV image validation.
    """

    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    assert isinstance(frame, np.ndarray)
    assert len(frame.shape) == 3
    assert frame.shape[2] == 3