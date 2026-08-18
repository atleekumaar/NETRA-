import numpy as np

from ai.perception.detector import NetraPerceptionEngine


def test_detector_initialization():
    """
    Test NETRA perception engine initialization.
    """

    detector = NetraPerceptionEngine(
        model_weight="models/yolov8n.pt",
        conf_thresh=0.45
    )

    assert detector is not None
    assert detector.conf_thresh == 0.45


def test_detector_blank_frame():
    """
    Test detector inference on a blank image.
    """

    detector = NetraPerceptionEngine(
        model_weight="models/yolov8n.pt",
        conf_thresh=0.45
    )

    frame = np.zeros(
        (480, 640, 3),
        dtype=np.uint8
    )

    result = detector.infer(frame)

    assert result is not None
    assert result.objects is not None
    assert isinstance(result.objects, list)


def test_detector_result_schema():
    """
    Verify that detector returns a structured
    PerceptionResult.
    """

    detector = NetraPerceptionEngine(
        model_weight="models/yolov8n.pt",
        conf_thresh=0.45
    )

    frame = np.zeros(
        (480, 640, 3),
        dtype=np.uint8
    )

    result = detector.infer(
        frame,
        frame_id="test_frame"
    )

    assert result.frame_id == "test_frame"
    assert result.latency_ms >= 0