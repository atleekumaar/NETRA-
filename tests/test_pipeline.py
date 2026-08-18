from ai.perception.pipeline import NetraVisionPipeline


def test_pipeline_initialization():
    """
    Test NETRA Vision Pipeline initialization.
    """

    pipeline = NetraVisionPipeline()

    assert pipeline is not None
    assert pipeline.camera is not None
    assert pipeline.detector is not None
    assert pipeline.running is False
    assert pipeline.frame_count == 0


def test_pipeline_start_stop():
    """
    Test that NETRA Vision Pipeline can start
    and stop correctly.

    Requires a working camera.
    """

    pipeline = NetraVisionPipeline()

    try:
        pipeline.start()

        assert pipeline.running is True
        assert pipeline.frame_count == 0

    finally:
        pipeline.stop()

    assert pipeline.running is False


def test_pipeline_process():
    """
    Test processing one camera frame.

    Requires a working camera.
    """

    pipeline = NetraVisionPipeline()

    try:
        pipeline.start()

        frame, perception_result = pipeline.process()

        assert frame is not None
        assert perception_result is not None

        assert pipeline.frame_count == 1

        assert perception_result.objects is not None
        assert perception_result.latency_ms >= 0

    finally:
        pipeline.stop()


def test_pipeline_annotate():
    """
    Test NETRA frame annotation.
    """

    pipeline = NetraVisionPipeline()

    try:
        pipeline.start()

        frame, perception_result = pipeline.process()

        annotated = pipeline.annotate(
            frame,
            perception_result
        )

        assert annotated is not None
        assert annotated.shape == frame.shape

    finally:
        pipeline.stop()


def test_pipeline_context_manager():
    """
    Test NETRA Vision Pipeline context manager.
    """

    with NetraVisionPipeline() as pipeline:

        assert pipeline.running is True

    assert pipeline.running is False