# NETRA Perception System

**Project:** NETRA
**Module:** AI Perception
**Version:** v0.1
**Development Phase:** Day 7
**Status:** Working Prototype

---

# 1. Overview

NETRA Perception is the first AI layer of the NETRA system.

Its primary responsibility is to convert raw sensor data into structured information that can be consumed by higher-level NETRA modules.

Current implementation focuses on camera-based visual perception.

The current pipeline is:

Camera
↓
Frame Capture
↓
Preprocessing
↓
Object Detection
↓
Structured Perception Result
↓
Visualization

---

# 2. Current Capabilities

The Day 7 prototype currently supports:

- Camera capture
- OpenCV frame processing
- YOLOv8 object detection
- CUDA GPU inference
- CPU fallback
- Confidence thresholding
- Bounding box extraction
- Object classification
- Detection latency measurement
- Structured perception output
- Real-time visualization
- Graceful shutdown

---

# 3. Architecture

```text
                    NETRA PERCEPTION
                           │
                           ▼
                    ┌─────────────┐
                    │   Camera    │
                    └──────┬──────┘
                           │
                           ▼
                    ┌─────────────┐
                    │ Preprocessor│
                    └──────┬──────┘
                           │
                           ▼
                    ┌─────────────┐
                    │  Detector   │
                    └──────┬──────┘
                           │
                           ▼
                    ┌─────────────┐
                    │   YOLOv8    │
                    └──────┬──────┘
                           │
                     CUDA / CPU
                           │
                           ▼
                  ┌──────────────────┐
                  │ PerceptionResult │
                  └────────┬─────────┘
                           │
                           ▼
                    Visualization
```

---

# 4. Directory Structure

```text
NETRA/
│
├── ai/
│   │
│   ├── interfaces/
│   │   ├── __init__.py
│   │   └── schemas.py
│   │
│   └── perception/
│       ├── __init__.py
│       ├── camera.py
│       ├── detector.py
│       ├── preprocessor.py
│       └── pipeline.py
│
├── scripts/
│   ├── __init__.py
│   ├── day5_camera_test.py
│   ├── day6_detection_test.py
│   └── day7_vision_test.py
│
├── models/
│   └── yolov8n.pt
│
├── tests/
│   ├── __init__.py
│   ├── test_camera.py
│   ├── test_detector.py
│   └── test_pipeline.py
│
├── configs/
│   └── perception.yaml
│
└── docs/
    └── perception.md
```

---

# 5. Camera Module

File:

```text
ai/perception/camera.py
```

The camera module is responsible for acquiring visual sensor data.

Current responsibilities:

* Open camera
* Configure resolution
* Configure FPS
* Capture frames
* Return frames to the perception pipeline
* Release camera resources

Conceptual interface:

```text
Camera
   │
   ├── open()
   │
   ├── read()
   │
   ├── get_fps()
   │
   └── release()
```

Output:

```text
Raw camera frame
```

---

# 6. Preprocessor

File:

```text
ai/perception/preprocessor.py
```

The preprocessor prepares raw sensor data before inference.

The module is designed to eventually handle:

* Image resizing
* Color conversion
* Normalization
* Input validation
* Image formatting
* Model-specific preprocessing

Current implementation is intentionally lightweight.

Future versions will expand preprocessing as additional perception models are introduced.

---

# 7. Detector

File:

```text
ai/perception/detector.py
```

The detector performs object detection using YOLOv8.

Pipeline:

```text
Frame
 ↓
YOLOv8
 ↓
Bounding Boxes
 ↓
Class IDs
 ↓
Class Labels
 ↓
Confidence Scores
```

The detector automatically selects the available compute device:

```text
CUDA available
      │
      ├── YES → CUDA
      │
      └── NO  → CPU
```

Example:

```text
[NETRA AI] Using Device: cuda
```

---

# 8. Detection Output

Each detected object contains:

```text
Object
├── ID
├── Class ID
├── Label
├── Confidence
└── Bounding Box
```

Example:

```text
Object:
    class_id: 0
    label: person
    confidence: 0.91

BoundingBox:
    xmin: 120
    ymin: 80
    xmax: 340
    ymax: 450
```

---

# 9. Data Schemas

File:

```text
ai/interfaces/schemas.py
```

The perception module uses structured data contracts.

Main schemas:

```text
BoundingBox
DetectedObject
PerceptionResult
```

Conceptual structure:

```text
PerceptionResult
│
├── frame_id
├── latency_ms
└── objects
      │
      ├── DetectedObject
      │     ├── class_id
      │     ├── label
      │     ├── confidence
      │     └── bbox
      │
      └── DetectedObject
```

This allows the perception layer to communicate with future NETRA modules without depending directly on YOLO's internal output format.

---

# 10. Vision Pipeline

File:

```text
ai/perception/pipeline.py
```

The pipeline combines the camera and detector into one unified perception system.

Flow:

```text
Camera
   ↓
Capture Frame
   ↓
Preprocessing
   ↓
Detection
   ↓
PerceptionResult
   ↓
Annotation
   ↓
Display
```

The pipeline maintains:

```text
running
frame_count
camera
detector
```

---

# 11. Hardware Acceleration

NETRA automatically checks PyTorch CUDA availability.

Logic:

```python
device = "cuda" if torch.cuda.is_available() else "cpu"
```

Therefore:

```text
NVIDIA GPU available
        ↓
CUDA inference

NVIDIA GPU unavailable
        ↓
CPU inference
```

This allows the same codebase to run on both development machines and systems without a GPU.

---

# 12. GPU Warmup

The detector performs a model warmup using a dummy frame.

Purpose:

* Initialize CUDA context
* Initialize model execution
* Reduce first-inference latency
* Detect device/model issues early

Conceptually:

```text
Model Load
    ↓
Dummy Frame
    ↓
Inference
    ↓
GPU Warmup Complete
    ↓
Real Camera Inference
```

---

# 13. Confidence Threshold

Current default confidence threshold:

```text
0.45
```

Only detections satisfying the confidence threshold are returned.

Example:

```text
Person: 0.91  → accepted
Car:    0.73  → accepted
Dog:    0.32  → rejected
```

The threshold can be adjusted depending on the application.

---

# 14. Inference Latency

The detector measures inference latency using:

```python
time.perf_counter()
```

The result is reported in milliseconds.

Example:

```text
Inference: 24.6 ms
```

Lower latency is important for real-time perception systems.

Future benchmarking will measure:

* Average latency
* Minimum latency
* Maximum latency
* FPS
* GPU utilization
* VRAM usage

---

# 15. Visualization

The Day 7 prototype provides real-time visualization.

The display contains:

```text
NETRA VISION v0.1

Device: CUDA
Objects: 2
Camera FPS: 28.4
Inference: 24.6 ms
```

Detected objects are displayed using bounding boxes.

Example:

```text
┌───────────────────────────────────────┐
│ NETRA VISION v0.1                     │
│ Device: cuda                          │
│ Objects: 1                            │
│                                       │
│       ┌───────────────┐               │
│       │    person     │               │
│       │     0.91      │               │
│       └───────────────┘               │
│                                       │
└───────────────────────────────────────┘
```

---

# 16. Day 5 → Day 7 Progress

## Day 5

Camera subsystem implemented.

```text
Camera
  ↓
OpenCV
  ↓
Live Frames
```

Status:

```text
COMPLETE
```

---

## Day 6

Object detection implemented.

```text
Frame
  ↓
YOLOv8
  ↓
Objects
```

CUDA acceleration and CPU fallback implemented.

Status:

```text
COMPLETE
```

---

## Day 7

Camera and detection integrated into a unified vision pipeline.

```text
Camera
  ↓
Preprocessor
  ↓
Detector
  ↓
YOLOv8
  ↓
PerceptionResult
  ↓
Visualization
```

Status:

```text
COMPLETE
```

---

# 17. Day 7 Validation

The Day 7 test is executed using:

```powershell
python -m scripts.day7_vision_test
```

Expected behavior:

```text
[NETRA] Vision Pipeline is running.
```

During execution:

```text
[NETRA] Frame: 1 | Objects: 0 | Inference: 25.21 ms
[NETRA] Frame: 2 | Objects: 1 | Inference: 24.71 ms
[NETRA] Frame: 3 | Objects: 1 | Inference: 24.32 ms
```

The user can terminate the pipeline using:

```text
Q
```

or:

```text
ESC
```

The system must release the camera and destroy OpenCV windows during shutdown.

---

# 18. Current Limitations

NETRA Perception v0.1 currently has several limitations.

### Detection

Currently:

```text
2D object detection
```

Only.

No:

```text
Tracking
3D perception
Depth estimation
Segmentation
Sensor fusion
```

yet.

### Sensor Support

Currently:

```text
Camera
```

Future:

```text
Camera
LiDAR
IMU
GPS
Depth
```

### Intelligence

Current system detects objects but does not understand their relationships or mission context.

Future versions will introduce:

```text
Object Tracking
        ↓
3D Perception
        ↓
Sensor Fusion
        ↓
World Model
        ↓
Multimodal Reasoning
```

---

# 19. Future Architecture

The long-term NETRA perception architecture is:

```text
                 SENSOR INPUTS
                      │
        ┌─────────────┼─────────────┐
        │             │             │
      Camera        LiDAR          IMU
        │             │             │
        └─────────────┼─────────────┘
                      │
                      ▼
                PREPROCESSING
                      │
                      ▼
                  PERCEPTION
                      │
        ┌─────────────┼─────────────┐
        │             │             │
   Detection      Tracking       Depth
        │             │             │
        └─────────────┼─────────────┘
                      │
                      ▼
                SENSOR FUSION
                      │
                      ▼
                  WORLD MODEL
                      │
                      ▼
             MULTIMODAL REASONING
                      │
                      ▼
              MISSION INTELLIGENCE
```

---

# 20. Roadmap

## Week 1 — Foundations

```text
Camera
Detection
GPU inference
Vision Pipeline
```

Status:

```text
COMPLETE
```

---

## Week 2 — Advanced Computer Vision

Planned:

```text
NMS
IoU
Confidence
Precision
Recall
mAP
Segmentation
```

---

## Week 3 — Tracking

Planned:

```text
Object Tracking
Track IDs
Kalman Filter
Motion Estimation
Occlusion Handling
```

---

## Week 4 — 3D Perception

Planned:

```text
Depth
Stereo Vision
Point Clouds
Coordinate Transformations
LiDAR
Open3D
```

---

## Week 5 — Sensor Fusion

Planned:

```text
Camera
LiDAR
IMU
GPS
     ↓
Coordinate Frames
     ↓
Kalman Filter
     ↓
Unified State
```

---

## Week 6 — World Model

Planned:

```text
WorldState
├── vehicle
├── objects
├── obstacles
├── terrain
├── motion
├── mission
└── confidence
```

---

## Week 7 — Multimodal Intelligence

Planned:

```text
Image
+
World State
+
Mission
     ↓
Multimodal Model
     ↓
Reasoning
```

---

## Week 8 — Optimization

Planned:

```text
PyTorch
   ↓
ONNX
   ↓
TensorRT
   ↓
Edge Inference
```

---

# 21. Day 7 Milestone

NETRA Perception v0.1 has achieved:

* [x] Camera input
* [x] OpenCV integration
* [x] YOLOv8 detection
* [x] CUDA inference
* [x] CPU fallback
* [x] Confidence filtering
* [x] Bounding box extraction
* [x] Structured perception output
* [x] Inference latency measurement
* [x] Real-time visualization
* [x] Graceful shutdown
* [x] Unified vision pipeline

---

# 22. Next Milestone

The next major milestone is:

```text
NETRA Perception v0.2
```

with:

```text
Detection
+
Segmentation
+
Better metrics
+
Object tracking
```

The immediate next development phase is **Advanced Computer Vision**.

---

# 23. Engineering Principle

NETRA perception should remain modular.

Each component should have a clear responsibility:

```text
camera.py
    → Sensor acquisition

preprocessor.py
    → Input preparation

detector.py
    → Object detection

schemas.py
    → Data contracts

pipeline.py
    → Module orchestration
```

This architecture allows individual components to be replaced without rewriting the complete perception system.

Example:

```text
YOLOv8
   ↓
YOLOv11
   ↓
RT-DETR
   ↓
Future NETRA Detector
```

The rest of the perception pipeline should remain compatible as long as the detector produces the required structured output.

---

# NETRA Perception v0.1

**Status:** Working Prototype

**Completed:** Day 7

**Primary achievement:**

```text
Camera
   ↓
Visual Perception
   ↓
Object Detection
   ↓
Structured Intelligence
```

This forms the foundation for the future NETRA perception, sensor fusion, world-model, and multimodal intelligence systems.