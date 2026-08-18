# NETRA 👁️
> **AI-Powered Perception and Multimodal Intelligence System**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Version](https://img.shields.io/badge/version-v0.1-green.svg)](https://github.com/atleekumaar/NETRA-)
  
   **NETRA** is an autonomous perception and spatial intelligence framework designed for edge AI and real-time computer vision workflows. It bridges live camera ingestion, deep learning inference, structured schema contracts, and downstream decision pipelines.

---

## 🚀 Key Features (v0.1)

- **Real-Time Video Pipeline:** Thread-safe frame capture with configurable resolution and target FPS.
- **Hardware-Aware Acceleration:** Automatic device detection (CUDA GPU acceleration with fallback to CPU).
- **YOLOv8 Object Detection:** High-speed inference with model warmup and latency tracking (~20–25 ms/frame).
- **Decoupled Data Contracts:** Standardized Pydantic schemas (`BoundingBox`, `DetectedObject`, `PerceptionResult`) for seamless integration with planning/control layers.
- **Live Annotated HUD:** Real-time visual overlay displaying bounding boxes, confidence scores, and runtime performance metrics.

---

## 📂 Project Structure

```text
NETRA-/
├── ai/
│   ├── interfaces/          # Pydantic schemas & standardized data contracts
│   └── perception/          # Camera ingestion, YOLOv8 detector, preprocessor, and pipeline
├── configs/                 # YAML configuration files (models, thresholds, camera settings)
├── docs/                    # Architecture documentation & API references
├── scripts/                 # Execution runners and standalone verification tests
├── tests/                   # Automated unit & integration tests
├── requirements.txt         # Project dependencies
└── README.md
```

---

## ⚙️ Getting Started

### 1. Prerequisites

- Python 3.10 or higher
- NVIDIA GPU with CUDA support (optional, CPU fallback supported)
- Web camera or video stream source

### 2. Installation

Clone the repository and set up a virtual environment:

```bash
git clone https://github.com/atleekumaar/NETRA-.git
cd NETRA-

# Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Running the Pipeline

To run the end-to-end perception test with live camera feed:

```bash
python -m scripts.day7_vision_test
```

Press `q` or `ESC` in the display window to exit.

---

## 📋 Structured Output Schema

NETRA produces standardized, decoupled JSON payloads for downstream robotics, tracking, or world-modeling modules:

```json
{
  "frame_id": 108,
  "timestamp": 1724000000.123,
  "latency_ms": 23.4,
  "objects": [
    {
      "class_id": 0,
      "label": "person",
      "confidence": 0.92,
      "bbox": {
        "xmin": 140,
        "ymin": 65,
        "xmax": 320,
        "ymax": 460
      }
    }
  ]
}
```

---

## 🗺️ Roadmap

- [x] **v0.1 — Foundations:** Camera stream ingestion, YOLOv8 inference, Pydantic schemas, and HUD display.
- [ ] **v0.2 — Tracking:** Multi-Object Tracking (ByteTrack / DeepSORT) and Kalman filtering.
- [ ] **v0.3 — 3D & Depth:** Monocular/Stereo depth estimation and spatial point cloud mapping.
- [ ] **v0.4 — Sensor Fusion:** Multi-sensor integration (Camera + LiDAR + IMU).
- [ ] **v0.5 — Multimodal Intelligence:** Contextual reasoning and edge optimization via TensorRT / ONNX.

---
