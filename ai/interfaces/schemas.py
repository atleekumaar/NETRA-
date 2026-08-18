from pydantic import BaseModel, Field
from typing import List, Optional
import time

class BoundingBox(BaseModel):
    xmin: float = Field(..., description="Top-left X coordinate in pixel space")
    ymin: float = Field(..., description="Top-left Y coordinate in pixel space")
    xmax: float = Field(..., description="Bottom-right X coordinate in pixel space")
    ymax: float = Field(..., description="Bottom-right Y coordinate in pixel space")

class DetectedObject(BaseModel):
    id: Optional[int] = Field(default=None, description="Tracking ID (None if tracking inactive)")
    label: str = Field(..., description="Class name, e.g., 'person', 'vehicle', 'obstacle'")
    class_id: int = Field(..., description="Numeric class ID")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Detection confidence score")
    bbox: BoundingBox
    position_3d: Optional[List[float]] = Field(default=None, description="[x, y, z] relative to camera frame in meters")
    velocity_3d: Optional[List[float]] = Field(default=None, description="[vx, vy, vz] in m/s")

class PerceptionResult(BaseModel):
    timestamp: float = Field(default_factory=time.time, description="Epoch timestamp of inference")
    frame_id: str = Field(default="camera_optical_frame", description="TF transform frame ID")
    latency_ms: float = Field(..., description="Inference latency in milliseconds")
    objects: List[DetectedObject] = Field(default_factory=list)