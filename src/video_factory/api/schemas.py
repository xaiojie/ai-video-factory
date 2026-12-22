"""Pydantic API schemas and MiniMax H3 dimension/frame alignment helpers."""
from __future__ import annotations

from enum import Enum
from typing import Any, Optional
from pydantic import BaseModel, Field


class VideoMode(str, Enum):
    t2va = "t2va"
    i2va = "i2va"
    fl2va = "fl2va"
    ref2va = "ref2va"
    director_continuous = "director_continuous"


class AspectRatio(str, Enum):
    landscape_16x9 = "16:9"
    portrait_9x16 = "9:16"
    square_1x1 = "1:1"


class ResolutionTier(str, Enum):
    draft_480p = "480p"
    standard_720p = "720p"
    cinema_1080p = "1080p"


class QualityTier(str, Enum):
    fast_4step = "fast_4step"
    high_8step = "high_8step"


class TaskStatus(str, Enum):
    queued = "queued"
    running = "running"
    upscaling = "upscaling"
    succeeded = "succeeded"
    failed = "failed"


def snap_h3_frames(duration_sec: float, fps: int = 24) -> int:
    """Snap target duration (seconds) to MiniMax H3's valid 17k + 5 frame grid."""
    raw = max(5, round(duration_sec * fps))
    rem = raw % 17
    delta = (5 - rem) % 17
    return raw + delta


def resolve_base_canvas(aspect_ratio: AspectRatio, tier: ResolutionTier) -> tuple[int, int]:
    """Return (width, height) divisible by 32 for MiniMax H3 native generation.

    For `1080p`, MiniMax H3 generates at 720p base canvas and FlashVSR-v1.1 2x supersamples to true 1080p.
    """
    if tier == ResolutionTier.draft_480p:
        return {
            AspectRatio.landscape_16x9: (832, 480),
            AspectRatio.portrait_9x16: (480, 832),
            AspectRatio.square_1x1: (640, 640),
        }[aspect_ratio]
    return {
        AspectRatio.landscape_16x9: (1280, 704),
        AspectRatio.portrait_9x16: (704, 1280),
        AspectRatio.square_1x1: (960, 960),
    }[aspect_ratio]


def resolve_output_1080p(aspect_ratio: AspectRatio) -> tuple[int, int]:
    return {
        AspectRatio.landscape_16x9: (1920, 1080),
        AspectRatio.portrait_9x16: (1080, 1920),
        AspectRatio.square_1x1: (1440, 1440),
    }[aspect_ratio]


class ReferenceInputs(BaseModel):
    first_frame: Optional[str] = Field(default=None, description="ComfyUI input-relative path or URL for I2VA/FL2VA start frame")
    last_frame: Optional[str] = Field(default=None, description="ComfyUI input-relative path or URL for FL2VA end frame")
    ref_images: list[str] = Field(default_factory=list, description="Up to 9 reference image paths for Ref2VA/Director")


class VideoGenerationRequest(BaseModel):
    mode: VideoMode = VideoMode.t2va
    preset: Optional[str] = Field(default=None, description="Optional preset name under configs/presets/")
    prompt: str = Field(..., min_length=2, description="Visual + dialogue + audio prompt")
    segment_prompts: list[str] = Field(default_factory=list, description="Optional explicit per-segment prompts for director_continuous")
    aspect_ratio: AspectRatio = AspectRatio.portrait_9x16
    duration_sec: float = Field(default=10.0, ge=2.0, le=60.0)
    resolution: ResolutionTier = ResolutionTier.standard_720p
    quality: QualityTier = QualityTier.fast_4step
    seed: int = Field(default=202601, ge=0)
    references: ReferenceInputs = Field(default_factory=ReferenceInputs)
    callback_url: Optional[str] = None


class TaskCreateResponse(BaseModel):
    task_id: str
    status: TaskStatus


class TaskDetailResponse(BaseModel):
    task_id: str
    status: TaskStatus
    progress: int = 0
    worker_id: Optional[str] = None
    video_url: Optional[str] = None
    local_path: Optional[str] = None
    meta: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = None
    created_at: str
    updated_at: str
