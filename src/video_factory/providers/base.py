"""Abstract provider interface so local ComfyUI workers and external APIs share one contract."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from video_factory.api.schemas import VideoGenerationRequest


@dataclass
class GenerationResult:
    local_path: str
    meta: dict[str, Any]
    metrics: dict[str, Any]
    worker_id: str


class BaseVideoProvider(ABC):
    @abstractmethod
    def health(self) -> bool:
        """Return True if this provider/worker is reachable and ready."""

    @abstractmethod
    def generate(self, task_id: str, req: VideoGenerationRequest, output_dir: str) -> GenerationResult:
        """Run video generation (plus optional 1080p upscaling) and return final verified local file."""
