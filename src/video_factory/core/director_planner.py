"""Golden 7.3s segment timeline planner for 小黄瓜导演台 (MiniMaxH3TimelinePlanner)."""
from __future__ import annotations

import json
import math
import os
from typing import Optional

SEGMENT_FRAMES = 175   # 10 * 17 + 5 = 7.2917s @ 24fps (sweet-spot attention window)
STRIDE_FRAMES = 136    # 8 * 17 (overlap = 39 frames = 1.625s smooth latent continuation)
FPS = 24


def compute_segment_windows(duration_sec: float) -> list[tuple[int, int]]:
    """Return list of (startFrame, endFrame) windows closely matching `duration_sec`."""
    # Allow 4-frame (~0.17s) tolerance so 13.0s -> 2 segs (311f=12.96s) and 30.0s -> 5 segs (719f=29.96s)
    target_frames = max(SEGMENT_FRAMES, round(duration_sec * FPS) - 4)
    if target_frames <= SEGMENT_FRAMES:
        return [(0, SEGMENT_FRAMES)]
    extra = target_frames - SEGMENT_FRAMES
    count = 1 + math.ceil(extra / STRIDE_FRAMES)
    return [(i * STRIDE_FRAMES, i * STRIDE_FRAMES + SEGMENT_FRAMES) for i in range(count)]


def build_director_timeline_json(
    width: int,
    height: int,
    duration_sec: float,
    anchor_image: Optional[str],
    base_prompt: str,
    segment_prompts: Optional[list[str]] = None,
    second_pass_high_steps: int = 3,
) -> str:
    """Build valid version-10 `timeline_data` JSON for MiniMaxH3TimelinePlanner."""
    windows = compute_segment_windows(duration_sec)
    images = []
    img_ids = []
    if anchor_image:
        images.append({
            "id": "anchor_0",
            "file": anchor_image,
            "name": os.path.basename(anchor_image),
            "width": width,
            "height": height,
        })
        img_ids = ["anchor_0"]

    segments = []
    for idx, (sf, ef) in enumerate(windows):
        if segment_prompts and idx < len(segment_prompts):
            p_text = segment_prompts[idx]
        elif idx == 0:
            prefix = "For the target video, at 0.00 seconds, <Picture 1> is fully referenced.\n" if anchor_image else ""
            p_text = prefix + base_prompt
        else:
            prefix = (
                "For the target video, <Picture 1> calibrates the established subject seamlessly continuing without a cut.\n"
                if anchor_image
                else "Seamlessly continue the previous motion, lighting, and voice without a hard cut.\n"
            )
            p_text = prefix + base_prompt

        segments.append({
            "images": img_ids,
            "audios": [],
            "startFrame": sf,
            "endFrame": ef,
            "prompt": p_text,
        })

    timeline = {
        "version": 10,
        "fps": FPS,
        "globalPrompt": "",
        "secondPass": True,
        "secondPassModel": "h3_upscaler_lms_v0.1.safetensors",
        "secondPassHighSteps": second_pass_high_steps,
        "selection": {"start": 0, "duration": SEGMENT_FRAMES / FPS},
        "videoAudioEnabled": False,
        "videoClips": [],
        "images": images,
        "audios": [],
        "segmentConfig": {
            "count": len(segments),
            "activeIndex": 0,
            "mode": "timeline",
            "segments": segments,
        },
    }
    return json.dumps(timeline, ensure_ascii=False)
