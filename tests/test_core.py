"""Unit tests for frame alignment, Director timeline math, and workflow graph compilation."""
import json

from video_factory.api.schemas import (
    AspectRatio,
    QualityTier,
    ReferenceInputs,
    ResolutionTier,
    VideoGenerationRequest,
    VideoMode,
    resolve_base_canvas,
    snap_h3_frames,
)
from video_factory.core.compiler import compile_flashvsr_graph, compile_generation_graph
from video_factory.core.director_planner import compute_segment_windows


def test_snap_h3_frames():
    assert snap_h3_frames(5.0) == 124
    assert snap_h3_frames(10.0) == 243
    assert snap_h3_frames(15.0) == 362
    for sec in (3.0, 5.0, 7.3, 10.0, 12.0, 15.0):
        f = snap_h3_frames(sec)
        assert f % 17 == 5


def test_base_canvas_divisible_by_32():
    for ar in AspectRatio:
        for tier in ResolutionTier:
            w, h = resolve_base_canvas(ar, tier)
            assert w % 32 == 0 and h % 32 == 0


def test_director_segment_windows():
    assert compute_segment_windows(7.0) == [(0, 175)]
    assert compute_segment_windows(13.0) == [(0, 175), (136, 311)]
    assert compute_segment_windows(24.0) == [(0, 175), (136, 311), (272, 447), (408, 583)]
    assert compute_segment_windows(30.0)[-1][1] == 719


def test_compile_director_and_ref2va():
    req = VideoGenerationRequest(
        mode=VideoMode.director_continuous,
        prompt="测试中文口播",
        aspect_ratio=AspectRatio.portrait_9x16,
        duration_sec=24.0,
        resolution=ResolutionTier.cinema_1080p,
        references=ReferenceInputs(ref_images=["anchor.png"]),
    )
    graph, out_node = compile_generation_graph(req, profile_name="5090d")
    assert out_node == "29"
    assert graph["2"]["inputs"]["clip_name"].endswith("nvfp4_awq.safetensors")
    td = json.loads(graph["41"]["inputs"]["timeline_data"])
    assert td["segmentConfig"]["count"] == 4

    req_ref = VideoGenerationRequest(
        mode=VideoMode.ref2va,
        prompt="三图锁定",
        quality=QualityTier.high_8step,
        references=ReferenceInputs(ref_images=["a.jpg", "b.jpg", "c.jpg"]),
    )
    g2, out2 = compile_generation_graph(req_ref, profile_name="a100")
    assert out2 == "16"
    assert g2["8"]["inputs"]["ref_images.ref_image_2"] == ["22", 0]
    assert g2["10"]["inputs"]["steps"] == 14


def test_compile_flashvsr():
    g, out = compile_flashvsr_graph("in.mp4", "out_1080p", tile_size=512)
    assert out == "4"
    assert g["3"]["inputs"]["tile_size"] == 512
