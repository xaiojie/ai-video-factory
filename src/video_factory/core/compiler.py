"""Dynamic compiler: VideoGenerationRequest + hardware profile -> ComfyUI prompt API graph."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from video_factory.api.schemas import (
    QualityTier,
    VideoGenerationRequest,
    VideoMode,
    resolve_base_canvas,
    snap_h3_frames,
)
from video_factory.core.director_planner import build_director_timeline_json


@dataclass(frozen=True)
class WorkerProfile:
    unet_fl2va: str
    unet_ref2va: str
    clip: str
    video_vae: str = "MiniMaxH3/minimax_h3_video_vae_fp16.safetensors"
    audio_vae: str = "MiniMaxH3/minimax_h3_audio_vae_fp32.safetensors"
    lora_fl2v_4step: str = "MiniMax_h3/lightx2v/minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors"
    lora_fl2v_8step: str = "MiniMax_h3/lightx2v/minimax_h3_fl2v_turbo_8step_v1.2_768p_comfyui_bf16.safetensors"
    lora_ref2v_4step: str = "MiniMax_h3/lightx2v/minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors"
    flashvsr_tile_size: int = 512


PROFILES: dict[str, WorkerProfile] = {
    "5090d": WorkerProfile(
        unet_fl2va="MiniMax-H3/Comfy-Org/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
        unet_ref2va="MiniMax-H3/Comfy-Org/minimax_h3_ref2va_pruned_int8_convrot.safetensors",
        clip="MiniMaxH3/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    ),
    "5090": WorkerProfile(
        unet_fl2va="MiniMax-H3/Comfy-Org/minimax_h3_fl2va_pruned_fp8_scaled.safetensors",
        unet_ref2va="MiniMax-H3/Comfy-Org/minimax_h3_ref2va_pruned_fp8_scaled.safetensors",
        clip="MiniMaxH3/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    ),
    "4090": WorkerProfile(
        unet_fl2va="MiniMax-H3/Comfy-Org/minimax_h3_fl2va_pruned_fp8_scaled.safetensors",
        unet_ref2va="MiniMax-H3/Comfy-Org/minimax_h3_ref2va_pruned_fp8_scaled.safetensors",
        clip="MiniMaxH3/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
        flashvsr_tile_size=256,
    ),
    "a100": WorkerProfile(
        unet_fl2va="MiniMax-H3/Comfy-Org/minimax_h3_hybrid_fl2va_ref2va_b25-49-int8.safetensors",
        unet_ref2va="MiniMax-H3/Comfy-Org/minimax_h3_hybrid_fl2va_ref2va_b25-49-int8.safetensors",
        clip="MiniMaxH3/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
    ),
    "h100": WorkerProfile(
        unet_fl2va="MiniMax-H3/Comfy-Org/minimax_h3_fl2va_pruned_fp8_scaled.safetensors",
        unet_ref2va="MiniMax-H3/Comfy-Org/minimax_h3_ref2va_pruned_fp8_scaled.safetensors",
        clip="MiniMaxH3/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
    ),
    "pro6000": WorkerProfile(
        unet_fl2va="MiniMax-H3/Comfy-Org/minimax_h3_fl2va_int8_convrot.safetensors",
        unet_ref2va="MiniMax-H3/Comfy-Org/minimax_h3_ref2va_int8_convrot.safetensors",
        clip="MiniMaxH3/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    ),
}


def compile_generation_graph(
    req: VideoGenerationRequest,
    profile_name: str = "5090d",
    filename_prefix: str = "vf_job",
) -> tuple[dict[str, Any], str]:
    """Compile request into (comfyui_prompt_dict, output_node_id)."""
    prof = PROFILES.get(profile_name, PROFILES["5090d"])
    width, height = resolve_base_canvas(req.aspect_ratio, req.resolution)

    is_ref = req.mode in (VideoMode.ref2va, VideoMode.director_continuous)
    unet_name = prof.unet_ref2va if is_ref else prof.unet_fl2va
    if req.quality == QualityTier.high_8step:
        lora_name = prof.lora_fl2v_8step
        steps, trans_step = 14, 9
    else:
        lora_name = prof.lora_ref2v_4step if is_ref else prof.lora_fl2v_4step
        steps, trans_step = 10, 7

    g: dict[str, Any] = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": unet_name, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": prof.clip, "type": "minimax", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": prof.video_vae}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": prof.audio_vae}},
        "5": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0], "lora_name": lora_name, "strength_model": 0.85}},
        "6": {"class_type": "MiniMaxH3MemoryEfficientSageAttentionPatch", "inputs": {"model": ["5", 0]}},
        "7": {"class_type": "MiniMaxH3SigmaShift", "inputs": {"model": ["6", 0], "shift_video": 12.0, "shift_audio": 3.0}},
    }

    if req.mode == VideoMode.director_continuous:
        anchor = req.references.ref_images[0] if req.references.ref_images else req.references.first_frame
        timeline_json = build_director_timeline_json(
            width=width,
            height=height,
            duration_sec=req.duration_sec,
            anchor_image=anchor,
            base_prompt=req.prompt,
            segment_prompts=req.segment_prompts or None,
            second_pass_high_steps=3,
        )
        director_steps = 10 if req.quality == QualityTier.high_8step else 8
        g["9"] = {"class_type": "BasicScheduler", "inputs": {"model": ["7", 0], "scheduler": "simple", "steps": director_steps, "denoise": 1.0}}
        g["13"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}}
        g["41"] = {
            "class_type": "MiniMaxH3TimelinePlanner",
            "inputs": {"width": width, "height": height, "generation_seconds": 7.3, "timeline_data": timeline_json},
        }
        g["30"] = {
            "class_type": "MiniMaxH3FiniteSegmentVideoSampler",
            "inputs": {
                "model": ["7", 0],
                "clip": ["2", 0],
                "vae": ["3", 0],
                "audio_vae": ["4", 0],
                "finite_plan": ["41", 2],
                "sampler": ["13", 0],
                "sigmas": ["9", 0],
                "seed": req.seed,
                "continue_audio_latent": True,
                "ref_image_size": "match",
            },
        }
        g["29"] = {
            "class_type": "SaveVideo",
            "inputs": {"video": ["30", 1], "filename_prefix": filename_prefix, "format": "mp4", "codec": "h264"},
        }
        return g, "29"

    frames = snap_h3_frames(req.duration_sec)
    if req.mode in (VideoMode.i2va, VideoMode.fl2va):
        node8_in: dict[str, Any] = {
            "clip": ["2", 0],
            "vae": ["3", 0],
            "prompt": req.prompt,
            "width": width,
            "height": height,
            "length": frames,
        }
        if req.references.first_frame:
            g["20"] = {"class_type": "LoadImage", "inputs": {"image": req.references.first_frame}}
            node8_in["first_frame"] = ["20", 0]
        if req.mode == VideoMode.fl2va and req.references.last_frame:
            g["21"] = {"class_type": "LoadImage", "inputs": {"image": req.references.last_frame}}
            node8_in["last_frame"] = ["21", 0]
        g["8"] = {"class_type": "MiniMaxH3ImageToVideo", "inputs": node8_in}
    else:
        node8_in = {
            "clip": ["2", 0],
            "vae": ["3", 0],
            "audio_vae": ["4", 0],
            "prompt": req.prompt,
            "width": width,
            "height": height,
            "length": frames,
            "ref_image_size": "match",
        }
        for idx, ref_img in enumerate(req.references.ref_images[:9]):
            nid = str(20 + idx)
            g[nid] = {"class_type": "LoadImage", "inputs": {"image": ref_img}}
            node8_in[f"ref_images.ref_image_{idx}"] = [nid, 0]
        g["8"] = {"class_type": "MiniMaxH3ReferenceToVideo", "inputs": node8_in}

    g.update({
        "9": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["8", 0]}},
        "10": {"class_type": "BasicScheduler", "inputs": {"model": ["7", 0], "scheduler": "simple", "steps": steps, "denoise": 1.0}},
        "11": {"class_type": "H3SigmaRefiner", "inputs": {"sigmas": ["10", 0], "extra_steps": 1, "start_at_sigma": 0.7, "end_at_sigma": 0.0, "spacing": "cosine"}},
        "12": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "13": {
            "class_type": "SelfLiftAvatarH3Sampler",
            "inputs": {
                "low_res_model": ["7", 0],
                "positive": ["8", 0],
                "negative": ["9", 0],
                "vae": ["3", 0],
                "latent_image": ["8", 1],
                "sampler": ["12", 0],
                "sigmas": ["11", 0],
                "seed": req.seed,
                "cfg": 1.0,
                "transition_step": trans_step,
                "lowres_scale": 0.5,
                "rho": 0.0,
                "w_min": 0.5,
                "w_max": 1.0,
                "upscaler_model": "h3_upscaler_lms_v0.1.safetensors",
                "highres_tiling": False,
            },
        },
        "14": {"class_type": "VAEDecode", "inputs": {"samples": ["13", 0], "vae": ["3", 0]}},
        "15": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["13", 0], "vae": ["4", 0]}},
        "16": {
            "class_type": "VHS_VideoCombine",
            "inputs": {
                "images": ["14", 0],
                "audio": ["15", 0],
                "frame_rate": 24,
                "loop_count": 0,
                "filename_prefix": filename_prefix,
                "format": "video/h264-mp4",
                "pix_fmt": "yuv420p",
                "crf": 14,
                "save_metadata": True,
                "trim_to_audio": False,
                "pingpong": False,
                "save_output": True,
            },
        },
    })
    return g, "16"


def compile_flashvsr_graph(
    input_video_name: str,
    output_prefix: str,
    seed: int = 202601,
    tile_size: int = 512,
    tile_overlap: int = 32,
) -> tuple[dict[str, Any], str]:
    """Compile FlashVSR-v1.1 2x temporal super-resolution graph."""
    g = {
        "1": {
            "class_type": "VHS_LoadVideo",
            "inputs": {
                "video": input_video_name,
                "force_rate": 0,
                "custom_width": 0,
                "custom_height": 0,
                "frame_load_cap": 0,
                "skip_first_frames": 0,
                "select_every_nth": 1,
                "format": "AnimateDiff",
            },
        },
        "2": {
            "class_type": "FlashVSRInitPipe",
            "inputs": {
                "model": "FlashVSR-v1.1",
                "mode": "tiny-long",
                "alt_vae": "Wan2.1_VAE.pth",
                "force_offload": True,
                "precision": "bf16",
                "device": "auto",
                "attention_mode": "sparse_sage_attention",
            },
        },
        "3": {
            "class_type": "FlashVSRNodeAdv",
            "inputs": {
                "pipe": ["2", 0],
                "frames": ["1", 0],
                "scale": 2,
                "color_fix": True,
                "tiled_vae": True,
                "tiled_dit": True,
                "tile_size": tile_size,
                "tile_overlap": tile_overlap,
                "unload_dit": False,
                "sparse_ratio": 2.0,
                "kv_ratio": 3.0,
                "local_range": 11,
                "seed": seed,
            },
        },
        "4": {
            "class_type": "VHS_VideoCombine",
            "inputs": {
                "images": ["3", 0],
                "audio": ["1", 2],
                "frame_rate": 24,
                "loop_count": 0,
                "filename_prefix": output_prefix,
                "format": "video/h264-mp4",
                "pix_fmt": "yuv420p",
                "crf": 14,
                "save_metadata": True,
                "trim_to_audio": False,
                "pingpong": False,
                "save_output": True,
            },
        },
    }
    return g, "4"
