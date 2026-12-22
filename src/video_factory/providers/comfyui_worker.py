"""ComfyUI HTTP worker provider supporting MiniMax H3 + automatic FlashVSR 1080P chaining."""
from __future__ import annotations

import os
import time
from typing import Any

import httpx

from video_factory.api.schemas import ResolutionTier, VideoGenerationRequest, resolve_output_1080p
from video_factory.core.compiler import compile_flashvsr_graph, compile_generation_graph
from video_factory.core.postprocess import finalize_mp4
from video_factory.providers.base import BaseVideoProvider, GenerationResult


class ComfyUIWorker(BaseVideoProvider):
    def __init__(
        self,
        worker_id: str = "local-comfy-01",
        base_url: str = "http://127.0.0.1:8188",
        profile: str = "5090d",
        flashvsr_tile_size: int = 512,
    ) -> None:
        self.worker_id = worker_id
        self.base_url = base_url.rstrip("/")
        self.profile = profile
        self.flashvsr_tile_size = flashvsr_tile_size

    def health(self) -> bool:
        try:
            r = httpx.get(f"{self.base_url}/system_stats", timeout=5.0)
            return r.status_code == 200
        except Exception:
            return False

    def free_vram(self, unload_models: bool = True) -> None:
        try:
            httpx.post(
                f"{self.base_url}/free",
                json={"unload_models": unload_models, "free_memory": True},
                timeout=15.0,
            )
            time.sleep(2.0)
        except Exception:
            pass

    def _submit_and_wait(self, graph: dict[str, Any], preferred_node: str, poll_sec: float = 3.0) -> tuple[str, str]:
        resp = httpx.post(f"{self.base_url}/prompt", json={"prompt": graph}, timeout=30.0)
        resp.raise_for_status()
        prompt_id = resp.json()["prompt_id"]

        while True:
            time.sleep(poll_sec)
            h = httpx.get(f"{self.base_url}/history/{prompt_id}", timeout=30.0)
            h.raise_for_status()
            data = h.json()
            if prompt_id in data:
                rec = data[prompt_id]
                st = rec.get("status", {})
                if st.get("status_str") == "error":
                    raise RuntimeError(f"ComfyUI execution failed: {st}")
                outputs = rec.get("outputs", {})
                for nid in [preferred_node] + list(outputs.keys()):
                    nout = outputs.get(nid, {})
                    if isinstance(nout, dict):
                        for key in ("gifs", "videos", "images"):
                            for item in nout.get(key, []) or []:
                                if isinstance(item, dict) and str(item.get("filename", "")).endswith((".mp4", ".mov", ".webm")):
                                    return item["filename"], item.get("subfolder", "")
                raise RuntimeError(f"No video artifact found in outputs for {prompt_id}")

    def _download_output(self, filename: str, subfolder: str, dst_path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
        params = {"filename": filename, "subfolder": subfolder, "type": "output"}
        with httpx.stream("GET", f"{self.base_url}/view", params=params, timeout=120.0) as r:
            r.raise_for_status()
            with open(dst_path, "wb") as f:
                for chunk in r.iter_bytes(262144):
                    f.write(chunk)

    def _upload_input(self, local_path: str, upload_name: str) -> str:
        with open(local_path, "rb") as f:
            files = {"image": (upload_name, f, "video/mp4")}
            r = httpx.post(f"{self.base_url}/upload/image", files=files, data={"overwrite": "true"}, timeout=120.0)
            r.raise_for_status()
            return r.json().get("name", upload_name)

    def generate(self, task_id: str, req: VideoGenerationRequest, output_dir: str) -> GenerationResult:
        t0 = time.time()
        metrics: dict[str, Any] = {}

        # Stage 1: MiniMax H3 base generation
        graph, out_node = compile_generation_graph(req, profile_name=self.profile, filename_prefix=f"{task_id}_base")
        fname, sub = self._submit_and_wait(graph, out_node)
        raw_base = os.path.join(output_dir, f"{task_id}_raw_base.mp4")
        self._download_output(fname, sub, raw_base)
        metrics["h3_gen_sec"] = round(time.time() - t0, 1)

        final_path = os.path.join(output_dir, f"{task_id}.mp4")

        # Stage 2: Optional FlashVSR-v1.1 2x -> true 1080p supersampling
        if req.resolution == ResolutionTier.cinema_1080p:
            t_vsr = time.time()
            self.free_vram(unload_models=True)
            uploaded_name = self._upload_input(raw_base, f"{task_id}_in.mp4")
            try:
                vsr_g, vsr_node = compile_flashvsr_graph(
                    uploaded_name, f"{task_id}_vsr", seed=req.seed, tile_size=self.flashvsr_tile_size
                )
                v_fname, v_sub = self._submit_and_wait(vsr_g, vsr_node)
            except RuntimeError as e:
                if "out of memory" in str(e).lower() and self.flashvsr_tile_size > 256:
                    self.free_vram(unload_models=True)
                    vsr_g, vsr_node = compile_flashvsr_graph(
                        uploaded_name, f"{task_id}_vsr256", seed=req.seed, tile_size=256, tile_overlap=24
                    )
                    v_fname, v_sub = self._submit_and_wait(vsr_g, vsr_node)
                else:
                    raise
            raw_vsr = os.path.join(output_dir, f"{task_id}_raw_vsr.mp4")
            self._download_output(v_fname, v_sub, raw_vsr)
            target_wh = resolve_output_1080p(req.aspect_ratio)
            meta = finalize_mp4(raw_vsr, final_path, target_size=target_wh)
            metrics["flashvsr_sec"] = round(time.time() - t_vsr, 1)
        else:
            meta = finalize_mp4(raw_base, final_path, target_size=None)

        metrics["total_sec"] = round(time.time() - t0, 1)
        return GenerationResult(local_path=final_path, meta=meta, metrics=metrics, worker_id=self.worker_id)
