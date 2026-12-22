"""FastAPI unified video generation gateway."""
from __future__ import annotations

import os
import queue
import threading
import uuid
from pathlib import Path
from typing import Optional

import httpx
import uvicorn
import yaml
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic_settings import BaseSettings

from video_factory.api.schemas import (
    TaskCreateResponse,
    TaskDetailResponse,
    TaskStatus,
    VideoGenerationRequest,
)
from video_factory.providers.comfyui_worker import ComfyUIWorker
from video_factory.queue.store import TaskStore


class Settings(BaseSettings):
    vf_comfyui_url: str = "http://127.0.0.1:8188"
    vf_hardware_profile: str = "5090d"
    vf_output_dir: str = "./outputs"
    vf_db_path: str = "./data/tasks.sqlite3"
    vf_host: str = "0.0.0.0"
    vf_port: int = 8090
    vf_api_key: str = "dev-secret-change-me"
    vf_public_base_url: str = "http://127.0.0.1:8090"

    model_config = {"env_file": ".env", "extra": "ignore"}


settings = Settings()
os.makedirs(settings.vf_output_dir, exist_ok=True)
store = TaskStore(settings.vf_db_path)
worker = ComfyUIWorker(
    worker_id=f"local-{settings.vf_hardware_profile}-01",
    base_url=settings.vf_comfyui_url,
    profile=settings.vf_hardware_profile,
)
job_queue: queue.Queue[tuple[str, VideoGenerationRequest]] = queue.Queue()

app = FastAPI(title="AI Video Factory API", version="0.1.0")
app.mount("/files", StaticFiles(directory=settings.vf_output_dir), name="files")


def _worker_loop() -> None:
    while True:
        task_id, req = job_queue.get()
        try:
            store.update(task_id, status=TaskStatus.running, progress=10, worker_id=worker.worker_id)
            res = worker.generate(task_id, req, settings.vf_output_dir)
            rel_name = os.path.basename(res.local_path)
            video_url = f"{settings.vf_public_base_url.rstrip('/')}/files/{rel_name}"
            store.update(
                task_id,
                status=TaskStatus.succeeded,
                progress=100,
                worker_id=res.worker_id,
                local_path=res.local_path,
                video_url=video_url,
                meta=res.meta,
                metrics=res.metrics,
            )
            if req.callback_url:
                try:
                    detail = store.get(task_id)
                    if detail:
                        httpx.post(req.callback_url, json=detail.model_dump(mode="json"), timeout=15.0)
                except Exception:
                    pass
        except Exception as e:
            store.update(task_id, status=TaskStatus.failed, error=str(e)[:2000])
        finally:
            job_queue.task_done()


threading.Thread(target=_worker_loop, daemon=True).start()


def verify_key(x_api_key: Optional[str] = Header(default=None)) -> None:
    if settings.vf_api_key and x_api_key != settings.vf_api_key:
        raise HTTPException(status_code=401, detail="Invalid X-API-Key")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "worker_id": worker.worker_id, "comfyui_ready": worker.health()}


@app.get("/v1/presets")
def list_presets() -> list[dict]:
    pdir = Path("configs/presets")
    out = []
    if pdir.exists():
        for p in sorted(pdir.glob("*.yaml")):
            with open(p, "r", encoding="utf-8") as f:
                out.append(yaml.safe_load(f))
    return out


@app.post("/v1/videos/generations", response_model=TaskCreateResponse, dependencies=[Depends(verify_key)])
def create_generation(req: VideoGenerationRequest) -> TaskCreateResponse:
    task_id = f"vid_{uuid.uuid4().hex[:12]}"
    store.create(task_id, req.model_dump(mode="json"))
    job_queue.put((task_id, req))
    return TaskCreateResponse(task_id=task_id, status=TaskStatus.queued)


@app.get("/v1/videos/tasks/{task_id}", response_model=TaskDetailResponse, dependencies=[Depends(verify_key)])
def get_task(task_id: str) -> TaskDetailResponse:
    detail = store.get(task_id)
    if not detail:
        raise HTTPException(status_code=404, detail="Task not found")
    return detail


@app.get("/v1/videos/tasks", response_model=list[TaskDetailResponse], dependencies=[Depends(verify_key)])
def list_tasks(limit: int = 20) -> list[TaskDetailResponse]:
    return store.list_recent(limit=limit)


def run_cli() -> None:
    uvicorn.run("video_factory.api.app:app", host=settings.vf_host, port=settings.vf_port, reload=False)
