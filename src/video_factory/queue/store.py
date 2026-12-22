"""Lightweight SQLite persistent task store (Phase 1-2; swap cleanly to Redis/Postgres in Phase 3)."""
from __future__ import annotations

import json
import os
import sqlite3
import threading
from datetime import datetime, timezone
from typing import Any, Optional

from video_factory.api.schemas import TaskDetailResponse, TaskStatus


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class TaskStore:
    def __init__(self, db_path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        self.db_path = db_path
        self._lock = threading.Lock()
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock, self._conn() as c:
            c.execute(
                """
                CREATE TABLE IF NOT EXISTS tasks (
                    task_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    progress INTEGER NOT NULL DEFAULT 0,
                    worker_id TEXT,
                    request_json TEXT NOT NULL,
                    local_path TEXT,
                    video_url TEXT,
                    meta_json TEXT NOT NULL DEFAULT '{}',
                    metrics_json TEXT NOT NULL DEFAULT '{}',
                    error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )

    def create(self, task_id: str, request_dict: dict[str, Any]) -> None:
        now = _now_iso()
        with self._lock, self._conn() as c:
            c.execute(
                "INSERT INTO tasks (task_id, status, progress, request_json, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
                (task_id, TaskStatus.queued.value, 0, json.dumps(request_dict, ensure_ascii=False), now, now),
            )

    def update(
        self,
        task_id: str,
        *,
        status: Optional[TaskStatus] = None,
        progress: Optional[int] = None,
        worker_id: Optional[str] = None,
        local_path: Optional[str] = None,
        video_url: Optional[str] = None,
        meta: Optional[dict[str, Any]] = None,
        metrics: Optional[dict[str, Any]] = None,
        error: Optional[str] = None,
    ) -> None:
        fields = ["updated_at = ?"]
        vals: list[Any] = [_now_iso()]
        if status is not None:
            fields.append("status = ?"); vals.append(status.value)
        if progress is not None:
            fields.append("progress = ?"); vals.append(progress)
        if worker_id is not None:
            fields.append("worker_id = ?"); vals.append(worker_id)
        if local_path is not None:
            fields.append("local_path = ?"); vals.append(local_path)
        if video_url is not None:
            fields.append("video_url = ?"); vals.append(video_url)
        if meta is not None:
            fields.append("meta_json = ?"); vals.append(json.dumps(meta, ensure_ascii=False))
        if metrics is not None:
            fields.append("metrics_json = ?"); vals.append(json.dumps(metrics, ensure_ascii=False))
        if error is not None:
            fields.append("error = ?"); vals.append(error)
        vals.append(task_id)
        with self._lock, self._conn() as c:
            c.execute(f"UPDATE tasks SET {', '.join(fields)} WHERE task_id = ?", vals)

    def _row_to_model(self, row: sqlite3.Row) -> TaskDetailResponse:
        return TaskDetailResponse(
            task_id=row["task_id"],
            status=TaskStatus(row["status"]),
            progress=row["progress"],
            worker_id=row["worker_id"],
            video_url=row["video_url"],
            local_path=row["local_path"],
            meta=json.loads(row["meta_json"]),
            metrics=json.loads(row["metrics_json"]),
            error=row["error"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def get(self, task_id: str) -> Optional[TaskDetailResponse]:
        with self._lock, self._conn() as c:
            row = c.execute("SELECT * FROM tasks WHERE task_id = ?", (task_id,)).fetchone()
            return self._row_to_model(row) if row else None

    def list_recent(self, limit: int = 20) -> list[TaskDetailResponse]:
        with self._lock, self._conn() as c:
            rows = c.execute("SELECT * FROM tasks ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
            return [self._row_to_model(r) for r in rows]
