"""Small unit-level state/attempt helper for fixed ablation training.

No model code, paths, or hyperparameters are defined here.  Each task has one
canonical output location; a retry archives any prior partial outputs into
``.attempts/<task>/attempt-N`` and starts a new attempt.  A task that has passed
its validator is marked COMPLETE and is skipped on subsequent invocations.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import socket
import time
from pathlib import Path
from typing import Callable, Iterable

PENDING = "PENDING"
RUNNING = "RUNNING"
COMPLETE = "COMPLETE"
INCOMPLETE = "INCOMPLETE"
FAILED = "FAILED"


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


class TaskState:
    def __init__(self, work: Path, task_id: str):
        self.work = Path(work)
        self.task_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", task_id)
        self.dir = self.work / ".state"
        self.path = self.dir / (self.task_id + ".json")
        self.data = self._load()

    def _load(self) -> dict:
        if self.path.is_file():
            return json.loads(self.path.read_text())
        return {"task_id": self.task_id, "status": PENDING, "attempt": 0}

    def save(self, **updates):
        self.data.update(updates)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=2) + "\n")

    @property
    def status(self) -> str:
        return self.data.get("status", PENDING)

    def process_alive(self) -> bool:
        pid = self.data.get("pid")
        if not pid:
            return False
        try:
            os.kill(int(pid), 0)
            return True
        except (OSError, ValueError):
            return False

    def prepare(self, outputs: Iterable[Path], log: Path) -> int:
        """Archive prior partial outputs and move the task to RUNNING."""
        if self.status == COMPLETE:
            return int(self.data.get("attempt", 0))
        if self.status == RUNNING and self.process_alive():
            raise RuntimeError(f"task {self.task_id} is already RUNNING (pid {self.data.get('pid')})")
        attempt = int(self.data.get("attempt", 0)) + 1
        archive = self.work / ".attempts" / self.task_id / f"attempt-{attempt:03d}"
        while archive.exists():
            attempt += 1
            archive = self.work / ".attempts" / self.task_id / f"attempt-{attempt:03d}"
        existing = list(outputs) + [Path(log)]
        for path in existing:
            path = Path(path)
            if path.exists():
                archive.mkdir(parents=True, exist_ok=True)
                shutil.move(str(path), str(archive / path.name))
        self.save(status=RUNNING, attempt=attempt, pid=os.getpid(),
                  host=socket.gethostname(), started_at=_now(),
                  finished_at=None, error=None, archive=str(archive))
        return attempt

    def complete(self):
        self.save(status=COMPLETE, pid=None, finished_at=_now(), error=None)

    def failed(self, error: BaseException | str, status: str = FAILED):
        self.save(status=status, pid=None, finished_at=_now(), error=str(error))


def run_task(work: Path, task_id: str, outputs: Iterable[Path], log: Path,
             action: Callable[[], None], validate: Callable[[], None]) -> str:
    """Run or resume one task.  Returns ``skipped`` or ``complete``."""
    state = TaskState(work, task_id)
    if state.status == COMPLETE:
        try:
            validate()
            print(f"SKIP COMPLETE {task_id}", flush=True)
            return "skipped"
        except Exception as error:
            state.failed(error, status=INCOMPLETE)
    state.prepare(outputs, log)
    try:
        action()
    except Exception as error:
        state.failed(error, status=FAILED)
        print(f"FAILED {task_id}: {error}", flush=True)
        raise
    try:
        validate()
    except Exception as error:
        state.failed(error, status=INCOMPLETE)
        print(f"INCOMPLETE {task_id}: {error}", flush=True)
        raise
    state.complete()
    print(f"COMPLETE {task_id} attempt={state.data.get('attempt')}", flush=True)
    return "complete"
