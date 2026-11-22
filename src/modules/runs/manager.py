from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from uuid import UUID, uuid4
import asyncio


class RunStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class Run:
    thread_id: str
    run_id: UUID = field(default_factory=uuid4)

    status: RunStatus = RunStatus.PENDING

    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    started_at: datetime | None = None
    finished_at: datetime | None = None

    task: asyncio.Task | None = field(
        default=None,
        repr=False,
        compare=False,
    )

    error: str | None = None


class RunManager:

    def __init__(self):
        self._runs: dict[UUID, Run] = {}
        self._active_runs: dict[str, UUID] = {}

    def create_run(self, thread_id: str) -> Run:

        if thread_id in self._active_runs:
            raise ValueError(f"Thread {thread_id} already has an active run")

        run = Run(thread_id=thread_id)

        self._runs[run.run_id] = run
        self._active_runs[thread_id] = run.run_id

        return run

    def get_run(self, run_id: UUID) -> Run | None:
        return self._runs.get(run_id)

    def get_active_run(self, thread_id: str) -> Run | None:

        run_id = self._active_runs.get(thread_id)

        if run_id is None:
            return None

        return self._runs.get(run_id)

    def start_run(self, run_id: UUID) -> Run:
        run = self.get_run(run_id)

        if run is None:
            raise ValueError("Run not found")

        if run.status != RunStatus.PENDING:
            raise ValueError("Only pending runs can be started")

        run.status = RunStatus.RUNNING
        run.started_at = datetime.now(timezone.utc)

        return run

    def complete_run(self, run_id: UUID) -> Run:
        run = self.get_run(run_id)

        if run is None:
            raise ValueError("Run not found")

        if run.status != RunStatus.RUNNING:
            raise ValueError("Only running runs can be completed")

        run.status = RunStatus.COMPLETED
        run.finished_at = datetime.now(timezone.utc)

        self._active_runs.pop(run.thread_id, None)

        return run

    def fail_run(self, run_id: UUID, error: str) -> Run:
        run = self.get_run(run_id)

        if run is None:
            raise ValueError("Run not found")

        if run.status != RunStatus.RUNNING:
            raise ValueError("Only running runs can fail")

        run.status = RunStatus.FAILED
        run.error = error
        run.finished_at = datetime.now(timezone.utc)

        self._active_runs.pop(run.thread_id, None)

        return run

    def execute_run(
        self,
        run_id: UUID,
        execution,
    ) -> asyncio.Task:

        run = self.get_run(run_id)

        if run is None:
            raise ValueError("Run not found")

        self.start_run(run_id)

        async def runner():
            try:
                await execution()
                self.complete_run(run_id)

            except asyncio.CancelledError:
                run.status = RunStatus.CANCELLED
                run.finished_at = datetime.now(timezone.utc)
                self._active_runs.pop(run.thread_id, None)
                raise

            except Exception as exc:
                self.fail_run(run_id, str(exc))

        task = asyncio.create_task(runner())

        run.task = task

        return task

    def cancel_run(self, run_id: UUID) -> Run:
        run = self.get_run(run_id)

        if run is None:
            raise ValueError("Run not found")

        if run.status != RunStatus.RUNNING:
            raise ValueError("Only running runs can be cancelled")

        if run.task is None:
            raise ValueError("Run has no active task")

        run.task.cancel()
        return run
