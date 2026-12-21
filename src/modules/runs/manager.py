from enum import StrEnum
from uuid import UUID
import asyncio
from sqlalchemy import select, update, func
from sqlalchemy.exc import IntegrityError

from db.session import AsyncSessionLocal
from modules.runs.models import Run


class RunStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    WAITING_APPROVAL = "waiting_approval"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class RunPaused(Exception):
    """Signal that LangGraph persisted pending tool approval interrupts."""


class RunManager:

    def __init__(self):
        self._tasks: dict[UUID, asyncio.Task] = {}

    async def create_run(self, thread_id: UUID) -> Run:
        async with AsyncSessionLocal() as db:
            active_run = await db.execute(
                select(Run).where(
                    Run.thread_id == thread_id,
                    Run.status.in_(
                        [
                            RunStatus.PENDING.value,
                            RunStatus.RUNNING.value,
                            RunStatus.WAITING_APPROVAL.value,
                        ]
                    ),
                )
            )

            if active_run.scalar_one_or_none():
                raise ValueError(f"Thread {thread_id} already has an active run")

            run = Run(
                thread_id=thread_id,
                status=RunStatus.PENDING.value,
            )

            db.add(run)

            try:
                await db.commit()
                await db.refresh(run)

            except IntegrityError as exc:
                await db.rollback()
                raise ValueError(
                    f"Thread {thread_id} already has an active run"
                ) from exc

            return run

    async def get_run(self, run_id: UUID) -> Run | None:
        async with AsyncSessionLocal() as db:
            result = await db.execute(select(Run).where(Run.id == run_id))
            return result.scalar_one_or_none()

    async def get_active_run(self, thread_id: UUID) -> Run | None:
        async with AsyncSessionLocal() as db:
            result = await db.execute(
                select(Run).where(
                    Run.thread_id == thread_id,
                    Run.status.in_(
                        [
                            RunStatus.PENDING.value,
                            RunStatus.RUNNING.value,
                            RunStatus.WAITING_APPROVAL.value,
                        ]
                    ),
                )
            )
            return result.scalar_one_or_none()

    async def start_run(self, run_id: UUID) -> Run:
        async with AsyncSessionLocal() as db:
            result = await db.execute(
                update(Run)
                .where(
                    Run.id == run_id,
                    Run.status == RunStatus.PENDING.value,
                )
                .values(
                    status=RunStatus.RUNNING.value,
                    started_at=func.now(),
                )
                .returning(Run.id)
            )

            updated_run_id = result.scalar_one_or_none()

            if updated_run_id is None:
                raise ValueError("Run not found or is not in pending state")

            await db.commit()

            run_result = await db.execute(select(Run).where(Run.id == run_id))

            return run_result.scalar_one()

    async def complete_run(self, run_id: UUID) -> Run:
        async with AsyncSessionLocal() as db:
            result = await db.execute(
                update(Run)
                .where(
                    Run.id == run_id,
                    Run.status == RunStatus.RUNNING.value,
                )
                .values(
                    status=RunStatus.COMPLETED.value,
                    finished_at=func.now(),
                )
                .returning(Run.id)
            )

            updated_run_id = result.scalar_one_or_none()

            if updated_run_id is None:
                raise ValueError("Run not found or is not running")

            await db.commit()

            run_result = await db.execute(select(Run).where(Run.id == run_id))

            return run_result.scalar_one()

    async def wait_for_approval(self, run_id: UUID) -> Run:
        async with AsyncSessionLocal() as db:
            result = await db.execute(
                update(Run)
                .where(
                    Run.id == run_id,
                    Run.status.in_(
                        [
                            RunStatus.RUNNING.value,
                            RunStatus.WAITING_APPROVAL.value,
                        ]
                    ),
                )
                .values(status=RunStatus.WAITING_APPROVAL.value)
                .returning(Run.id)
            )
            if result.scalar_one_or_none() is None:
                raise ValueError("Run is not active and cannot await approval")
            await db.commit()
            return (await db.execute(select(Run).where(Run.id == run_id))).scalar_one()

    async def resume_waiting_run(self, run_id: UUID, execution) -> asyncio.Task:
        async with AsyncSessionLocal() as db:
            result = await db.execute(
                update(Run)
                .where(
                    Run.id == run_id,
                    Run.status == RunStatus.WAITING_APPROVAL.value,
                )
                .values(status=RunStatus.RUNNING.value)
                .returning(Run.id)
            )
            if result.scalar_one_or_none() is None:
                raise ValueError("Run is not waiting for approval")
            await db.commit()

        return await self._schedule(run_id, execution)

    async def fail_run(self, run_id: UUID, error: str) -> Run:
        async with AsyncSessionLocal() as db:
            result = await db.execute(
                update(Run)
                .where(
                    Run.id == run_id,
                    Run.status == RunStatus.RUNNING.value,
                )
                .values(
                    status=RunStatus.FAILED.value,
                    error=error,
                    finished_at=func.now(),
                )
                .returning(Run.id)
            )

            updated_run_id = result.scalar_one_or_none()

            if updated_run_id is None:
                raise ValueError("Run not found or is not running")

            await db.commit()

            run_result = await db.execute(select(Run).where(Run.id == run_id))

            return run_result.scalar_one()

    async def execute_run(
        self,
        run_id: UUID,
        execution,
    ) -> asyncio.Task:

        await self.start_run(run_id)
        return await self._schedule(run_id, execution)

    async def _schedule(self, run_id: UUID, execution) -> asyncio.Task:
        async def runner():
            try:
                await execution()
                await self.complete_run(run_id)

            except RunPaused:
                await self.wait_for_approval(run_id)

            except asyncio.CancelledError:
                await self.mark_cancelled(run_id)
                raise

            except Exception as exc:
                await self.fail_run(run_id, str(exc))

            finally:
                if self._tasks.get(run_id) is asyncio.current_task():
                    self._tasks.pop(run_id, None)

        task = asyncio.create_task(runner())

        self._tasks[run_id] = task

        return task

    async def cancel_run(self, run_id: UUID) -> Run:
        run = await self.get_run(run_id)

        if run is None:
            raise ValueError("Run not found")

        if run.status == RunStatus.WAITING_APPROVAL.value:
            return await self.mark_cancelled(run_id)

        if run.status != RunStatus.RUNNING.value:
            raise ValueError("Only running runs can be cancelled")

        task = self._tasks.get(run_id)

        if task is None:
            raise ValueError("Run has no active task")

        task.cancel()

        return run

    async def mark_cancelled(self, run_id: UUID) -> Run:
        async with AsyncSessionLocal() as db:
            result = await db.execute(
                update(Run)
                .where(
                    Run.id == run_id,
                    Run.status.in_(
                        [
                            RunStatus.RUNNING.value,
                            RunStatus.WAITING_APPROVAL.value,
                        ]
                    ),
                )
                .values(
                    status=RunStatus.CANCELLED.value,
                    finished_at=func.now(),
                )
                .returning(Run.id)
            )

            updated_run_id = result.scalar_one_or_none()

            if updated_run_id is None:
                raise ValueError("Run not found or is not running")

            await db.commit()

            run_result = await db.execute(select(Run).where(Run.id == run_id))

            return run_result.scalar_one()
