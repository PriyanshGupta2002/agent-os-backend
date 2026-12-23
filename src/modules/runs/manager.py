from contextlib import suppress
from datetime import datetime, timedelta, timezone
from enum import StrEnum
import asyncio
import logging
import os
import socket
from uuid import UUID, uuid4

from sqlalchemy import func, or_, select, update
from sqlalchemy.exc import IntegrityError

from core.config import settings
from db.session import AsyncSessionLocal
from modules.runs.models import Run

logger = logging.getLogger(__name__)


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

    def __init__(
        self,
        *,
        owner_id: str | None = None,
        lease_seconds: int | None = None,
        heartbeat_interval_seconds: float | None = None,
    ):
        self.owner_id = owner_id or (
            f"{socket.gethostname()}:{os.getpid()}:{uuid4()}"
        )
        self.lease_seconds = (
            lease_seconds
            if lease_seconds is not None
            else settings.run_execution_lease_seconds
        )
        self.heartbeat_interval_seconds = (
            heartbeat_interval_seconds
            if heartbeat_interval_seconds is not None
            else settings.run_execution_heartbeat_interval_seconds
        )
        self._tasks: dict[UUID, asyncio.Task] = {}
        self._cancel_requested: set[UUID] = set()
        self._lease_lost: set[UUID] = set()
        self._stopping = False

    @staticmethod
    def _now() -> datetime:
        return datetime.now(timezone.utc)

    def _lease_deadline(self, now: datetime) -> datetime:
        return now + timedelta(seconds=self.lease_seconds)

    @staticmethod
    def _owned_run_conditions(
        *,
        owner_id: str | None,
        attempt: int | None,
    ) -> list:
        conditions = []
        if owner_id is not None:
            conditions.append(Run.execution_owner == owner_id)
        if attempt is not None:
            conditions.append(Run.execution_attempt == attempt)
        return conditions

    async def create_run(
        self,
        thread_id: UUID,
        *,
        db=None,
        commit: bool = True,
    ) -> Run:
        if db is None:
            async with AsyncSessionLocal() as session:
                return await self._create_run_in_session(
                    session,
                    thread_id,
                    commit=commit,
                )
        return await self._create_run_in_session(
            db,
            thread_id,
            commit=commit,
        )

    async def _create_run_in_session(
        self,
        db,
        thread_id: UUID,
        *,
        commit: bool,
    ) -> Run:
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

        if commit:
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

        try:
            async with db.begin_nested():
                db.add(run)
                await db.flush()
        except IntegrityError as exc:
            raise ValueError(
                f"Thread {thread_id} already has an active run"
            ) from exc
        await db.refresh(run)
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

    async def start_run(
        self,
        run_id: UUID,
        *,
        db=None,
        commit: bool = True,
        execution_payload: dict | None = None,
    ) -> Run:
        if db is None:
            async with AsyncSessionLocal() as session:
                return await self._start_run_in_session(
                    session,
                    run_id,
                    commit=commit,
                    execution_payload=execution_payload,
                )
        return await self._start_run_in_session(
            db,
            run_id,
            commit=commit,
            execution_payload=execution_payload,
        )

    async def _start_run_in_session(
        self,
        db,
        run_id: UUID,
        *,
        commit: bool,
        execution_payload: dict | None = None,
    ) -> Run:
        now = self._now()
        values = {
            "status": RunStatus.RUNNING.value,
            "started_at": func.now(),
            "execution_owner": self.owner_id,
            "execution_attempt": func.coalesce(Run.execution_attempt, 0) + 1,
            "execution_lease_expires_at": self._lease_deadline(now),
            "execution_heartbeat_at": now,
        }
        if execution_payload is not None:
            values["execution_payload"] = execution_payload

        result = await db.execute(
            update(Run)
            .where(
                Run.id == run_id,
                Run.status == RunStatus.PENDING.value,
            )
            .values(**values)
            .returning(Run.id)
        )

        updated_run_id = result.scalar_one_or_none()

        if updated_run_id is None:
            raise ValueError("Run not found or is not in pending state")

        if commit:
            await db.commit()
        else:
            await db.flush()

        run_result = await db.execute(
            select(Run)
            .where(Run.id == run_id)
            .execution_options(populate_existing=True)
        )

        return run_result.scalar_one()

    async def claim_pending_run_for_execution(
        self,
        run_id: UUID,
        *,
        execution_payload: dict | None = None,
    ) -> Run | None:
        async with AsyncSessionLocal() as db:
            try:
                return await self._start_run_in_session(
                    db,
                    run_id,
                    commit=True,
                    execution_payload=execution_payload,
                )
            except ValueError:
                run = await db.get(Run, run_id)
                if run is None:
                    raise
                if run.status in {
                    RunStatus.CANCELLED.value,
                    RunStatus.COMPLETED.value,
                    RunStatus.FAILED.value,
                }:
                    return None
                if run.status == RunStatus.RUNNING.value or (
                    run.status == RunStatus.WAITING_APPROVAL.value
                ):
                    return None
                raise

    async def claim_waiting_run_for_resume(
        self,
        run_id: UUID,
        *,
        execution_payload: dict | None = None,
    ) -> Run | None:
        now = self._now()
        async with AsyncSessionLocal() as db:
            result = await db.execute(
                update(Run)
                .where(
                    Run.id == run_id,
                    Run.status == RunStatus.WAITING_APPROVAL.value,
                    Run.cancel_requested_at.is_(None),
                )
                .values(
                    status=RunStatus.RUNNING.value,
                    execution_owner=self.owner_id,
                    execution_attempt=func.coalesce(Run.execution_attempt, 0) + 1,
                    execution_lease_expires_at=self._lease_deadline(now),
                    execution_heartbeat_at=now,
                    execution_payload=execution_payload,
                )
                .returning(Run.id)
            )
            updated_run_id = result.scalar_one_or_none()
            if updated_run_id is None:
                await db.rollback()
                return None
            await db.commit()
            run_result = await db.execute(
                select(Run)
                .where(Run.id == run_id)
                .execution_options(populate_existing=True)
            )
            return run_result.scalar_one()

    async def claim_stale_runs(
        self,
        *,
        limit: int | None = None,
        now: datetime | None = None,
    ) -> list[Run]:
        current = now or self._now()
        batch_size = limit or settings.run_recovery_batch_size
        stale_condition = or_(
            Run.execution_lease_expires_at.is_(None),
            Run.execution_lease_expires_at <= current,
        )
        async with AsyncSessionLocal() as db:
            stale_ids = (
                select(Run.id)
                .where(
                    Run.status == RunStatus.RUNNING.value,
                    stale_condition,
                )
                .order_by(
                    Run.execution_lease_expires_at.asc().nullsfirst(),
                    Run.created_at.asc(),
                )
                .limit(batch_size)
                .with_for_update(skip_locked=True)
                .scalar_subquery()
            )
            result = await db.execute(
                update(Run)
                .where(
                    Run.id.in_(stale_ids),
                    Run.status == RunStatus.RUNNING.value,
                    stale_condition,
                )
                .values(
                    execution_owner=self.owner_id,
                    execution_attempt=func.coalesce(Run.execution_attempt, 0) + 1,
                    execution_lease_expires_at=self._lease_deadline(current),
                    execution_heartbeat_at=current,
                )
                .returning(Run)
                .execution_options(synchronize_session=False)
            )
            runs = list(result.scalars().all())
            await db.commit()
            return runs

    async def renew_execution_lease(
        self,
        run_id: UUID,
        *,
        owner_id: str,
        attempt: int,
    ) -> bool:
        now = self._now()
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
                    Run.execution_owner == owner_id,
                    Run.execution_attempt == attempt,
                )
                .values(
                    execution_lease_expires_at=self._lease_deadline(now),
                    execution_heartbeat_at=now,
                )
                .returning(Run.id)
            )
            renewed = result.scalar_one_or_none() is not None
            await db.commit()
            return renewed

    async def release_execution_lease(
        self,
        run_id: UUID,
        *,
        owner_id: str,
        attempt: int,
    ) -> bool:
        now = self._now()
        async with AsyncSessionLocal() as db:
            result = await db.execute(
                update(Run)
                .where(
                    Run.id == run_id,
                    Run.status == RunStatus.RUNNING.value,
                    Run.execution_owner == owner_id,
                    Run.execution_attempt == attempt,
                )
                .values(
                    execution_owner=None,
                    execution_lease_expires_at=now,
                    execution_heartbeat_at=now,
                )
                .returning(Run.id)
            )
            released = result.scalar_one_or_none() is not None
            await db.commit()
            return released

    async def complete_run(
        self,
        run_id: UUID,
        *,
        owner_id: str | None = None,
        attempt: int | None = None,
    ) -> Run:
        async with AsyncSessionLocal() as db:
            result = await db.execute(
                update(Run)
                .where(
                    Run.id == run_id,
                    Run.status == RunStatus.RUNNING.value,
                    Run.cancel_requested_at.is_(None),
                    *self._owned_run_conditions(
                        owner_id=owner_id,
                        attempt=attempt,
                    ),
                )
                .values(
                    status=RunStatus.COMPLETED.value,
                    finished_at=func.now(),
                    execution_owner=None,
                    execution_lease_expires_at=None,
                    execution_heartbeat_at=None,
                    execution_payload=None,
                )
                .returning(Run.id)
            )

            updated_run_id = result.scalar_one_or_none()

            if updated_run_id is None:
                if owner_id is not None:
                    await db.rollback()
                    existing = await db.get(Run, run_id)
                    if existing is None:
                        raise ValueError("Run not found")
                    return existing
                raise ValueError("Run not found or is not running")

            await db.commit()

            run_result = await db.execute(select(Run).where(Run.id == run_id))

            return run_result.scalar_one()

    async def wait_for_approval(
        self,
        run_id: UUID,
        *,
        owner_id: str | None = None,
        attempt: int | None = None,
    ) -> Run:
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
                    Run.cancel_requested_at.is_(None),
                    *self._owned_run_conditions(
                        owner_id=owner_id,
                        attempt=attempt,
                    ),
                )
                .values(
                    status=RunStatus.WAITING_APPROVAL.value,
                    execution_owner=None,
                    execution_lease_expires_at=None,
                    execution_heartbeat_at=None,
                    execution_payload=None,
                )
                .returning(Run.id)
            )
            if result.scalar_one_or_none() is None:
                if owner_id is not None:
                    await db.rollback()
                    existing = await db.get(Run, run_id)
                    if existing is None:
                        raise ValueError("Run not found")
                    return existing
                raise ValueError("Run is not active and cannot await approval")
            await db.commit()
            return (await db.execute(select(Run).where(Run.id == run_id))).scalar_one()

    async def resume_waiting_run(
        self,
        run_id: UUID,
        execution,
        *,
        execution_payload: dict | None = None,
    ) -> asyncio.Task:
        now = self._now()
        async with AsyncSessionLocal() as db:
            result = await db.execute(
                update(Run)
                .where(
                    Run.id == run_id,
                    Run.status == RunStatus.WAITING_APPROVAL.value,
                    Run.cancel_requested_at.is_(None),
                )
                .values(
                    status=RunStatus.RUNNING.value,
                    execution_owner=self.owner_id,
                    execution_attempt=func.coalesce(Run.execution_attempt, 0) + 1,
                    execution_lease_expires_at=self._lease_deadline(now),
                    execution_heartbeat_at=now,
                    execution_payload=execution_payload,
                )
                .returning(Run.id)
            )
            if result.scalar_one_or_none() is None:
                raise ValueError("Run is not waiting for approval")
            await db.commit()
            run_result = await db.execute(
                select(Run)
                .where(Run.id == run_id)
                .execution_options(populate_existing=True)
            )
            run = run_result.scalar_one()

        return await self._schedule(
            run_id,
            execution,
            owner_id=run.execution_owner,
            attempt=run.execution_attempt,
        )

    async def fail_run(
        self,
        run_id: UUID,
        error: str,
        *,
        owner_id: str | None = None,
        attempt: int | None = None,
    ) -> Run:
        async with AsyncSessionLocal() as db:
            result = await db.execute(
                update(Run)
                .where(
                    Run.id == run_id,
                    Run.status == RunStatus.RUNNING.value,
                    Run.cancel_requested_at.is_(None),
                    *self._owned_run_conditions(
                        owner_id=owner_id,
                        attempt=attempt,
                    ),
                )
                .values(
                    status=RunStatus.FAILED.value,
                    error=error,
                    finished_at=func.now(),
                    execution_owner=None,
                    execution_lease_expires_at=None,
                    execution_heartbeat_at=None,
                    execution_payload=None,
                )
                .returning(Run.id)
            )

            updated_run_id = result.scalar_one_or_none()

            if updated_run_id is None:
                if owner_id is not None:
                    await db.rollback()
                    existing = await db.get(Run, run_id)
                    if existing is None:
                        raise ValueError("Run not found")
                    return existing
                raise ValueError("Run not found or is not running")

            await db.commit()

            run_result = await db.execute(select(Run).where(Run.id == run_id))

            return run_result.scalar_one()

    async def schedule_started_run(
        self,
        run_id: UUID,
        execution,
        *,
        owner_id: str | None = None,
        attempt: int | None = None,
    ) -> asyncio.Task:
        return await self._schedule(
            run_id,
            execution,
            owner_id=owner_id,
            attempt=attempt,
        )

    def is_locally_cancel_requested(self, run_id: UUID) -> bool:
        return run_id in self._cancel_requested

    async def is_cancel_requested(self, run_id: UUID) -> bool:
        if run_id in self._cancel_requested:
            return True
        async with AsyncSessionLocal() as db:
            result = await db.execute(
                select(Run.status, Run.cancel_requested_at).where(
                    Run.id == run_id
                )
            )
            row = result.first()
            if row is None:
                return False
            status, cancel_requested_at = row
            return (
                cancel_requested_at is not None
                or status == RunStatus.CANCELLED.value
            )

    def signal_local_cancel(self, run_id: UUID) -> bool:
        task = self._tasks.get(run_id)
        if task is None or task.done():
            return False
        self._cancel_requested.add(run_id)
        if task.cancelling() == 0:
            task.cancel()
        return True

    def has_local_task(self, run_id: UUID) -> bool:
        task = self._tasks.get(run_id)
        return task is not None and not task.done()

    def should_emit_interrupted(self, run_id: UUID) -> bool:
        return not self._stopping and run_id not in self._lease_lost

    async def execute_run(
        self,
        run_id: UUID,
        execution,
        *,
        execution_payload: dict | None = None,
    ) -> asyncio.Task:

        started = await self.start_run(
            run_id,
            execution_payload=execution_payload,
        )
        return await self._schedule(
            run_id,
            execution,
            owner_id=started.execution_owner,
            attempt=started.execution_attempt,
        )

    async def _heartbeat_loop(
        self,
        run_id: UUID,
        owner_id: str,
        attempt: int,
    ) -> None:
        while True:
            await asyncio.sleep(self.heartbeat_interval_seconds)
            try:
                renewed = await self.renew_execution_lease(
                    run_id,
                    owner_id=owner_id,
                    attempt=attempt,
                )
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception(
                    "run.heartbeat_failed run_id=%s attempt=%s",
                    run_id,
                    attempt,
                )
                continue

            if not renewed:
                self._lease_lost.add(run_id)
                task = self._tasks.get(run_id)
                if task is not None and task is not asyncio.current_task():
                    task.cancel()
                return

    async def _schedule(
        self,
        run_id: UUID,
        execution,
        *,
        owner_id: str | None = None,
        attempt: int | None = None,
    ) -> asyncio.Task:
        async def runner():
            heartbeat_task = None
            if owner_id is not None and attempt is not None:
                heartbeat_task = asyncio.create_task(
                    self._heartbeat_loop(run_id, owner_id, attempt)
                )
            try:
                await execution()
                await self.complete_run(
                    run_id,
                    owner_id=owner_id,
                    attempt=attempt,
                )

            except RunPaused:
                await self.wait_for_approval(
                    run_id,
                    owner_id=owner_id,
                    attempt=attempt,
                )

            except asyncio.CancelledError:
                if self._stopping:
                    if owner_id is not None and attempt is not None:
                        await self.release_execution_lease(
                            run_id,
                            owner_id=owner_id,
                            attempt=attempt,
                        )
                elif run_id not in self._lease_lost:
                    await self.mark_cancelled(
                        run_id,
                        owner_id=owner_id,
                        attempt=attempt,
                    )
                raise

            except Exception as exc:
                await self.fail_run(
                    run_id,
                    str(exc),
                    owner_id=owner_id,
                    attempt=attempt,
                )

            finally:
                if heartbeat_task is not None:
                    heartbeat_task.cancel()
                    with suppress(asyncio.CancelledError):
                        await heartbeat_task
                self._cancel_requested.discard(run_id)
                self._lease_lost.discard(run_id)
                if self._tasks.get(run_id) is asyncio.current_task():
                    self._tasks.pop(run_id, None)

        task = asyncio.create_task(runner())

        self._tasks[run_id] = task

        return task

    async def cancel_run(self, run_id: UUID) -> Run:
        run = await self.get_run(run_id)

        if run is None:
            raise ValueError("Run not found")

        if run.status in {
            RunStatus.PENDING.value,
            RunStatus.WAITING_APPROVAL.value,
        }:
            return await self.mark_cancelled(run_id)

        if run.status != RunStatus.RUNNING.value:
            raise ValueError("Only running runs can be cancelled")

        task = self._tasks.get(run_id)

        if task is None or task.done():
            return await self.mark_cancelled(run_id)

        self._cancel_requested.add(run_id)
        if task.cancelling() == 0:
            task.cancel()

        return run

    async def mark_cancelled(
        self,
        run_id: UUID,
        *,
        owner_id: str | None = None,
        attempt: int | None = None,
    ) -> Run:
        async with AsyncSessionLocal() as db:
            result = await db.execute(
                update(Run)
                .where(
                    Run.id == run_id,
                    Run.status.in_(
                        [
                            RunStatus.PENDING.value,
                            RunStatus.RUNNING.value,
                            RunStatus.WAITING_APPROVAL.value,
                        ]
                    ),
                    *self._owned_run_conditions(
                        owner_id=owner_id,
                        attempt=attempt,
                    ),
                )
                .values(
                    status=RunStatus.CANCELLED.value,
                    finished_at=func.now(),
                    execution_owner=None,
                    execution_lease_expires_at=None,
                    execution_heartbeat_at=None,
                    execution_payload=None,
                )
                .returning(Run.id)
            )

            updated_run_id = result.scalar_one_or_none()

            if updated_run_id is None:
                if owner_id is not None:
                    await db.rollback()
                    existing = await db.get(Run, run_id)
                    if existing is None:
                        raise ValueError("Run not found")
                    return existing
                existing = await db.get(Run, run_id)
                if (
                    existing is not None
                    and existing.status == RunStatus.CANCELLED.value
                ):
                    return existing
                raise ValueError("Run not found or is not running")

            await db.commit()

            run_result = await db.execute(select(Run).where(Run.id == run_id))

            return run_result.scalar_one()

    async def stop(self, timeout: float | None = None) -> None:
        self._stopping = True
        tasks = [task for task in self._tasks.values() if not task.done()]
        if tasks:
            wait_timeout = (
                timeout
                if timeout is not None
                else settings.run_shutdown_timeout_seconds
            )
            _, pending = await asyncio.wait(tasks, timeout=wait_timeout)
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
        self._stopping = False
