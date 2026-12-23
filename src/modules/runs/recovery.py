import asyncio
import logging

from core.config import settings
from modules.agent_protocol.event_normalizer import (
    normalize_activity_end_event,
    normalize_run_lifecycle_event,
)
from modules.outbox.handlers import _execute_payload
from modules.runs.manager import RunManager

logger = logging.getLogger(__name__)


class RunRecoveryWorker:
    def __init__(
        self,
        run_manager: RunManager,
        service,
        *,
        interval_seconds: float | None = None,
        batch_size: int | None = None,
    ) -> None:
        self.run_manager = run_manager
        self.service = service
        self.interval_seconds = (
            interval_seconds
            if interval_seconds is not None
            else settings.run_recovery_interval_seconds
        )
        self.batch_size = (
            batch_size
            if batch_size is not None
            else settings.run_recovery_batch_size
        )
        self._stop_event = asyncio.Event()
        self._task: asyncio.Task | None = None

    def start(self) -> asyncio.Task:
        if self._task is None or self._task.done():
            self._stop_event.clear()
            self._task = asyncio.create_task(self.run_forever())
        return self._task

    async def stop(self) -> None:
        self._stop_event.set()
        if self._task is not None:
            await self._task

    async def recover_once(self) -> int:
        runs = await self.run_manager.claim_stale_runs(
            limit=self.batch_size,
        )
        for run in runs:
            if run.cancel_requested_at is not None:
                await self.run_manager.mark_cancelled(
                    run.id,
                    owner_id=run.execution_owner,
                    attempt=run.execution_attempt,
                )
                emit_event = getattr(self.service, "_emit_event", None)
                if emit_event is not None:
                    await emit_event(
                        str(run.thread_id),
                        normalize_activity_end_event(
                            "interrupted",
                            str(run.id),
                        ),
                        str(run.id),
                        dedupe_key=f"run.cancel:{run.id}:activity_end",
                    )
                    await emit_event(
                        str(run.thread_id),
                        normalize_run_lifecycle_event("interrupted"),
                        str(run.id),
                        dedupe_key=f"run.cancel:{run.id}:lifecycle",
                    )
                continue

            payload = run.execution_payload
            if not payload:
                await self.run_manager.fail_run(
                    run.id,
                    "Run execution state unavailable",
                    owner_id=run.execution_owner,
                    attempt=run.execution_attempt,
                )
                logger.error(
                    "run.recovery_missing_payload run_id=%s attempt=%s",
                    run.id,
                    run.execution_attempt,
                )
                continue

            await self.run_manager.schedule_started_run(
                run.id,
                lambda payload=payload: _execute_payload(
                    self.service,
                    payload,
                ),
                owner_id=run.execution_owner,
                attempt=run.execution_attempt,
            )
            logger.info(
                "run.recovery_rescheduled run_id=%s attempt=%s",
                run.id,
                run.execution_attempt,
            )
        return len(runs)

    async def run_forever(self) -> None:
        while not self._stop_event.is_set():
            try:
                await self.recover_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("run.recovery_iteration_failed")

            try:
                await asyncio.wait_for(
                    self._stop_event.wait(),
                    timeout=self.interval_seconds,
                )
            except TimeoutError:
                pass
