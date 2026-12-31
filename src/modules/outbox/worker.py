import asyncio
from collections.abc import Awaitable, Callable, Sequence
from contextlib import suppress
from datetime import datetime, timedelta, timezone
import logging
import time

from core.config import settings
from db.session import AsyncSessionLocal
from modules.idempotency.store import cleanup_expired_idempotency_keys
from modules.outbox.errors import PermanentOutboxError
from modules.outbox.store import (
    OutboxEventSnapshot,
    claim_outbox_events,
    delete_dead_lettered_outbox_events,
    delete_published_outbox_events,
    heartbeat_outbox_event,
    mark_exhausted_outbox_events_dead_lettered,
    mark_outbox_dead_lettered,
    mark_outbox_published,
    retry_outbox_event,
)

logger = logging.getLogger(__name__)

OutboxHandler = Callable[[OutboxEventSnapshot], Awaitable[None]]

DEFAULT_OUTBOX_LANE = "default"
ORPHAN_OUTBOX_LANE = "__orphan__"


class OutboxDispatcher:
    def __init__(self) -> None:
        self._handlers: dict[str, OutboxHandler] = {}
        self._lanes: dict[str, str] = {}

    def register(
        self,
        event_type: str,
        handler: OutboxHandler,
        *,
        lane: str | None = None,
    ) -> None:
        self._handlers[event_type] = handler
        self._lanes[event_type] = lane or DEFAULT_OUTBOX_LANE

    async def dispatch(self, event: OutboxEventSnapshot) -> None:
        handler = self._handlers.get(event.event_type)
        if handler is None:
            raise LookupError(
                f"No outbox handler registered for {event.event_type}"
            )
        await handler(event)

    def known_event_types(self) -> tuple[str, ...]:
        return tuple(self._handlers)

    def lanes(self) -> dict[str, tuple[str, ...]]:
        lanes: dict[str, list[str]] = {}
        for event_type, lane in self._lanes.items():
            lanes.setdefault(lane, []).append(event_type)
        return {lane: tuple(types) for lane, types in lanes.items()}

    def event_types_for_lane(self, lane: str) -> tuple[str, ...]:
        return self.lanes().get(lane, ())


class OutboxWorker:
    def __init__(
        self,
        dispatcher: OutboxDispatcher,
        *,
        session_factory=None,
    ) -> None:
        self.dispatcher = dispatcher
        self.session_factory = session_factory or AsyncSessionLocal
        self._stop_event = asyncio.Event()
        self._last_cleanup_at = 0.0
        self._task: asyncio.Task | None = None
        self._lane_tasks: list[asyncio.Task] = []

    def start(self) -> asyncio.Task:
        if self._task is None or self._task.done():
            self._stop_event.clear()
            self._lane_tasks = []
            self._task = asyncio.create_task(self.run_forever())
        return self._task

    async def stop(self, timeout: float | None = None) -> None:
        self._stop_event.set()
        tasks: list[asyncio.Task] = []
        if self._task is not None:
            tasks.append(self._task)
        for task in self._lane_tasks:
            if task not in tasks:
                tasks.append(task)
        if not tasks:
            return

        wait_timeout = (
            timeout
            if timeout is not None
            else settings.outbox_stop_timeout_seconds
        )
        try:
            await asyncio.wait_for(
                asyncio.gather(*tasks, return_exceptions=True),
                timeout=wait_timeout,
            )
        except TimeoutError:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def process_batch(
        self,
        *,
        lane: str | None = None,
        event_types: Sequence[str] | None = None,
        exclude_event_types: Sequence[str] | None = None,
    ) -> int:
        if lane == ORPHAN_OUTBOX_LANE:
            exclude_event_types = self.dispatcher.known_event_types()
        elif lane is not None and event_types is None:
            event_types = self.dispatcher.event_types_for_lane(lane)
        return await self._process_batch(
            event_types=event_types,
            exclude_event_types=exclude_event_types,
        )

    async def _process_batch(
        self,
        *,
        event_types: Sequence[str] | None = None,
        exclude_event_types: Sequence[str] | None = None,
    ) -> int:
        async with self.session_factory() as db:
            events = await claim_outbox_events(
                db,
                limit=settings.outbox_batch_size,
                lease_seconds=settings.outbox_lease_seconds,
                event_types=event_types,
                exclude_event_types=exclude_event_types,
                max_attempts=settings.outbox_max_attempts,
                ordered_aggregate_types=("run",),
            )
            await db.commit()

        for event in events:
            await self._process_claimed_event(event)
        return len(events)

    async def _process_claimed_event(self, event: OutboxEventSnapshot) -> None:
        handler_task = asyncio.create_task(self.dispatcher.dispatch(event))
        heartbeat_task = asyncio.create_task(self._heartbeat_loop(event))
        try:
            await handler_task
        except asyncio.CancelledError:
            if not handler_task.done():
                handler_task.cancel()
                with suppress(asyncio.CancelledError):
                    await handler_task
            raise
        except Exception as exc:
            permanent = isinstance(exc, (PermanentOutboxError, LookupError))
            logger.exception(
                "outbox.delivery_failed event_id=%s event_type=%s attempts=%s permanent=%s",
                event.id,
                event.event_type,
                event.attempts,
                permanent,
            )
            from modules.privacy.service import privacy_service

            await self._record_failure(
                event,
                privacy_service.redact_for_log(
                    f"{type(exc).__name__}: {exc}"
                ),
                permanent=permanent,
            )
        else:
            await self._mark_published(event)
        finally:
            heartbeat_task.cancel()
            with suppress(asyncio.CancelledError):
                await heartbeat_task

    async def _mark_published(self, event: OutboxEventSnapshot) -> None:
        async with self.session_factory() as db:
            published = await mark_outbox_published(
                db,
                event_id=event.id,
                lock_token=event.lock_token,
            )
            if not published:
                await db.rollback()
                logger.warning(
                    "outbox.lease_lost_on_publish event_id=%s event_type=%s",
                    event.id,
                    event.event_type,
                )
                return
            await db.commit()

    async def _record_failure(
        self,
        event: OutboxEventSnapshot,
        error: str,
        *,
        permanent: bool = False,
    ) -> None:
        async with self.session_factory() as db:
            if permanent:
                recorded = await mark_outbox_dead_lettered(
                    db,
                    event_id=event.id,
                    lock_token=event.lock_token,
                    error=error,
                )
                action = "dead_letter"
            else:
                recorded = await retry_outbox_event(
                    db,
                    event_id=event.id,
                    lock_token=event.lock_token,
                    attempts=event.attempts,
                    error=error,
                    base_seconds=settings.outbox_retry_base_seconds,
                    max_seconds=settings.outbox_retry_max_seconds,
                    max_attempts=settings.outbox_max_attempts,
                )
                action = "retry"
            if not recorded:
                await db.rollback()
                logger.warning(
                    "outbox.lease_lost_on_%s event_id=%s event_type=%s",
                    action,
                    event.id,
                    event.event_type,
                )
                return
            await db.commit()

    async def _heartbeat_loop(self, event: OutboxEventSnapshot) -> None:
        interval = max(0.1, settings.outbox_lease_seconds / 3)
        while True:
            await asyncio.sleep(interval)
            try:
                async with self.session_factory() as db:
                    renewed = await heartbeat_outbox_event(
                        db,
                        event_id=event.id,
                        lock_token=event.lock_token,
                        lease_seconds=settings.outbox_lease_seconds,
                    )
                    if not renewed:
                        await db.rollback()
                        return
                    await db.commit()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception(
                    "outbox.heartbeat_failed event_id=%s",
                    event.id,
                )

    async def cleanup_once(self) -> tuple[int, int]:
        now = datetime.now(timezone.utc)
        async with self.session_factory() as db:
            await mark_exhausted_outbox_events_dead_lettered(
                db,
                max_attempts=settings.outbox_max_attempts,
                now=now,
            )
            published_removed = await delete_published_outbox_events(
                db,
                published_before=now
                - timedelta(days=settings.outbox_retention_days),
            )
            dead_letter_removed = await delete_dead_lettered_outbox_events(
                db,
                dead_lettered_before=now
                - timedelta(days=settings.outbox_dead_letter_retention_days),
            )
            idempotency_removed = await cleanup_expired_idempotency_keys(
                db,
                now=now,
            )
            await db.commit()
        return published_removed + dead_letter_removed, idempotency_removed

    async def _maybe_cleanup(self) -> None:
        now = time.monotonic()
        if (
            now - self._last_cleanup_at
            < settings.idempotency_cleanup_interval_seconds
        ):
            return
        self._last_cleanup_at = now
        try:
            await self.cleanup_once()
        except Exception:
            logger.exception("outbox.cleanup_failed")

    async def _run_lane(
        self,
        lane: str,
        *,
        event_types: Sequence[str] | None = None,
        exclude_event_types: Sequence[str] | None = None,
    ) -> None:
        while not self._stop_event.is_set():
            try:
                processed = await self._process_batch(
                    event_types=event_types,
                    exclude_event_types=exclude_event_types,
                )
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception(
                    "outbox.worker_lane_failed lane=%s",
                    lane,
                )
                processed = 0

            if processed == 0:
                try:
                    await asyncio.wait_for(
                        self._stop_event.wait(),
                        timeout=settings.outbox_poll_interval_seconds,
                    )
                except TimeoutError:
                    pass

    async def _cleanup_loop(self) -> None:
        while not self._stop_event.is_set():
            await self._maybe_cleanup()
            try:
                await asyncio.wait_for(
                    self._stop_event.wait(),
                    timeout=settings.outbox_poll_interval_seconds,
                )
            except TimeoutError:
                pass

    async def run_forever(self) -> None:
        tasks: list[asyncio.Task] = []
        try:
            for lane, event_types in self.dispatcher.lanes().items():
                tasks.append(
                    asyncio.create_task(
                        self._run_lane(lane, event_types=event_types)
                    )
                )
            tasks.append(
                asyncio.create_task(
                    self._run_lane(
                        ORPHAN_OUTBOX_LANE,
                        exclude_event_types=self.dispatcher.known_event_types(),
                    )
                )
            )
            tasks.append(asyncio.create_task(self._cleanup_loop()))
            self._lane_tasks = tasks
            await asyncio.gather(*tasks)
        except asyncio.CancelledError:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
        finally:
            self._lane_tasks = [
                task for task in self._lane_tasks if not task.done()
            ]
