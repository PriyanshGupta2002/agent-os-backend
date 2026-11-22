import asyncio
from collections import deque
from collections.abc import AsyncIterator
from uuid import uuid4

from modules.agent_protocol.schemas import ProtocolEvent


class EventBroker:
    def __init__(self, max_events_per_thread: int = 1000):
        self._max_events_per_thread = max_events_per_thread

        self._events: dict[str, deque[ProtocolEvent]] = {}
        self._sequences: dict[str, int] = {}
        self._subscribers: dict[str, set[asyncio.Queue[ProtocolEvent]]] = {}

        self._lock = asyncio.Lock()

    async def publish(
        self,
        thread_id: str,
        event: ProtocolEvent,
    ) -> ProtocolEvent:

        async with self._lock:
            sequence = self._sequences.get(thread_id, 0) + 1
            self._sequences[thread_id] = sequence

            event = event.model_copy(
                update={
                    "event_id": str(uuid4()),
                    "seq": sequence,
                }
            )

            if thread_id not in self._events:
                self._events[thread_id] = deque(maxlen=self._max_events_per_thread)

            self._events[thread_id].append(event)

            subscribers = self._subscribers.get(thread_id, set())

            for queue in subscribers:
                queue.put_nowait(event)

            return event

    async def subscribe(
        self,
        thread_id: str,
        since: int = 0,
    ) -> AsyncIterator[ProtocolEvent]:

        queue: asyncio.Queue[ProtocolEvent] = asyncio.Queue()

        async with self._lock:
            events = self._events.get(thread_id, deque())

            replay_events = [
                event for event in events if event.seq is not None and event.seq > since
            ]

            if thread_id not in self._subscribers:
                self._subscribers[thread_id] = set()

            self._subscribers[thread_id].add(queue)

        try:
            # First deliver historical events
            for event in replay_events:
                yield event

            # Then deliver live events
            while True:
                event = await queue.get()
                yield event

        finally:
            async with self._lock:
                subscribers = self._subscribers.get(thread_id)

                if subscribers:
                    subscribers.discard(queue)

                    if not subscribers:
                        self._subscribers.pop(thread_id, None)
