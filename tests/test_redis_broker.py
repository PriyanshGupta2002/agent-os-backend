import asyncio
from uuid import uuid4

import pytest
import redis.asyncio as redis

from core.config import settings
from modules.agent_protocol.schemas import EventParams, ProtocolEvent
from modules.agent_protocol.redis_broker import (
    RedisEventBroker,
    ReplayGapError,
)


def make_event(data: dict, timestamp: int = 123) -> ProtocolEvent:
    return ProtocolEvent(
        method="lifecycle",
        params=EventParams(
            timestamp=timestamp,
            data=data,
        ),
    )


@pytest.mark.asyncio
async def test_publish_event_to_redis():
    client = redis.from_url(settings.redis_url, decode_responses=True)
    broker = RedisEventBroker(client)

    thread_id = f"test-thread-{uuid4()}"
    run_id = f"run-{uuid4()}"

    try:
        published_event = await broker.publish(
            thread_id,
            make_event({"event": "started", "items": []}),
            run_id,
        )

        assert published_event.seq == 1
        assert published_event.event_id is not None
        assert published_event.method == "lifecycle"
        assert published_event.params.namespace == []
        assert published_event.params.data["items"] == []

    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_subscribe_replays_existing_events():
    client = redis.from_url(settings.redis_url, decode_responses=True)
    broker = RedisEventBroker(client)

    thread_id = f"replay-{uuid4()}"
    run_id = f"run-{uuid4()}"

    try:
        for index in range(3):
            await broker.publish(
                thread_id,
                make_event({"index": index}, timestamp=index),
                run_id,
            )

        events = []

        async for event in broker.subscribe(thread_id, run_id, since=1):
            events.append(event)
            if len(events) == 2:
                break

        assert [event.seq for event in events] == [2, 3]

    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_subscribe_receives_live_events():
    client = redis.from_url(settings.redis_url, decode_responses=True)
    broker = RedisEventBroker(client)

    thread_id = f"live-{uuid4()}"
    run_id = f"run-{uuid4()}"

    async def publish_after_delay():
        await asyncio.sleep(0.2)
        await broker.publish(
            thread_id,
            make_event({"event": "started"}),
            run_id,
        )

    try:
        publisher = asyncio.create_task(publish_after_delay())
        events = []

        async for event in broker.subscribe(thread_id, run_id):
            events.append(event)
            if len(events) == 1:
                break

        await publisher

        assert len(events) == 1
        assert events[0].seq == 1
        assert events[0].params.data["event"] == "started"

    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_multiple_subscribers_receive_same_event():
    client = redis.from_url(settings.redis_url, decode_responses=True)
    broker = RedisEventBroker(client)

    thread_id = f"multi-{uuid4()}"
    run_id = f"run-{uuid4()}"

    async def receive_one_event():
        async for event in broker.subscribe(thread_id, run_id):
            return event

    try:
        subscriber_one = asyncio.create_task(receive_one_event())
        subscriber_two = asyncio.create_task(receive_one_event())

        await asyncio.sleep(0.2)

        published = await broker.publish(
            thread_id,
            make_event({"event": "started"}),
            run_id,
        )

        event_one, event_two = await asyncio.gather(
            subscriber_one,
            subscriber_two,
        )

        assert event_one.event_id == published.event_id
        assert event_two.event_id == published.event_id
        assert event_one.seq == event_two.seq == 1

    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_thread_isolation():
    client = redis.from_url(settings.redis_url, decode_responses=True)
    broker = RedisEventBroker(client)

    thread_one = f"thread-one-{uuid4()}"
    thread_two = f"thread-two-{uuid4()}"
    run_id = f"run-{uuid4()}"

    try:
        event_one = await broker.publish(
            thread_one,
            make_event({"thread": "one"}),
            run_id,
        )

        await broker.publish(
            thread_two,
            make_event({"thread": "two"}),
            run_id,
        )

        assert event_one.seq == 1

        received = []

        async for event in broker.subscribe(thread_one, run_id):
            received.append(event)
            break

        assert len(received) == 1
        assert received[0].params.data["thread"] == "one"
        assert received[0].event_id == event_one.event_id

    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_events_are_isolated_by_run():
    client = redis.from_url(settings.redis_url, decode_responses=True)
    broker = RedisEventBroker(client)

    thread_id = f"shared-thread-{uuid4()}"
    run_one = f"run-one-{uuid4()}"
    run_two = f"run-two-{uuid4()}"

    try:
        await broker.publish(
            thread_id,
            make_event({"message": "run one"}),
            run_one,
        )

        await broker.publish(
            thread_id,
            make_event({"message": "run two"}),
            run_two,
        )

        events_one = []
        events_two = []

        async for event in broker.subscribe(thread_id, run_one):
            events_one.append(event)
            break

        async for event in broker.subscribe(thread_id, run_two):
            events_two.append(event)
            break

        assert len(events_one) == 1
        assert len(events_two) == 1

        assert events_one[0].params.data["message"] == "run one"
        assert events_two[0].params.data["message"] == "run two"

    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_sequence_numbers_are_independent_per_run():
    client = redis.from_url(settings.redis_url, decode_responses=True)
    broker = RedisEventBroker(client)

    thread_id = f"shared-thread-{uuid4()}"
    run_one = f"run-one-{uuid4()}"
    run_two = f"run-two-{uuid4()}"

    try:
        first = await broker.publish(
            thread_id,
            make_event({"message": "first"}),
            run_one,
        )

        second = await broker.publish(
            thread_id,
            make_event({"message": "second"}),
            run_two,
        )

        assert first.seq == 1
        assert second.seq == 1

        next_event = await broker.publish(
            thread_id,
            make_event({"message": "third"}),
            run_one,
        )

        assert next_event.seq == 2

    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_replay_gap_detection():
    client = redis.from_url(settings.redis_url, decode_responses=True)
    broker = RedisEventBroker(client)

    thread_id = f"gap-{uuid4()}"
    run_id = f"run-{uuid4()}"

    try:
        for index in range(5):
            await broker.publish(
                thread_id,
                make_event({"index": index}, timestamp=index),
                run_id,
            )

        stream_key, _ = broker._get_keys(thread_id, run_id)

        await client.xtrim(
            stream_key,
            minid="3-0",
            approximate=False,
        )

        with pytest.raises(ReplayGapError) as exc:
            async for _ in broker.subscribe(thread_id, run_id, since=1):
                pass

        assert exc.value.requested_since == 1
        assert exc.value.earliest_available == 3

    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_detects_missing_event_in_stream():
    client = redis.from_url(settings.redis_url, decode_responses=True)
    broker = RedisEventBroker(client)

    thread_id = f"missing-{uuid4()}"
    run_id = f"run-{uuid4()}"

    try:
        for index in range(3):
            await broker.publish(
                thread_id,
                make_event({"index": index}, timestamp=index),
                run_id,
            )

        stream_key, _ = broker._get_keys(thread_id, run_id)

        await client.xdel(stream_key, "2-0")

        with pytest.raises(ReplayGapError) as exc:
            async for _ in broker.subscribe(thread_id, run_id, since=1):
                pass

        assert exc.value.requested_since == 1
        assert exc.value.earliest_available == 3

    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_outbox_retry_dedupe_returns_original_event():
    client = redis.from_url(settings.redis_url, decode_responses=True)
    broker = RedisEventBroker(client)
    thread_id = f"dedupe-{uuid4()}"
    run_id = f"run-{uuid4()}"
    event = make_event({"event": "started"})
    event_id = str(uuid4())
    dedupe_key = f"protocol:{run_id}:{event_id}"
    try:
        first = await broker.publish(
            thread_id,
            event,
            run_id,
            event_id=event_id,
            dedupe_key=dedupe_key,
        )
        second = await broker.publish(
            thread_id,
            event,
            run_id,
            event_id=event_id,
            dedupe_key=dedupe_key,
        )
        stream_key, _ = broker._get_keys(thread_id, run_id)
        entries = await client.xrange(stream_key, min="-", max="+")
        assert first.seq == 1
        assert second.seq == 1
        assert second.event_id == event_id
        assert len(entries) == 1
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_publish_sets_stream_and_sequence_ttl():
    client = redis.from_url(settings.redis_url, decode_responses=True)
    broker = RedisEventBroker(client)
    thread_id = f"ttl-{uuid4()}"
    run_id = f"run-{uuid4()}"
    event = make_event({"event": "started"})
    try:
        await broker.publish(thread_id, event, run_id)
        stream_key, sequence_key = broker._get_keys(thread_id, run_id)
        stream_ttl = await client.ttl(stream_key)
        sequence_ttl = await client.ttl(sequence_key)
        assert stream_ttl > 0
        assert sequence_ttl > 0
    finally:
        await client.aclose()
