from __future__ import annotations

import asyncio
import os
from uuid import uuid4

import pytest
import pytest_asyncio
import redis.asyncio as redis
from redis.exceptions import RedisError

from modules.agent_protocol.redis_broker import RedisEventBroker
from modules.agent_protocol.schemas import EventParams, ProtocolEvent

pytestmark = [
    pytest.mark.redis_integration,
    pytest.mark.skipif(
        not os.getenv("TEST_REDIS_URL"),
        reason="Real Redis integration tests require TEST_REDIS_URL",
    ),
]


def make_event(data: dict, *, namespace: list[str] | None = None) -> ProtocolEvent:
    return ProtocolEvent(
        type="event",
        method="lifecycle",
        params=EventParams(
            namespace=namespace or [],
            timestamp=1234567890,
            data=data,
        ),
    )


@pytest_asyncio.fixture
async def redis_env():
    url = os.environ["TEST_REDIS_URL"]
    thread_id = f"redis-it-{uuid4()}"
    client = redis.from_url(
        url,
        decode_responses=True,
        socket_connect_timeout=2,
        socket_timeout=2,
    )
    broker = RedisEventBroker(client)
    try:
        yield client, broker, thread_id
    finally:
        cleanup = redis.from_url(url, decode_responses=True)
        try:
            keys = [key async for key in cleanup.scan_iter(match=f"*{thread_id}*")]
            if keys:
                await cleanup.delete(*keys)
        finally:
            await cleanup.aclose()
        await client.aclose()


async def _receive(broker, thread_id, run_id, count, *, since=0):
    received = []

    async def consume():
        async for event in broker.subscribe(thread_id, run_id, since=since):
            received.append(event)
            if len(received) >= count:
                return

    await asyncio.wait_for(consume(), timeout=5)
    return received


@pytest.mark.asyncio
async def test_publish_subscribe_roundtrip_and_serialization(redis_env):
    _client, broker, thread_id = redis_env
    run_id = f"run-{uuid4()}"
    event = make_event(
        {
            "event": "content-block-delta",
            "unicode": "synthetic-नमस्ते-✅",
            "nested": {"items": [1, 2, {"ok": True}]},
        },
        namespace=["agentos-supervisor"],
    )
    published = await broker.publish(thread_id, event, run_id)
    assert published.seq == 1
    assert published.event_id
    assert published.params.namespace == ["agentos-supervisor"]

    received = await _receive(broker, thread_id, run_id, 1)
    assert received[0].model_dump() == published.model_dump()
    assert received[0].seq == 1
    assert received[0].params.data["nested"] == {
        "items": [1, 2, {"ok": True}]
    }


@pytest.mark.asyncio
async def test_multiple_subscribers_receive_same_ordered_events(redis_env):
    _client, broker, thread_id = redis_env
    run_id = f"run-{uuid4()}"

    one = asyncio.create_task(_receive(broker, thread_id, run_id, 3))
    two = asyncio.create_task(_receive(broker, thread_id, run_id, 3))
    await asyncio.sleep(0.05)

    for index in range(3):
        await broker.publish(
            thread_id,
            make_event({"index": index}),
            run_id,
        )

    first, second = await asyncio.gather(one, two)
    assert [event.seq for event in first] == [1, 2, 3]
    assert [event.seq for event in second] == [1, 2, 3]
    assert [event.event_id for event in first] == [
        event.event_id for event in second
    ]
    assert [event.params.data["index"] for event in first] == [0, 1, 2]


@pytest.mark.asyncio
async def test_reconnect_after_connection_loss_with_since_cursor(redis_env):
    client, broker, thread_id = redis_env
    run_id = f"run-{uuid4()}"
    await broker.publish(thread_id, make_event({"index": 0}), run_id)
    await broker.publish(thread_id, make_event({"index": 1}), run_id)
    first_connection = await _receive(broker, thread_id, run_id, 2)
    assert [event.seq for event in first_connection] == [1, 2]

    # Drop the Redis connection pool (an abrupt consumer disconnect), then
    # reconnect using a fresh subscriber with the last sequence cursor.
    await client.connection_pool.disconnect()
    assert await client.ping() is True

    await broker.publish(
        thread_id,
        make_event({"index": 2}),
        run_id,
    )
    resumed = await _receive(
        broker,
        thread_id,
        run_id,
        1,
        since=2,
    )
    assert [event.seq for event in resumed] == [3]
    assert [event.params.data["index"] for event in resumed] == [2]

    full_replay = await _receive(
        broker,
        thread_id,
        run_id,
        3,
        since=0,
    )
    assert [event.seq for event in full_replay] == [1, 2, 3]
    assert [event.params.data["index"] for event in full_replay] == [
        0,
        1,
        2,
    ]


@pytest.mark.asyncio
async def test_temporary_redis_unavailability_then_recovery(redis_env):
    _client, broker, thread_id = redis_env
    run_id = f"run-{uuid4()}"
    unavailable = redis.from_url(
        "redis://127.0.0.1:1/15",
        decode_responses=True,
        socket_connect_timeout=0.2,
        socket_timeout=0.2,
    )
    try:
        with pytest.raises((RedisError, OSError)):
            await RedisEventBroker(unavailable).publish(
                thread_id,
                make_event({"event": "unavailable"}),
                run_id,
            )
    finally:
        await unavailable.aclose()

    # The isolated healthy instance remains usable after the failed attempt.
    published = await broker.publish(
        thread_id,
        make_event({"event": "recovered"}),
        run_id,
    )
    assert published.seq == 1
    received = await _receive(broker, thread_id, run_id, 1)
    assert received[0].params.data["event"] == "recovered"


@pytest.mark.asyncio
async def test_duplicate_and_delayed_delivery_is_idempotent(redis_env):
    client, broker, thread_id = redis_env
    run_id = f"run-{uuid4()}"
    stream_key, _ = broker._get_keys(thread_id, run_id)
    event_id = str(uuid4())
    first_event = make_event({"event": "first"})

    first = await broker.publish(
        thread_id,
        first_event,
        run_id,
        event_id=event_id,
    )
    second = await broker.publish(
        thread_id,
        make_event({"event": "second"}),
        run_id,
    )
    delayed_duplicate = await broker.publish(
        thread_id,
        first_event,
        run_id,
        event_id=event_id,
        dedupe_key=f"protocol:{run_id}:{event_id}",
    )
    third = await broker.publish(
        thread_id,
        make_event({"event": "third"}),
        run_id,
    )

    assert first.seq == 1
    assert second.seq == 2
    assert delayed_duplicate.seq == 1
    assert delayed_duplicate.event_id == event_id
    assert third.seq == 3
    entries = await client.xrange(stream_key, min="-", max="+")
    assert len(entries) == 3

    events = await _receive(broker, thread_id, run_id, 3)
    assert [event.seq for event in events] == [1, 2, 3]
    assert [event.params.data["event"] for event in events] == [
        "first",
        "second",
        "third",
    ]


@pytest.mark.asyncio
async def test_consumer_cleanup_on_close_cancel_and_shutdown(redis_env):
    client, broker, thread_id = redis_env
    run_id = f"run-{uuid4()}"
    await broker.publish(thread_id, make_event({"index": 0}), run_id)

    generator = broker.subscribe(thread_id, run_id, since=0)
    first = await asyncio.wait_for(anext(generator), timeout=5)
    assert first.seq == 1
    await generator.aclose()

    async def consume_forever():
        async for _ in broker.subscribe(thread_id, run_id, since=1):
            await asyncio.sleep(10)

    task = asyncio.create_task(consume_forever())
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    # A fresh subscriber still works after consumer close/cancel.
    await broker.publish(thread_id, make_event({"index": 1}), run_id)
    events = await _receive(broker, thread_id, run_id, 2)
    assert [event.seq for event in events] == [1, 2]

    pool = client.connection_pool
    await client.aclose()
    assert pool._available_connections is not None
