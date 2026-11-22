import asyncio
from datetime import datetime, timezone

from modules.agent_protocol.broker import EventBroker
from modules.agent_protocol.schemas import EventParams, ProtocolEvent


def make_event(message: str) -> ProtocolEvent:
    return ProtocolEvent(
        method="lifecycle",
        params=EventParams(
            namespace=[],
            timestamp=int(datetime.now(timezone.utc).timestamp() * 1000),
            data={"message": message},
        ),
    )


async def test_publish_assigns_sequence_and_event_id():
    broker = EventBroker()

    first = await broker.publish("thread-1", make_event("first"))
    second = await broker.publish("thread-1", make_event("second"))

    assert first.seq == 1
    assert second.seq == 2
    assert first.event_id
    assert second.event_id
    assert first.event_id != second.event_id


async def test_replay_returns_events_after_since_cursor():
    broker = EventBroker()

    await broker.publish("thread-1", make_event("one"))
    await broker.publish("thread-1", make_event("two"))
    await broker.publish("thread-1", make_event("three"))

    subscription = broker.subscribe("thread-1", since=1)

    try:
        second = await asyncio.wait_for(anext(subscription), timeout=1)
        third = await asyncio.wait_for(anext(subscription), timeout=1)

        assert second.seq == 2
        assert second.params.data["message"] == "two"
        assert third.seq == 3
        assert third.params.data["message"] == "three"
    finally:
        await subscription.aclose()


async def test_subscriber_receives_live_events():
    broker = EventBroker()
    subscription = broker.subscribe("thread-1", since=0)

    try:
        # Start the async generator so it registers the subscriber.
        pending_event = asyncio.create_task(anext(subscription))
        await asyncio.sleep(0)

        published = await broker.publish("thread-1", make_event("live"))
        received = await asyncio.wait_for(pending_event, timeout=1)

        assert received.seq == published.seq == 1
        assert received.params.data["message"] == "live"
    finally:
        await subscription.aclose()


async def test_events_are_isolated_by_thread():
    broker = EventBroker()

    await broker.publish("thread-1", make_event("thread one"))
    await broker.publish("thread-2", make_event("thread two"))

    subscription = broker.subscribe("thread-1", since=0)

    try:
        received = await asyncio.wait_for(anext(subscription), timeout=1)
        assert received.params.data["message"] == "thread one"
        assert received.seq == 1
    finally:
        await subscription.aclose()


async def main():
    tests = [
        test_publish_assigns_sequence_and_event_id,
        test_replay_returns_events_after_since_cursor,
        test_subscriber_receives_live_events,
        test_events_are_isolated_by_thread,
    ]

    for test in tests:
        await test()
        print(f"PASS: {test.__name__}")

    print(f"\nAll {len(tests)} broker tests passed.")


if __name__ == "__main__":
    asyncio.run(main())
