from hashlib import sha256
from uuid import uuid4

from redis.asyncio import Redis

from core.config import settings

from modules.agent_protocol.schemas import ProtocolEvent
from collections.abc import AsyncIterator

PUBLISH_EVENT_SCRIPT = """
local dedupe_ttl = tonumber(ARGV[2])
local has_custom_dedupe = ARGV[5] == '1'
if dedupe_ttl and dedupe_ttl > 0 then
    if has_custom_dedupe then
        local existing_custom = redis.call('GET', KEYS[3])
        if existing_custom then
            return existing_custom
        end
    end
    local existing_event = redis.call('GET', KEYS[4])
    if existing_event then
        return existing_event
    end
end

local sequence = redis.call('INCR', KEYS[2])

local serialized_event = string.gsub(
    ARGV[1],
    '"seq":0',
    '"seq":' .. tostring(sequence),
    1
)

local maxlen = tonumber(ARGV[3])
local ttl = tonumber(ARGV[4])
local entry_id = tostring(sequence) .. '-0'
if maxlen and maxlen > 0 then
    redis.call(
        'XADD',
        KEYS[1],
        'MAXLEN',
        '~',
        tostring(maxlen),
        entry_id,
        'event',
        serialized_event
    )
else
    redis.call(
        'XADD',
        KEYS[1],
        entry_id,
        'event',
        serialized_event
    )
end

if dedupe_ttl and dedupe_ttl > 0 then
    if has_custom_dedupe then
        redis.call('SET', KEYS[3], serialized_event, 'EX', dedupe_ttl)
    end
    redis.call('SET', KEYS[4], serialized_event, 'EX', dedupe_ttl)
end

if ttl and ttl > 0 then
    redis.call('EXPIRE', KEYS[1], ttl)
    redis.call('EXPIRE', KEYS[2], ttl)
end

return serialized_event
"""


class ReplayGapError(Exception):
    def __init__(self, requested_since: int, earliest_available: int):
        self.requested_since = requested_since
        self.earliest_available = earliest_available

        super().__init__(
            f"Replay gap detected. Requested after sequence "
            f"{requested_since}, but earliest available sequence "
            f"is {earliest_available}."
        )


class RedisEventBroker:

    def __init__(self, redis: Redis):
        self.redis = redis
        self.publish_script = redis.register_script(PUBLISH_EVENT_SCRIPT)

    def _get_keys(self, thread_id: str, run_id: str):
        stream_key = f"agentos:thread:{{{thread_id}}}:run:{run_id}:events"
        sequence_key = f"agentos:thread:{{{thread_id}}}:run:{run_id}:sequence"

        return stream_key, sequence_key

    def _get_dedupe_key(self, thread_id: str, dedupe_key: str) -> str:
        digest = sha256(dedupe_key.encode("utf-8")).hexdigest()
        return f"agentos:thread:{{{thread_id}}}:dedupe:{digest}"

    async def publish(
        self,
        thread_id: str,
        event: ProtocolEvent,
        run_id: str,
        *,
        event_id: str | None = None,
        dedupe_key: str | None = None,
        dedupe_ttl_seconds: int | None = None,
    ) -> ProtocolEvent:

        stream_key, sequence_key = self._get_keys(thread_id, run_id)

        requested_event_id = event_id or event.event_id
        stable_event_id = requested_event_id or str(uuid4())
        event = event.model_copy(
            update={
                "event_id": stable_event_id,
                "seq": 0,
            }
        )

        payload = event.model_dump_json(
            by_alias=True,
            exclude_none=True,
        )
        ttl = 0
        if dedupe_key is not None or requested_event_id is not None:
            ttl = (
                dedupe_ttl_seconds
                if dedupe_ttl_seconds is not None
                else settings.outbox_dedupe_ttl_seconds
            )
        custom_dedupe_key = (
            self._get_dedupe_key(thread_id, dedupe_key)
            if dedupe_key is not None
            else stream_key
        )
        event_dedupe_key = self._get_dedupe_key(
            thread_id,
            f"event-id:{stable_event_id}",
        )

        result = await self.publish_script(
            keys=[
                stream_key,
                sequence_key,
                custom_dedupe_key,
                event_dedupe_key,
            ],
            args=[
                payload,
                str(max(0, ttl)),
                str(max(0, settings.redis_stream_maxlen)),
                str(max(0, settings.redis_stream_ttl_seconds)),
                "1" if dedupe_key is not None else "0",
            ],
        )

        return ProtocolEvent.model_validate_json(result)

    async def subscribe(
        self,
        thread_id: str,
        run_id: str,
        since: int = 0,
    ) -> AsyncIterator[ProtocolEvent]:

        stream_key, _ = self._get_keys(thread_id, run_id)

        last_id = f"{since}-0"
        first_entry = await self.redis.xrange(
            stream_key,
            min="-",
            max="+",
            count=1,
        )

        if first_entry:
            earliest_id = first_entry[0][0]
            earliest_sequence = int(earliest_id.split("-")[0])

            if earliest_sequence > since + 1:
                raise ReplayGapError(
                    requested_since=since,
                    earliest_available=earliest_sequence,
                )

        while True:
            entries = await self.redis.xread(
                streams={stream_key: last_id},
                count=100,
                block=1000,
            )

            for _, messages in entries:
                for message_id, fields in messages:
                    event_data = fields["event"]

                    event = ProtocolEvent.model_validate_json(event_data)

                    expected_sequence = int(last_id.split("-")[0]) + 1

                    if event.seq is None:
                        raise ValueError("Redis event is missing its sequence number")

                    if event.seq != expected_sequence:
                        raise ReplayGapError(
                            requested_since=expected_sequence - 1,
                            earliest_available=event.seq,
                        )

                    last_id = message_id

                    yield event

    async def list_events(
        self,
        thread_id: str,
        run_id: str,
        count: int = 500,
    ) -> list[ProtocolEvent]:
        stream_key, _ = self._get_keys(thread_id, run_id)
        entries = await self.redis.xrevrange(
            stream_key,
            max="+",
            min="-",
            count=count,
        )

        return [
            ProtocolEvent.model_validate_json(fields["event"])
            for _, fields in reversed(entries)
        ]
