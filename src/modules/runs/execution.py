from typing import Any
from uuid import UUID


def payload_uuid(payload: dict[str, Any], key: str) -> UUID:
    return UUID(str(payload[key]))


def build_execution_payload(
    *,
    run_id: UUID,
    thread_id: str,
    message: str,
    user_id: UUID,
    request_id: str | None,
    resume: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "run_id": str(run_id),
        "thread_id": str(thread_id),
        "message": message,
        "user_id": str(user_id),
        "request_id": request_id,
    }
    if resume is not None:
        payload["resume"] = resume
    return payload


def execution_kwargs_from_payload(payload: dict[str, Any]) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "run_id": payload_uuid(payload, "run_id"),
        "thread_id": str(payload["thread_id"]),
        "message": payload.get("message", ""),
        "user_id": payload_uuid(payload, "user_id"),
        "request_id": payload.get("request_id"),
    }
    if payload.get("resume") is not None:
        kwargs["resume"] = payload["resume"]
    return kwargs
