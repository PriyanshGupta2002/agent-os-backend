"""LangChain middleware protecting outbound LLM requests and responses."""

from dataclasses import replace
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import (
    ExtendedModelResponse,
    ModelRequest,
    ModelResponse,
)
from langchain_core.messages import AIMessage, BaseMessage

from modules.privacy.conversation import extract_trusted_names_from_messages
from modules.privacy.schemas import PolicyAction, PolicyContext
from modules.privacy.service import PrivacyService, privacy_service


class PrivacyPolicyBlockedError(RuntimeError):
    """Raised when privacy policy blocks an outbound model request."""


class PIIModelGuardMiddleware(AgentMiddleware):
    """Redact PII from model requests and restore scoped placeholders."""

    def __init__(
        self,
        service: PrivacyService | None = None,
        *,
        authorized_purpose: str | None = None,
        authorized_entities: frozenset[str] = frozenset(),
    ) -> None:
        super().__init__()
        self.service = service or privacy_service
        self.authorized_purpose = authorized_purpose
        self.authorized_entities = frozenset(authorized_entities)

    def _context(
        self,
        *,
        trusted_names: frozenset[str] = frozenset(),
    ) -> PolicyContext:
        return PolicyContext(
            source="llm_request",
            destination="external_llm",
            operation="model_call",
            authorized=bool(self.authorized_purpose),
            authorized_entities=self.authorized_entities,
            trusted_names=frozenset(trusted_names),
        )

    def _redact_message(
        self,
        message: BaseMessage,
        *,
        context: PolicyContext,
        mapping: dict[str, str],
        detections: list,
        decisions: list,
    ):
        service = self.service or privacy_service
        content_result = service.protect_value(
            message.content,
            context=context,
            placeholders=True,
            mapping=mapping,
            log=False,
            fail_closed=True,
        )
        detections.extend(content_result.detections)
        decisions.extend(content_result.decisions)
        updates: dict[str, Any] = {"content": content_result.value}

        tool_calls = getattr(message, "tool_calls", None)
        if isinstance(tool_calls, list) and tool_calls:
            new_calls = []
            for call in tool_calls:
                if isinstance(call, dict):
                    call_copy = dict(call)
                    if "args" in call_copy:
                        args_result = service.protect_value(
                            call_copy["args"],
                            context=context,
                            placeholders=True,
                            mapping=mapping,
                            log=False,
                            fail_closed=True,
                        )
                        detections.extend(args_result.detections)
                        decisions.extend(args_result.decisions)
                        call_copy["args"] = args_result.value
                    new_calls.append(call_copy)
                else:
                    new_calls.append(call)
            updates["tool_calls"] = new_calls

        try:
            return message.model_copy(update=updates)
        except Exception:
            return AIMessage(
                content=content_result.value
                if isinstance(content_result.value, str)
                else str(content_result.value)
            )

    def _redact_request(
        self,
        request: ModelRequest,
    ) -> tuple[ModelRequest, dict[str, str]]:
        if not self.service:
            return request, {}
        trusted_names = extract_trusted_names_from_messages(request.messages)
        context = self._context(trusted_names=trusted_names)
        mapping: dict[str, str] = {}
        detections: list = []
        decisions: list = []
        new_messages = [
            self._redact_message(
                message,
                context=context,
                mapping=mapping,
                detections=detections,
                decisions=decisions,
            )
            for message in request.messages
        ]
        new_system = request.system_message
        if new_system is not None:
            new_system = self._redact_message(
                new_system,
                context=context,
                mapping=mapping,
                detections=detections,
                decisions=decisions,
            )
        if decisions:
            self.service.record_decisions(
                detections,
                decisions,
                source="llm_request",
            )
        blocked = any(
            decision.action
            in {PolicyAction.BLOCK, PolicyAction.REQUIRE_APPROVAL}
            for decision in decisions
        )
        if blocked:
            raise PrivacyPolicyBlockedError(
                "Model request blocked by privacy policy"
            )
        return request.override(
            messages=new_messages,
            system_message=new_system,
        ), mapping

    def _restore_message(
        self,
        message: Any,
        mapping: dict[str, str],
        trusted_names: frozenset[str] = frozenset(),
    ) -> Any:
        if not isinstance(message, BaseMessage):
            return message
        updates: dict[str, Any] = {}
        restored_content = (
            self.service.restore_value(message.content, mapping)
            if mapping
            else message.content
        )
        response_context = PolicyContext(
            source="assistant_response",
            destination="assistant_response",
            authorized=bool(self.authorized_purpose),
            authorized_entities=self.authorized_entities,
            trusted_names=frozenset(trusted_names),
        )
        protected = self.service.protect_value(
            restored_content,
            context=response_context,
            placeholders=False,
            log=False,
            fail_closed=True,
        )
        if protected.value != message.content:
            updates["content"] = protected.value
        if protected.decisions:
            self.service.record_decisions(
                protected.detections,
                protected.decisions,
                source="assistant_response",
            )
        tool_calls = getattr(message, "tool_calls", None)
        if mapping and isinstance(tool_calls, list) and tool_calls:
            restored_calls = []
            for call in tool_calls:
                if isinstance(call, dict) and "args" in call:
                    call_copy = dict(call)
                    call_copy["args"] = self.service.restore_value(
                        call_copy["args"], mapping
                    )
                    restored_calls.append(call_copy)
                else:
                    restored_calls.append(call)
            if restored_calls != tool_calls:
                updates["tool_calls"] = restored_calls
        if not updates:
            return message
        try:
            return message.model_copy(update=updates)
        except Exception:
            return AIMessage(
                content=message.content
                if isinstance(message.content, str)
                else str(message.content)
            )

    def _restore_response(
        self,
        response: Any,
        mapping: dict[str, str],
        trusted_names: frozenset[str] = frozenset(),
    ) -> Any:
        if isinstance(response, ExtendedModelResponse):
            restored_inner = self._restore_response(
                response.model_response,
                mapping,
                trusted_names,
            )
            return ExtendedModelResponse(
                model_response=restored_inner,
                command=response.command,
            )
        if isinstance(response, ModelResponse):
            return replace(
                response,
                result=[
                    self._restore_message(message, mapping, trusted_names)
                    for message in response.result
                ],
            )
        if isinstance(response, AIMessage):
            return self._restore_message(response, mapping, trusted_names)
        if isinstance(response, list):
            return [
                self._restore_message(message, mapping, trusted_names)
                for message in response
            ]
        return response

    def wrap_model_call(self, request, handler):
        if not self.service:
            return handler(request)
        trusted_names = extract_trusted_names_from_messages(request.messages)
        redacted_request, mapping = self._redact_request(request)
        response = handler(redacted_request)
        return self._restore_response(response, mapping, trusted_names)

    async def awrap_model_call(self, request, handler):
        if not self.service:
            return await handler(request)
        trusted_names = extract_trusted_names_from_messages(request.messages)
        redacted_request, mapping = self._redact_request(request)
        response = await handler(redacted_request)
        return self._restore_response(response, mapping, trusted_names)


def build_pii_model_guard_middleware(
    *,
    authorized_purpose: str | None = None,
    authorized_entities: frozenset[str] = frozenset(),
) -> PIIModelGuardMiddleware:
    return PIIModelGuardMiddleware(
        privacy_service,
        authorized_purpose=authorized_purpose,
        authorized_entities=authorized_entities,
    )
