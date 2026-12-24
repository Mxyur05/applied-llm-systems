"""Anthropic Python SDK v2 wrapper aligned with API version 2026-10-21."""

from __future__ import annotations

import copy
import os
from collections.abc import Sequence
from typing import Any, Literal, TypeVar

from anthropic import Anthropic
from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv()

TModel = TypeVar("TModel", bound=BaseModel)
EffortLevel = Literal["low", "medium", "high", "xhigh", "max"]


class ModelRefusalError(RuntimeError):
    """Raised when the model declines a request (stop_reason == 'refusal')."""

    def __init__(self, stop_details: Any = None) -> None:
        self.stop_details = stop_details
        super().__init__(f"Model refused request (stop_details={stop_details!r})")


class TruncatedOutputError(RuntimeError):
    """Raised when generation stops early (max_tokens or context window limit)."""

    def __init__(self, stop_reason: str) -> None:
        self.stop_reason = stop_reason
        super().__init__(f"Model output truncated (stop_reason={stop_reason!r})")


def _strict_json_schema(model_cls: type[BaseModel]) -> dict[str, Any]:
    """Ensure every object node with properties sets additionalProperties: false."""
    schema = copy.deepcopy(model_cls.model_json_schema())

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            if node.get("type") == "object" and "properties" in node:
                node.setdefault("additionalProperties", False)
            for value in node.values():
                _walk(value)
        elif isinstance(node, list):
            for item in node:
                _walk(item)

    _walk(schema)
    return schema


def extract_text_blocks(message: Any) -> str:
    """Filter response blocks by type instead of assuming content[0] is text."""
    parts = [
        block.text
        for block in getattr(message, "content", [])
        if getattr(block, "type", None) == "text"
    ]
    return "\n".join(parts)


class ClaudeClient:
    """Thin, testable wrapper around Anthropic Messages API v2."""

    def __init__(
        self,
        *,
        model: str | None = None,
        client: Any | None = None,
    ) -> None:
        self.model = model or os.getenv("CLAUDE_MODEL", "claude-haiku-5-5")
        self._client = client if client is not None else Anthropic()

    def _check_stop_reason(self, response: Any) -> None:
        reason = getattr(response, "stop_reason", None)
        if reason == "refusal":
            raise ModelRefusalError(getattr(response, "stop_details", None))
        if reason in {"max_tokens", "model_context_window_exceeded"}:
            raise TruncatedOutputError(reason)

    def generate_text(
        self,
        messages: list[dict[str, Any]],
        *,
        system: str | None = None,
        max_tokens: int = 1024,
        effort: EffortLevel | None = None,
        stop_sequences: Sequence[str] | None = None,
    ) -> str:
        params: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": messages,
        }
        if system:
            params["system"] = system
        if stop_sequences:
            params["stop_sequences"] = list(stop_sequences)
        if effort is not None:
            params["output_config"] = {"effort": effort}

        response = self._client.messages.create(**params)
        self._check_stop_reason(response)
        return extract_text_blocks(response)

    def generate_structured(
        self,
        messages: list[dict[str, Any]],
        schema_model: type[TModel],
        *,
        system: str | None = None,
        max_tokens: int = 2048,
        effort: EffortLevel | None = None,
    ) -> TModel:
        """Request strict JSON Schema output, guard stop_reason first, then validate."""
        output_config: dict[str, Any] = {
            "format": {
                "type": "json_schema",
                "schema": _strict_json_schema(schema_model),
            }
        }
        if effort is not None:
            output_config["effort"] = effort

        params: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": messages,
            "output_config": output_config,
        }
        if system:
            params["system"] = system

        response = self._client.messages.create(**params)
        self._check_stop_reason(response)
        text = extract_text_blocks(response).strip()
        if not text:
            raise ValueError("Model returned no text blocks to validate.")
        return schema_model.model_validate_json(text)
