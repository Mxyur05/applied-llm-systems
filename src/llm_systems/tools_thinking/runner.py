"""Deterministic tool registry and bounded agentic loop for ClaudeClient."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from llm_systems.client import ClaudeClient, EffortLevel, TruncatedOutputError, extract_text_blocks


class UnknownToolError(KeyError):
    """Raised when the model requests a tool name not registered in ToolRegistry."""


class MaxTurnsExceededError(RuntimeError):
    """Raised when the tool loop exceeds max_turns without reaching end_turn."""


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any]
    handler: Callable[[dict[str, Any]], Any]

    def to_anthropic_tool(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }


@dataclass(frozen=True)
class ToolCallRecord:
    tool_use_id: str
    name: str
    input: dict[str, Any]
    output: str
    is_error: bool = False


@dataclass
class ToolLoopResult:
    final_text: str
    turns: int
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    messages: list[dict[str, Any]] = field(default_factory=list)


class ToolRegistry:
    """Registry of callable tools with strict name lookup."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def get(self, name: str) -> ToolSpec:
        if name not in self._tools:
            raise UnknownToolError(f"Unknown tool: {name}")
        return self._tools[name]

    def schemas(self) -> list[dict[str, Any]]:
        return [spec.to_anthropic_tool() for spec in self._tools.values()]


def _serialize_tool_output(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def _block_get(block: Any, key: str, default: Any = None) -> Any:
    if isinstance(block, dict):
        return block.get(key, default)
    return getattr(block, key, default)


def run_tool_loop(
    client: ClaudeClient,
    registry: ToolRegistry,
    messages: Sequence[dict[str, Any]],
    *,
    system: str | None = None,
    max_tokens: int = 1024,
    effort: EffortLevel | None = "medium",
    max_turns: int = 6,
    fail_on_unknown_tool: bool = True,
) -> ToolLoopResult:
    """Run a bounded tool-use loop, filtering thinking blocks and returning tool_result turns."""
    conversation: list[dict[str, Any]] = [dict(m) for m in messages]
    records: list[ToolCallRecord] = []
    tools = registry.schemas()

    for turn in range(1, max_turns + 1):
        params: dict[str, Any] = {
            "model": client.model,
            "max_tokens": max_tokens,
            "messages": conversation,
        }
        if system:
            params["system"] = system
        if tools:
            params["tools"] = tools
        if effort is not None:
            params["output_config"] = {"effort": effort}

        response = client._client.messages.create(**params)
        client._check_stop_reason(response)

        content = list(getattr(response, "content", []) or [])
        assistant_blocks: list[dict[str, Any]] = []
        tool_uses: list[tuple[str, str, dict[str, Any]]] = []

        for block in content:
            btype = _block_get(block, "type")
            if btype == "text":
                assistant_blocks.append({"type": "text", "text": _block_get(block, "text", "")})
            elif btype == "tool_use":
                tool_id = str(_block_get(block, "id", ""))
                name = str(_block_get(block, "name", ""))
                raw_input = _block_get(block, "input", {}) or {}
                inp = dict(raw_input) if isinstance(raw_input, dict) else {"value": raw_input}
                assistant_blocks.append(
                    {"type": "tool_use", "id": tool_id, "name": name, "input": inp}
                )
                tool_uses.append((tool_id, name, inp))

        conversation.append({"role": "assistant", "content": assistant_blocks})

        stop_reason = getattr(response, "stop_reason", None)
        if stop_reason != "tool_use" or not tool_uses:
            final_text = extract_text_blocks(response).strip()
            return ToolLoopResult(
                final_text=final_text,
                turns=turn,
                tool_calls=records,
                messages=conversation,
            )

        tool_results: list[dict[str, Any]] = []
        for tool_id, name, inp in tool_uses:
            try:
                spec = registry.get(name)
            except UnknownToolError:
                if fail_on_unknown_tool:
                    raise
                err_msg = f"Unknown tool: {name}"
                records.append(ToolCallRecord(tool_id, name, inp, err_msg, is_error=True))
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": tool_id,
                        "content": err_msg,
                        "is_error": True,
                    }
                )
                continue

            try:
                raw_out = spec.handler(inp)
                out_text = _serialize_tool_output(raw_out)
                records.append(ToolCallRecord(tool_id, name, inp, out_text, is_error=False))
                tool_results.append(
                    {"type": "tool_result", "tool_use_id": tool_id, "content": out_text}
                )
            except Exception as exc:
                err_msg = f"{type(exc).__name__}: {exc}"
                records.append(ToolCallRecord(tool_id, name, inp, err_msg, is_error=True))
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": tool_id,
                        "content": err_msg,
                        "is_error": True,
                    }
                )

        conversation.append({"role": "user", "content": tool_results})

    raise MaxTurnsExceededError(f"Tool loop exceeded max_turns={max_turns}.")


__all__ = [
    "MaxTurnsExceededError",
    "ToolCallRecord",
    "ToolLoopResult",
    "ToolRegistry",
    "ToolSpec",
    "TruncatedOutputError",
    "UnknownToolError",
    "run_tool_loop",
]
