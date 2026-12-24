"""Offline tests for Module 2 (tools_thinking) bounded loop and guards."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from llm_systems.client import ClaudeClient
from llm_systems.tools_thinking import (
    MaxTurnsExceededError,
    ToolLoopResult,
    ToolRegistry,
    ToolSpec,
    UnknownToolError,
    run_tool_loop,
)


class _FakeMessages:
    def __init__(self, responses: list[SimpleNamespace]) -> None:
        self._responses = list(responses)
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self._responses.pop(0)


def _registry_with_add() -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(
        ToolSpec(
            name="add",
            description="Add two integers.",
            input_schema={
                "type": "object",
                "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                "required": ["a", "b"],
            },
            handler=lambda inp: int(inp["a"]) + int(inp["b"]),
        )
    )
    return reg


def test_tool_loop_executes_tool_and_filters_thinking() -> None:
    turn1 = SimpleNamespace(
        stop_reason="tool_use",
        content=[
            SimpleNamespace(type="thinking", thinking="internal plan"),
            SimpleNamespace(type="tool_use", id="tu_1", name="add", input={"a": 7, "b": 5}),
        ],
    )
    turn2 = SimpleNamespace(
        stop_reason="end_turn",
        content=[SimpleNamespace(type="text", text="12")],
    )
    fake = _FakeMessages([turn1, turn2])
    client = ClaudeClient(model="claude-haiku-5-5", client=SimpleNamespace(messages=fake))

    result = run_tool_loop(
        client,
        _registry_with_add(),
        [{"role": "user", "content": "Add 7 and 5"}],
        effort="medium",
    )

    assert isinstance(result, ToolLoopResult)
    assert result.final_text == "12"
    assert result.turns == 2
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].output == "12"
    # Assistant history should not re-send raw thinking blocks
    assistant_msg = result.messages[1]
    assert all(b["type"] != "thinking" for b in assistant_msg["content"])
    # Tool result should be returned in next user turn
    tool_msg = result.messages[2]
    assert tool_msg["content"][0]["type"] == "tool_result"
    assert tool_msg["content"][0]["content"] == "12"


def test_tool_loop_unknown_tool_raises_or_returns_error() -> None:
    turn1 = SimpleNamespace(
        stop_reason="tool_use",
        content=[SimpleNamespace(type="tool_use", id="tu_2", name="missing", input={})],
    )
    turn2 = SimpleNamespace(
        stop_reason="end_turn",
        content=[SimpleNamespace(type="text", text="handled")],
    )
    fake_strict = _FakeMessages([turn1])
    client_strict = ClaudeClient(model="claude-haiku-5-5", client=SimpleNamespace(messages=fake_strict))
    with pytest.raises(UnknownToolError):
        run_tool_loop(client_strict, ToolRegistry(), [{"role": "user", "content": "hi"}])

    fake_soft = _FakeMessages([turn1, turn2])
    client_soft = ClaudeClient(model="claude-haiku-5-5", client=SimpleNamespace(messages=fake_soft))
    res = run_tool_loop(
        client_soft,
        ToolRegistry(),
        [{"role": "user", "content": "hi"}],
        fail_on_unknown_tool=False,
    )
    assert res.final_text == "handled"
    assert res.tool_calls[0].is_error is True


def test_tool_loop_max_turns_exceeded() -> None:
    loop_resp = SimpleNamespace(
        stop_reason="tool_use",
        content=[SimpleNamespace(type="tool_use", id="tu_x", name="add", input={"a": 1, "b": 2})],
    )
    fake = _FakeMessages([loop_resp, loop_resp])
    client = ClaudeClient(model="claude-haiku-5-5", client=SimpleNamespace(messages=fake))
    with pytest.raises(MaxTurnsExceededError):
        run_tool_loop(
            client,
            _registry_with_add(),
            [{"role": "user", "content": "loop"}],
            max_turns=2,
        )
