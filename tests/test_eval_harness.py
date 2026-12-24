"""Offline tests verifying SDK v2 guards, syntax grading, escaping, and PromptEvaluator."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from llm_systems.client import ClaudeClient, ModelRefusalError, TruncatedOutputError
from llm_systems.eval_harness import PromptEvaluator, TestCase, grade_syntax, render_html_report


class _SampleSchema(BaseModel):
    answer: str
    score: int


class _FakeMessages:
    def __init__(self, responses: list[SimpleNamespace]) -> None:
        self._responses = list(responses)
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self._responses.pop(0)


def _make_client(responses: list[SimpleNamespace]) -> tuple[ClaudeClient, _FakeMessages]:
    fake_messages = _FakeMessages(responses)
    fake_sdk = SimpleNamespace(messages=fake_messages)
    return ClaudeClient(model="claude-haiku-5-5", client=fake_sdk), fake_messages


def test_structured_output_skips_thinking_block_and_omits_sampling_params() -> None:
    response = SimpleNamespace(
        stop_reason="end_turn",
        content=[
            SimpleNamespace(type="thinking", thinking="reasoning"),
            SimpleNamespace(type="text", text='{"answer": "ok", "score": 9}'),
        ],
    )
    client, fake_messages = _make_client([response])
    parsed = client.generate_structured(
        [{"role": "user", "content": "hi"}],
        _SampleSchema,
        effort="low",
    )
    assert parsed == _SampleSchema(answer="ok", score=9)
    sent = fake_messages.calls[0]
    assert "temperature" not in sent
    assert sent["output_config"]["effort"] == "low"
    assert sent["output_config"]["format"]["schema"]["additionalProperties"] is False


def test_refusal_raises_before_json_validation() -> None:
    response = SimpleNamespace(
        stop_reason="refusal",
        stop_details={"category": "policy"},
        content=[SimpleNamespace(type="text", text="I cannot help with that.")],
    )
    client, _ = _make_client([response])
    with pytest.raises(ModelRefusalError):
        client.generate_structured([{"role": "user", "content": "x"}], _SampleSchema)


def test_truncation_raises_even_if_partial_json_looks_valid() -> None:
    response = SimpleNamespace(
        stop_reason="max_tokens",
        content=[SimpleNamespace(type="text", text='{"answer": "ok", "score": 9}')],
    )
    client, _ = _make_client([response])
    with pytest.raises(TruncatedOutputError):
        client.generate_structured([{"role": "user", "content": "x"}], _SampleSchema)


@pytest.mark.parametrize(
    ("output", "fmt", "expected"),
    [
        ('{"k": 1}', "json", 10),
        ("{bad json", "json", 0),
        ("def f(x):\n    return x + 1", "python", 10),
        ("def f(:", "python", 0),
        (r"^i-[0-9a-f]{8,17}$", "regex", 10),
        ("[unclosed", "regex", 0),
        ("free text", "text", None),
    ],
)
def test_grade_syntax(output: str, fmt: str, expected: int | None) -> None:
    assert grade_syntax(output, fmt) == expected  # type: ignore[arg-type]


def test_evaluator_handles_non_string_inputs_and_escapes_html(tmp_path) -> None:
    judge_response = SimpleNamespace(
        stop_reason="end_turn",
        content=[
            SimpleNamespace(
                type="text",
                text='{"strengths":["Valid"],"weaknesses":[],"reasoning":"Matches rubric","score":8}',
            )
        ],
    )
    client, _ = _make_client([judge_response])
    evaluator = PromptEvaluator(client, max_concurrent_tasks=1)
    case = TestCase(
        task_description="Extract JSON",
        scenario="Numeric input & HTML payload",
        prompt_inputs={"count": 42, "raw": "<script>alert(1)</script>"},
        solution_criteria=["Valid JSON"],
        expected_format="json",
    )
    html_path = tmp_path / "report.html"
    results = evaluator.run_evaluation(
        lambda _inputs: '{"status": "<b>ok</b>"}',
        [case],
        html_output_file=html_path,
    )
    assert results[0].final_score == 9.0
    html_content = html_path.read_text(encoding="utf-8")
    assert "<script>alert(1)</script>" not in html_content
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_content
    assert "&lt;b&gt;ok&lt;/b&gt;" in render_html_report(results)
