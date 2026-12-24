"""Pydantic schemas for test cases, grading rubrics, and evaluation results."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

OutputFormat = Literal["json", "python", "regex", "text"]


class IdeaBatch(BaseModel):
    ideas: list[str] = Field(min_length=1)


class GeneratedTestCasePayload(BaseModel):
    prompt_inputs: dict[str, Any]
    solution_criteria: list[str] = Field(min_length=1, max_length=4)


class TestCase(BaseModel):
    task_description: str
    scenario: str
    prompt_inputs: dict[str, Any]
    solution_criteria: list[str] = Field(min_length=1)
    expected_format: OutputFormat = "text"


class JudgeGrade(BaseModel):
    strengths: list[str] = Field(min_length=1, max_length=3)
    weaknesses: list[str] = Field(default_factory=list, max_length=3)
    reasoning: str
    score: int = Field(ge=1, le=10)


class EvalResult(BaseModel):
    test_case: TestCase
    output: str
    model_score: int = Field(ge=1, le=10)
    syntax_score: int | None = Field(default=None, ge=0, le=10)
    final_score: float = Field(ge=0.0, le=10.0)
    reasoning: str
    strengths: list[str] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)
