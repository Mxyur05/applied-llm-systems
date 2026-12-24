"""Concurrent synthetic dataset generator, deterministic syntax validator, and LLM judge."""

from __future__ import annotations

import ast
import concurrent.futures
import json
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from llm_systems.client import ClaudeClient
from llm_systems.eval_harness.models import (
    EvalResult,
    GeneratedTestCasePayload,
    IdeaBatch,
    JudgeGrade,
    OutputFormat,
    TestCase,
)
from llm_systems.eval_harness.report import render_html_report


def grade_syntax(output: str, expected_format: OutputFormat) -> int | None:
    """Return 10 for valid syntax, 0 for invalid, or None when unchecked ('text')."""
    text = output.strip()
    if expected_format == "text":
        return None
    if expected_format == "json":
        try:
            json.loads(text)
            return 10
        except json.JSONDecodeError:
            return 0
    if expected_format == "python":
        try:
            ast.parse(text)
            return 10
        except SyntaxError:
            return 0
    if expected_format == "regex":
        try:
            re.compile(text)
            return 10
        except re.error:
            return 0
    raise ValueError(f"Unsupported format: {expected_format}")


def _format_inputs_for_prompt(inputs: dict[str, Any]) -> str:
    return json.dumps(inputs, indent=2, ensure_ascii=False)


class PromptEvaluator:
    def __init__(self, client: ClaudeClient, *, max_concurrent_tasks: int = 3) -> None:
        self.client = client
        self.max_concurrent_tasks = max_concurrent_tasks

    def generate_unique_ideas(
        self,
        task_description: str,
        prompt_inputs_spec: dict[str, str],
        num_cases: int,
    ) -> list[str]:
        spec_json = json.dumps(prompt_inputs_spec, indent=2, ensure_ascii=False)
        prompt = (
            f"Generate {num_cases} unique, diverse ideas for testing a prompt.\n\n"
            f"<task_description>\n{task_description}\n</task_description>\n\n"
            f"<prompt_inputs_spec>\n{spec_json}\n</prompt_inputs_spec>\n\n"
            "Keep each scenario distinct, practical, and solvable within ~400 output tokens."
        )
        batch = self.client.generate_structured(
            [{"role": "user", "content": prompt}],
            IdeaBatch,
            system="You are a test scenario designer focused on diverse, realistic eval cases.",
            effort="low",
        )
        return batch.ideas[:num_cases]

    def generate_test_case(
        self,
        task_description: str,
        idea: str,
        prompt_inputs_spec: dict[str, str],
        expected_format: OutputFormat = "text",
    ) -> TestCase:
        allowed_keys = list(prompt_inputs_spec.keys())
        spec_json = json.dumps(prompt_inputs_spec, indent=2, ensure_ascii=False)
        prompt = (
            "Create one detailed test case for a prompt evaluation.\n\n"
            f"<task_description>\n{task_description}\n</task_description>\n\n"
            f"<specific_idea>\n{idea}\n</specific_idea>\n\n"
            f"<prompt_inputs_spec>\n{spec_json}\n</prompt_inputs_spec>\n\n"
            f"Use ONLY these exact keys in prompt_inputs: {allowed_keys}. "
            "Provide 1 to 4 concise, measurable solution_criteria."
        )
        payload = self.client.generate_structured(
            [{"role": "user", "content": prompt}],
            GeneratedTestCasePayload,
            system="You are a test case creator designing precise evaluation scenarios.",
            effort="low",
        )
        missing = set(allowed_keys) - set(payload.prompt_inputs)
        extra = set(payload.prompt_inputs) - set(allowed_keys)
        if missing or extra:
            raise ValueError(
                f"Generated prompt_inputs mismatch (missing={sorted(missing)}, extra={sorted(extra)})"
            )
        return TestCase(
            task_description=task_description,
            scenario=idea,
            prompt_inputs=payload.prompt_inputs,
            solution_criteria=payload.solution_criteria,
            expected_format=expected_format,
        )

    def generate_dataset(
        self,
        task_description: str,
        prompt_inputs_spec: dict[str, str],
        *,
        num_cases: int = 3,
        expected_format: OutputFormat = "text",
        output_file: str | Path = "dataset.json",
    ) -> list[TestCase]:
        ideas = self.generate_unique_ideas(task_description, prompt_inputs_spec, num_cases)
        dataset: list[TestCase] = []
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=self.max_concurrent_tasks
        ) as executor:
            futures = [
                executor.submit(
                    self.generate_test_case,
                    task_description,
                    idea,
                    prompt_inputs_spec,
                    expected_format,
                )
                for idea in ideas
            ]
            for future in concurrent.futures.as_completed(futures):
                dataset.append(future.result())

        Path(output_file).write_text(
            json.dumps([case.model_dump() for case in dataset], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return dataset

    def grade_output(
        self,
        test_case: TestCase,
        output: str,
        extra_criteria: str | None = None,
    ) -> JudgeGrade:
        extra_block = ""
        if extra_criteria:
            extra_block = (
                "\nMandatory requirements (ANY violation => score <= 3):\n"
                f"<extra_criteria>\n{extra_criteria}\n</extra_criteria>\n"
            )
        criteria_lines = "\n".join(f"- {c}" for c in test_case.solution_criteria)
        prompt = (
            "Evaluate the following AI-generated solution rigorously.\n\n"
            f"<task_description>\n{test_case.task_description}\n</task_description>\n\n"
            f"<task_inputs>\n{_format_inputs_for_prompt(test_case.prompt_inputs)}\n</task_inputs>\n\n"
            f"<solution>\n{output}\n</solution>\n\n"
            f"<criteria>\n{criteria_lines}\n</criteria>\n"
            f"{extra_block}\n"
            "Score 1-10 strictly against the listed criteria."
        )
        return self.client.generate_structured(
            [{"role": "user", "content": prompt}],
            JudgeGrade,
            system="You are an impartial, strict evaluation judge.",
            effort="medium",
        )

    def run_test_case(
        self,
        test_case: TestCase,
        run_prompt_fn: Callable[[dict[str, Any]], str],
        extra_criteria: str | None = None,
    ) -> EvalResult:
        output = run_prompt_fn(test_case.prompt_inputs)
        grade = self.grade_output(test_case, output, extra_criteria=extra_criteria)
        syntax_score = grade_syntax(output, test_case.expected_format)
        final_score = (
            (grade.score + syntax_score) / 2.0 if syntax_score is not None else float(grade.score)
        )
        return EvalResult(
            test_case=test_case,
            output=output,
            model_score=grade.score,
            syntax_score=syntax_score,
            final_score=final_score,
            reasoning=grade.reasoning,
            strengths=grade.strengths,
            weaknesses=grade.weaknesses,
        )

    def run_evaluation(
        self,
        run_prompt_fn: Callable[[dict[str, Any]], str],
        dataset: Sequence[TestCase] | str | Path,
        *,
        extra_criteria: str | None = None,
        json_output_file: str | Path | None = None,
        html_output_file: str | Path | None = None,
    ) -> list[EvalResult]:
        if isinstance(dataset, (str, Path)):
            raw = json.loads(Path(dataset).read_text(encoding="utf-8"))
            cases = [TestCase.model_validate(item) for item in raw]
        else:
            cases = list(dataset)

        results: list[EvalResult] = []
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=self.max_concurrent_tasks
        ) as executor:
            futures = [
                executor.submit(self.run_test_case, case, run_prompt_fn, extra_criteria)
                for case in cases
            ]
            for future in concurrent.futures.as_completed(futures):
                results.append(future.result())

        if json_output_file is not None:
            Path(json_output_file).write_text(
                json.dumps([r.model_dump() for r in results], indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        if html_output_file is not None:
            Path(html_output_file).write_text(
                render_html_report(results),
                encoding="utf-8",
            )
        return results
