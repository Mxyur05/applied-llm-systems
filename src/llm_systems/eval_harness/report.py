"""XSS-safe HTML report builder for prompt evaluation results."""

from __future__ import annotations

import html
from collections.abc import Sequence
from statistics import mean

from llm_systems.eval_harness.models import EvalResult


def _score_class(score: float) -> str:
    if score >= 8.0:
        return "score-high"
    if score <= 5.0:
        return "score-low"
    return "score-medium"


def render_html_report(results: Sequence[EvalResult], pass_threshold: float = 7.0) -> str:
    total = len(results)
    scores = [r.final_score for r in results]
    avg_score = mean(scores) if scores else 0.0
    pass_rate = (100.0 * sum(s >= pass_threshold for s in scores) / total) if total else 0.0

    rows: list[str] = []
    for r in results:
        inputs_html = "<br>".join(
            f"<strong>{html.escape(str(k))}:</strong> {html.escape(str(v))}"
            for k, v in r.test_case.prompt_inputs.items()
        )
        criteria_html = "<br>• ".join(html.escape(c) for c in r.test_case.solution_criteria)
        cls = _score_class(r.final_score)
        rows.append(
            f"""
            <tr>
              <td>{html.escape(r.test_case.scenario)}</td>
              <td>{inputs_html}</td>
              <td>• {criteria_html}</td>
              <td><pre>{html.escape(r.output)}</pre></td>
              <td><span class="score {cls}">{r.final_score:.1f}</span></td>
              <td>{html.escape(r.reasoning)}</td>
            </tr>"""
        )

    rows_html = "\n".join(rows)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Prompt Evaluation Report</title>
  <style>
    body {{ font-family: system-ui, sans-serif; margin: 24px; color: #1f2937; }}
    .stats {{ display: flex; gap: 16px; margin-bottom: 24px; flex-wrap: wrap; }}
    .card {{ border: 1px solid #e5e7eb; border-radius: 8px; padding: 14px 18px; min-width: 160px; }}
    .val {{ font-size: 22px; font-weight: 700; margin-top: 4px; }}
    table {{ width: 100%; border-collapse: collapse; }}
    th, td {{ padding: 10px; border-bottom: 1px solid #e5e7eb; vertical-align: top; text-align: left; }}
    th {{ background: #111827; color: #fff; }}
    pre {{ background: #f3f4f6; padding: 10px; border-radius: 6px; white-space: pre-wrap; word-break: break-word; margin: 0; }}
    .score {{ font-weight: 700; padding: 4px 8px; border-radius: 4px; display: inline-block; }}
    .score-high {{ background: #dcfce7; color: #166534; }}
    .score-medium {{ background: #fef9c3; color: #854d0e; }}
    .score-low {{ background: #fee2e2; color: #991b1b; }}
  </style>
</head>
<body>
  <h1>Prompt Evaluation Report</h1>
  <div class="stats">
    <div class="card"><div>Total Cases</div><div class="val">{total}</div></div>
    <div class="card"><div>Average Score</div><div class="val">{avg_score:.1f} / 10</div></div>
    <div class="card"><div>Pass Rate (&ge;{pass_threshold:g})</div><div class="val">{pass_rate:.1f}%</div></div>
  </div>
  <table>
    <thead>
      <tr>
        <th>Scenario</th><th>Prompt Inputs</th><th>Criteria</th>
        <th>Output</th><th>Score</th><th>Reasoning</th>
      </tr>
    </thead>
    <tbody>
      {rows_html}
    </tbody>
  </table>
</body>
</html>
"""
