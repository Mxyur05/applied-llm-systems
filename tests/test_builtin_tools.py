"""Offline tests for Module 3 (builtin_tools) specs and extractors."""

from __future__ import annotations

from types import SimpleNamespace

from llm_systems.builtin_tools import (
    code_execution_tool,
    extract_citations,
    extract_server_tool_results,
    web_fetch_tool,
    web_search_tool,
)


def test_builtin_tool_definitions() -> None:
    ws = web_search_tool(max_uses=3, allowed_domains=["docs.anthropic.com"])
    assert ws["name"] == "web_search"
    assert ws["max_uses"] == 3
    assert ws["allowed_domains"] == ["docs.anthropic.com"]

    wf = web_fetch_tool(max_uses=2)
    assert wf["name"] == "web_fetch"
    assert "allowed_domains" not in wf

    ce = code_execution_tool()
    assert ce["name"] == "code_execution"


def test_extract_citations_and_server_tool_results() -> None:
    response = SimpleNamespace(
        content=[
            SimpleNamespace(
                type="web_search_tool_result",
                tool_use_id="srv_1",
                content=[{"type": "web_search_result", "url": "https://example.com"}],
            ),
            SimpleNamespace(
                type="text",
                text="Claim with source.",
                citations=[
                    {
                        "type": "web_search_result_location",
                        "cited_text": "Claim with source.",
                        "title": "Example",
                        "url": "https://example.com",
                    }
                ],
            ),
        ]
    )

    results = extract_server_tool_results(response)
    assert len(results) == 1
    assert results[0].tool_use_id == "srv_1"

    citations = extract_citations(response)
    assert len(citations) == 1
    assert citations[0].title == "Example"
    assert citations[0].url == "https://example.com"
