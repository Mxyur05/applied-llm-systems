"""Helpers for Anthropic built-in/server-side tools and citation extraction."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def web_search_tool(
    *,
    max_uses: int = 5,
    allowed_domains: Sequence[str] | None = None,
    blocked_domains: Sequence[str] | None = None,
) -> dict[str, Any]:
    tool: dict[str, Any] = {
        "type": "web_search_20250305",
        "name": "web_search",
        "max_uses": max_uses,
    }
    if allowed_domains:
        tool["allowed_domains"] = list(allowed_domains)
    if blocked_domains:
        tool["blocked_domains"] = list(blocked_domains)
    return tool


def web_fetch_tool(
    *,
    max_uses: int = 5,
    allowed_domains: Sequence[str] | None = None,
) -> dict[str, Any]:
    tool: dict[str, Any] = {
        "type": "web_fetch_20250910",
        "name": "web_fetch",
        "max_uses": max_uses,
    }
    if allowed_domains:
        tool["allowed_domains"] = list(allowed_domains)
    return tool


def code_execution_tool() -> dict[str, Any]:
    return {
        "type": "code_execution_20250825",
        "name": "code_execution",
    }


@dataclass(frozen=True)
class Citation:
    cited_text: str
    source_type: str
    title: str | None = None
    url: str | None = None


@dataclass(frozen=True)
class ServerToolResult:
    tool_use_id: str
    block_type: str
    content: Any


def extract_citations(message: Any) -> list[Citation]:
    """Extract normalized citations from text blocks in a Messages response."""
    citations: list[Citation] = []
    for block in _get(message, "content", []) or []:
        if _get(block, "type") != "text":
            continue
        for cite in _get(block, "citations", []) or []:
            ctype = str(_get(cite, "type", "unknown"))
            citations.append(
                Citation(
                    cited_text=str(_get(cite, "cited_text", "")),
                    source_type=ctype,
                    title=_get(cite, "title"),
                    url=_get(cite, "url"),
                )
            )
    return citations


def extract_server_tool_results(message: Any) -> list[ServerToolResult]:
    """Collect server-side tool result blocks (search/fetch/code_execution outputs)."""
    results: list[ServerToolResult] = []
    for block in _get(message, "content", []) or []:
        btype = str(_get(block, "type", ""))
        if btype.endswith("_tool_result") or btype in {
            "web_search_tool_result",
            "web_fetch_tool_result",
            "code_execution_tool_result",
        }:
            results.append(
                ServerToolResult(
                    tool_use_id=str(_get(block, "tool_use_id", "")),
                    block_type=btype,
                    content=_get(block, "content"),
                )
            )
    return results
