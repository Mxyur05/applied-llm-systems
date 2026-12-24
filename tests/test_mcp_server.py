"""Offline in-memory tests for MCP v2 MCPServer and Client."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from mcp import Client

from llm_systems.mcp_server import create_server


def _run(coro):
    return asyncio.run(coro)


def test_mcp_tools_list_read_search_write(tmp_path: Path) -> None:
    (tmp_path / "alpha.md").write_text("Hybrid RAG combines BM25 and vectors.", encoding="utf-8")
    (tmp_path / "beta.md").write_text("Adaptive thinking uses effort levels.", encoding="utf-8")
    server = create_server(tmp_path)

    async def _check() -> None:
        async with Client(server) as client:
            tools = await client.list_tools()
            names = {t.name for t in tools.tools}
            assert {"list_docs", "read_doc", "search_docs", "write_note"} <= names

            listed = await client.call_tool("list_docs", {})
            assert "alpha.md" in str(listed)

            found = await client.call_tool("search_docs", {"query": "bm25"})
            assert "alpha.md" in str(found)
            assert "beta.md" not in str(found)

            wrote = await client.call_tool(
                "write_note", {"filename": "notes/summary.txt", "content": "ok"}
            )
            assert "notes/summary.txt" in str(wrote)
            assert (tmp_path / "notes" / "summary.txt").read_text(encoding="utf-8") == "ok"

    _run(_check())


def test_mcp_resource_and_prompt(tmp_path: Path) -> None:
    (tmp_path / "guide.txt").write_text("hello mcp v2", encoding="utf-8")
    server = create_server(tmp_path)

    async def _check() -> None:
        async with Client(server) as client:
            res = await client.read_resource("doc://guide.txt")
            assert "hello mcp v2" in str(res)

            prompt = await client.get_prompt(
                "summarize_doc", {"filename": "guide.txt", "focus": "risks"}
            )
            assert "guide.txt" in str(prompt)
            assert "risks" in str(prompt)

    _run(_check())


def test_mcp_rejects_path_traversal(tmp_path: Path) -> None:
    server = create_server(tmp_path)

    async def _check() -> None:
        async with Client(server) as client:
            res = await client.call_tool("read_doc", {"filename": "../secret.txt"})
            assert getattr(res, "is_error", False) or "escapes" in str(res).lower() or "error" in str(res).lower()

    _run(_check())
