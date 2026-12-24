# applied-llm-systems

Production-updated Python primitives for building reliable LLM systems — eval harnesses, typed tool loops, adaptive thinking, hybrid RAG with citations, and MCP v2 servers — backed by offline `pytest` suites.

## Architecture

```mermaid
flowchart LR
    A[examples/ 01..06] --> B[llm_systems.client<br/>API 2026-10-21 Wrapper]
    B --> C1[eval_harness<br/>Synthetic + Hybrid Graders]
    B --> C2[tools_thinking<br/>Streaming + Adaptive Thinking]
    B --> C3[builtin_tools<br/>Code Exec / Editor / Search]
    B --> C4[rag_hybrid<br/>BM25 + Vector + Citations]
    B --> C5[multimodal_caching<br/>Vision + Prompt Caching]
    A --> C6[mcp_server<br/>MCPServer v2 + Client]
    T[tests/ Offline pytest] -. Mocked Responses .-> C1
    T -. In-Memory Client .-> C6
Modules
ModulePackageWhat it demonstrates
01eval_harnessConcurrent synthetic eval runner, AST/JSON/Regex + LLM-judge grading, escaped HTML/JSON reports
02tools_thinkingTyped tool loops, streaming responses, adaptive thinking controlled via effort
03builtin_toolsServer/agent tools: code execution, text editor, and web search
04rag_hybridChunking, BM25 + vector hybrid retrieval, and span-cited answers
05multimodal_cachingImage inputs and prompt caching benchmarks (512-token minimum on Haiku 5.5)
06mcp_serverFile-backed sandboxed MCP v2 MCPServer (tools, resources, prompts) + in-memory Client tests
Late-2026 API Updates Applied
API version 2026-10-21 (anthropic>=2.25.0): Drops deprecated sampling params (temperature, top_p, top_k) and assistant message prefills.
Defensive structured outputs: Uses output_config.format JSON schemas via messages.create(), checks stop_reason (refusal, max_tokens, model_context_window_exceeded) before Pydantic parsing, and filters response blocks by block.type.
Adaptive thinking: Steers reasoning depth via output_config.effort instead of deprecated budget_tokens.
MCP SDK v2 (mcp>=2.4.0): Uses from mcp.server import MCPServer and in-memory Client(mcp) testing instead of v1 FastMCP.
Quickstart (Windows PowerShell)
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
Copy-Item .env.example .env

# Run offline tests (no API key required)
pytest -v
License

MIT — see LICENSE.

Independent project; not affiliated with, sponsored by, or endorsed by Anthropic, PBC.
