

https://github.com/user-attachments/assets/06bdede8-300d-412f-bd54-0c447e9f218f

# applied-llm-systems

[![CI](https://github.com/Mxyur05/applied-llm-systems/actions/workflows/ci.yml/badge.svg)](https://github.com/Mxyur05/applied-llm-systems/actions/workflows/ci.yml)
[![Claude Academy: Building with the Claude API](https://img.shields.io/badge/Claude%20Academy-Building%20with%20the%20Claude%20API-C15F3C?style=flat-square&logo=anthropic&logoColor=white)](https://academy.claude.com/verify/0b4655193724d3e49e67285966bf7435)

Production-updated Python primitives for building reliable LLM systems — eval harnesses, typed tool loops, adaptive thinking, hybrid RAG with citations, and MCP v2 servers — backed by offline `pytest` suites.

## Architecture

```mermaid
flowchart LR
    A[examples/ 01..06] --> B[llm_systems.client<br/>API 2026-10-21 Wrapper]
    B --> C1[eval_harness<br/>Synthetic + Hybrid Graders]
    B --> C2[tools_thinking<br/>Bounded Loop + Effort]
    B --> C3[builtin_tools<br/>Search / Fetch / Code Exec]
    B --> C4[rag_hybrid<br/>Chunking + BM25 + RRF]
    B --> C5[multimodal_caching<br/>Blocks + TTL LRU Cache]
    A --> C6[mcp_server<br/>MCPServer v2 + Client]
    T[tests/ Offline pytest] -. Mocked Responses .-> C1
    T -. In-Memory Client .-> C6
```

## Modules

| Module | Package | What it demonstrates |
| --- | --- | --- |
| 01 | `eval_harness` | Concurrent synthetic eval runner, AST/JSON/Regex + LLM-judge grading, XSS-safe HTML/JSON reports |
| 02 | `tools_thinking` | Bounded tool loops, thinking-block filtering, `tool_result` turns, effort steering |
| 03 | `builtin_tools` | Server/agent tool specs (`web_search`, `web_fetch`, `code_execution`) and citation/result extractors |
| 04 | `rag_hybrid` | Overlapping chunking, BM25 scoring, and Reciprocal Rank Fusion (`rrf_fuse`) |
| 05 | `multimodal_caching` | Base64 image/PDF blocks (`cache_control`) and SHA-256 TTL LRU response cache |
| 06 | `mcp_server` | Sandboxed file-backed MCP v2 `MCPServer` (tools, `doc://` resources, prompts) + in-memory `Client` tests |

## Late-2026 API Updates Applied

- **API version `2026-10-21` (`anthropic>=2.25.0`)**: Omits deprecated sampling params (`temperature`, `top_p`, `top_k`) and assistant prefills.
- **Defensive structured outputs**: Uses `output_config.format` JSON schemas, checks `stop_reason` (`refusal`, `max_tokens`, `model_context_window_exceeded`) before Pydantic validation, and filters blocks by `type`.
- **Adaptive thinking**: Steers reasoning depth via `output_config.effort`.
- **MCP SDK v2 (`mcp>=2.4.0`)**: Uses `mcp.server.MCPServer` and in-memory `Client(server)` tests.

## Quickstart (Windows PowerShell)

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
Copy-Item .env.example .env

# Run offline tests (no API key required)
pytest -v
```
## Credential & Origin

This repository was built to apply the patterns covered in **Claude Academy's *Building with the Claude API*** course.

- **Credential:** Course Completion Badge — *Building with the Claude API*
- **Issuer:** Anthropic / Claude Academy
- **Issued:** December 23, 2026
- **Presented to:** Mishra Mayur
- **Verification ID:** `0b4655193724d3e49e67285966bf7435`
- **Verify:** https://academy.claude.com/verify/0b4655193724d3e49e67285966bf7435

## License

MIT — see [LICENSE](LICENSE).

Independent project; not affiliated with, sponsored by, or endorsed by Anthropic, PBC.
