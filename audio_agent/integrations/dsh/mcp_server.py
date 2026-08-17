#!/usr/bin/env python3
"""
Aggregate MCP server exposing Audio-Mind to DeepSeek Harness (dsh).

dsh's plugin architecture mounts external capabilities through its
``@deepseek-ai/dsh-mcp-client`` plugin: one Cordis row per stdio MCP server,
tools exposed to the model as ``mcp__<serverName>__<tool>``. This server is
that seam for Audio-Mind — it aggregates the five SURE-harness-backed task
tools (SD / VAD / SA-ASR / ASR / TTS) behind one stdio endpoint, and can
optionally expose the full Audio-Mind agent as a single ``ask_audio_agent``
tool.

Run (what the dsh row's ``command`` invokes):
    python -m audio_agent.integrations.dsh.mcp_server            # tools only
    python -m audio_agent.integrations.dsh.mcp_server --with-agent

stdout carries JSON-RPC only; all diagnostics go to stderr.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from typing import Any

from audio_agent.core.schemas import ToolCallRequest
from audio_agent.harness.registration import register_sure_harness_tools
from audio_agent.tools.mcp.server_manager import MCPServerManager
from audio_agent.tools.registry import ToolRegistry

PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "audio-mind", "version": "0.1.0"}


# Planner-facing names are sure_<cat>; dsh already prefixes mcp__<serverName>__,
# so expose the bare category names to keep the final ids short:
# mcp__audio_mind__sa_asr instead of mcp__audio_mind__sure_sa_asr.
def _exposed_name(planner_name: str) -> str:
    return planner_name.removeprefix("sure_")


AGENT_TOOL_NAME = "ask_audio_agent"
AGENT_TOOL_SPEC = {
    "name": AGENT_TOOL_NAME,
    "description": (
        "Ask the full Audio-Mind agent a question about one or more audio "
        "files. Runs the complete plan/tool/fuse loop (DeepSeek planner + "
        "audio LALM frontend + audio tools) and returns the final answer "
        "with an evidence summary. Slower than the individual tools; use "
        "for open-ended questions that need multi-step reasoning."
    ),
    "inputSchema": {
        "type": "object",
        "properties": {
            "audio_paths": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Absolute path(s) to the audio file(s).",
            },
            "question": {"type": "string", "description": "Question about the audio."},
            "max_steps": {
                "type": "integer",
                "description": "Optional cap on agent tool-loop steps (default 10).",
            },
        },
        "required": ["audio_paths", "question"],
    },
}


def _log(message: str) -> None:
    print(f"[audio-mind-mcp] {message}", file=sys.stderr, flush=True)


def _redirect_agent_logging_to_stderr() -> None:
    """Keep stdout protocol-clean: audio_agent's logger defaults to stdout."""
    import logging

    logger = logging.getLogger("audio_agent")
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s [%(name)s] %(message)s"))
    logger.addHandler(handler)
    logger.propagate = False


class AudioMindMCPServer:
    """Stdio JSON-RPC server aggregating Audio-Mind capabilities for dsh."""

    def __init__(self, with_agent: bool = False, categories: list[str] | None = None) -> None:
        self._with_agent = with_agent
        self._categories = categories
        self._registry = ToolRegistry()
        self._server_manager = MCPServerManager()
        # exposed tool name -> planner tool name in the registry
        self._tool_names: dict[str, str] = {}
        self._report: dict[str, dict[str, Any]] = {}

    async def setup(self) -> None:
        """Register SURE-harness-backed task tools (units resolved, not started)."""
        self._report = await register_sure_harness_tools(
            self._registry,
            self._server_manager,
            categories=self._categories,
        )
        for category, row in self._report.items():
            if row["status"] == "registered":
                exposed = _exposed_name(row["tool"])
                self._tool_names[exposed] = row["tool"]
                _log(f"tool ready: {exposed} -> {row['model']} ({row['source']})")
            else:
                _log(f"tool skipped: {category} [{row['status']}] {row.get('note', '')}")
        if self._with_agent:
            _log(f"tool ready: {AGENT_TOOL_NAME} (full agent)")

    def _list_tools(self) -> list[dict[str, Any]]:
        tools: list[dict[str, Any]] = []
        for exposed, planner_name in sorted(self._tool_names.items()):
            spec = self._registry.get(planner_name).spec
            tools.append(
                {
                    "name": exposed,
                    "description": spec.description,
                    "inputSchema": spec.input_schema,
                }
            )
        if self._with_agent:
            tools.append(AGENT_TOOL_SPEC)
        tools.append(
            {
                "name": "healthcheck",
                "description": "Report per-category readiness of the linked SURE harness units.",
                "inputSchema": {"type": "object", "properties": {}},
            }
        )
        return tools

    async def _call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name == "healthcheck":
            return self._text_result({"categories": self._report, "with_agent": self._with_agent})

        if name == AGENT_TOOL_NAME:
            if not self._with_agent:
                return self._error_result(
                    f"{AGENT_TOOL_NAME} is disabled (start with --with-agent)"
                )
            return await self._run_agent(arguments)

        planner_name = self._tool_names.get(name)
        if planner_name is None:
            return self._error_result(
                f"Unknown tool '{name}'. Available: {sorted(self._tool_names)} + healthcheck"
            )

        tool = self._registry.get(planner_name)
        result = await tool.invoke(ToolCallRequest(tool_name=planner_name, args=arguments))
        if not result.success:
            return self._error_result(result.error_message or "tool failed")
        return self._text_result(result.output)

    async def _run_agent(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """Run the full Audio-Mind agent as one tool call."""
        from audio_agent.config.settings import AgentConfig
        from audio_agent.frontend.openai_compatible_frontend import OpenAICompatibleFrontend
        from audio_agent.fusion.default_fuser import DefaultEvidenceFuser
        from audio_agent.main import AudioAgent, create_deepseek_planner

        audio_paths = arguments.get("audio_paths") or []
        question = arguments.get("question") or ""
        if not audio_paths or not question:
            return self._error_result("audio_paths and question are required")

        max_steps = int(arguments.get("max_steps") or 10)
        agent = AudioAgent(
            frontend=OpenAICompatibleFrontend(model="qwen3-omni-flash"),
            planner=create_deepseek_planner(),
            registry=self._registry,
            fuser=DefaultEvidenceFuser(),
            config=AgentConfig(max_steps=max_steps, enable_run_logging=False),
        )
        state = await agent.arun(question=question, audio_paths=list(audio_paths))
        answer = agent.get_answer(state)
        if answer is None:
            return self._error_result("agent produced no answer")
        return self._text_result(
            {
                "answer": answer.answer,
                "confidence": answer.confidence,
                "evidence_summary": answer.evidence_summary,
            }
        )

    @staticmethod
    def _text_result(payload: Any) -> dict[str, Any]:
        result: dict[str, Any] = {
            "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}],
            "isError": False,
        }
        if isinstance(payload, dict):
            # dsh's mcp-client surfaces structuredContent when present; older
            # clients ignore the extra field.
            result["structuredContent"] = payload
        return result

    @staticmethod
    def _error_result(message: str) -> dict[str, Any]:
        return {"content": [{"type": "text", "text": message}], "isError": True}

    async def handle(self, request: dict[str, Any]) -> dict[str, Any] | None:
        """Handle one JSON-RPC message; None for notifications."""
        method = request.get("method")
        request_id = request.get("id")
        params = request.get("params") or {}

        if method == "initialize":
            return self._ok(
                request_id,
                {
                    "protocolVersion": params.get("protocolVersion") or PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": SERVER_INFO,
                },
            )
        if method in ("notifications/initialized", "initialized"):
            return None
        if method == "tools/list":
            return self._ok(request_id, {"tools": self._list_tools()})
        if method == "tools/call":
            name = params.get("name") or ""
            arguments = params.get("arguments") or {}
            try:
                result = await self._call_tool(name, arguments)
            except Exception as e:  # surface as tool error, keep the server alive
                _log(f"tool '{name}' raised: {e}")
                result = self._error_result(f"{name} failed: {e}")
            return self._ok(request_id, result)
        if method == "ping":
            return self._ok(request_id, {})
        if request_id is not None:
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            }
        return None

    @staticmethod
    def _ok(request_id: Any, result: dict[str, Any]) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": request_id, "result": result}

    async def serve(self) -> None:
        """Read JSON-RPC lines from stdin, write responses to stdout."""
        loop = asyncio.get_running_loop()
        while True:
            line = await loop.run_in_executor(None, sys.stdin.readline)
            if not line:
                break
            line = line.strip()
            if not line:
                continue
            try:
                request = json.loads(line)
            except json.JSONDecodeError as e:
                self._write(
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32700, "message": f"Parse error: {e}"},
                    }
                )
                continue
            response = await self.handle(request)
            if response is not None:
                self._write(response)

    @staticmethod
    def _write(message: dict[str, Any]) -> None:
        sys.stdout.write(json.dumps(message, ensure_ascii=False) + "\n")
        sys.stdout.flush()

    async def shutdown(self) -> None:
        await self._server_manager.shutdown_all()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Audio-Mind aggregate MCP server for dsh")
    parser.add_argument(
        "--with-agent",
        action="store_true",
        help=f"Also expose the full agent as '{AGENT_TOOL_NAME}' "
        "(needs DEEPSEEK_API_KEY and DASHSCOPE_API_KEY).",
    )
    parser.add_argument(
        "--categories",
        nargs="*",
        default=None,
        choices=["sd", "vad", "sa_asr", "asr", "tts"],
        help="Task categories to expose (default: all mapped and resolvable).",
    )
    return parser


async def amain(args: argparse.Namespace) -> int:
    _redirect_agent_logging_to_stderr()
    server = AudioMindMCPServer(with_agent=args.with_agent, categories=args.categories)
    await server.setup()
    try:
        await server.serve()
    finally:
        await server.shutdown()
    return 0


def main() -> int:
    args = build_parser().parse_args()
    return asyncio.run(amain(args))


if __name__ == "__main__":
    sys.exit(main())
