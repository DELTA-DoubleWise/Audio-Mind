"""Protocol tests for the dsh-facing aggregate MCP server (subprocess, real stdio)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

FAKE_UNIT_SERVER = """#!/usr/bin/env python3
import json, sys

TOOLS = [
    {"name": "transcribe_with_speakers", "description": "SA-ASR",
     "inputSchema": {"type": "object", "properties": {"audio": {"type": "string"}},
                     "required": ["audio"]}},
    {"name": "healthcheck", "description": "health",
     "inputSchema": {"type": "object", "properties": {}}},
]

def reply(req_id, result):
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": result}) + "\\n")
    sys.stdout.flush()

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    method, req_id = msg.get("method"), msg.get("id")
    if method == "initialize":
        reply(req_id, {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}},
                       "serverInfo": {"name": "fake", "version": "0"}})
    elif method == "tools/list":
        reply(req_id, {"tools": TOOLS})
    elif method == "tools/call":
        payload = {"segments": [
            {"start_time": 0.0, "end_time": 1.0, "speaker_id": "S1", "transcript": "hi"},
            {"start_time": 1.0, "end_time": 2.0, "speaker_id": "S2", "transcript": "yo"},
        ]}
        reply(req_id, {"content": [{"type": "text", "text": json.dumps(payload)}],
                       "isError": False})
    elif req_id is not None:
        reply(req_id, {})
"""


@pytest.fixture()
def fake_models_dir(tmp_path: Path) -> Path:
    unit = tmp_path / "Fake__sa-asr-unit"
    venv_bin = unit / ".venv" / "bin"
    venv_bin.mkdir(parents=True)
    (unit / "server.py").write_text(FAKE_UNIT_SERVER, encoding="utf-8")
    (unit / "model.py").write_text("", encoding="utf-8")
    (unit / "model.spec.yaml").write_text("task_type: sa-asr\n", encoding="utf-8")
    (venv_bin / "python").symlink_to(sys.executable)
    return tmp_path


@pytest.fixture()
def server(fake_models_dir: Path):
    env = dict(os.environ)
    env.update(
        {
            "SURE_MODELS_DIR": str(fake_models_dir),
            "SURE_SA_ASR_MODEL": "Fake__sa-asr-unit",
        }
    )
    proc = subprocess.Popen(
        [sys.executable, "-m", "audio_agent.integrations.dsh.mcp_server", "--categories", "sa_asr"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        cwd=str(Path(__file__).resolve().parents[1]),
    )

    def rpc(msg: dict) -> dict | None:
        proc.stdin.write(json.dumps(msg) + "\n")
        proc.stdin.flush()
        if "id" in msg:
            line = proc.stdout.readline()
            assert line, f"server died: {proc.stderr.read()[:2000]}"
            return json.loads(line)
        return None

    yield rpc
    proc.stdin.close()
    proc.wait(timeout=15)


def _handshake(rpc) -> None:
    response = rpc(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "dsh-mcp-client", "version": "0.0.1"},
            },
        }
    )
    assert response["result"]["serverInfo"]["name"] == "audio-mind"
    rpc({"jsonrpc": "2.0", "method": "notifications/initialized"})


class TestDshMCPServer:
    def test_initialize_and_list_tools(self, server):
        _handshake(server)

        tools = server({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})["result"]["tools"]

        names = [t["name"] for t in tools]
        assert names == ["sa_asr", "healthcheck"]
        # dsh's public-name contract: [A-Za-z0-9_-], and short enough that
        # mcp__audio_mind__<name> stays under 64 chars.
        for name in names:
            assert len(f"mcp__audio_mind__{name}") <= 64
            assert all(c.isalnum() or c in "_-" for c in name)

    def test_call_sa_asr_returns_normalized_structured_content(self, server):
        _handshake(server)

        response = server(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "sa_asr", "arguments": {"audio_path": "/tmp/x.wav"}},
            }
        )

        result = response["result"]
        assert result["isError"] is False
        structured = result["structuredContent"]
        assert structured["num_speakers"] == 2
        assert structured["text"] == "hi yo"
        # content text mirrors structuredContent for older clients
        assert json.loads(result["content"][0]["text"]) == structured

    def test_unknown_tool_is_tool_error_not_crash(self, server):
        _handshake(server)

        response = server(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "nope", "arguments": {}},
            }
        )

        assert response["result"]["isError"] is True
        # server must still answer afterwards
        follow_up = server({"jsonrpc": "2.0", "id": 5, "method": "tools/list"})
        assert "tools" in follow_up["result"]

    def test_healthcheck_reports_categories(self, server):
        _handshake(server)

        response = server(
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {"name": "healthcheck", "arguments": {}},
            }
        )

        payload = response["result"]["structuredContent"]
        assert payload["categories"]["sa_asr"]["status"] == "registered"
        assert payload["with_agent"] is False

    def test_unknown_method_returns_jsonrpc_error(self, server):
        _handshake(server)

        response = server({"jsonrpc": "2.0", "id": 7, "method": "resources/list"})

        assert response["error"]["code"] == -32601

    def test_stdout_stays_protocol_clean(self, server):
        # The very first stdout line after initialize must be valid JSON —
        # regression guard for the logger-to-stdout leak.
        _handshake(server)
