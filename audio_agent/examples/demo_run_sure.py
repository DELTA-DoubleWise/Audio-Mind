#!/usr/bin/env python3
"""
Demo aligned with the SURE harness deployment: DeepSeek planner + task-typed
tools (SD / VAD / SA-ASR / ASR / TTS) served by linked harness units.

Differences from demo_run.py:
- Planner defaults to DeepSeek (deepseek-chat, DEEPSEEK_API_KEY) instead of
  DashScope. The frontend (LALM) stays an audio-capable API model.
- SURE-harness-backed tools are registered from the category mapping
  (audio_agent/config/sure_harness_models.yaml); deployment units are
  resolved via SURE_MODELS_DIR / LEGACY_SURE_EVAL_ROOT / SURE_HARNESS_ROOT
  or the models/sure symlink created by ./link_sure_harness.sh.

Usage:
    export DEEPSEEK_API_KEY="sk-..."          # planner
    export DASHSCOPE_API_KEY="sk-..."         # frontend (LALM)
    ./link_sure_harness.sh /path/to/sure-harness

    python -m audio_agent.examples.demo_run_sure \
        --audio /path/to/audio.wav \
        --question "Who says what in this recording?"

    # Check unit readiness without running the agent:
    python -m audio_agent.harness.doctor
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from audio_agent.config.settings import AgentConfig
from audio_agent.core.logging import set_debug_mode, setup_logger
from audio_agent.frontend.openai_compatible_frontend import OpenAICompatibleFrontend
from audio_agent.fusion.default_fuser import DefaultEvidenceFuser
from audio_agent.harness import register_sure_harness_tools
from audio_agent.main import AudioAgent, create_deepseek_planner
from audio_agent.tools.catalog import register_all_mcp_tools
from audio_agent.tools.mcp import MCPServerManager
from audio_agent.tools.registry import ToolRegistry


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the audio agent with a DeepSeek planner and SURE-harness-backed tools."
    )
    parser.add_argument("--audio", required=True, nargs="+", help="Input audio file path(s).")
    parser.add_argument("--question", required=True, help="Question about the audio.")
    parser.add_argument(
        "--planner-model",
        default="deepseek-chat",
        help="DeepSeek planner model (default: deepseek-chat).",
    )
    parser.add_argument(
        "--planner-base-url",
        default="https://api.deepseek.com/v1",
        help="Planner API base URL.",
    )
    parser.add_argument(
        "--planner-api-key",
        default=None,
        help="Planner API key (default: DEEPSEEK_API_KEY env).",
    )
    parser.add_argument(
        "--frontend-model",
        default="qwen3-omni-flash",
        help="Audio-capable frontend model (default: qwen3-omni-flash via DashScope).",
    )
    parser.add_argument(
        "--frontend-api-key",
        default=None,
        help="Frontend API key (default: DASHSCOPE_API_KEY env).",
    )
    parser.add_argument(
        "--frontend-base-url",
        default="https://dashscope.aliyuncs.com/compatible-mode/v1",
        help="Frontend API base URL.",
    )
    parser.add_argument(
        "--categories",
        nargs="*",
        default=None,
        choices=["sd", "vad", "sa_asr", "asr", "tts"],
        help="Harness task categories to register (default: all mapped).",
    )
    parser.add_argument(
        "--no-catalog-tools",
        action="store_true",
        help="Skip the built-in catalog tools; use only SURE-harness-backed tools.",
    )
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--debug", action="store_true")
    return parser


async def run(args: argparse.Namespace) -> int:
    setup_logger()
    if args.debug:
        set_debug_mode(True)

    for audio in args.audio:
        if not Path(audio).exists():
            print(f"error: audio file not found: {audio}", file=sys.stderr)
            return 1

    registry = ToolRegistry()
    server_manager = MCPServerManager()

    if not args.no_catalog_tools:
        print("Registering catalog tools...")
        await register_all_mcp_tools(registry, server_manager, verbose=args.debug)

    print("Registering SURE-harness-backed tools...")
    report = await register_sure_harness_tools(
        registry,
        server_manager,
        categories=args.categories,
        verbose=True,
    )
    registered = [c for c, row in report.items() if row["status"] == "registered"]
    if not registered:
        print(
            "warning: no harness category registered — run ./link_sure_harness.sh "
            "and check python -m audio_agent.harness.doctor",
            file=sys.stderr,
        )

    planner = create_deepseek_planner(
        model=args.planner_model,
        api_key=args.planner_api_key,
        base_url=args.planner_base_url,
    )
    frontend = OpenAICompatibleFrontend(
        model=args.frontend_model,
        api_key=args.frontend_api_key or os.environ.get("DASHSCOPE_API_KEY"),
        base_url=args.frontend_base_url,
    )

    agent = AudioAgent(
        frontend=frontend,
        planner=planner,
        registry=registry,
        fuser=DefaultEvidenceFuser(),
        config=AgentConfig(max_steps=args.max_steps, debug=args.debug),
    )

    try:
        state = await agent.arun(question=args.question, audio_paths=list(args.audio))
    finally:
        await server_manager.shutdown_all()

    final_answer = agent.get_answer(state)
    print("\n" + "=" * 60)
    print("  Final Answer")
    print("=" * 60)
    print(final_answer.answer if final_answer else "(no answer produced)")
    return 0 if agent.is_successful(state) else 2


def main() -> int:
    args = build_parser().parse_args()
    return asyncio.run(run(args))


if __name__ == "__main__":
    sys.exit(main())
