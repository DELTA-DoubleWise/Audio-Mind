"""
Registration of SURE-harness-backed task tools into the agent's tool registry.

Reads the category -> deployment-unit mapping
(audio_agent/config/sure_harness_models.yaml, overridable per category via
SURE_<CATEGORY>_MODEL env vars), resolves each unit through the harness
search order, and registers one task-typed tool per resolvable category.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

try:
    import yaml

    HAS_YAML = True
except ImportError:  # pragma: no cover - exercised only in minimal environments
    yaml = None
    HAS_YAML = False

from audio_agent.harness.resolver import (
    load_model_spec,
    resolve_harness_model_dir,
)
from audio_agent.harness.task_models import TASK_TOOL_CLASSES, SureHarnessTool
from audio_agent.tools.mcp.server_manager import MCPServerManager
from audio_agent.tools.registry import ToolRegistry

DEFAULT_MAPPING_PATH = Path(__file__).resolve().parents[1] / "config" / "sure_harness_models.yaml"

ENV_MODEL_OVERRIDES = {
    "sd": "SURE_SD_MODEL",
    "vad": "SURE_VAD_MODEL",
    "sa_asr": "SURE_SA_ASR_MODEL",
    "asr": "SURE_ASR_MODEL",
    "tts": "SURE_TTS_MODEL",
}

DEVICE_ENV_OVERRIDE = "SURE_HARNESS_DEVICE"


def load_harness_model_mapping(mapping_path: str | Path | None = None) -> dict[str, dict[str, Any]]:
    """Load the category mapping with env overrides applied."""
    if not HAS_YAML:
        raise ValueError("PyYAML is required to load the SURE harness model mapping")

    path = Path(mapping_path) if mapping_path else DEFAULT_MAPPING_PATH
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else {}
    categories = (raw or {}).get("categories") or {}

    mapping: dict[str, dict[str, Any]] = {}
    for category in TASK_TOOL_CLASSES:
        entry = dict(categories.get(category) or {})
        env_name = ENV_MODEL_OVERRIDES[category]
        env_model = os.environ.get(env_name)
        if env_model:
            entry["model"] = env_model
        device = os.environ.get(DEVICE_ENV_OVERRIDE) or entry.get("device") or "cpu"
        entry["device"] = device
        mapping[category] = entry
    return mapping


def _spec_task_type_matches(tool_cls: type[SureHarnessTool], model_dir: Path) -> tuple[bool, str]:
    """Compare the unit's declared task_type against the category (advisory)."""
    spec = load_model_spec(model_dir)
    declared = str(spec.get("task_type") or "").lower()
    if not declared:
        return True, ""
    return declared in tool_cls.task_types, declared


async def register_sure_harness_tools(
    registry: ToolRegistry,
    server_manager: MCPServerManager,
    mapping_path: str | Path | None = None,
    categories: list[str] | None = None,
    verbose: bool = False,
) -> dict[str, dict[str, Any]]:
    """
    Register one harness-backed tool per resolvable task category.

    Returns a per-category report:
    {category: {"status": "registered"|"disabled"|"unresolved"|"not_runnable",
                "model": ..., "path": ..., "source": ..., "note": ...}}
    """
    mapping = load_harness_model_mapping(mapping_path)
    wanted = categories or list(TASK_TOOL_CLASSES)

    report: dict[str, dict[str, Any]] = {}
    for category in wanted:
        tool_cls = TASK_TOOL_CLASSES[category]
        entry = mapping.get(category, {})
        model_name = entry.get("model")

        if not model_name:
            report[category] = {"status": "disabled", "model": None, "note": "no unit mapped"}
            if verbose:
                print(f"  ⏭ {category}: disabled (no unit mapped)")
            continue

        resolved = resolve_harness_model_dir(model_name)
        if resolved is None:
            report[category] = {
                "status": "unresolved",
                "model": model_name,
                "note": "unit directory not found in any harness model root",
            }
            if verbose:
                print(f"  ✗ {category}: {model_name} not found")
            continue

        if not resolved.is_runnable:
            report[category] = {
                "status": "not_runnable",
                "model": model_name,
                "path": str(resolved.path),
                "source": resolved.source,
                "note": f"missing runtime files: {resolved.checks}",
            }
            if verbose:
                print(f"  ✗ {category}: {model_name} missing server.py/.venv")
            continue

        matches, declared = _spec_task_type_matches(tool_cls, resolved.path)
        note = ""
        if not matches:
            note = f"spec task_type '{declared}' != category '{category}' (registered anyway)"
            if verbose:
                print(f"  ⚠ {category}: {note}")

        tool = tool_cls(
            model_dir=resolved,
            server_manager=server_manager,
            device=str(entry.get("device", "cpu")),
        )
        server_manager.register_config(tool.server_key, tool.build_server_config())
        registry.register_mcp(tool)

        report[category] = {
            "status": "registered",
            "model": model_name,
            "path": str(resolved.path),
            "source": resolved.source,
            "tool": tool.planner_name,
            "note": note,
        }
        if verbose:
            print(f"  ✓ {category}: {tool.planner_name} -> {model_name} ({resolved.source})")

    return report
