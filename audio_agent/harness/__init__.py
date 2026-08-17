"""
SURE harness bridge.

Aligns the audio agent's model-backed tools with SURE harness deployment
units (sure/models/<Model__Name>/): each task category (SD / VAD / SA-ASR /
ASR / TTS) is a separate tool class that wraps one onboarded unit, and model
deployment is delegated to the harness — units are resolved via env vars or
a symlink instead of being downloaded by this repo.

See docs/SURE_HARNESS.md for the full workflow.
"""

from audio_agent.harness.registration import (
    load_harness_model_mapping,
    register_sure_harness_tools,
)
from audio_agent.harness.resolver import (
    HarnessModelDir,
    resolve_harness_model_dir,
    runtime_checks,
)
from audio_agent.harness.task_models import (
    TASK_TOOL_CLASSES,
    ASRTool,
    SAASRTool,
    SpeakerDiarizationTool,
    SureHarnessTool,
    TTSTool,
    VADTool,
)

__all__ = [
    "HarnessModelDir",
    "resolve_harness_model_dir",
    "runtime_checks",
    "SureHarnessTool",
    "SpeakerDiarizationTool",
    "VADTool",
    "SAASRTool",
    "ASRTool",
    "TTSTool",
    "TASK_TOOL_CLASSES",
    "load_harness_model_mapping",
    "register_sure_harness_tools",
]
