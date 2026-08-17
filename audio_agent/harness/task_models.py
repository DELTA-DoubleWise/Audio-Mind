"""
Task-typed tool classes backed by SURE harness deployment units.

One class per task category — Speaker Diarization (SD), Voice Activity
Detection (VAD), Speaker-Attributed ASR (SA-ASR), ASR, and TTS — each
wrapping one onboarded harness unit (``sure/models/<Model__Name>/``) and
speaking to it through the unit's own MCP server (``.venv/bin/python
server.py`` inside the unit directory).

The classes normalize heterogeneous unit outputs into a stable per-category
shape so the planner can rely on consistent evidence structure regardless of
which concrete model is linked behind a category.
"""

from __future__ import annotations

import json
from typing import Any, ClassVar

from audio_agent.core.schemas import ToolCallRequest, ToolResult, ToolSpec
from audio_agent.harness.resolver import (
    DEFAULT_SERVER_COMMAND,
    HarnessModelDir,
    load_unit_server_section,
)
from audio_agent.tools.base import BaseTool
from audio_agent.tools.mcp.schemas import MCPServerConfig, MCPToolInfo
from audio_agent.tools.mcp.server_manager import MCPServerManager

AUDIO_PATH_ALIASES = ("audio_path", "audio", "audio_file", "wav_path", "input_path", "path", "file")
TEXT_ALIASES = ("text", "input_text", "prompt", "content")
OUTPUT_PATH_ALIASES = ("output_path", "audio_path", "wav_path", "out_path", "output_file")

SEGMENT_START_ALIASES = ("start", "start_time", "begin", "onset", "from")
SEGMENT_END_ALIASES = ("end", "end_time", "finish", "offset", "to")
SEGMENT_SPEAKER_ALIASES = ("speaker", "speaker_id", "spk", "label")
SEGMENT_TEXT_ALIASES = ("text", "transcript", "content", "words")


def _first_key(payload: dict[str, Any], aliases: tuple[str, ...]) -> Any:
    for key in aliases:
        if key in payload and payload[key] is not None:
            return payload[key]
    return None


def _find_segments(payload: Any) -> list[dict[str, Any]]:
    """Locate a list of segment dicts anywhere reasonable in a unit payload."""
    if isinstance(payload, list) and all(isinstance(item, dict) for item in payload):
        return payload
    if not isinstance(payload, dict):
        return []
    for key in ("segments", "results", "chunks", "utterances", "speech_segments", "timestamps"):
        value = payload.get(key)
        if isinstance(value, list) and all(isinstance(item, dict) for item in value):
            return value
    return []


def _normalize_segment(raw: dict[str, Any], with_speaker: bool, with_text: bool) -> dict[str, Any]:
    segment: dict[str, Any] = {
        "start": _first_key(raw, SEGMENT_START_ALIASES),
        "end": _first_key(raw, SEGMENT_END_ALIASES),
    }
    if with_speaker:
        segment["speaker"] = _first_key(raw, SEGMENT_SPEAKER_ALIASES)
    if with_text:
        segment["text"] = _first_key(raw, SEGMENT_TEXT_ALIASES)
    return segment


class SureHarnessTool(BaseTool):
    """
    Base tool wrapping one SURE harness deployment unit.

    Subclasses fix the task category: planner-facing name, accepted
    ``task_type`` values from model.spec.yaml, preferred MCP tool names on
    the unit's server, the planner input schema, and output normalization.
    """

    # Per-category contract (overridden by subclasses)
    category: ClassVar[str] = ""
    planner_name: ClassVar[str] = ""
    task_types: ClassVar[tuple[str, ...]] = ()
    preferred_tool_names: ClassVar[tuple[str, ...]] = ()
    description: ClassVar[str] = ""
    input_schema: ClassVar[dict[str, Any]] = {}

    def __init__(
        self,
        model_dir: HarnessModelDir,
        server_manager: MCPServerManager,
        device: str = "cpu",
    ) -> None:
        self._model_dir = model_dir
        self._server_manager = server_manager
        self._device = device
        self._server_key = f"sure_{self.category}"
        self._tool_infos: list[MCPToolInfo] | None = None
        self._spec = ToolSpec(
            name=self.planner_name,
            description=(
                f"{self.description} Backed by SURE harness unit " f"'{model_dir.model_name}'."
            ),
            input_schema=self.input_schema,
            output_schema={"type": "object"},
            tags=["mcp", "sure_harness", self.category],
        )

    @property
    def spec(self) -> ToolSpec:
        return self._spec

    @property
    def model_name(self) -> str:
        return self._model_dir.model_name

    @property
    def server_key(self) -> str:
        return self._server_key

    def build_server_config(self) -> MCPServerConfig:
        """Build an MCP server config from the unit directory (harness conventions)."""
        section = load_unit_server_section(self._model_dir.path)

        command = section.get("command") or list(DEFAULT_SERVER_COMMAND)
        if isinstance(command, str):
            command = [command]
        command = [str(part) for part in command]

        env = {str(k): str(v) for k, v in (section.get("env") or {}).items()}
        env.setdefault("DEVICE", self._device)
        if env.get("DEVICE") == "cpu":
            # Some unit runtimes still auto-select CUDA under DEVICE=cpu and can
            # OOM on a busy GPU (see sure/compat/README.md); hide CUDA explicitly.
            env.setdefault("CUDA_VISIBLE_DEVICES", "")

        working_dir = section.get("working_dir") or "."
        resolved_dir = (self._model_dir.path / str(working_dir)).resolve()

        timeout = section.get("timeout") or section.get("startup_timeout_sec") or 300
        try:
            timeout = int(timeout)
        except (TypeError, ValueError):
            timeout = 300

        return MCPServerConfig(
            command=command,
            working_dir=str(resolved_dir),
            env=env,
            lifecycle="session",
            startup_timeout_sec=timeout,
        )

    async def _select_tool(self) -> MCPToolInfo:
        """Pick the unit-server tool matching this category."""
        client = await self._server_manager.get_client(self._server_key)
        if self._tool_infos is None:
            self._tool_infos = await client.list_tools()

        by_name = {info.name: info for info in self._tool_infos}
        for name in self.preferred_tool_names:
            if name in by_name:
                return by_name[name]

        callable_tools = [info for info in self._tool_infos if info.name != "healthcheck"]
        if len(callable_tools) == 1:
            return callable_tools[0]

        available = sorted(info.name for info in self._tool_infos)
        raise ValueError(
            f"No {self.category} tool found on unit '{self.model_name}'. "
            f"Preferred: {list(self.preferred_tool_names)}; available: {available}"
        )

    def _map_args(self, target_schema: dict[str, Any], args: dict[str, Any]) -> dict[str, Any]:
        """Map planner args onto the unit tool's own argument names."""
        properties = target_schema.get("properties") or {}
        if not properties:
            return dict(args)

        mapped = {key: value for key, value in args.items() if key in properties}

        def fill(source_keys: tuple[str, ...], target_keys: tuple[str, ...]) -> None:
            value = _first_key(args, source_keys)
            if value is None:
                return
            for key in target_keys:
                if key in properties and key not in mapped:
                    mapped[key] = value
                    return

        fill(("audio_path",), AUDIO_PATH_ALIASES)
        fill(("text",), TEXT_ALIASES)
        fill(("output_path",), OUTPUT_PATH_ALIASES)
        return mapped

    @staticmethod
    def _parse_payload(text: str) -> Any:
        """Parse a unit server text response as JSON when possible."""
        stripped = text.strip()
        if not stripped:
            return {}
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            return {"text": stripped}

    def _normalize(self, payload: Any) -> dict[str, Any]:
        """Convert a parsed unit payload into the per-category output shape."""
        raise NotImplementedError

    async def invoke(self, request: ToolCallRequest) -> ToolResult:
        self.validate_request(request)
        client = None
        try:
            tool_info = await self._select_tool()
            client = await self._server_manager.get_client(self._server_key)
            arguments = self._map_args(tool_info.inputSchema, request.args)
            result = await client.call_tool(name=tool_info.name, arguments=arguments)

            if result.isError:
                return ToolResult(
                    tool_name=self.spec.name,
                    success=False,
                    output={},
                    error_message=result.error or f"Unit '{self.model_name}' returned an error",
                )

            text_parts = [item.text for item in result.content if item.type == "text"]
            payload = self._parse_payload("\n".join(text_parts))
            output = self._normalize(payload)
            output["model"] = self.model_name
            output["raw"] = payload
            return ToolResult(tool_name=self.spec.name, success=True, output=output)
        except Exception as e:
            return ToolResult(
                tool_name=self.spec.name,
                success=False,
                output={},
                error_message=f"SURE harness {self.category} tool failed: {e}",
            )
        finally:
            if client is not None and self._server_manager.is_per_call(self._server_key):
                try:
                    await client.stop()
                except Exception:
                    pass


class SpeakerDiarizationTool(SureHarnessTool):
    """Multi-speaker diarization (SD): who speaks when."""

    category = "sd"
    planner_name = "sure_sd"
    task_types = ("sd",)
    preferred_tool_names = (
        "diarize_audio",
        "diarize",
        "speaker_diarization",
        "run_diarization",
    )
    description = (
        "Multi-speaker diarization: segments the audio into per-speaker time "
        "regions (start/end/speaker). Use for 'how many speakers' and "
        "'who speaks when' questions."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "audio_path": {"type": "string", "description": "Path to the audio file."},
        },
        "required": ["audio_path"],
    }

    def _normalize(self, payload: Any) -> dict[str, Any]:
        segments = [
            _normalize_segment(seg, with_speaker=True, with_text=False)
            for seg in _find_segments(payload)
        ]
        speakers = sorted({seg["speaker"] for seg in segments if seg.get("speaker") is not None})
        return {"segments": segments, "speakers": speakers, "num_speakers": len(speakers)}


class VADTool(SureHarnessTool):
    """Voice activity detection (VAD): speech / non-speech regions."""

    category = "vad"
    planner_name = "sure_vad"
    task_types = ("vad",)
    preferred_tool_names = (
        "detect_voice_activity",
        "vad_predict",
        "vad",
        "get_speech_timestamps",
        "detect_speech",
    )
    description = (
        "Voice activity detection: locates speech regions (start/end) in the "
        "audio. Use to find where speech occurs before running ASR/SD on "
        "long or sparse recordings."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "audio_path": {"type": "string", "description": "Path to the audio file."},
        },
        "required": ["audio_path"],
    }

    def _normalize(self, payload: Any) -> dict[str, Any]:
        segments = [
            _normalize_segment(seg, with_speaker=False, with_text=False)
            for seg in _find_segments(payload)
        ]
        total_speech = 0.0
        for seg in segments:
            start, end = seg.get("start"), seg.get("end")
            if isinstance(start, (int, float)) and isinstance(end, (int, float)) and end > start:
                total_speech += end - start
        return {
            "segments": segments,
            "num_segments": len(segments),
            "total_speech_sec": total_speech,
        }


class SAASRTool(SureHarnessTool):
    """Speaker-attributed ASR (SA-ASR): joint transcription + diarization."""

    category = "sa_asr"
    planner_name = "sure_sa_asr"
    task_types = ("sa-asr", "sa_asr")
    preferred_tool_names = (
        "transcribe_with_speakers",
        "transcribe_diarize",
        "sa_asr",
        "transcribe_audio",
        "transcribe",
    )
    description = (
        "Speaker-attributed ASR: transcribes speech AND attributes each "
        "segment to a speaker (start/end/speaker/text) in one pass. "
        "Prefer over separate ASR+SD for multi-speaker transcripts."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "audio_path": {"type": "string", "description": "Path to the audio file."},
        },
        "required": ["audio_path"],
    }

    def _normalize(self, payload: Any) -> dict[str, Any]:
        segments = [
            _normalize_segment(seg, with_speaker=True, with_text=True)
            for seg in _find_segments(payload)
        ]
        speakers = sorted({seg["speaker"] for seg in segments if seg.get("speaker") is not None})
        text = None
        if isinstance(payload, dict):
            text = _first_key(payload, SEGMENT_TEXT_ALIASES)
        if not text and segments:
            text = " ".join(str(seg["text"]) for seg in segments if seg.get("text"))
        return {
            "segments": segments,
            "speakers": speakers,
            "num_speakers": len(speakers),
            "text": text,
        }


class ASRTool(SureHarnessTool):
    """Plain ASR: speech to text."""

    category = "asr"
    planner_name = "sure_asr"
    task_types = ("asr",)
    preferred_tool_names = ("transcribe_audio", "transcribe", "asr", "recognize")
    description = (
        "Automatic speech recognition: transcribes the audio to text. Use for "
        "single-speaker or content-only transcription."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "audio_path": {"type": "string", "description": "Path to the audio file."},
            "language": {"type": "string", "description": "Optional language hint."},
        },
        "required": ["audio_path"],
    }

    def _normalize(self, payload: Any) -> dict[str, Any]:
        text = None
        if isinstance(payload, dict):
            text = _first_key(payload, ("text", "transcript", "transcription", "result"))
        elif isinstance(payload, str):
            text = payload
        return {"text": text}


class TTSTool(SureHarnessTool):
    """Text to speech synthesis."""

    category = "tts"
    planner_name = "sure_tts"
    task_types = ("tts",)
    preferred_tool_names = ("synthesize_speech", "synthesize", "tts", "text_to_speech")
    description = (
        "Text-to-speech synthesis: renders input text as an audio file and "
        "returns its path. The generated file is a derived artifact, not "
        "evidence about the input audio."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "text": {"type": "string", "description": "Text to synthesize."},
            "output_path": {"type": "string", "description": "Optional output wav path."},
        },
        "required": ["text"],
    }

    def _normalize(self, payload: Any) -> dict[str, Any]:
        audio_path = None
        if isinstance(payload, dict):
            audio_path = _first_key(payload, OUTPUT_PATH_ALIASES)
        return {"audio_path": audio_path}


TASK_TOOL_CLASSES: dict[str, type[SureHarnessTool]] = {
    cls.category: cls for cls in (SpeakerDiarizationTool, VADTool, SAASRTool, ASRTool, TTSTool)
}
