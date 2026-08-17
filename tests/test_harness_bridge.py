"""Tests for the SURE harness bridge (resolver, mapping, task-tool normalization)."""

from __future__ import annotations

from pathlib import Path

import pytest

from audio_agent.harness.registration import (
    ENV_MODEL_OVERRIDES,
    load_harness_model_mapping,
)
from audio_agent.harness.resolver import (
    resolve_harness_model_dir,
    runtime_checks,
)
from audio_agent.harness.task_models import (
    TASK_TOOL_CLASSES,
    ASRTool,
    SAASRTool,
    SpeakerDiarizationTool,
    TTSTool,
    VADTool,
)

HARNESS_ENV_KEYS = (
    "SURE_MODELS_DIR",
    "SURE_MODEL_ROOT",
    "LEGACY_SURE_MODELS_DIR",
    "LEGACY_SURE_EVAL_ROOT",
    "SURE_HARNESS_ROOT",
    "SURE_HARNESS_DEVICE",
    *ENV_MODEL_OVERRIDES.values(),
)


@pytest.fixture(autouse=True)
def clean_harness_env(monkeypatch):
    """Isolate tests from harness env vars exported in the outer shell."""
    for key in HARNESS_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


def make_unit(tmp_path: Path, name: str, runnable: bool = True) -> Path:
    """Create a minimal fake deployment unit directory."""
    unit = tmp_path / name
    unit.mkdir(parents=True)
    (unit / "model.spec.yaml").write_text("task_type: asr\n", encoding="utf-8")
    (unit / "model.py").write_text("", encoding="utf-8")
    if runnable:
        (unit / "server.py").write_text("", encoding="utf-8")
        venv_bin = unit / ".venv" / "bin"
        venv_bin.mkdir(parents=True)
        (venv_bin / "python").write_text("", encoding="utf-8")
    return unit


class TestResolver:
    def test_resolves_via_sure_models_dir(self, tmp_path, monkeypatch):
        make_unit(tmp_path, "Fake__unit")
        monkeypatch.setenv("SURE_MODELS_DIR", str(tmp_path))

        resolved = resolve_harness_model_dir("Fake__unit")

        assert resolved is not None
        assert resolved.source == "SURE_MODELS_DIR"
        assert resolved.is_runnable

    def test_legacy_sure_eval_root_layout(self, tmp_path, monkeypatch):
        models_dir = tmp_path / "src" / "sure_eval" / "models"
        make_unit(models_dir, "Legacy__unit")
        monkeypatch.delenv("SURE_MODELS_DIR", raising=False)
        monkeypatch.setenv("LEGACY_SURE_EVAL_ROOT", str(tmp_path))

        resolved = resolve_harness_model_dir("Legacy__unit")

        assert resolved is not None
        assert resolved.source == "LEGACY_SURE_EVAL_ROOT"

    def test_missing_unit_returns_none(self, tmp_path, monkeypatch):
        monkeypatch.setenv("SURE_MODELS_DIR", str(tmp_path))

        assert resolve_harness_model_dir("Nope__missing") is None

    def test_runtime_checks_flags_missing_venv(self, tmp_path):
        unit = make_unit(tmp_path, "NoVenv__unit", runnable=False)

        checks = runtime_checks(unit)

        assert checks["model_py"]
        assert not checks["server_py"]
        assert not checks["venv_python"]


class TestMapping:
    def test_default_mapping_covers_all_categories(self):
        mapping = load_harness_model_mapping()

        assert set(mapping) == set(TASK_TOOL_CLASSES)
        assert mapping["sa_asr"]["model"] == "OpenMOSS-Team__MOSS-Transcribe-Diarize"
        assert mapping["asr"]["model"] == "nvidia__parakeet-rnnt-1.1b"
        assert mapping["tts"]["model"] == "rednote-hilab__dots.tts-base"

    def test_env_override_wins(self, monkeypatch):
        monkeypatch.setenv(ENV_MODEL_OVERRIDES["sd"], "Custom__sd-unit")

        mapping = load_harness_model_mapping()

        assert mapping["sd"]["model"] == "Custom__sd-unit"

    def test_device_env_override(self, monkeypatch):
        monkeypatch.setenv("SURE_HARNESS_DEVICE", "cuda")

        mapping = load_harness_model_mapping()

        assert all(entry["device"] == "cuda" for entry in mapping.values())


class TestTaskClasses:
    def test_five_separate_classes(self):
        assert set(TASK_TOOL_CLASSES) == {"sd", "vad", "sa_asr", "asr", "tts"}
        assert len(set(TASK_TOOL_CLASSES.values())) == 5

    def test_planner_names_are_distinct(self):
        names = [cls.planner_name for cls in TASK_TOOL_CLASSES.values()]
        assert len(names) == len(set(names))


class TestNormalization:
    def test_sd_normalizes_segments_and_counts_speakers(self):
        payload = {
            "segments": [
                {"start_time": 0.0, "end_time": 1.5, "speaker_id": "S1"},
                {"start_time": 1.5, "end_time": 3.0, "speaker_id": "S2"},
            ]
        }

        out = SpeakerDiarizationTool._normalize(SpeakerDiarizationTool, payload)

        assert out["num_speakers"] == 2
        assert out["segments"][0] == {"start": 0.0, "end": 1.5, "speaker": "S1"}

    def test_vad_totals_speech_duration(self):
        payload = {"timestamps": [{"start": 0.0, "end": 2.0}, {"start": 5.0, "end": 6.5}]}

        out = VADTool._normalize(VADTool, payload)

        assert out["num_segments"] == 2
        assert out["total_speech_sec"] == pytest.approx(3.5)

    def test_sa_asr_joins_text_from_segments(self):
        payload = {
            "segments": [
                {"start": 0, "end": 1, "speaker": "A", "text": "hello"},
                {"start": 1, "end": 2, "speaker": "B", "text": "world"},
            ]
        }

        out = SAASRTool._normalize(SAASRTool, payload)

        assert out["num_speakers"] == 2
        assert out["text"] == "hello world"

    def test_asr_extracts_text_aliases(self):
        assert ASRTool._normalize(ASRTool, {"transcript": "hi"})["text"] == "hi"
        assert ASRTool._normalize(ASRTool, "plain text")["text"] == "plain text"

    def test_tts_extracts_audio_path(self):
        out = TTSTool._normalize(TTSTool, {"output_path": "/tmp/out.wav"})

        assert out["audio_path"] == "/tmp/out.wav"


class TestArgMapping:
    def test_maps_audio_path_alias(self):
        schema = {"properties": {"audio": {"type": "string"}}, "required": ["audio"]}

        mapped = call_map_args(schema, {"audio_path": "/a.wav"})

        assert mapped == {"audio": "/a.wav"}

    def test_passthrough_when_names_match(self):
        schema = {"properties": {"audio_path": {}, "language": {}}}

        mapped = call_map_args(schema, {"audio_path": "/a.wav", "language": "zh"})

        assert mapped == {"audio_path": "/a.wav", "language": "zh"}

    def test_drops_unknown_args(self):
        schema = {"properties": {"text": {}}}

        mapped = call_map_args(schema, {"text": "hi", "bogus": 1})

        assert mapped == {"text": "hi"}


def call_map_args(schema, args):
    """Call the unbound _map_args without spawning a server."""
    from audio_agent.harness.task_models import SureHarnessTool

    return SureHarnessTool._map_args(SureHarnessTool, schema, args)
