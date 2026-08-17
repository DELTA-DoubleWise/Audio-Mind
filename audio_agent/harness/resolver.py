"""
SURE harness deployment-unit resolution.

Mirrors the search order used by the SURE harness's own
``resolve_model_dir.py`` so that a unit onboarded by ``/sure_onboard`` is
found the same way from both repos:

1. explicit directory argument
2. ``SURE_MODELS_DIR`` / ``SURE_MODEL_ROOT`` / ``LEGACY_SURE_MODELS_DIR``
3. ``LEGACY_SURE_EVAL_ROOT`` (``<root>/src/sure_eval/models``)
4. ``SURE_HARNESS_ROOT`` (``<root>/sure/models``)
5. ``<this repo>/models/sure`` — the symlink created by ``link_sure_harness.sh``

Deployment units are never copied or downloaded here; they are reused in
place from the harness sandbox.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import yaml

    HAS_YAML = True
except ImportError:  # pragma: no cover - exercised only in minimal environments
    yaml = None
    HAS_YAML = False

DEFAULT_SERVER_COMMAND = [".venv/bin/python", "server.py"]

RUNTIME_CHECK_FILES = (
    "config.yaml",
    "model.spec.yaml",
    "model.py",
    "server.py",
)


def _repo_root() -> Path:
    # resolver.py -> harness/ -> audio_agent/ -> <repo>
    return Path(__file__).resolve().parents[2]


def _legacy_models_dir(root: str | Path) -> Path:
    path = Path(root).expanduser()
    if path.name == "models":
        return path
    return path / "src" / "sure_eval" / "models"


def candidate_model_roots() -> list[tuple[str, Path]]:
    """Ordered (source, models_dir) candidates for harness unit lookup."""
    candidates: list[tuple[str, Path]] = []

    for key in ("SURE_MODELS_DIR", "SURE_MODEL_ROOT", "LEGACY_SURE_MODELS_DIR"):
        value = os.environ.get(key)
        if value:
            candidates.append((key, Path(value).expanduser()))

    value = os.environ.get("LEGACY_SURE_EVAL_ROOT")
    if value:
        candidates.append(("LEGACY_SURE_EVAL_ROOT", _legacy_models_dir(value)))

    value = os.environ.get("SURE_HARNESS_ROOT")
    if value:
        candidates.append(("SURE_HARNESS_ROOT", Path(value).expanduser() / "sure" / "models"))

    candidates.append(("repo_models_sure_symlink", _repo_root() / "models" / "sure"))
    return candidates


@dataclass
class HarnessModelDir:
    """A resolved SURE harness deployment unit."""

    model_name: str
    source: str
    path: Path
    checks: dict[str, bool] = field(default_factory=dict)

    @property
    def is_runnable(self) -> bool:
        """Server + venv present — enough to spawn the unit's MCP server."""
        return self.checks.get("server_py", False) and self.checks.get("venv_python", False)


def runtime_checks(model_dir: Path) -> dict[str, bool]:
    """Static readiness checks matching the harness's resolve_model_dir report."""
    checks = {name.replace(".", "_"): (model_dir / name).exists() for name in RUNTIME_CHECK_FILES}
    checks["venv_python"] = (model_dir / ".venv" / "bin" / "python").exists()
    checks["verdict_json"] = (model_dir / "verdict.json").exists() or (
        model_dir / "artifacts" / "verdict.json"
    ).exists()
    return checks


def resolve_harness_model_dir(
    model_name: str,
    explicit_dir: str | Path | None = None,
) -> HarnessModelDir | None:
    """Resolve a deployment unit directory by its normalized model name."""
    if explicit_dir is not None:
        path = Path(explicit_dir).expanduser()
        if path.is_dir():
            return HarnessModelDir(
                model_name=model_name,
                source="explicit_model_dir",
                path=path,
                checks=runtime_checks(path),
            )
        return None

    seen: set[Path] = set()
    for source, root in candidate_model_roots():
        path = root / model_name
        resolved = path.resolve() if path.exists() else path
        if resolved in seen:
            continue
        seen.add(resolved)
        if path.is_dir():
            return HarnessModelDir(
                model_name=model_name,
                source=source,
                path=path,
                checks=runtime_checks(path),
            )
    return None


def load_model_spec(model_dir: Path) -> dict[str, Any]:
    """Load model.spec.yaml if present (empty dict otherwise)."""
    spec_path = model_dir / "model.spec.yaml"
    if not spec_path.exists() or not HAS_YAML:
        return {}
    loaded = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    return loaded if isinstance(loaded, dict) else {}


def load_unit_server_section(model_dir: Path) -> dict[str, Any]:
    """Load the server section of the unit's config.yaml (harness convention)."""
    config_path = model_dir / "config.yaml"
    if not config_path.exists() or not HAS_YAML:
        return {}
    loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        return {}
    server = loaded.get("server")
    return server if isinstance(server, dict) else {}


def load_verdict(model_dir: Path) -> dict[str, Any]:
    """Load verdict.json (root or artifacts/) if present."""
    for path in (model_dir / "verdict.json", model_dir / "artifacts" / "verdict.json"):
        if path.exists():
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return {}
            return loaded if isinstance(loaded, dict) else {}
    return {}
