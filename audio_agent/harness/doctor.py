"""
Readiness report for SURE-harness-backed task tools.

Usage:
    python -m audio_agent.harness.doctor [--json]

Prints, per task category (SD / VAD / SA-ASR / ASR / TTS): the mapped
deployment unit, where it resolved from, static runtime checks, and the
verdict status if the unit records one. No model process is started.
"""

from __future__ import annotations

import argparse
import json
import sys

from audio_agent.harness.registration import (
    ENV_MODEL_OVERRIDES,
    load_harness_model_mapping,
)
from audio_agent.harness.resolver import (
    candidate_model_roots,
    load_verdict,
    resolve_harness_model_dir,
)
from audio_agent.harness.task_models import TASK_TOOL_CLASSES


def collect_report() -> dict:
    """Build the per-category readiness report."""
    mapping = load_harness_model_mapping()
    roots = [
        {"source": source, "path": str(path), "exists": path.is_dir()}
        for source, path in candidate_model_roots()
    ]

    categories = {}
    for category, tool_cls in TASK_TOOL_CLASSES.items():
        entry = mapping[category]
        model_name = entry.get("model")
        row: dict = {
            "tool": tool_cls.planner_name,
            "model": model_name,
            "env_override": ENV_MODEL_OVERRIDES[category],
            "device": entry.get("device"),
        }
        if not model_name:
            row["status"] = "disabled"
        else:
            resolved = resolve_harness_model_dir(model_name)
            if resolved is None:
                row["status"] = "unresolved"
            else:
                verdict = load_verdict(resolved.path)
                row.update(
                    {
                        "status": "runnable" if resolved.is_runnable else "not_runnable",
                        "source": resolved.source,
                        "path": str(resolved.path),
                        "checks": resolved.checks,
                        "verdict_status": verdict.get("status") or verdict.get("verdict"),
                    }
                )
        categories[category] = row

    return {"model_roots": roots, "categories": categories}


def main() -> int:
    parser = argparse.ArgumentParser(description="SURE harness bridge readiness report")
    parser.add_argument("--json", action="store_true", help="Emit the report as JSON")
    args = parser.parse_args()

    report = collect_report()
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    print("SURE harness model roots (search order):")
    for root in report["model_roots"]:
        marker = "✓" if root["exists"] else "✗"
        print(f"  {marker} {root['source']}: {root['path']}")

    print("\nTask categories:")
    for category, row in report["categories"].items():
        status = row["status"]
        model = row["model"] or "-"
        line = f"  [{status:>12}] {category:<7} {row['tool']:<12} unit={model}"
        if row.get("source"):
            line += f" ({row['source']})"
        print(line)
        if status == "not_runnable":
            missing = [name for name, ok in (row.get("checks") or {}).items() if not ok]
            print(f"                missing: {', '.join(missing)}")
        if row.get("verdict_status"):
            print(f"                verdict: {row['verdict_status']}")
        if status in ("disabled", "unresolved"):
            print(f"                set {row['env_override']} or edit sure_harness_models.yaml")

    ready = sum(1 for row in report["categories"].values() if row["status"] == "runnable")
    print(f"\n{ready}/{len(report['categories'])} categories runnable")
    return 0


if __name__ == "__main__":
    sys.exit(main())
