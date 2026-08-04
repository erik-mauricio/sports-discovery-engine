"""Builds and writes an experiment report."""

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def current_git_commit() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL)
            .decode()
            .strip()
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def build_report(
    *,
    experiment_name: str,
    dataset_version: str,
    model_version: str,
    config: dict,
    per_query: list[dict],
    aggregate_metrics: dict,
    category_metrics: dict,
    latency_summary: dict,
) -> dict:
    return {
        "experiment_name": experiment_name,
        "git_commit": current_git_commit(),
        "dataset_version": dataset_version,
        "model_version": model_version,
        "config": config,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "per_query": per_query,
        "aggregate_metrics": aggregate_metrics,
        "category_metrics": category_metrics,
        "latency_summary": latency_summary,
    }


def write_report(report: dict, output_path: Path, force: bool = False) -> None:
    if output_path.exists() and not force:
        raise FileExistsError(
            f"{output_path} already exists; pass --force to overwrite intentionally"
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2))
