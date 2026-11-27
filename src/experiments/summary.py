"""Rebuild aggregate benchmark tables from the append-only raw run records."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from metrics.benchmark import aggregate_runs, compute_run_metrics
from storage.results import save_aggregate_summaries


def summarize_records(
    records: list[dict[str, Any]], experiment_dir: str | Path
) -> list[dict[str, Any]]:
    """Compute registered per-run metrics and persist grouped summaries."""
    enriched = []
    for record in records:
        normalized = dict(record)
        normalized.update(compute_run_metrics(normalized))
        enriched.append(normalized)
    summaries = aggregate_runs(enriched)
    save_aggregate_summaries(Path(experiment_dir), summaries)
    return summaries


def summarize_experiment(experiment_dir: str | Path) -> list[dict[str, Any]]:
    """Recreate aggregates from an experiment's `results.jsonl` file."""
    directory = Path(experiment_dir)
    results_path = directory / "results.jsonl"
    if not results_path.is_file():
        raise FileNotFoundError(f"Raw benchmark results not found: {results_path}")
    records = [
        json.loads(line)
        for line in results_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return summarize_records(records, directory)
