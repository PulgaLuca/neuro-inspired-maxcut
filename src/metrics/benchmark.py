"""Extensible per-run and aggregate optimization-performance metrics."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from statistics import fmean, pvariance
from typing import Any

Scalar = str | int | float | bool | None
RunMetric = Callable[[Mapping[str, Any]], Mapping[str, Scalar]]
AggregateMetric = Callable[
    [Sequence[Mapping[str, Any]]], Scalar | Mapping[str, Scalar]
]
_GROUP_KEYS = ("graph_id", "algorithm", "backend")


class BenchmarkMetricRegistry:
    """Register independent run and aggregate calculators by metric name."""

    def __init__(self) -> None:
        self._run_metrics: dict[str, RunMetric] = {}
        self._aggregate_metrics: dict[str, AggregateMetric] = {}

    def register_run_metric(self, name: str, calculator: RunMetric) -> None:
        """Register a calculator that adds scalar fields to each run record."""
        _register(self._run_metrics, name, calculator)

    def register_aggregate_metric(
        self, name: str, calculator: AggregateMetric
    ) -> None:
        """Register a calculator that summarizes the runs in one group."""
        _register(self._aggregate_metrics, name, calculator)

    def compute_run_metrics(self, record: Mapping[str, Any]) -> dict[str, Scalar]:
        """Return all registered scalar metrics for one raw benchmark run."""
        metrics: dict[str, Scalar] = {}
        for calculator in self._run_metrics.values():
            _merge_metrics(metrics, calculator(record))
        return metrics

    def aggregate(self, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Scalar]]:
        """Aggregate raw runs by graph, algorithm, and backend."""
        groups: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
        for record in records:
            key = tuple(record.get(column) for column in _GROUP_KEYS)
            groups[key].append(record)

        summaries = []
        for key, rows in sorted(
            groups.items(), key=lambda item: tuple(map(str, item[0]))
        ):
            summary = dict(zip(_GROUP_KEYS, key, strict=True))
            for name, calculator in self._aggregate_metrics.items():
                value = calculator(rows)
                if isinstance(value, Mapping):
                    _merge_metrics(summary, value)
                else:
                    _merge_metrics(summary, {name: value})
            summaries.append(summary)
        return summaries


def _register(registry: dict, name: str, calculator: Callable) -> None:
    """Reject ambiguous registrations so metric extensions stay predictable."""
    if not name or name in registry:
        raise ValueError(f"Metric name is empty or already registered: {name!r}.")
    registry[name] = calculator


def _merge_metrics(target: dict[str, Scalar], values: Mapping[str, Scalar]) -> None:
    """Merge a metric plugin result while rejecting duplicate output columns."""
    duplicates = target.keys() & values.keys()
    if duplicates:
        raise ValueError(f"Duplicate benchmark metric fields: {sorted(duplicates)}.")
    target.update(values)


def _run_quality_metrics(record: Mapping[str, Any]) -> Mapping[str, Scalar]:
    """Calculate cut, approximation ratio, target status, and cut fraction."""
    objective = _finite_number(record.get("objective_value"))
    best_known = _finite_number(record.get("best_known_cut"))
    target = _finite_number(record.get("target_cut"))
    total_weight = _finite_number(record.get("total_edge_weight"))
    ratio = (
        objective / best_known
        if objective is not None and best_known is not None and best_known > 0
        else None
    )
    fraction = (
        objective / total_weight
        if objective is not None and total_weight is not None and total_weight > 0
        else None
    )
    target_reached = (
        objective is not None and objective >= target if target is not None else None
    )
    return {
        "cut_value": objective,
        "approximation_ratio": ratio,
        "cut_fraction": fraction,
        "target_reached": target_reached,
    }


def _run_progress_metrics(record: Mapping[str, Any]) -> Mapping[str, Scalar]:
    """Normalize target timing, work counts, and convergence metadata."""
    metadata = record.get("metadata") or {}
    if not isinstance(metadata, Mapping):
        metadata = {}
    work_units, work_unit = _work_measure(record, metadata)
    converged = _converged(metadata)
    convergence_iterations, convergence_unit = _convergence_measure(
        metadata, converged
    )
    runtime = _finite_number(record.get("runtime_seconds"))
    iterations = _finite_number(metadata.get("iterations"))
    work_rate = (
        work_units / runtime
        if isinstance(work_units, (int, float)) and runtime is not None and runtime > 0
        else None
    )
    return {
        "time_to_target_seconds": record.get("time_to_target_seconds"),
        "target_work_units": record.get("target_work_units"),
        "target_work_unit": record.get("target_work_unit"),
        "converged": converged,
        "convergence_iterations": convergence_iterations,
        "convergence_unit": convergence_unit,
        "work_units": work_units,
        "work_unit": work_unit,
        "work_units_per_second": work_rate,
        "iterations_per_second": (
            iterations / runtime
            if iterations is not None and runtime is not None and runtime > 0
            else None
        ),
    }


def _run_energy_metrics(record: Mapping[str, Any]) -> Mapping[str, Scalar]:
    """Normalize measured device energy into power and work-normalized values."""
    measurement = record.get("physical_energy") or {}
    if not isinstance(measurement, Mapping):
        measurement = {}
    joules = (
        _finite_number(measurement.get("joules"))
        if measurement.get("status") == "measured"
        else None
    )
    runtime = _finite_number(record.get("runtime_seconds"))
    metadata = record.get("metadata") or {}
    if not isinstance(metadata, Mapping):
        metadata = {}
    iterations = _iteration_count(metadata)
    solutions = 1 if _finite_number(record.get("objective_value")) is not None else 0
    return {
        "cpu_package_energy_joules": (
            joules if measurement.get("scope") == "cpu_package" else None
        ),
        "total_execution_energy_joules": joules,
        "energy_measurement_status": measurement.get("status"),
        "energy_measurement_method": measurement.get("method"),
        "energy_scope": measurement.get("scope"),
        "energy_measurement_error": measurement.get("error"),
        "average_power_watts": (
            joules / runtime if joules is not None and runtime and runtime > 0 else None
        ),
        "energy_per_iteration_joules": (
            joules / iterations
            if joules is not None and iterations is not None and iterations > 0
            else None
        ),
        "energy_per_solution_joules": (
            joules / solutions if joules is not None and solutions else None
        ),
        "solutions_found": solutions,
        "energy_iteration_count": iterations,
        "energy_iteration_unit": _iteration_unit(metadata, iterations),
    }


def _iteration_count(metadata: Mapping[str, Any]) -> float | None:
    """Read an algorithm's primary iteration count without mixing work units."""
    for key in ("iterations", "optimizer_iterations", "steps_completed", "time_steps_completed"):
        count = _finite_number(metadata.get(key))
        if count is not None:
            return count
    return None


def _iteration_unit(metadata: Mapping[str, Any], count: float | None) -> str | None:
    """Label the source of the per-iteration energy denominator."""
    if count is None:
        return None
    for key, unit in (
        ("iterations", "algorithm_iterations"),
        ("optimizer_iterations", "optimizer_iterations"),
        ("steps_completed", "algorithm_steps"),
        ("time_steps_completed", "simulation_time_steps"),
    ):
        if metadata.get(key) is not None:
            return unit
    return None


def _work_measure(
    record: Mapping[str, Any], metadata: Mapping[str, Any]
) -> tuple[int | float | None, str | None]:
    """Return a generic work count and retain its algorithm-specific unit."""
    if metadata.get("work_units") is not None:
        unit = str(metadata.get("work_unit", "algorithm_units"))
        return metadata["work_units"], unit
    fields = {
        "exact": ("evaluated_solutions", "candidate_solutions"),
        "local_search": ("flip_evaluations", "candidate_flip_evaluations"),
        "simulated_annealing": ("steps_completed", "single_spin_proposals"),
        "hopfield": ("neuron_updates", "neuron_updates"),
        "boltzmann": ("gibbs_updates", "gibbs_spin_updates"),
        "spiking_neural_network": ("neuron_updates", "neuron_pair_updates"),
    }
    field = fields.get(str(record.get("algorithm")))
    if field is None:
        return None, None
    value = metadata.get(field[0])
    return (value, field[1]) if isinstance(value, (int, float)) else (None, field[1])


def _converged(metadata: Mapping[str, Any]) -> bool | None:
    """Read convergence using the explicit outcome each algorithm exposes."""
    for key in ("converged", "local_optimum", "optimality_certified"):
        if key in metadata:
            return bool(metadata[key])
    return None


def _convergence_measure(
    metadata: Mapping[str, Any], converged: bool | None
) -> tuple[int | float | None, str | None]:
    """Return iterations only for algorithms that report a convergence event."""
    if converged is not True:
        return None, None
    if metadata.get("convergence_iterations") is not None:
        return metadata["convergence_iterations"], str(
            metadata.get("convergence_unit", "algorithm_iterations")
        )
    for key, unit in (
        ("flip_evaluations", "candidate_flip_evaluations"),
        ("neuron_updates", "neuron_updates"),
        ("evaluated_solutions", "candidate_solutions"),
    ):
        if metadata.get(key) is not None:
            return metadata[key], unit
    return None, None


def _finite_number(value: Any) -> float | None:
    """Normalize JSON numeric fields and discard missing or non-finite values."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if number == number and abs(number) != float("inf") else None


def _values(rows: Sequence[Mapping[str, Any]], key: str) -> list[float]:
    """Collect finite numeric values for one field, excluding failed runs."""
    return [
        value
        for row in rows
        if row.get("status") != "failed"
        if (value := _finite_number(row.get(key))) is not None
    ]


def _constant(rows: Sequence[Mapping[str, Any]], key: str) -> Scalar:
    """Return the first nonmissing value for a group-constant field."""
    return next((row[key] for row in rows if row.get(key) is not None), None)


def _aggregate_base(rows: Sequence[Mapping[str, Any]]) -> Mapping[str, Scalar]:
    """Aggregate solution quality, reliability, timing, and convergence."""
    cuts = _values(rows, "cut_value")
    ratios = _values(rows, "approximation_ratio")
    times_to_target = _values(rows, "time_to_target_seconds")
    convergence = _values(rows, "convergence_iterations")
    work = _values(rows, "work_units")
    runtimes = _values(rows, "runtime_seconds")
    cpu_times = _values(rows, "cpu_time_seconds")
    ram_peaks = _values(rows, "peak_ram_bytes")
    cpu_utilization = _values(rows, "cpu_utilization_percent")
    work_rates = _values(rows, "work_units_per_second")
    iteration_rates = _values(rows, "iterations_per_second")
    energy_values = _values(rows, "total_execution_energy_joules")
    powers = _values(rows, "average_power_watts")
    energy_per_iteration = _values(rows, "energy_per_iteration_joules")
    energy_per_solution = _values(rows, "energy_per_solution_joules")
    convergence_runs = [row for row in rows if row.get("converged") is not None]
    target = _finite_number(_constant(rows, "target_cut"))
    target_runs = [
        row for row in rows
        if _finite_number(row.get("target_cut")) is not None
    ]
    successes = sum(row.get("target_reached") is True for row in target_runs)
    valid_count = len(cuts)
    return {
        "runs": len(rows),
        "scored_runs": valid_count,
        "completed_runs": sum(row.get("status") == "completed" for row in rows),
        "time_limited_runs": sum(row.get("status") == "time_limit" for row in rows),
        "best_cut_value": max(cuts) if cuts else None,
        "average_cut_value": fmean(cuts) if cuts else None,
        "cut_value_variance": pvariance(cuts) if cuts else None,
        "best_approximation_ratio": max(ratios) if ratios else None,
        "average_approximation_ratio": fmean(ratios) if ratios else None,
        "best_known_cut": _constant(rows, "best_known_cut"),
        "target_cut": target,
        "target_successes": successes if target_runs else None,
        "success_probability": successes / len(target_runs) if target_runs else None,
        "average_time_to_target_seconds": (
            fmean(times_to_target) if times_to_target else None
        ),
        "median_time_to_target_seconds": (
            _median(times_to_target) if times_to_target else None
        ),
        "time_to_target_successes": len(times_to_target),
        "average_runtime_seconds": fmean(runtimes) if runtimes else None,
        "median_runtime_seconds": _median(runtimes) if runtimes else None,
        "runtime_variance": pvariance(runtimes) if runtimes else None,
        "n_nodes": _constant(rows, "n_nodes"),
        "density": _constant(rows, "density"),
        "average_cpu_time_seconds": fmean(cpu_times) if cpu_times else None,
        "average_peak_ram_bytes": fmean(ram_peaks) if ram_peaks else None,
        "average_cpu_utilization_percent": (
            fmean(cpu_utilization) if cpu_utilization else None
        ),
        "average_work_units_per_second": fmean(work_rates) if work_rates else None,
        "average_iterations_per_second": (
            fmean(iteration_rates) if iteration_rates else None
        ),
        "measured_energy_runs": len(energy_values),
        "average_cpu_package_energy_joules": _mean_for_scope(
            rows, "cpu_package_energy_joules"
        ),
        "average_total_execution_energy_joules": (
            fmean(energy_values) if energy_values else None
        ),
        "average_power_watts": fmean(powers) if powers else None,
        "average_energy_per_iteration_joules": (
            fmean(energy_per_iteration) if energy_per_iteration else None
        ),
        "average_energy_per_solution_joules": (
            fmean(energy_per_solution) if energy_per_solution else None
        ),
        "energy_scope": _constant(rows, "energy_scope"),
        "energy_iteration_unit": _constant(rows, "energy_iteration_unit"),
        "converged_runs": sum(row.get("converged") is True for row in rows),
        "convergence_applicable_runs": len(convergence_runs),
        "convergence_probability": (
            sum(row.get("converged") is True for row in convergence_runs)
            / len(convergence_runs)
            if convergence_runs
            else None
        ),
        "average_convergence_iterations": (
            fmean(convergence) if convergence else None
        ),
        "convergence_unit": _constant(rows, "convergence_unit"),
        "target_timing_resolution": _constant(rows, "target_timing_resolution"),
        "average_work_units": fmean(work) if work else None,
        "work_unit": _constant(rows, "work_unit"),
    }


def _median(values: Sequence[float]) -> float:
    """Return the median of a nonempty numeric sequence."""
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2


def _mean_for_scope(rows: Sequence[Mapping[str, Any]], key: str) -> float | None:
    """Average a scope-specific energy field over its measured runs."""
    values = _values(rows, key)
    return fmean(values) if values else None


DEFAULT_BENCHMARK_METRICS = BenchmarkMetricRegistry()
DEFAULT_BENCHMARK_METRICS.register_run_metric("quality", _run_quality_metrics)
DEFAULT_BENCHMARK_METRICS.register_run_metric("progress", _run_progress_metrics)
DEFAULT_BENCHMARK_METRICS.register_run_metric("energy", _run_energy_metrics)
DEFAULT_BENCHMARK_METRICS.register_aggregate_metric(
    "optimization_performance", _aggregate_base
)


def compute_run_metrics(record: Mapping[str, Any]) -> dict[str, Scalar]:
    """Calculate standard metrics with the extensible default registry."""
    return DEFAULT_BENCHMARK_METRICS.compute_run_metrics(record)


def aggregate_runs(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Scalar]]:
    """Produce one optimization-performance summary per graph/solver/backend."""
    return DEFAULT_BENCHMARK_METRICS.aggregate(records)
