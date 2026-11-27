import pytest

from metrics.benchmark import BenchmarkMetricRegistry, aggregate_runs, compute_run_metrics
from metrics.progress import TargetProgressTracker
from contracts import ProgressEvent


def test_run_metrics_compute_quality_target_work_and_convergence():
    record = {
        "algorithm": "local_search",
        "backend": "cpu",
        "objective_value": 8.0,
        "total_edge_weight": 10.0,
        "best_known_cut": 10.0,
        "target_cut": 8.0,
        "time_to_target_seconds": 0.4,
        "target_work_units": 7,
        "target_work_unit": "candidate_flip_evaluations",
        "metadata": {"local_optimum": True, "flip_evaluations": 12},
    }

    metrics = compute_run_metrics(record)

    assert metrics["cut_value"] == 8.0
    assert metrics["cut_fraction"] == 0.8
    assert metrics["approximation_ratio"] == 0.8
    assert metrics["target_reached"] is True
    assert metrics["time_to_target_seconds"] == 0.4
    assert metrics["work_units"] == 12
    assert metrics["work_unit"] == "candidate_flip_evaluations"
    assert metrics["converged"] is True
    assert metrics["convergence_iterations"] == 12


def test_aggregate_metrics_include_failed_attempts_in_success_probability():
    runs = [
        {
            "graph_id": "G1", "algorithm": "local_search", "backend": "cpu",
            "status": "completed", "cut_value": 8.0,
            "approximation_ratio": 0.8, "target_cut": 8.0,
            "target_reached": True, "time_to_target_seconds": 0.4,
            "converged": True, "convergence_iterations": 12,
            "convergence_unit": "candidate_flip_evaluations",
            "work_units": 12, "work_unit": "candidate_flip_evaluations",
            "best_known_cut": 10.0, "runtime_seconds": 1.0,
            "total_execution_energy_joules": 8.0,
            "cpu_package_energy_joules": 8.0, "average_power_watts": 8.0,
            "energy_per_iteration_joules": 0.5,
            "energy_per_solution_joules": 8.0,
        },
        {
            "graph_id": "G1", "algorithm": "local_search", "backend": "cpu",
            "status": "time_limit", "cut_value": 6.0,
            "approximation_ratio": 0.6, "target_cut": 8.0,
            "target_reached": False, "time_to_target_seconds": None,
            "converged": False, "convergence_iterations": None,
            "convergence_unit": None, "work_units": 20,
            "work_unit": "candidate_flip_evaluations", "best_known_cut": 10.0,
            "runtime_seconds": 2.0,
            "total_execution_energy_joules": 12.0,
            "cpu_package_energy_joules": 12.0, "average_power_watts": 6.0,
            "energy_per_iteration_joules": 0.6,
            "energy_per_solution_joules": 12.0,
        },
        {
            "graph_id": "G1", "algorithm": "local_search", "backend": "cpu",
            "status": "failed", "cut_value": None,
            "approximation_ratio": None, "target_cut": 8.0,
            "target_reached": False, "time_to_target_seconds": None,
            "converged": None, "convergence_iterations": None,
            "convergence_unit": None, "work_units": None, "work_unit": None,
            "best_known_cut": 10.0, "runtime_seconds": None,
        },
    ]

    summary = aggregate_runs(runs)[0]

    assert summary["runs"] == 3
    assert summary["scored_runs"] == 2
    assert summary["best_cut_value"] == 8.0
    assert summary["average_cut_value"] == 7.0
    assert summary["cut_value_variance"] == 1.0
    assert summary["success_probability"] == pytest.approx(1 / 3)
    assert summary["average_time_to_target_seconds"] == 0.4
    assert summary["average_runtime_seconds"] == 1.5
    assert summary["average_cpu_time_seconds"] is None
    assert summary["average_convergence_iterations"] == 12
    assert summary["convergence_applicable_runs"] == 2
    assert summary["convergence_probability"] == 0.5
    assert summary["average_total_execution_energy_joules"] == 10.0
    assert summary["average_cpu_package_energy_joules"] == 10.0
    assert summary["average_power_watts"] == 7.0
    assert summary["average_energy_per_iteration_joules"] == 0.55
    assert summary["average_energy_per_solution_joules"] == 10.0


def test_metric_registry_accepts_additional_run_and_aggregate_calculators():
    registry = BenchmarkMetricRegistry()
    registry.register_run_metric(
        "node_count", lambda record: {"node_count": record["n_nodes"]}
    )
    registry.register_aggregate_metric(
        "maximum_node_count", lambda rows: max(row["n_nodes"] for row in rows)
    )
    rows = [{"graph_id": "G1", "algorithm": "x", "backend": "cpu", "n_nodes": 5}]

    assert registry.compute_run_metrics(rows[0]) == {"node_count": 5}
    assert registry.aggregate(rows)[0]["maximum_node_count"] == 5
    with pytest.raises(ValueError, match="already registered"):
        registry.register_run_metric("node_count", lambda record: {})


def test_target_tracker_records_only_the_first_reaching_event():
    tracker = TargetProgressTracker(target_value=9.0)
    tracker(ProgressEvent(8.0, 0.2, 3, "updates"))
    tracker(ProgressEvent(9.0, 0.7, 5, "updates"))
    tracker(ProgressEvent(10.0, 0.9, 8, "updates"))

    assert tracker.time_to_target_seconds == 0.7
    assert tracker.work_units_to_target == 5
    assert tracker.objective_at_target == 9.0


def test_throughput_metrics_keep_iteration_and_work_units_separate():
    metrics = compute_run_metrics({
        "algorithm": "local_search", "backend": "cpu", "runtime_seconds": 2.0,
        "metadata": {"iterations": 10, "flip_evaluations": 40},
    })

    assert metrics["iterations_per_second"] == 5.0
    assert metrics["work_units_per_second"] == 20.0


def test_energy_metrics_require_measured_counter_and_normalize_by_work():
    record = {
        "algorithm": "local_search", "backend": "cpu", "runtime_seconds": 2.0,
        "objective_value": 12.0,
        "metadata": {"iterations": 6},
        "physical_energy": {
            "joules": 18.0, "status": "measured", "scope": "cpu_package",
            "method": "test_rapl",
        },
    }

    metrics = compute_run_metrics(record)

    assert metrics["cpu_package_energy_joules"] == 18.0
    assert metrics["total_execution_energy_joules"] == 18.0
    assert metrics["average_power_watts"] == 9.0
    assert metrics["energy_per_iteration_joules"] == 3.0
    assert metrics["energy_iteration_unit"] == "algorithm_iterations"
    assert metrics["energy_per_solution_joules"] == 18.0
    assert metrics["solutions_found"] == 1

    unavailable = compute_run_metrics({
        **record, "physical_energy": {"joules": None, "status": "unavailable"}
    })
    assert unavailable["total_execution_energy_joules"] is None
    assert unavailable["average_power_watts"] is None
