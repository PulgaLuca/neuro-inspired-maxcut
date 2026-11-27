from algorithms.registry import create_algorithm
from graphs.erdos_renyi import erdos_renyi
from metrics.progress import TargetProgressTracker


def test_cpu_solvers_emit_progress_events_for_a_reached_target():
    graph = erdos_renyi(4, 1.0, seed=7)
    algorithms = [
        ("exact", {"max_nodes": 8}, "cpu"),
        ("local_search", {"max_iterations": 20}, "cpu"),
        ("simulated_annealing", {"steps": 5}, "cpu"),
        ("hopfield", {"max_iterations": 20}, "cpu"),
        ("boltzmann", {"steps": 5}, "cpu"),
        ("spiking_neural_network", {"time_steps": 2}, "cpu"),
    ]

    for index, (name, params, backend) in enumerate(algorithms):
        tracker = TargetProgressTracker(target_value=-1_000_000.0)
        result = create_algorithm(name, params).solve(
            graph,
            hardware=backend,
            seed=index,
            progress_observer=tracker,
        )
        assert result.objective_value == float(graph.evaluate(result.solution))
        assert tracker.time_to_target_seconds is not None
        assert tracker.objective_at_target is not None
        assert tracker.work_units_to_target == 0
