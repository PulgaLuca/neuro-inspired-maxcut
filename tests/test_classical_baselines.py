"""Reproducibility checks for the CPU classical Max-Cut baselines."""

import numpy as np
import pytest

from algorithms.local_search import LocalSearch
from algorithms.simulated_annealing import SimulatedAnnealing
from graphs.erdos_renyi import erdos_renyi


@pytest.mark.parametrize("seed", [0, 17, 2025])
@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(lambda: LocalSearch(max_iterations=200), id="local_search"),
        pytest.param(
            lambda: SimulatedAnnealing(steps=500), id="simulated_annealing"
        ),
    ],
)
def test_classical_cpu_solver_repeats_results_for_multiple_seeds(factory, seed):
    """Each solver reproduces the same cut when rerun with the same seed."""
    graph = erdos_renyi(18, 0.35, seed=44, weighted=True)
    solver = factory()

    first = solver.solve(graph, hardware="cpu", seed=seed)
    second = solver.solve(graph, hardware="cpu", seed=seed)

    assert first.seed == second.seed == seed
    assert first.status == second.status == "completed"
    np.testing.assert_array_equal(first.solution, second.solution)
    assert first.objective_value == pytest.approx(second.objective_value)
    assert first.objective_value == pytest.approx(graph.evaluate(first.solution))


@pytest.mark.parametrize(
    "solver, parameters",
    [
        (LocalSearch, {"max_iterations": 10}),
        (SimulatedAnnealing, {"steps": 10}),
    ],
)
def test_classical_solver_reports_explicit_stopping_reason(solver, parameters):
    """Zero wall-clock budget returns a valid result with an explicit stop."""
    graph = erdos_renyi(8, 0.4, seed=3)
    result = solver(**parameters).solve(
        graph, hardware="cpu", seed=9, time_limit_seconds=0
    )

    assert result.status == "time_limit"
    assert result.metadata["stopping_criterion"] == "time_limit"
    assert result.objective_value == pytest.approx(graph.evaluate(result.solution))
