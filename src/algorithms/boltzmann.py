"""Fixed-temperature Boltzmann-machine solver using single-spin Gibbs updates."""
from __future__ import annotations

import time

import numpy as np
from scipy.special import expit

from algorithms.base import Algorithm, report_incumbent, validate_time_limit
from contracts import ProgressObserver, SolveResult
from problems.maxcut import MaxCutProblem


def _ising_energy(graph: MaxCutProblem, spins: np.ndarray) -> float:
    """Return the Ising energy ``sum_(i,j) w_ij*s_i*s_j`` over graph edges."""
    return float(
        sum(
            weight * int(spins[u]) * int(spins[v])
            for u, v, weight in graph.iter_edges()
        )
    )


def _conditional_probability_plus(local_field: float, temperature: float) -> float:
    """Return the exact single-spin Gibbs conditional probability for +1."""
    return float(expit(-2.0 * local_field / temperature))


class BoltzmannMachine(Algorithm):
    """Sample Max-Cut states with asynchronous heat-bath/Gibbs dynamics.

    The energy is ``E(s)=sum_(i,j) w_ij*s_i*s_j`` and the state distribution is
    proportional to ``exp(-E(s)/temperature)``. Thus lower energy corresponds
    to a larger Max-Cut. Unlike simulated annealing, this implementation uses
    one fixed temperature and conditional Gibbs resampling. It has no hidden
    units: each visible spin directly represents one graph vertex.
    """

    name = "boltzmann"

    def __init__(self, steps: int = 50_000, temperature: float = 1.0) -> None:
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
            raise ValueError("steps deve essere un intero >= 1.")
        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not np.isfinite(temperature)
            or temperature <= 0
        ):
            raise ValueError("temperature deve essere un numero finito > 0.")
        self.steps = steps
        self.temperature = float(temperature)

    def solve(
        self,
        graph: MaxCutProblem,
        hardware: str,
        seed: int = 0,
        time_limit_seconds: float | None = None,
        progress_observer: ProgressObserver | None = None,
        **params,
    ) -> SolveResult:
        validate_time_limit(time_limit_seconds)
        if hardware != "cpu":
            raise ValueError(f"Hardware not supported by {self.name}: {hardware}")
        if graph.n_variables < 1:
            raise ValueError("Boltzmann Machine requires a graph with at least one node.")

        start = time.perf_counter()
        rng = np.random.default_rng(seed)
        current = rng.choice(np.array([-1, 1], dtype=np.int8), size=graph.n_variables)
        current_value = float(graph.evaluate(current))
        initial_value = current_value
        initial_energy = _ising_energy(graph, current)
        best = current.copy()
        best_value = current_value
        report_incumbent(
            progress_observer, best_value, start,
            work_units=0, work_unit="initialization",
        )
        best_step = 0
        updates = 0
        spin_flips = 0
        timed_out = False

        for step in range(1, self.steps + 1):
            if (
                time_limit_seconds is not None
                and time.perf_counter() - start >= time_limit_seconds
            ):
                timed_out = True
                break

            node = int(rng.integers(graph.n_variables))
            # flip_delta = s_i * local_field for the current spin s_i.
            local_field = float(current[node] * graph.flip_delta(current, node))

            # P(s_i=+1 | s_-i) = sigmoid(-2 * sum_j w_ij s_j / T)
            probability_plus = _conditional_probability_plus(
                local_field, self.temperature
            )
            new_spin = 1 if rng.random() < probability_plus else -1
            updates += 1

            if new_spin != current[node]:
                delta = graph.flip_delta(current, node)
                current[node] = new_spin
                current_value += delta
                spin_flips += 1

                if current_value > best_value:
                    best_value = current_value
                    best = current.copy()
                    best_step = step
                    report_incumbent(
                        progress_observer, best_value, start,
                        work_units=updates,
                        work_unit="gibbs_spin_updates",
                    )

        elapsed = time.perf_counter() - start
        status = "time_limit" if timed_out else "completed"
        verified_best_value = float(graph.evaluate(best))
        final_chain_value = float(graph.evaluate(current))
        final_energy = _ising_energy(graph, current)
        best_energy = _ising_energy(graph, best)
        return SolveResult(
            self.name,
            hardware,
            best,
            verified_best_value,
            elapsed,
            status,
            seed,
            {
                "dynamics": "asynchronous_single_spin_gibbs",
                "steps_requested": self.steps,
                "gibbs_updates": updates,
                "spin_flips": spin_flips,
                "flip_rate": spin_flips / updates if updates else 0.0,
                "temperature": self.temperature,
                "best_step": best_step,
                "initial_objective_value": initial_value,
                "best_objective_value": verified_best_value,
                "final_chain_objective_value": final_chain_value,
                "initial_energy": initial_energy,
                "best_energy": best_energy,
                "final_chain_energy": final_energy,
                "energy_definition": "sum_edge_weights_times_spin_products",
                "state_distribution": (
                    "proportional_to_exp_minus_energy_over_temperature"
                ),
                "hidden_units": 0,
                "coupling": "negative_maxcut_weights",
            },
        )
