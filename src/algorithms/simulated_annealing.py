"""CPU and GPU simulated annealing baselines for weighted Max-Cut."""

import math
import time

import numpy as np

from algorithms.base import (
    Algorithm,
    report_incumbent,
    time_limit_reached,
    validate_time_limit,
)
from backends.cupy_backend import require_cupy, to_cupy_csr
from contracts import ProgressObserver, SolveResult
from problems.maxcut import MaxCutProblem


class SimulatedAnnealing(Algorithm):
    """Single-spin Metropolis annealing with a geometric cooling schedule.

    At each step a vertex is sampled uniformly. A move with objective change
    ``delta`` is accepted with probability ``min(1, exp(delta / temperature))``.
    The solver returns the best state seen, not necessarily the final chain state.
    """

    name = "simulated_annealing"

    def __init__(
        self,
        steps: int = 10_000,
        initial_temperature: float = 10.0,
        final_temperature: float = 0.01,
        gpu_replicas: int = 128,
    ) -> None:
        """Configure the number of proposals, temperature range, and GPU chains."""
        self.steps = _positive_integer(steps, "steps")
        self.initial_temperature = _positive_finite(
            initial_temperature, "initial_temperature"
        )
        self.final_temperature = _positive_finite(
            final_temperature, "final_temperature"
        )
        if self.final_temperature > self.initial_temperature:
            raise ValueError(
                "final_temperature deve essere <= initial_temperature."
            )
        self.gpu_replicas = _positive_integer(gpu_replicas, "gpu_replicas")

    def solve(
        self,
        graph: MaxCutProblem,
        hardware: str,
        seed: int = 0,
        time_limit_seconds: float | None = None,
        progress_observer: ProgressObserver | None = None,
        **params: object,
    ) -> SolveResult:
        """Run on the requested CPU/GPU backend with reproducible RNG seeding."""
        validate_time_limit(time_limit_seconds)
        if hardware == "cpu":
            return self._solve_cpu(
                graph, seed, time_limit_seconds, progress_observer
            )
        if hardware == "gpu":
            return self._solve_gpu(
                graph,
                seed,
                time_limit_seconds,
                progress_observer,
                device_index=int(params.get("device_index", 0)),
            )
        raise ValueError(f"Hardware not supported by {self.name}: {hardware}")

    def _temperature_at(self, step: int) -> float:
        """Return the geometric schedule temperature for a zero-based step."""
        if step == 0 or self.steps == 1:
            return self.initial_temperature
        if step == self.steps - 1:
            return self.final_temperature
        fraction = step / max(1, self.steps - 1)
        log_temperature = math.log(self.initial_temperature) + fraction * (
            math.log(self.final_temperature) - math.log(self.initial_temperature)
        )
        return math.exp(log_temperature)

    @staticmethod
    def _accept_move(delta: float, temperature: float, rng) -> bool:
        """Apply the Metropolis rule to an objective change for maximization."""
        return delta >= 0 or rng.random() < math.exp(delta / temperature)

    def _solve_cpu(
        self,
        graph: MaxCutProblem,
        seed: int,
        time_limit_seconds: float | None,
        progress_observer: ProgressObserver | None,
    ) -> SolveResult:
        """Run one asynchronous Metropolis chain on CPU."""
        start = time.perf_counter()
        rng = np.random.default_rng(seed)
        current = rng.choice(np.array([-1, 1], dtype=np.int8), size=graph.n_variables)
        current_value = graph.evaluate(current)
        best, best_value = current.copy(), current_value
        report_incumbent(
            progress_observer, best_value, start,
            work_units=0, work_unit="initialization",
        )
        completed_steps = 0

        for step in range(self.steps):
            if time_limit_reached(start, time_limit_seconds):
                break
            temperature = self._temperature_at(step)
            node = int(rng.integers(graph.n_variables))
            delta = graph.flip_delta(current, node)
            if self._accept_move(delta, temperature, rng):
                current[node] *= -1
                current_value += delta
                if current_value > best_value:
                    best, best_value = current.copy(), current_value
                    report_incumbent(
                        progress_observer, best_value, start,
                        work_units=completed_steps + 1,
                        work_unit="single_spin_proposals",
                    )
            completed_steps += 1

        elapsed = time.perf_counter() - start
        status = "completed" if completed_steps == self.steps else "time_limit"
        return SolveResult(
            self.name,
            "cpu",
            best,
            float(graph.evaluate(best)),
            elapsed,
            status,
            seed,
            {
                "steps_requested": self.steps,
                "steps_completed": completed_steps,
                "initial_temperature": self.initial_temperature,
                "final_temperature": self.final_temperature,
                "cooling_schedule": "geometric",
                "stopping_criterion": (
                    "time_limit" if status == "time_limit" else "step_budget"
                ),
                "best_state_returned": True,
            },
        )

    def _solve_gpu(
        self,
        graph: MaxCutProblem,
        seed: int,
        time_limit_seconds: float | None,
        progress_observer: ProgressObserver | None,
        *,
        device_index: int,
    ) -> SolveResult:
        """Run independent annealing chains in parallel on the selected GPU."""
        start = time.perf_counter()
        cp, device_name = require_cupy(device_index)
        weights = to_cupy_csr(graph, cp)
        rng = cp.random.RandomState(seed)
        n = graph.n_variables
        replicas = self.gpu_replicas
        solutions = rng.choice(cp.asarray([-1, 1], dtype=cp.int8), size=(replicas, n))
        replica_indices = cp.arange(replicas)
        total_weight = float(sum(weight for _, _, weight in graph.iter_edges()))
        initial_neighbors = weights @ solutions.T
        current_values = 0.5 * total_weight - 0.25 * cp.sum(
            solutions.T * initial_neighbors, axis=0
        )
        best_values = current_values.copy()
        best_solutions = solutions.copy()
        best_index = int(cp.argmax(best_values).item())
        best_value = float(best_values[best_index].item())
        best_solution = cp.asnumpy(best_solutions[best_index]).astype(np.int8)
        report_incumbent(
            progress_observer, best_value, start,
            work_units=0, work_unit="initialization",
        )
        completed_steps = 0
        stream = cp.cuda.get_current_stream()

        for step in range(self.steps):
            if step % 32 == 0:
                stream.synchronize()
                if time_limit_reached(start, time_limit_seconds):
                    break

            temperature = self._temperature_at(step)
            nodes = rng.randint(0, n, size=replicas)
            neighbor_sums = weights @ solutions.T
            deltas = solutions[replica_indices, nodes] * neighbor_sums[
                nodes, replica_indices
            ]
            accept = (deltas >= 0) | (
                rng.random_sample(replicas) < cp.exp(deltas / temperature)
            )
            accepted_replicas = replica_indices[accept]
            accepted_nodes = nodes[accept]
            solutions[accepted_replicas, accepted_nodes] *= -1
            current_values += cp.where(accept, deltas, 0.0)
            improved = current_values > best_values
            best_solutions[improved] = solutions[improved]
            best_values[improved] = current_values[improved]
            completed_steps += 1
            if progress_observer is not None and step % 32 == 31:
                best_index = int(cp.argmax(best_values).item())
                candidate_value = float(best_values[best_index].item())
                if candidate_value > best_value:
                    best_value = candidate_value
                    best_solution = cp.asnumpy(
                        best_solutions[best_index]
                    ).astype(np.int8)
                    report_incumbent(
                        progress_observer, best_value, start,
                        work_units=completed_steps,
                        work_unit="parallel_replica_proposals",
                    )

        stream.synchronize()
        best_index = int(cp.argmax(best_values).item())
        best = cp.asnumpy(best_solutions[best_index]).astype(np.int8)
        if progress_observer is not None:
            final_best_value = float(best_values[best_index].item())
            if final_best_value > best_value:
                report_incumbent(
                    progress_observer, final_best_value, start,
                    work_units=completed_steps,
                    work_unit="parallel_replica_proposals",
                )
        elapsed = time.perf_counter() - start
        status = "completed" if completed_steps == self.steps else "time_limit"
        return SolveResult(
            self.name,
            "gpu",
            best,
            float(graph.evaluate(best)),
            elapsed,
            status,
            seed,
            {
                "steps_requested": self.steps,
                "steps_completed": completed_steps,
                "initial_temperature": self.initial_temperature,
                "final_temperature": self.final_temperature,
                "cooling_schedule": "geometric",
                "stopping_criterion": (
                    "time_limit" if status == "time_limit" else "step_budget"
                ),
                "execution_strategy": "parallel_independent_annealing_chains",
                "gpu_replicas": replicas,
                "device_index": device_index,
                "device": device_name,
                "best_state_returned": True,
            },
        )


def _positive_integer(value: object, name: str) -> int:
    """Validate and return a positive integer parameter (excluding booleans)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} deve essere un intero >= 1.")
    return value


def _positive_finite(value: object, name: str) -> float:
    """Validate and return a finite positive floating-point parameter."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} deve essere finito e > 0.")
    normalized = float(value)
    if not math.isfinite(normalized) or normalized <= 0:
        raise ValueError(f"{name} deve essere finito e > 0.")
    return normalized
