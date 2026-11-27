"""Paired discrete LIF simulation for weighted Max-Cut.

For each graph vertex, two competing populations encode spins +1 and -1.
Their inputs are rectified from the Ising local field ``h_i = (W @ s)_i``:
``max(-h_i, 0)`` drives +1 and ``max(h_i, 0)`` drives -1. Membrane voltage
decays and integrates this input until threshold, after which a spike may
update the spin. The dynamics are an asynchronous CPU heuristic; they do not
model stochastic spike times or execute on neuromorphic hardware.
See ``docs/theory/custom_snn_model.md`` for the derivation and limitations.
"""
from __future__ import annotations

import time

import numpy as np

from algorithms.base import Algorithm, report_incumbent
from algorithms.snn_monitor import SNNMonitor
from contracts import ProgressObserver, SolveResult
from problems.maxcut import MaxCutProblem


def _local_ising_field(
    graph: MaxCutProblem, spins: np.ndarray, node_index: int
) -> float:
    """Return ``sum_j W_ij*s_j`` using the canonical flip-delta operation."""
    return graph.flip_delta(spins, node_index) * int(spins[node_index])


def _rectified_synaptic_drives(local_field: float) -> tuple[float, float]:
    """Map the Ising field to nonnegative drives for the +1 and -1 neurons."""
    return max(-local_field, 0.0), max(local_field, 0.0)


def _initial_spins(rng: np.random.Generator, node_count: int) -> np.ndarray:
    """Sample independent, equiprobable initial spins from ``{-1, +1}``."""
    return rng.choice(np.array([-1, 1], dtype=np.int8), size=node_count)


def _randomized_sweep(rng: np.random.Generator, node_count: int) -> np.ndarray:
    """Return a uniformly randomized asynchronous node-update order."""
    return rng.permutation(node_count)


def _synapse_degrees(graph: MaxCutProblem) -> np.ndarray:
    """Count incoming nonzero weighted connections for each graph vertex."""
    degrees = np.zeros(graph.n_variables, dtype=np.int64)
    for source, target, _ in graph.iter_edges():
        degrees[source] += 1
        degrees[target] += 1
    return degrees


def _spike_selected_spin(
    positive_fired: bool,
    negative_fired: bool,
    positive_voltage: float,
    negative_voltage: float,
    current_spin: int,
) -> int:
    """Choose the spin encoded by threshold-crossing populations."""
    if positive_fired and negative_fired:
        if positive_voltage > negative_voltage:
            return 1
        if negative_voltage > positive_voltage:
            return -1
        return current_spin
    return 1 if positive_fired else -1


class SpikingNeuralNetwork(Algorithm):
    """CPU simulation with two competing LIF neurons for each Max-Cut spin.

    Positive and negative populations encode the two spin values. Their
    rectified inputs follow the local Ising field, so positive input to the
    positive-spin neuron favors a larger cut. A spike selects that spin and
    resets/refracts the competing pair. This is a software simulator, not a
    neuromorphic hardware provider.
    """

    name = "spiking_neural_network"

    def __init__(
        self,
        time_steps: int = 1000,
        threshold: float = 1.0,
        membrane_decay: float = 0.2,
        synaptic_scale: float = 0.1,
        refractory_steps: int = 1,
    ) -> None:
        if isinstance(time_steps, bool) or not isinstance(time_steps, int) or time_steps < 1:
            raise ValueError("time_steps deve essere un intero >= 1.")
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or not np.isfinite(threshold)
            or threshold <= 0
        ):
            raise ValueError("threshold deve essere finita e > 0.")
        if (
            isinstance(membrane_decay, bool)
            or not isinstance(membrane_decay, (int, float))
            or not np.isfinite(membrane_decay)
            or not 0 <= membrane_decay < 1
        ):
            raise ValueError("membrane_decay deve essere finita e compresa tra 0 e 1.")
        if (
            isinstance(synaptic_scale, bool)
            or not isinstance(synaptic_scale, (int, float))
            or not np.isfinite(synaptic_scale)
            or synaptic_scale <= 0
        ):
            raise ValueError("synaptic_scale deve essere finita e > 0.")
        if (
            isinstance(refractory_steps, bool)
            or not isinstance(refractory_steps, int)
            or refractory_steps < 0
        ):
            raise ValueError("refractory_steps deve essere un intero >= 0.")

        self.time_steps = time_steps
        self.threshold = float(threshold)
        self.membrane_decay = float(membrane_decay)
        self.synaptic_scale = float(synaptic_scale)
        self.refractory_steps = refractory_steps

    def solve(
        self,
        graph: MaxCutProblem,
        hardware: str,
        seed: int = 0,
        time_limit_seconds: float | None = None,
        progress_observer: ProgressObserver | None = None,
        **params,
    ) -> SolveResult:
        if hardware != "cpu":
            raise ValueError(f"Hardware not supported by {self.name}: {hardware}")

        start = time.perf_counter()
        rng = np.random.default_rng(seed)
        node_count = graph.n_variables
        spins = _initial_spins(rng, node_count)
        best = spins.copy()
        current_value = float(graph.evaluate(spins))
        best_value = current_value
        best_time_step = 0
        report_incumbent(
            progress_observer, best_value, start,
            work_units=0, work_unit="initialization",
        )

        positive_voltage = np.zeros(node_count, dtype=np.float64)
        negative_voltage = np.zeros(node_count, dtype=np.float64)
        refractory = np.zeros(node_count, dtype=np.int64)
        time_steps_completed = 0
        monitor = SNNMonitor(node_count)
        synapse_degrees = _synapse_degrees(graph)
        timed_out = False

        for time_step in range(1, self.time_steps + 1):
            if (
                time_limit_seconds is not None
                and time.perf_counter() - start >= time_limit_seconds
            ):
                timed_out = True
                break

            monitor.begin_time_step()
            for node in _randomized_sweep(rng, node_count):
                if (
                    time_limit_seconds is not None
                    and time.perf_counter() - start >= time_limit_seconds
                ):
                    timed_out = True
                    break

                node_index = int(node)
                monitor.record_neuron_update()
                if refractory[node_index] > 0:
                    refractory[node_index] -= 1
                    continue

                monitor.record_synaptic_events(int(synapse_degrees[node_index]))
                local_field = _local_ising_field(graph, spins, node_index)
                positive_drive, negative_drive = _rectified_synaptic_drives(
                    local_field
                )
                retention = 1.0 - self.membrane_decay
                positive_voltage[node_index] = (
                    retention * positive_voltage[node_index]
                    + self.synaptic_scale * positive_drive
                )
                negative_voltage[node_index] = (
                    retention * negative_voltage[node_index]
                    + self.synaptic_scale * negative_drive
                )

                monitor.record_membrane_potential(
                    positive_voltage[node_index], negative_voltage[node_index]
                )

                positive_fired = positive_voltage[node_index] >= self.threshold
                negative_fired = negative_voltage[node_index] >= self.threshold
                if not positive_fired and not negative_fired:
                    continue

                monitor.record_spikes(node_index, positive_fired, negative_fired)
                new_spin = _spike_selected_spin(
                    positive_fired,
                    negative_fired,
                    positive_voltage[node_index],
                    negative_voltage[node_index],
                    int(spins[node_index]),
                )

                positive_voltage[node_index] = 0.0
                negative_voltage[node_index] = 0.0
                refractory[node_index] = self.refractory_steps

                spin_changed = new_spin != spins[node_index]
                monitor.record_spin_decision(spin_changed)
                if spin_changed:
                    delta = graph.flip_delta(spins, node_index)
                    spins[node_index] = new_spin
                    current_value += delta
                    if current_value > best_value:
                        best_value = current_value
                        best = spins.copy()
                        best_time_step = time_step
                        report_incumbent(
                            progress_observer, best_value, start,
                            work_units=monitor.neuron_updates,
                            work_unit="neuron_pair_updates",
                        )

            monitor.record_time_step(time_step, sweep_completed=not timed_out)
            if timed_out:
                break
            time_steps_completed = time_step

        elapsed = time.perf_counter() - start
        run_metrics = monitor.metrics(
            positive_voltage, negative_voltage, graph.n_edges
        )
        best_value = float(graph.evaluate(best))
        return SolveResult(
            self.name,
            hardware,
            best,
            best_value,
            elapsed,
            "time_limit" if timed_out else "completed",
            seed,
            {
                "model": "paired_competitive_lif",
                "dynamics": "asynchronous_discrete_lif",
                "time_steps_requested": self.time_steps,
                "time_steps_completed": time_steps_completed,
                **run_metrics,
                "initialization_distribution": "iid_uniform_spins",
                "update_order_distribution": "uniform_random_permutation_per_sweep",
                "spike_noise_model": "none",
                "synaptic_model": "weighted_ising_local_field",
                "state_representation": "spin_in_minus1_plus1",
                "best_time_step": best_time_step,
                "best_objective_value": best_value,
                "final_chain_objective_value": float(graph.evaluate(spins)),
                "threshold": self.threshold,
                "membrane_decay": self.membrane_decay,
                "synaptic_scale": self.synaptic_scale,
                "refractory_steps": self.refractory_steps,
                "provider": "cpu_snn_simulator",
                "device": "CPU simulation",
                "neuromorphic_hardware_used": False,
            },
        )
