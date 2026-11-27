"""Lightweight run metrics for the CPU paired-LIF Max-Cut simulator."""
from __future__ import annotations

import numpy as np


class SNNMonitor:
    """Accumulate spike, membrane, synapse, and spin-update statistics."""

    def __init__(self, node_count: int) -> None:
        """Initialize counters for the two neurons associated with each node."""
        self.neuron_updates = 0
        self.synapse_processing_updates = 0
        self.synaptic_events = 0
        self.positive_spikes = 0
        self.negative_spikes = 0
        self.spin_update_attempts = 0
        self.spin_state_updates = 0
        self._positive_active = np.zeros(node_count, dtype=bool)
        self._negative_active = np.zeros(node_count, dtype=bool)
        self._max_positive_voltage = 0.0
        self._max_negative_voltage = 0.0
        self.activity_over_time: list[dict[str, int]] = []
        self._step_start_positive_spikes = 0
        self._step_start_negative_spikes = 0
        self._step_start_updates = 0

    def begin_time_step(self) -> None:
        """Remember counters before a sweep to measure activity in that sweep."""
        self._step_start_positive_spikes = self.positive_spikes
        self._step_start_negative_spikes = self.negative_spikes
        self._step_start_updates = self.spin_state_updates

    def record_time_step(self, time_step: int, *, sweep_completed: bool) -> None:
        """Store a compact per-sweep activity sample, including partial sweeps."""
        positive_spikes = self.positive_spikes - self._step_start_positive_spikes
        negative_spikes = self.negative_spikes - self._step_start_negative_spikes
        self.activity_over_time.append({
            "time_step": time_step,
            "sweep_completed": sweep_completed,
            "positive_spikes": positive_spikes,
            "negative_spikes": negative_spikes,
            "total_spikes": positive_spikes + negative_spikes,
            "active_neurons": int(
                np.count_nonzero(self._positive_active)
                + np.count_nonzero(self._negative_active)
            ),
            "state_updates": self.spin_state_updates - self._step_start_updates,
        })

    def record_neuron_update(self) -> None:
        """Count one attempted neuron-pair update, including refractory steps."""
        self.neuron_updates += 1

    def record_synaptic_events(self, incoming_synapses: int) -> None:
        """Count incoming edge contributions processed at an active node."""
        self.synapse_processing_updates += 1
        self.synaptic_events += incoming_synapses

    def record_membrane_potential(self, positive: float, negative: float) -> None:
        """Track the largest pre-reset membrane values reached during the run."""
        self._max_positive_voltage = max(self._max_positive_voltage, positive)
        self._max_negative_voltage = max(self._max_negative_voltage, negative)

    def record_spikes(
        self, node: int, positive_fired: bool, negative_fired: bool
    ) -> None:
        """Count population spikes and mark neurons active at least once."""
        self.positive_spikes += int(positive_fired)
        self.negative_spikes += int(negative_fired)
        self._positive_active[node] |= positive_fired
        self._negative_active[node] |= negative_fired

    def record_spin_decision(self, changed: bool) -> None:
        """Count a spike-triggered decision and whether it changed the spin."""
        self.spin_update_attempts += 1
        self.spin_state_updates += int(changed)

    def metrics(
        self,
        positive_voltage: np.ndarray,
        negative_voltage: np.ndarray,
        edge_count: int,
    ) -> dict[str, int | float]:
        """Return JSON-compatible run metrics, including membrane summaries."""
        exposures = 2 * self.neuron_updates
        total_spikes = self.positive_spikes + self.negative_spikes
        return {
            "neuron_updates": self.neuron_updates,
            "synapse_processing_updates": self.synapse_processing_updates,
            "synaptic_events": self.synaptic_events,
            "synaptic_events_per_edge": (
                self.synaptic_events / edge_count if edge_count else 0.0
            ),
            "synaptic_events_per_neuron_update": (
                self.synaptic_events / self.neuron_updates
                if self.neuron_updates else 0.0
            ),
            "synaptic_events_per_synapse_update": (
                self.synaptic_events / self.synapse_processing_updates
                if self.synapse_processing_updates else 0.0
            ),
            "positive_spikes": self.positive_spikes,
            "negative_spikes": self.negative_spikes,
            "total_spikes": total_spikes,
            "firing_rate": total_spikes / exposures if exposures else 0.0,
            "active_positive_neurons": int(np.count_nonzero(self._positive_active)),
            "active_negative_neurons": int(np.count_nonzero(self._negative_active)),
            "active_neurons": int(
                np.count_nonzero(self._positive_active)
                + np.count_nonzero(self._negative_active)
            ),
            "max_positive_membrane_potential": self._max_positive_voltage,
            "max_negative_membrane_potential": self._max_negative_voltage,
            "final_positive_membrane_potential_mean": float(
                np.mean(positive_voltage)
            ),
            "final_negative_membrane_potential_mean": float(
                np.mean(negative_voltage)
            ),
            "final_positive_membrane_potential_max": float(
                np.max(positive_voltage, initial=0.0)
            ),
            "final_negative_membrane_potential_max": float(
                np.max(negative_voltage, initial=0.0)
            ),
            "spin_update_attempts": self.spin_update_attempts,
            "spin_state_updates": self.spin_state_updates,
            "activity_over_time": self.activity_over_time,
            # The current implementation runs serially in one CPU process.
            "communication_events_between_processes": 0,
            "synchronization_overhead_seconds": 0.0,
            "distributed_execution": False,
        }
