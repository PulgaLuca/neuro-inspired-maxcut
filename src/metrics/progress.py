"""Progress tracking shared by the experiment runner and solver implementations."""
from __future__ import annotations

from contracts import ProgressEvent


class TargetProgressTracker:
    """Capture the first incumbent event that reaches a configured cut target."""

    def __init__(self, target_value: float | None) -> None:
        self.target_value = target_value
        self.time_to_target_seconds: float | None = None
        self.work_units_to_target: int | None = None
        self.work_unit_to_target: str | None = None
        self.objective_at_target: float | None = None

    @property
    def is_complete(self) -> bool:
        """Whether the configured target has already been observed."""
        return self.time_to_target_seconds is not None

    def __call__(self, event: ProgressEvent) -> None:
        """Store the first qualifying event; later incumbents do not overwrite it."""
        if self.target_value is None or self.time_to_target_seconds is not None:
            return
        if event.objective_value < self.target_value:
            return
        self.time_to_target_seconds = event.elapsed_seconds
        self.work_units_to_target = event.work_units
        self.work_unit_to_target = event.work_unit
        self.objective_at_target = event.objective_value


class BenchmarkProgressTracker(TargetProgressTracker):
    """Capture incumbent history for anytime plots and retain target timing."""

    def __init__(self, target_value: float | None) -> None:
        super().__init__(target_value)
        self.history: list[dict[str, int | float | str | None]] = []

    @property
    def is_complete(self) -> bool:
        """Keep observing after a target so the complete quality curve is saved."""
        return False

    def __call__(self, event: ProgressEvent) -> None:
        super().__call__(event)
        if self.history and event.objective_value <= self.history[-1]["objective_value"]:
            return
        self.history.append({
            "elapsed_seconds": event.elapsed_seconds,
            "objective_value": event.objective_value,
            "work_units": event.work_units,
            "work_unit": event.work_unit,
        })
