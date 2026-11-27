from dataclasses import dataclass, asdict, field
from typing import Any, Literal, Protocol
import numpy as np


@dataclass
class SolveResult:
    """Common output contract returned by every solver implementation.

    ``status`` is ``completed`` when the configured stopping condition is met,
    or ``time_limit`` when the wall-clock budget interrupts the solver. Run
    failures are recorded by the experiment runner and do not create results.
    Solutions use the Max-Cut spin representation ``{-1, +1}``.
    """
    algorithm: str
    hardware: str
    solution: np.ndarray
    objective_value: float
    runtime_seconds: float
    status: Literal["completed", "time_limit"]
    seed: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["solution"] = self.solution.astype(int).tolist()
        return result


@dataclass(frozen=True)
class ProgressEvent:
    """An incumbent solution event emitted while a solver is running."""

    objective_value: float
    elapsed_seconds: float
    work_units: int | None = None
    work_unit: str | None = None


class ProgressObserver(Protocol):
    """Callable observer for incumbent events, optionally filtered by target."""

    target_value: float | None
    is_complete: bool

    def __call__(self, event: ProgressEvent) -> None:
        """Consume an incumbent solution event."""
