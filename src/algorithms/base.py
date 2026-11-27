from abc import ABC, abstractmethod
import math
import time

from contracts import ProgressObserver, ProgressEvent, SolveResult
from problems.maxcut import MaxCutProblem


class Algorithm(ABC):
    """Common solver contract used by algorithms and the experiment runner."""

    name: str

    @abstractmethod
    def solve(
        self,
        graph: MaxCutProblem,
        hardware: str,
        seed: int = 0,
        time_limit_seconds: float | None = None,
        progress_observer: ProgressObserver | None = None,
        **params: object,
    ) -> SolveResult:
        """Solve a Max-Cut instance and return the shared result structure.

        ``seed`` controls randomized decisions; ``time_limit_seconds`` is an
        optional wall-clock limit. Algorithm-specific options are keyword-only
        in spirit and are supplied by the registry/experiment configuration.
        """
        raise NotImplementedError


def report_incumbent(
    observer: ProgressObserver | None,
    objective_value: float,
    start_time: float,
    *,
    work_units: int | None = None,
    work_unit: str | None = None,
) -> None:
    """Notify an observer of an incumbent, filtering values below its target."""
    if observer is None:
        return
    if observer.is_complete:
        return
    target = observer.target_value
    if target is not None and objective_value < target:
        return
    observer(
        ProgressEvent(
            objective_value=float(objective_value),
            elapsed_seconds=max(0.0, time.perf_counter() - start_time),
            work_units=work_units,
            work_unit=work_unit,
        )
    )


def validate_time_limit(time_limit_seconds: float | None) -> None:
    """Reject invalid wall-clock limits consistently across solvers."""
    if time_limit_seconds is None:
        return
    if (
        isinstance(time_limit_seconds, bool)
        or not isinstance(time_limit_seconds, (int, float))
        or not math.isfinite(time_limit_seconds)
        or time_limit_seconds < 0
    ):
        raise ValueError("time_limit_seconds deve essere finito e >= 0.")


def time_limit_reached(
    start_time: float, time_limit_seconds: float | None
) -> bool:
    """Check whether an optional wall-clock budget has elapsed."""
    return (
        time_limit_seconds is not None
        and time.perf_counter() - start_time >= time_limit_seconds
    )
