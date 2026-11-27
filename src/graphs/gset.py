"""Load Gset benchmark instances into the Max-Cut domain model."""

from pathlib import Path
import re
from typing import Sequence, TextIO

import numpy as np
from scipy import sparse

from problems.maxcut import MaxCutProblem


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
GSET_DIRECTORY = REPOSITORY_ROOT / "istances"
_INSTANCE_PATTERN = re.compile(r"G(\d+)\Z")


def gset_directory(directory: str | Path | None = None) -> Path:
    """Resolve a Gset directory, using the repository data folder by default."""
    if directory is None:
        return GSET_DIRECTORY
    path = Path(directory)
    return path if path.is_absolute() else REPOSITORY_ROOT / path


def _available_instances(directory: Path) -> list[str]:
    """List instance folders whose matching text file exists."""
    names = {
        path.parent.name
        for path in directory.glob("G*/*.txt")
        if path.stem == path.parent.name
        and _INSTANCE_PATTERN.fullmatch(path.parent.name)
    }
    return sorted(names, key=lambda name: int(name[1:]))


def resolve_gset_instances(
    instances: str | Sequence[str],
    directory: str | Path | None = None,
) -> list[str]:
    """Validate and resolve one, several, or all available Gset identifiers."""
    root = gset_directory(directory)
    available = _available_instances(root)
    selected = _select_instances(instances, available)
    _validate_selection(selected, available, root)
    return selected


def _select_instances(
    instances: str | Sequence[str], available: list[str]
) -> list[str]:
    """Expand the ``all`` alias or copy an explicit selection."""
    if isinstance(instances, str):
        return available if instances.lower() == "all" else [instances]
    if isinstance(instances, Sequence) and not isinstance(
        instances, (bytes, bytearray)
    ):
        return list(instances)
    raise ValueError("'instances' must be an instance name, a list of names, or 'all'.")


def _validate_selection(
    selected: list[str], available: list[str], directory: Path
) -> None:
    """Reject empty, malformed, repeated, and unavailable instance names."""
    if not selected:
        raise ValueError("At least one Gset instance must be selected.")
    if any(
        not isinstance(instance, str)
        or not _INSTANCE_PATTERN.fullmatch(instance)
        for instance in selected
    ):
        raise ValueError("Gset instance names must use the format 'G<number>'.")
    if len(set(selected)) != len(selected):
        raise ValueError("Gset instance selection contains duplicates.")
    missing = [instance for instance in selected if instance not in available]
    if missing:
        names = ", ".join(missing)
        message = f"Gset instance file(s) not found in {directory}: {names}"
        raise FileNotFoundError(message)


def _read_header(stream: TextIO, path: Path) -> tuple[int, int]:
    """Parse the declared vertex and edge counts from the first line."""
    fields = stream.readline().split()
    if len(fields) != 2:
        raise ValueError(f"{path}:1: expected '<node_count> <edge_count>'.")
    try:
        node_count, edge_count = map(int, fields)
    except ValueError as exc:
        raise ValueError(
            f"{path}:1: node and edge counts must be integers."
        ) from exc
    if node_count < 1 or edge_count < 0:
        raise ValueError(
            f"{path}:1: node count must be positive and edge count non-negative."
        )
    return node_count, edge_count


def _parse_edge(
    line: str, line_number: int, path: Path, node_count: int
) -> tuple[int, int, float]:
    """Parse and validate one 1-based Gset edge record."""
    fields = line.split()
    if len(fields) != 3:
        raise ValueError(f"{path}:{line_number}: expected '<u> <v> <weight>'.")
    try:
        u, v = int(fields[0]), int(fields[1])
        weight = float(fields[2])
    except ValueError as exc:
        raise ValueError(f"{path}:{line_number}: invalid edge values.") from exc
    if not np.isfinite(weight):
        raise ValueError(f"{path}:{line_number}: edge weight must be finite.")
    if not (1 <= u <= node_count and 1 <= v <= node_count):
        raise ValueError(
            f"{path}:{line_number}: node indices must be between 1 and {node_count}."
        )
    if u == v:
        raise ValueError(f"{path}:{line_number}: self-loops are not supported.")
    return u - 1, v - 1, weight


def _read_edges(
    stream: TextIO, path: Path, node_count: int
) -> tuple[list[int], list[int], list[float]]:
    """Read edge records, rejecting duplicate undirected pairs."""
    rows: list[int] = []
    columns: list[int] = []
    weights: list[float] = []
    seen_edges: set[tuple[int, int]] = set()
    for line_number, line in enumerate(stream, start=2):
        content = line.strip()
        if not content or content.startswith("#"):
            continue
        u, v, weight = _parse_edge(content, line_number, path, node_count)
        edge = (min(u, v), max(u, v))
        if edge in seen_edges:
            raise ValueError(f"{path}:{line_number}: duplicate edge {edge}.")
        seen_edges.add(edge)
        rows.extend((u, v))
        columns.extend((v, u))
        weights.extend((weight, weight))
    return rows, columns, weights


def _load_gset_instance(instance: str, directory: Path) -> MaxCutProblem:
    """Parse one Gset file and construct its sparse adjacency matrix."""
    path = directory / instance / f"{instance}.txt"
    with path.open("r", encoding="utf-8") as stream:
        node_count, edge_count = _read_header(stream, path)
        rows, columns, weights = _read_edges(stream, path, node_count)
    if len(weights) // 2 != edge_count:
        actual_count = len(weights) // 2
        raise ValueError(
            f"{path}: header declares {edge_count} edges, but {actual_count} were read."
        )
    adjacency = sparse.coo_matrix(
        (weights, (rows, columns)),
        shape=(node_count, node_count),
        dtype=np.float64,
    ).tocsr()
    return MaxCutProblem(weights=adjacency)


def load_gset(
    instances: str | Sequence[str] = "all",
    directory: str | Path | None = None,
) -> dict[str, MaxCutProblem]:
    """Load selected Gset graph files as sparse weighted Max-Cut problems."""
    root = gset_directory(directory)
    selected = resolve_gset_instances(instances, root)
    return {instance: _load_gset_instance(instance, root) for instance in selected}
