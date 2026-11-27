"""Domain model and objective functions for weighted Max-Cut instances."""

from dataclasses import dataclass
from typing import Iterator

import numpy as np
from scipy import sparse


def _normalize_weights(
    weights: np.ndarray | sparse.spmatrix,
) -> np.ndarray | sparse.csr_matrix:
    """Return weights in a canonical float64 dense or CSR representation."""
    if sparse.issparse(weights):
        normalized = weights.astype(np.float64).tocsr()
        normalized.sum_duplicates()
        normalized.sort_indices()
        return normalized
    return np.asarray(weights, dtype=np.float64)


def _validate_weights(weights: np.ndarray | sparse.csr_matrix) -> None:
    """Reject adjacency matrices that do not describe a valid undirected graph."""
    if len(weights.shape) != 2 or weights.shape[0] != weights.shape[1]:
        raise ValueError("Adjacency matrix must be two-dimensional and square.")

    values = weights.data if sparse.issparse(weights) else weights
    if not np.all(np.isfinite(values)):
        raise ValueError("Matrix weights must be finite.")
    if not _is_symmetric(weights):
        raise ValueError("Adjacency matrix must be symmetric.")
    if not np.allclose(weights.diagonal(), 0):
        raise ValueError("Graph must not contain self-loops.")


def _is_symmetric(weights: np.ndarray | sparse.csr_matrix) -> bool:
    """Check symmetry without densifying sparse adjacency matrices."""
    difference = weights - weights.T
    values = difference.data if sparse.issparse(difference) else difference
    return bool(np.allclose(values, 0))


def _validate_spins(solution: np.ndarray, size: int) -> np.ndarray:
    """Convert a candidate cut to an array of exactly ``size`` valid spins."""
    spins = np.asarray(solution)
    if spins.shape != (size,):
        raise ValueError("Invalid solution dimension.")
    if not np.all(np.isin(spins, (-1, 1))):
        raise ValueError("Each variable must have spin equal to -1 or +1.")
    return spins


@dataclass
class MaxCutProblem:
    """Weighted undirected graph encoded by a symmetric adjacency matrix.

    A solution uses spins in ``{-1, +1}``. Its objective is the sum of
    weights whose endpoints have different spins. Signed edge weights are
    supported, as in Gset instances.
    """

    weights: np.ndarray | sparse.spmatrix

    def __post_init__(self) -> None:
        """Canonicalize and validate the graph adjacency matrix."""
        self.weights = _normalize_weights(self.weights)
        _validate_weights(self.weights)

    @property
    def n_variables(self) -> int:
        """Return the number of vertices in the graph."""
        return self.weights.shape[0]

    @property
    def n_edges(self) -> int:
        """Return the number of nonzero undirected edges."""
        if sparse.issparse(self.weights):
            return int(sparse.triu(self.weights, k=1).nnz)
        return int(np.count_nonzero(np.triu(self.weights, k=1)))

    def iter_edges(self) -> Iterator[tuple[int, int, float]]:
        """Yield each undirected edge once as ``(u, v, weight)``."""
        upper = sparse.triu(self.weights, k=1).tocoo() if sparse.issparse(
            self.weights
        ) else None
        if upper is not None:
            yield from (
                (int(u), int(v), float(weight))
                for u, v, weight in zip(upper.row, upper.col, upper.data)
            )
            return

        rows, columns = np.nonzero(np.triu(self.weights, k=1))
        yield from (
            (int(u), int(v), float(self.weights[u, v]))
            for u, v in zip(rows, columns)
        )

    def evaluate(self, solution: np.ndarray) -> float:
        """Return the total weight of edges crossing the supplied spin cut."""
        return maxcut_objective(self, solution)

    def to_qubo(self) -> np.ndarray | sparse.csr_matrix:
        """Return ``Q`` for the binary minimization objective ``x.T @ Q @ x``.

        Binary variables use ``x_i = (1 - s_i) / 2``. The returned QUBO
        energy equals the negative Max-Cut value, with no added constant:
        minimizing it therefore maximizes the cut. The output preserves the
        dense or sparse representation of the adjacency matrix.
        """
        if sparse.issparse(self.weights):
            weighted_degrees = np.asarray(self.weights.sum(axis=1)).ravel()
            diagonal = sparse.diags(-weighted_degrees, format="csr")
            return (self.weights + diagonal).tocsr()

        qubo = self.weights.copy()
        np.fill_diagonal(qubo, -np.sum(self.weights, axis=1))
        return qubo

    def flip_delta(self, solution: np.ndarray, node: int) -> float:
        """Return the objective change caused by flipping one spin."""
        spins = _validate_spins(solution, self.n_variables)
        if isinstance(node, bool) or not isinstance(node, (int, np.integer)):
            raise ValueError("Node index must be an integer.")
        if not 0 <= node < self.n_variables:
            raise IndexError("Node index is outside the graph.")
        if sparse.issparse(self.weights):
            neighbor_sum = self.weights.getrow(node).dot(spins)[0]
        else:
            neighbor_sum = np.dot(self.weights[node], spins)
        return float(spins[node] * neighbor_sum)


def maxcut_objective(problem: MaxCutProblem, solution: np.ndarray) -> float:
    """Calculate the weighted cut value for a validated Max-Cut problem.

    This solver-independent function is the canonical objective implementation.
    ``MaxCutProblem.evaluate`` delegates here to preserve the existing API.
    The solution uses spins in ``{-1, +1}``; dense and sparse adjacency matrices
    are both supported.
    """
    spins = _validate_spins(solution, problem.n_variables)
    weights = problem.weights
    if sparse.issparse(weights):
        upper = sparse.triu(weights, k=1).tocoo()
        values = upper.data * (1 - spins[upper.row] * spins[upper.col]) / 2
        return float(np.sum(values))

    rows, columns = np.triu_indices(problem.n_variables, k=1)
    values = weights[rows, columns] * (
        1 - spins[rows] * spins[columns]
    ) / 2
    return float(np.sum(values))
