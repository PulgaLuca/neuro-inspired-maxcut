"""Focused checks for Gset loading and Max-Cut objective representations."""

from itertools import product
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

from algorithms.exact import ExactMaxCut
from graphs.gset import load_gset
from problems.maxcut import MaxCutProblem, maxcut_objective


ROOT = Path(__file__).resolve().parents[1]


def _write_gset(directory: Path, name: str, contents: str) -> None:
    """Create one minimal Gset directory and input file."""
    instance_directory = directory / name
    instance_directory.mkdir(parents=True)
    (instance_directory / f"{name}.txt").write_text(contents, encoding="utf-8")


def test_loads_bundled_gset_instance_as_sparse_graph():
    """The bundled G1 file loads with its declared dimensions and edge count."""
    graph = load_gset("G1")["G1"]

    assert sparse.isspmatrix_csr(graph.weights)
    assert graph.n_variables == 800
    assert graph.n_edges == 19_176
    assert graph.evaluate(np.ones(graph.n_variables, dtype=np.int8)) == 0


def test_load_gset_parses_one_based_edges_and_signed_weights(tmp_path):
    """Gset indexing becomes zero-based and its weights reach the objective."""
    _write_gset(
        tmp_path,
        "G2",
        "3 3\n# comment\n1 2 2.0\n2 3 -1.5\n1 3 4.0\n",
    )

    graph = load_gset("G2", tmp_path)["G2"]

    assert graph.n_variables == 3
    assert graph.n_edges == 3
    assert graph.weights[0, 1] == 2.0
    assert graph.weights[1, 2] == -1.5
    assert graph.evaluate(np.array([-1, 1, -1])) == pytest.approx(0.5)


def test_load_gset_rejects_duplicate_undirected_edges(tmp_path):
    """An edge repeated with reversed endpoints is rejected with its line."""
    _write_gset(tmp_path, "G3", "2 2\n1 2 1\n2 1 1\n")

    with pytest.raises(ValueError, match=r"G3\.txt:3: duplicate edge"):
        load_gset("G3", tmp_path)


@pytest.mark.parametrize("use_sparse", [False, True])
def test_qubo_energy_equals_negative_cut_for_every_small_assignment(use_sparse):
    """The QUBO conversion preserves the objective for all binary states."""
    adjacency = np.array(
        [[0.0, 2.0, -3.0], [2.0, 0.0, 1.5], [-3.0, 1.5, 0.0]]
    )
    weights = sparse.csr_matrix(adjacency) if use_sparse else adjacency
    graph = MaxCutProblem(weights)
    qubo = graph.to_qubo()
    matrix = qubo.toarray() if sparse.issparse(qubo) else qubo

    assert sparse.issparse(qubo) is use_sparse
    for binary in product((0, 1), repeat=graph.n_variables):
        assignment = np.asarray(binary, dtype=np.int8)
        spins = 1 - 2 * assignment
        energy = assignment @ matrix @ assignment
        assert energy == pytest.approx(-graph.evaluate(spins))


def test_dense_and_sparse_graphs_share_the_same_representation_contract():
    """Dense and CSR inputs expose identical graph and objective operations."""
    adjacency = np.array(
        [
            [0.0, 2.0, -1.0, 0.0],
            [2.0, 0.0, 3.0, 1.0],
            [-1.0, 3.0, 0.0, 4.0],
            [0.0, 1.0, 4.0, 0.0],
        ]
    )
    dense = MaxCutProblem(adjacency)
    compressed = MaxCutProblem(sparse.csr_matrix(adjacency))

    assert dense.n_variables == compressed.n_variables
    assert dense.n_edges == compressed.n_edges
    assert list(dense.iter_edges()) == list(compressed.iter_edges())
    np.testing.assert_allclose(dense.to_qubo(), compressed.to_qubo().toarray())

    for spins in product((-1, 1), repeat=dense.n_variables):
        solution = np.asarray(spins, dtype=np.int8)
        assert dense.evaluate(solution) == pytest.approx(compressed.evaluate(solution))
        for node in range(dense.n_variables):
            assert dense.flip_delta(solution, node) == pytest.approx(
                compressed.flip_delta(solution, node)
            )


@pytest.mark.parametrize("use_sparse", [False, True])
def test_standalone_objective_matches_graph_method(use_sparse):
    """The shared objective function matches evaluate for dense and CSR graphs."""
    adjacency = np.array([[0.0, -2.0, 3.0], [-2.0, 0.0, 1.0], [3.0, 1.0, 0.0]])
    weights = sparse.csr_matrix(adjacency) if use_sparse else adjacency
    graph = MaxCutProblem(weights)
    solution = np.array([-1, 1, -1], dtype=np.int8)

    assert maxcut_objective(graph, solution) == pytest.approx(
        graph.evaluate(solution)
    )


@pytest.mark.parametrize(
    "solution, error", [([1, -1], "dimension"), ([1, 0, -1], "spin")]
)
def test_standalone_objective_rejects_invalid_solutions(solution, error):
    """The public objective function enforces the spin-vector contract."""
    graph = MaxCutProblem(np.zeros((3, 3)))

    with pytest.raises(ValueError, match=error):
        maxcut_objective(graph, np.asarray(solution))


def test_exact_solver_matches_independent_exhaustive_objective():
    """The exact solver's optimum agrees with direct enumeration on a tiny graph."""
    graph = MaxCutProblem(
        np.array(
            [[0.0, 2.0, -1.0, 0.0], [2.0, 0.0, 3.0, 1.0],
             [-1.0, 3.0, 0.0, 4.0], [0.0, 1.0, 4.0, 0.0]]
        )
    )
    expected = max(
        graph.evaluate(np.asarray(spins, dtype=np.int8))
        for spins in product((-1, 1), repeat=graph.n_variables)
    )

    result = ExactMaxCut(max_nodes=graph.n_variables).solve(graph, hardware="cpu")

    assert result.status == "completed"
    assert result.metadata["optimality_certified"]
    assert result.objective_value == pytest.approx(expected)
