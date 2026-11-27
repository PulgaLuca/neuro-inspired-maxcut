"""Graph topology metrics shared by benchmark records and analyses."""
from __future__ import annotations

from collections import Counter
from statistics import fmean, median, pstdev
from typing import Any

from problems.maxcut import MaxCutProblem


def compute_graph_structure_metrics(graph: MaxCutProblem) -> dict[str, Any]:
    """Return degree distribution and connected-component sizes for a graph."""
    node_count = graph.n_variables
    degrees = [0] * node_count
    neighbors: list[list[int]] = [[] for _ in range(node_count)]
    for source, target, _ in graph.iter_edges():
        degrees[source] += 1
        degrees[target] += 1
        neighbors[source].append(target)
        neighbors[target].append(source)

    component_sizes: list[int] = []
    visited = [False] * node_count
    for start in range(node_count):
        if visited[start]:
            continue
        visited[start] = True
        stack = [start]
        size = 0
        while stack:
            node = stack.pop()
            size += 1
            for neighbor in neighbors[node]:
                if not visited[neighbor]:
                    visited[neighbor] = True
                    stack.append(neighbor)
        component_sizes.append(size)

    component_sizes.sort(reverse=True)
    degree_counts = Counter(degrees)
    mean_degree = fmean(degrees) if degrees else 0.0
    largest_component_size = component_sizes[0] if component_sizes else 0
    return {
        "mean_degree": mean_degree,
        "degree_std": pstdev(degrees) if degrees else 0.0,
        "median_degree": median(degrees) if degrees else 0.0,
        "min_degree": min(degrees, default=0),
        "max_degree": max(degrees, default=0),
        "isolated_vertices": degree_counts.get(0, 0),
        "degree_histogram": {
            str(degree): count for degree, count in sorted(degree_counts.items())
        },
        "connected_components": len(component_sizes),
        "component_sizes": component_sizes,
        "largest_component_size": largest_component_size,
        "largest_component_fraction": (
            largest_component_size / node_count if node_count else 0.0
        ),
    }
