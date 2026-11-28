"""Reproduce the offline search in Section 4.4 for the archived theorem experiment.

Search decisions use full-graph responses and multipliers, link costs and delays.
Archived per-graph SLS values are read only after search, for the stopping-point
evaluation and exhaustive cross-check. Inputs and returned values are floating point.
"""
from dataclasses import dataclass
import numpy as np

from benchmark_table_search import search
from figure_bounds_data import DEFAULT_ARCHIVE, full_graph_weights


@dataclass
class SearchResult:
    expanded: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    values: np.ndarray
    graph_ids: np.ndarray
    min_upper: float
    j_star: float
    v_full: float
    gamma: float
    budget: int
    q: int
    cap: float
    warm_path_edges: tuple


def run_search(archive=None, q=1, cap=0.1, budget=4):
    """Path initialization, best-bound branching and post hoc evaluation.

    Default edge order is the archived order. Equal-cost paths favor shorter delay,
    then lexicographic edge sequence. Equal path scores favor lexicographic paths,
    and equal search bounds use FIFO order (installed child first).
    """
    if archive is None:
        archive = DEFAULT_ARCHIVE
    cap_name = {2.0: "loose", 0.1: "active"}[cap]
    key = f"q{q}_{cap_name}"
    with np.load(archive) as data:
        links = data["links"].astype(int)
        _, _, weights, gamma = full_graph_weights(
            data["D"], data["B_lift"], data["Q"], data["R"], data["Sigma"],
            data[key + "_U"][-1], data[key + "_nu"][-1])
    history, explored, chosen_paths, U, price = search(
        links, weights, q, budget, "bound", audit=True)

    # Numerical validation only: these per-graph quantities never select a path or node.
    with np.load(archive) as data:
        graphs = data["graphs"]
        prices = data["graph_costs"]
        values = data[key + "_objectives"]
        masks = data[key + "_availability"]
    all_upper = np.sum((~masks) * weights, axis=(1, 2))
    assert np.allclose([U(g) for g in range(len(graphs))], all_upper, rtol=1e-12, atol=1e-12)
    ids = np.arange(len(graphs))
    assert np.array_equal(graphs @ (1 << np.arange(len(links))), ids)
    assert np.array_equal(prices, [price(g) for g in range(len(graphs))])
    feasible = prices <= budget
    for S, X, b in explored:
        completions = feasible & ((ids & S) == S) & ((ids & X) == 0)
        assert b <= np.min(all_upper[completions]) + 1e-11
    min_upper = float(np.min(all_upper[feasible]))
    lower = np.array([r[0] for r in history])
    upper = np.array([r[1] for r in history])
    graph_ids = np.array([r[2] for r in history])
    assert np.all(np.diff(lower) >= -1e-12) and np.all(np.diff(upper) <= 1e-12)
    assert np.allclose([lower[-1], upper[-1]], min_upper, atol=1e-11, rtol=1e-13)
    return SearchResult(np.arange(len(history)), lower, upper, values[graph_ids], graph_ids,
                        min_upper, float(np.min(values[feasible])), float(values[-1]),
                        gamma, budget, q, cap, tuple(chosen_paths))
