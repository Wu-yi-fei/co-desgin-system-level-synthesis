"""Certify the five-bus optimum by enumerating every graph with at most three links."""
from fractions import Fraction
from functools import lru_cache
from itertools import combinations

import numpy as np

from verified_horizon_bounds import certify_column
from voltage_horizon import optimize_column
from voltage_model import feeder_model

def directed_decimal(value, digits=14, *, upper=False):
    """Format an exact rational using integer floor or ceiling division."""
    scaled = value * 10**digits
    units = (-((-scaled.numerator) // scaled.denominator) if upper
             else scaled.numerator // scaled.denominator)
    whole, frac = divmod(abs(units), 10**digits)
    return f"{'-' if units < 0 else ''}{whole}.{frac:0{digits}d}"


def certify_five(horizon=50):
    budget, n, cap = 3, 5, 5
    a, b, sigma, _ = feeder_model(n)
    edges = [e for i in range(n - 1) for e in [(i, i+1), (i+1, i)]]
    @lru_cache(maxsize=None)
    def source_bounds(source, receivers):
        _, controls, _, _, multipliers = optimize_column(
            a, b, 22., .35, source, receivers, horizon, cap)
        lo, hi = certify_column(a, b, sigma[source], source, receivers,
                                controls, multipliers, cap=cap)
        if not 0 < lo <= hi:
            raise ArithmeticError("Invalid source cost enclosure.")
        return Fraction.from_float(float(lo)), Fraction.from_float(float(hi))

    graph_bounds = {}
    for k in range(budget + 1):
        for selection in combinations(edges, k):
            graph = frozenset(selection)
            source_values = [
                source_bounds(j, tuple(sorted(i for i, src in graph if src == j)))
                for j in range(n)
            ]
            graph_bounds[graph] = tuple(map(sum, zip(*source_values)))
    if len(graph_bounds) != 93:
        raise ArithmeticError("Incomplete graph enumeration.")

    incumbent = min(graph_bounds, key=lambda g: graph_bounds[g][1])
    incumbent_upper = graph_bounds[incumbent][1]
    optimum_lower = min(bounds[0] for bounds in graph_bounds.values())
    branches = []
    margins = []
    for edge in edges:
        opposite = [bound[0] for graph, bound in graph_bounds.items()
                    if (edge in graph) != (edge in incumbent)]
        lower = min(opposite)
        margin = lower - incumbent_upper
        if margin <= 0:
            raise ArithmeticError(f"Opposite decision on {edge} is not excluded.")
        margins.append(margin)
        branches.append({"edge": list(edge), "installed": edge in incumbent,
                         "graphs_in_opposite_branch": len(opposite),
                         "conditional_lower_floor": directed_decimal(lower),
                         "margin_lower_floor": directed_decimal(margin)})
    return {
        "horizon": horizon, "budget": budget, "nodes": n, "group_bound": cap,
        "edge_order": ["receiver", "source"], "zero_based": True,
        "feasible_graphs": len(graph_bounds),
        "distinct_source_problems": source_bounds.cache_info().currsize,
        "unique_optimal_graph": [list(e) for e in sorted(incumbent)],
        "lower_floor": directed_decimal(optimum_lower),
        "upper_ceiling": directed_decimal(incumbent_upper, upper=True),
        "minimum_opposite_branch_margin_lower": directed_decimal(min(margins)),
        "branches": branches,
    }
