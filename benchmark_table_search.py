"""Four graph-selection methods used for the table and the Section 5.2 search plot."""
from functools import lru_cache
from heapq import heappop, heappush
from itertools import count

import numpy as np


def select_graph(links, weights, q, budget, method):
    """Return the selected integer edge mask and number of popped nodes, including leaves.

    Edge and path initialization both maximize the strict decrease in U per new
    installation cost. The two search methods share the path initialization,
    lowest undecided edge, installed child first and FIFO among equal bounds.
    'zero' uses 0 for node bounds; 'bound' uses the deadline/budget bound.
    """
    return search(links, weights, q, budget, method, audit=False)


def search(links, weights, q, budget, method, audit=False):
    """In audit mode also retain node histories for the Section 5.2 search figure."""
    if method not in ("edge", "path", "zero", "bound"):
        raise ValueError(f"Unknown graph method: {method}")
    if audit and method not in ("zero", "bound"):
        raise ValueError("Only branch searches produce node histories.")
    links = np.asarray(links, dtype=int)
    rows, columns = weights.shape
    n = columns // 2 - rows
    if n <= 0 or rows % n or columns != 2 * (rows + n):
        raise ValueError("Expected scalar-input state feedback with two source channels.")
    T = rows // n
    if budget < 0:
        raise ValueError("The deployment budget must be nonnegative.")

    # Identical source, destination and deadline give identical availability.
    groups = {}
    for row, col in np.argwhere(weights > 0):
        time, receiver = divmod(int(row), n)
        block, source = divmod(int(col), n)
        prediction = block >= T + 1
        target = block % (T + 1)
        release = max(0, target - q) if prediction else target
        deadline = time - release
        assert deadline >= 0
        group = (source, receiver, deadline)
        groups[group] = groups.get(group, 0.0) + weights[row, col]

    total_mask = (1 << len(links)) - 1

    @lru_cache(maxsize=None)
    def price(installed):
        return sum(int(fee) for e, fee in enumerate(links[:, 3]) if installed & (1 << e))

    @lru_cache(maxsize=None)
    def path_frontier(installed, excluded, source):
        # Table entry: (new cost, delay, ordered edge indices). Carrying a label
        # forward implements an at-most deadline, not an exact-length walk.
        table = [[None] * n for _ in range(T + 1)]
        table[0][source] = (0, 0, ())
        for allowance in range(1, T + 1):
            table[allowance] = table[allowance - 1].copy()
            for edge, (k, i, delay, cost) in enumerate(links):
                if excluded & (1 << edge) or delay > allowance:
                    continue
                prefix = table[allowance - delay][k]
                if prefix is None:
                    continue
                extra = 0 if installed & (1 << edge) else int(cost)
                candidate = (prefix[0] + extra, prefix[1] + int(delay), prefix[2] + (edge,))
                prior = table[allowance][i]
                if prior is None or candidate < prior:
                    table[allowance][i] = candidate
        return table

    def bound(installed, excluded, remaining):
        unavailable = 0.0
        for (source, dest, deadline), weight in groups.items():
            path = path_frontier(installed, excluded, source)[deadline][dest]
            if path is None or path[0] > remaining:
                unavailable += weight
        return unavailable

    @lru_cache(maxsize=None)
    def U(installed):
        # With no additional expenditure, exactly the installed links can carry signals.
        return bound(installed, 0, 0)

    incumbent = 0
    chosen_paths = []
    while True:
        candidates = {}
        if method == "edge":
            # The link baseline uses the same gain per newly installed cost as paths.
            for e, fee in enumerate(links[:, 3]):
                if incumbent & (1 << e) or price(incumbent) + fee > budget:
                    continue
                new_graph = incumbent | (1 << e)
                gain = U(incumbent) - U(new_graph)
                if gain > 0:
                    candidates[(e,)] = (gain / fee, new_graph)
        else:
            for source, dest, deadline in groups:
                path = path_frontier(incumbent, 0, source)[deadline][dest]
                if path is None or path[0] == 0 or price(incumbent) + path[0] > budget:
                    continue
                new_graph = incumbent
                for e in path[2]:
                    new_graph |= 1 << e
                gain = U(incumbent) - U(new_graph)
                if gain > 0:
                    candidates[path[2]] = (gain / path[0], new_graph)
        if not candidates:
            break
        best_path = min(candidates, key=lambda path: (-candidates[path][0], path))
        incumbent = candidates[best_path][1]
        chosen_paths.append(best_path)

    if method in ("edge","path"):
        return incumbent, None

    sequence = count()
    node_bound = bound if method == "bound" else lambda installed, excluded, remaining: 0.0
    initial_bound = node_bound(0, 0, budget)
    queue = [(initial_bound, next(sequence), 0, 0)]
    lower = initial_bound
    expansions = 0
    if audit:
        history = [(lower, U(incumbent), incumbent)]
        explored = [(0, 0, lower)]
    while queue and U(incumbent) > lower:
        expansions += 1
        _, _, installed, excluded = heappop(queue)
        undecided = total_mask & ~(installed | excluded)
        if undecided:
            branch = undecided & -undecided
            for S, X in ((installed | branch, excluded), (installed, excluded | branch)):
                if price(S) > budget:
                    continue
                if U(S) < U(incumbent):
                    incumbent = S
                b = node_bound(S, X, budget - price(S))
                if audit:
                    explored.append((S, X, b))
                if b < U(incumbent):
                    heappush(queue, (b, next(sequence), S, X))
        best = U(incumbent)
        lower = min(best, queue[0][0]) if queue else best
        if audit:
            history.append((lower, best, incumbent))
    if audit:
        return history, explored, tuple(chosen_paths), U, price
    return incumbent, expansions

