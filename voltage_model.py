"""Synthetic voltage feeders and the five-step perspective link ranking (§5.3).

Edges are (receiver, source), with zero-based bus indices. The voltage study
uses observed disturbances with diagonal covariance and no prediction input.
"""
import numpy as np
import cvxpy as cp


def feeder_model(n):
    if n == 5:
        parent = np.arange(-1, 4)
        reactance = np.linspace(0.018, 0.032, n)
        sigma = np.array([.014, .017, .015, .020, .018])
    elif n == 8:
        parent = np.array([-1, 0, 0, 1, 1, 2, 2, 5])
        reactance = np.array([.020, .024, .018, .030, .022, .027, .025, .031])
        sigma = np.array([.009, .011, .010, .013, .012, .010, .011, .014])
    else:
        raise ValueError("The voltage experiments use five or eight buses.")

    paths = []
    adjacency = np.zeros((n, n))
    for bus, par in enumerate(parent):
        if par >= 0:
            adjacency[bus, par] = adjacency[par, bus] = 1
        path = set()
        node = bus
        while node >= 0:
            path.add(node)
            node = int(parent[node])
        paths.append(path)
    sensitivity = np.array([[2.0 * sum(reactance[k] for k in (p & q))
                             for q in paths] for p in paths])
    sensitivity /= np.linalg.norm(sensitivity, 2)
    degree = adjacency.sum(axis=1)
    coupling = adjacency / np.sqrt(np.outer(degree, degree))
    a = .80 * np.eye(n) + .035 * coupling
    b = -.31 * sensitivity
    return a, b, sigma, parent


def rank_voltage_links(a, b, sigma, horizon=5, budget=12, cap=5):
    """Solve the perspective relaxation; keep the largest link variables."""
    n = len(a)
    edges = [(i, j) for i in range(n) for j in range(n) if i != j]
    u = {(t, s): cp.Variable((n, n)) for t in range(horizon) for s in range(t + 1)}
    x = {}
    for s in range(horizon + 1):
        x[s, s] = np.eye(n)
        for t in range(s, horizon):
            x[t + 1, s] = a @ x[t, s] + b @ u[t, s]
    state_cost = sum(22 * cp.sum_squares(block @ np.diag(sigma)) for block in x.values())
    constraints = [u[t, t][i, j] == 0 for t in range(horizon) for i, j in edges]
    local_cost = 0
    for i in range(n):
        local = [sigma[i] * u[t, s][i, i] for t in range(horizon) for s in range(t + 1)]
        local_cost += .35 * cp.sum_squares(cp.hstack(local))
    link_values = {}
    remote_cost = 0
    for i, j in edges:
        block = cp.hstack([u[t, s][i, j] for t in range(horizon) for s in range(t)])
        z = cp.Variable(nonneg=True)
        tau = cp.Variable(nonneg=True)
        weighted = np.sqrt(.35) * sigma[j] * block
        constraints.extend([z <= 1, cp.norm(block, 2) <= cap * z,
                            cp.SOC(tau + z, cp.hstack([2 * weighted, tau - z]))])
        link_values[i, j] = z
        remote_cost += tau
    constraints.append(cp.sum(cp.hstack(list(link_values.values()))) <= budget)
    problem = cp.Problem(cp.Minimize(state_cost + local_cost + remote_cost), constraints)
    problem.solve(solver=cp.ECOS, abstol=1e-9, reltol=1e-9, feastol=1e-9, max_iters=2000)
    if problem.status not in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}:
        raise ArithmeticError(f"Voltage link selection failed: {problem.status}")
    scores = {edge: float(z.value) for edge, z in link_values.items()}
    if not all(np.isfinite(list(scores.values()))):
        raise ArithmeticError("Nonfinite voltage link score.")
    order = sorted(edges, key=lambda edge: (-scores[edge], *edge))
    return order[:budget], scores
