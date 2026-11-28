"""Budget and control-loss curves from the 32 archived fixed-graph SLS solves."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np


DEFAULT_ARCHIVE = Path(__file__).resolve().parent / "output" / "theorem.npz"


@dataclass
class BoundsData:
    case: str
    graphs: np.ndarray
    links: np.ndarray
    deployment: np.ndarray
    availability: np.ndarray
    weights: np.ndarray
    mu: float
    gamma: float
    full_value: float
    kappa: int
    graph_loss: np.ndarray
    graph_lower: np.ndarray
    graph_upper: np.ndarray
    graph_truncated: np.ndarray
    budgets: np.ndarray
    feasible_count: np.ndarray
    optimal_id: np.ndarray
    selected_id: np.ndarray
    optimum: np.ndarray
    selected_loss: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    truncated: np.ndarray


def full_graph_weights(D, B, Q, R, sigma, response, multipliers):
    """Weights for the routing objective and the control-gap comparison factor."""
    G = np.linalg.solve(D, B)
    sigma_min, sigma_max = np.linalg.eigvalsh(sigma)[[0, -1]]
    mu = float(sigma_min * np.linalg.eigvalsh(R)[0])
    curvature = sigma_max * np.linalg.eigvalsh(R + G.T @ Q @ G)[-1]
    weights = (curvature + 2 * multipliers) * response**2
    gamma = float((curvature + 2 * multipliers).max() / mu)
    return G, mu, weights, gamma


def load_bounds(archive=None, case="q1_active"):
    """Compute the theorem bounds. All costs returned except full_value are gaps.

    Graph ID is the bit mask in the archive's candidate-link order. Equal
    objectives are resolved first by installation cost, then by graph ID.
    """
    with np.load(DEFAULT_ARCHIVE if archive is None else archive, allow_pickle=False) as d:
        graphs, links, deployment = d["graphs"], d["links"], d["graph_costs"]
        availability = d[case + "_availability"]
        responses, multipliers = d[case + "_U"], d[case + "_nu"]
        values, truncated_values = d[case + "_objectives"], d[case + "_truncated_objectives"]
        D, B, Q, R, sigma = (d[name] for name in ("D", "B_lift", "Q", "R", "Sigma"))

    ids = np.arange(len(graphs))
    assert np.array_equal(graphs @ (1 << np.arange(len(links))), ids)
    assert np.array_equal(graphs @ links[:, 3], deployment)
    assert len(ids) == 1 << len(links)
    full = len(ids) - 1
    G, mu, weights, gamma = full_graph_weights(D, B, Q, R, sigma, responses[full], multipliers[full])
    coefficient_squares = responses[full]**2
    missing = ~availability
    graph_lower = mu * (missing * coefficient_squares).sum(axis=(1, 2))
    graph_upper = (missing * weights).sum(axis=(1, 2))
    full_value = float(values[full])
    graph_loss = values - full_value
    graph_truncated = truncated_values - full_value

    # Re-evaluate the archived controller costs using x = X0 + G U.
    D_inv = np.linalg.solve(D, np.eye(len(D)))
    X0 = np.hstack((D_inv, np.zeros_like(D_inv)))
    for U, archived in ((responses, values), (availability * responses[full], truncated_values)):
        X = X0 + G @ U
        quadratic = X.transpose(0, 2, 1) @ Q @ X + U.transpose(0, 2, 1) @ R @ U
        evaluated = np.trace(quadratic @ sigma, axis1=1, axis2=2)
        np.testing.assert_allclose(evaluated, archived, atol=1e-9, rtol=1e-12)

    # These are numerical checks against the archived solver tolerance.
    verification_tol = 2e-6
    assert np.all(graph_lower <= graph_loss + verification_tol)
    assert np.all(graph_loss <= graph_truncated + verification_tol)
    assert np.all(graph_truncated <= graph_upper + verification_tol)
    support = np.abs(responses[full]) > 1e-6
    implements_full = np.all(availability | ~support, axis=(1, 2))
    kappa = int(deployment[implements_full].min())
    same_mask = np.all(availability == availability[full], axis=(1, 2))
    assert kappa == deployment[same_mask].min()
    budgets = np.arange(deployment.max() + 1)
    feasible = [ids[deployment <= c] for c in budgets]

    def minimizing_ids(objective):
        return np.array([pool[np.lexsort((pool, deployment[pool], objective[pool]))[0]] for pool in feasible])

    optimal_id, selected_id = minimizing_ids(graph_loss), minimizing_ids(graph_upper)
    optimum, selected_loss = graph_loss[optimal_id], graph_loss[selected_id]
    lower = np.array([graph_lower[pool].min() for pool in feasible])
    upper = graph_upper[selected_id]
    truncated = np.array([graph_truncated[pool].min() for pool in feasible])
    assert np.all(lower <= optimum + verification_tol)
    assert np.all(optimum <= selected_loss + verification_tol)
    assert np.all(selected_loss <= upper + verification_tol)
    assert np.array_equal(np.abs(optimum) <= verification_tol, budgets >= kappa)

    return BoundsData(
        case=case, graphs=graphs, links=links, deployment=deployment,
        availability=availability, weights=weights, mu=mu, gamma=gamma,
        full_value=full_value, kappa=kappa, graph_loss=graph_loss,
        graph_lower=graph_lower, graph_upper=graph_upper, graph_truncated=graph_truncated,
        budgets=budgets, feasible_count=np.array([len(pool) for pool in feasible]),
        optimal_id=optimal_id, selected_id=selected_id, optimum=optimum,
        selected_loss=selected_loss, lower=lower, upper=upper, truncated=truncated,
    )
