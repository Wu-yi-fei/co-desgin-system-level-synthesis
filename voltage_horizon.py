"""Fixed-graph response synthesis and the 400-trajectory voltage simulation."""
import numpy as np
from scipy.optimize import minimize, least_squares

DRAWS, SEED = 400, 8

def column_responses(a, b, q, r, source, receivers, horizon, multipliers):
    n = len(a)
    actuators = [source, *receivers]
    inputs = b[:, actuators]
    penalty = np.diag(np.r_[r, r + multipliers])
    stage = q * np.eye(n)
    p = stage.copy()
    local_b = b[:, source]
    delayed_gain = []
    current_gain = []
    for _ in range(horizon):
        # Only the local actuator can use a newly measured disturbance.
        local = -(local_b @ p @ a[:, source]) / (r + local_b @ p @ local_b)
        gain = -np.linalg.solve(penalty + inputs.T @ p @ inputs, inputs.T @ p @ a)
        current_gain.append(local)
        delayed_gain.append(gain)
        closed = a + inputs @ gain
        p = stage + closed.T @ p @ closed + gain.T @ penalty @ gain

    # X[t, :, s] and U[t, :, s] are responses to source j at time s.
    states = np.zeros((horizon + 1, n, horizon + 1))
    controls = np.zeros((horizon, len(actuators), horizon))
    for t in range(horizon):
        states[t, source, t] = 1.
        controls[t, 0, t] = current_gain[horizon - 1 - t]
        controls[t, :, :t] = delayed_gain[horizon - 1 - t] @ states[t, :, :t]
        states[t + 1, :, :t + 1] = (
            a @ states[t, :, :t + 1] + inputs @ controls[t, :, :t + 1])
    states[horizon, source, horizon] = 1.
    energy = np.sum(controls[:, 1:, :] ** 2, axis=(0, 2))
    cost = q * np.sum(states**2) + r * np.sum(controls**2)
    return states, controls, energy, cost


def optimize_column(a, b, q, r, source, receivers, horizon, cap):
    def evaluate(mult):
        return column_responses(a, b, q, r, source, receivers, horizon, mult)

    def dual(mult):
        _, _, energy, cost = evaluate(mult)
        slack = cap**2 - energy
        return -cost + mult @ slack, slack

    multipliers = np.zeros(len(receivers))
    _, _, energy, _ = evaluate(multipliers)
    if np.any(energy > cap**2):
        solution = minimize(dual, multipliers, jac=True, method="L-BFGS-B",
                            bounds=[(0., None)] * len(receivers),
                            options={"ftol": 1e-15, "gtol": 1e-10, "maxiter": 500})
        if not solution.success:
            raise RuntimeError(solution.message)
        multipliers = solution.x
        active = multipliers > 1e-8
        # Restore the active squared norm equations to near machine precision.
        def active_slack(values):
            mult = np.zeros(len(receivers))
            mult[active] = values
            return evaluate(mult)[2][active] - cap**2
        if active.any():
            roots = least_squares(active_slack, multipliers[active], bounds=(0, np.inf),
                                  ftol=1e-13, gtol=1e-13, xtol=1e-13)
            if not roots.success:
                raise RuntimeError(roots.message)
            multipliers = np.zeros(len(receivers))
            multipliers[active] = roots.x
    states, controls, energy, cost = evaluate(multipliers)
    if np.max(energy - cap**2, initial=0.) > 1e-8:
        raise ArithmeticError("A response group violates the squared norm limit.")
    if np.max(np.abs(multipliers * (energy - cap**2)), initial=0.) > 1e-8:
        raise ArithmeticError("A response group fails complementarity.")
    return states, controls, energy, cost, multipliers


def feasible_voltage_inputs(controls):
    """Retain the local coefficients and leave strict slack in every remote ball."""
    witness = controls.copy()
    witness[:, 1:, :] *= 1.0 - 2.0**-36
    return witness


def run_graph(a, b, sigma, q, r, edges, cap, noise, certify_inputs=False):
    draws, times, n = noise.shape
    horizon = times - 1
    physical_states = np.zeros((draws, times, n))
    physical_inputs = np.zeros((draws, horizon, n))
    optimum = max_norm = kkt = 0.
    active_count = 0
    for j in range(n):
        receivers = sorted(i for i, src in edges if src == j)
        states, inputs, energy, unit_cost, multipliers = optimize_column(
            a, b, q, r, j, receivers, horizon, cap)
        if certify_inputs and receivers:
            # Use the same feasible binary64 input coefficients as the cost witness.
            inputs = feasible_voltage_inputs(inputs)
            actuators = [j, *receivers]
            for t in range(horizon):
                states[t + 1, :, :t + 1] = (
                    a @ states[t, :, :t + 1] + b[:, actuators] @ inputs[t, :, :t + 1])
            energy = np.sum(inputs[:, 1:, :]**2, axis=(0, 2))
            unit_cost = q * np.sum(states**2) + r * np.sum(inputs**2)
        physical_states += np.einsum("ds,tis->dti", noise[:, :, j], states, optimize=True)
        actions = np.einsum("ds,tis->dti", noise[:, :horizon, j], inputs, optimize=True)
        physical_inputs[:, :, [j, *receivers]] += actions
        # Check stationarity independently using the plant adjoint on all
        # free direct-link response entries. Only local entries may use t=s.
        adjoint = 2*q*states[-1]
        actuators = [j, *receivers]
        weights = r + np.r_[0., multipliers]
        for t in reversed(range(horizon)):
            gradient = (2*weights[:, None]*inputs[t, :, :t+1]
                        + b[:, actuators].T @ adjoint[:, :t+1])
            kkt = max(kkt, abs(float(gradient[0, t])),
                      np.max(np.abs(gradient[:, :t]), initial=0.))
            adjoint = 2*q*states[t] + a.T @ adjoint
        optimum += sigma[j]**2 * unit_cost
        max_norm = max(max_norm, np.sqrt(np.max(energy, initial=0.)))
        active_count += int(np.sum(multipliers > 1e-8))
    residual = np.max(np.abs(physical_states[:, 1:] - (
        physical_states[:, :-1] @ a.T + physical_inputs @ b.T + noise[:, 1:])))
    if residual > 1e-12 or kkt > 1e-9:
        raise ArithmeticError(f"Plant residual {residual:g}, stationarity residual {kkt:g}")
    maxima = np.max(np.abs(physical_states), axis=2)
    return {"p90_percent": (100*np.quantile(maxima, .9, axis=0)).tolist(),
            "link_count": len(edges), "expected_cost": optimum,
            "maximum_remote_group_norm": max_norm, "active_remote_group_bounds": active_count,
            "maximum_stationarity_residual_unit_variance": kkt,
            "maximum_sample_plant_residual": float(residual)}


def simulate_voltage(a, b, sigma, selected):
    n = len(a)
    candidates = [(i, j) for i in range(n) for j in range(n) if i != j]
    graphs = {"Local": [], "Perspective": selected, "Full": candidates}
    rng = np.random.default_rng(SEED)
    original_noise = rng.normal(size=(DRAWS, 6, len(a))) * sigma
    noise = np.concatenate([original_noise, rng.normal(size=(DRAWS, 45, len(a))) * sigma], axis=1)
    curves = {
        name: run_graph(a, b, sigma, 22., .35, edges, 5, noise, certify_inputs=True)
        for name, edges in graphs.items()
    }
    return {"horizon": 50, "selection_horizon": 5, "draws": DRAWS, "seed": SEED,
            "statistic": "90th percentile of 100*max_i(abs(x_i,t)) across common trajectories",
            "curves": curves}
