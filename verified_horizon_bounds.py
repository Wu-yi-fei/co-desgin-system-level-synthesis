"""Rational fixed-graph bounds for one independent disturbance source.

The state and input stage weights of the voltage experiment are 22 and 7/20.
Floating-point Riccati outputs are suggestions for primal/dual witnesses only.
The final objective calculations, feasibility tests and weak-duality bound use
Python integers and fractions. All source/receiver indices here are zero-based.
"""
from fractions import Fraction
from math import inf, isqrt, ldexp, nextafter

import numpy as np


Q = 22
R = Fraction(7, 20)
COSTATE_BITS = 56


def _exact_arrays(*arrays):
    """Store binary64 matrices exactly with one power-of-two denominator."""
    bits = max(float(v).as_integer_ratio()[1].bit_length() - 1
               for a in arrays for v in a.flat)

    def integer(v):
        if v == 0:
            return 0
        p, q = float(v).as_integer_ratio()
        return p << (bits - q.bit_length() + 1)

    return bits, [np.frompyfunc(integer, 1, 1)(a) for a in arrays]


def _square_sum(matrix):
    return sum((matrix * matrix).flat)


def _primal(a_int, b_int, model_bits, source, u, cap):
    """Evaluate a feasible dyadic input and its exact plant state responses."""
    ubits, (u_int,) = _exact_arrays(u)
    horizon, channels, _ = u_int.shape
    scale = 1 << ubits
    if cap is not None:
        radius = int(cap * scale)
        for k in range(1, channels):
            block = u_int[:, k, :]
            energy = _square_sum(block)
            if energy <= radius * radius:
                continue
            # Use an integer ceiling on the Euclidean norm, then truncate
            # every scaled magnitude toward zero. This proves feasibility.
            divisor = isqrt(energy - 1) + 1
            u_int[:, k, :] = np.sign(block) * (abs(block) * radius // divisor)
            if _square_sum(u_int[:, k, :]) > radius * radius:
                raise ArithmeticError("Failed to enforce a response group norm.")

    n = len(a_int)
    state = np.zeros((n, 1), dtype=object)
    state[source, 0] = scale
    state_energy = scale * scale
    # At stage t, state contains X[t,:,0:t+1] times 2**(ubits+t*model_bits).
    for t in range(horizon):
        new = np.empty((n, t + 2), dtype=object)
        new[:, :t + 1] = a_int @ state + (b_int @ u_int[t, :, :t + 1]) * (1 << (t * model_bits))
        new[:, t + 1] = 0
        new[source, t + 1] = 1 << (ubits + (t + 1) * model_bits)
        state_energy = (state_energy << (2 * model_bits)) + _square_sum(new)
        state = new
    state_norm = Fraction(state_energy, 1 << (2 * (ubits + horizon * model_bits)))
    input_norm = Fraction(_square_sum(u_int), scale * scale)
    return Q * state_norm + R * input_norm


def _costates(a, b, source, u):
    """Choose costate witnesses. Their accuracy affects tightness only."""
    horizon, _, _ = u.shape
    n = len(a)
    x = np.zeros((horizon + 1, n, horizon + 1))
    for t in range(horizon):
        x[t, source, t] = 1.
        x[t + 1, :, :t + 1] = a @ x[t, :, :t + 1] + b @ u[t, :, :t + 1]
    x[horizon, source, horizon] = 1.
    y = 2 * Q * x
    for t in range(horizon - 1, -1, -1):
        y[t, :, :t + 1] += a.T @ y[t + 1, :, :t + 1]
    # Every subsequent calculation uses these integer witnesses, not the
    # floating-point adjoint equation as an equality.
    return np.frompyfunc(lambda v: round(ldexp(float(v), COSTATE_BITS)), 1, 1)(y)


def _dual(a_int, b_int, model_bits, source, y, nu, cap):
    """Evaluate the Lagrangian infimum, minimizing each state/input coordinate.

    Insert y'(Ax+Bu-x_next) and the initial condition for each disturbance
    impulse, and nu*(||U_edge||^2-cap^2) for each remote channel. For a
    coordinate with linear coefficient d and positive weight w, the infimum
    of w*v^2+d*v is -d^2/(4*w). At t=s only the source input is free.
    """
    horizon = len(y) - 1
    linear = state_energy = 0
    input_energy = [0] * b_int.shape[1]
    for t in range(horizon + 1):
        current = y[t, :, :t + 1]
        linear += current[source, t]
        state_term = -current * (1 << model_bits)
        if t < horizon:
            nxt = y[t + 1, :, :t + 1]
            state_term += a_int.T @ nxt
            bu = b_int.T @ nxt
            for k, row in enumerate(bu):
                input_energy[k] += _square_sum(row if k == 0 else row[:t])
        state_energy += _square_sum(state_term)
    square_denominator = 1 << (2 * (COSTATE_BITS + model_bits))
    lower = Fraction(linear, 1 << COSTATE_BITS) - Fraction(state_energy, 4 * Q * square_denominator)
    for energy, multiplier in zip(input_energy, [Fraction(0), *nu]):
        lower -= Fraction(energy, 4 * square_denominator) / (R + multiplier)
    if cap is not None:
        lower -= cap**2 * sum(nu)
    return lower


def _outward(value, upward):
    result = float(value)
    if upward and Fraction(result) < value:
        return nextafter(result, inf)
    if not upward and Fraction(result) > value:
        return nextafter(result, -inf)
    return result


def certify_column(a, b, sigma, source, receivers, controls, multipliers=None, cap=5):
    """Return outward-rounded lower/upper cost bounds for one source column.

    sigma is the standard deviation of this source. controls has dimensions
    (time, actuator, disturbance arrival time); actuator order is source then
    receivers. Multipliers refer to the unit-variance column problem. Setting
    cap=None gives the unbounded input problem and requires zero multipliers.
    """
    a, b, u = (np.asarray(v, dtype=np.float64) for v in (a, b, controls))
    receivers = list(receivers)
    channels = [source, *receivers]
    if (a.ndim != 2 or a.shape[0] != a.shape[1] or b.shape != a.shape or
            len(set(channels)) != len(channels) or
            any(index < 0 or index >= len(a) for index in channels) or
            u.ndim != 3 or u.shape[0] != u.shape[2] or u.shape[1] != len(channels)):
        raise ValueError("Inconsistent plant/control dimensions or receiver indices.")
    horizon = len(u)
    for t in range(horizon):
        if np.any(u[t, :, t + 1:]) or np.any(u[t, 1:, t]):
            raise ValueError("The witness violates the direct-link time mask.")
    b = b[:, channels]
    variance = Fraction(float(sigma))**2
    cap = None if cap is None else Fraction(cap)
    nu = [Fraction(float(v)) for v in multipliers] if multipliers is not None else [Fraction(0)] * len(receivers)
    if (len(nu) != len(receivers) or any(v < 0 for v in nu) or variance <= 0 or
            (cap is None and any(nu)) or (cap is not None and cap < 0)):
        raise ValueError("Invalid multipliers, disturbance variance, or group bound.")
    bits, (a_int, b_int) = _exact_arrays(a, b)
    y = _costates(a, b, source, u)
    lower = variance * _dual(a_int, b_int, bits, source, y, nu, cap)
    upper = variance * _primal(a_int, b_int, bits, source, u, cap)
    if lower > upper:
        raise ArithmeticError("Inconsistent rational bounds.")
    return _outward(lower, False), _outward(upper, True)
