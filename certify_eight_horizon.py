"""Enclose the eight-bus optimal cost using rational primal and dual witnesses."""
from fractions import Fraction

import numpy as np
from voltage_horizon import (column_responses,
                             feasible_voltage_inputs, optimize_column)
from verified_horizon_bounds import certify_column

HORIZON = 50
WITNESS_SCALE = 1.0 - 2.0**-36


def directed_decimal(value, places, up=False):
    """Directed rounding of a nonnegative rational, with no floating conversion."""
    scaled = value * 10**places
    integer = -(-scaled.numerator // scaled.denominator) if up else scaled.numerator // scaled.denominator
    whole, part = divmod(integer, 10**places)
    return f"{whole}.{part:0{places}d}"


def exact_squared_norm(values):
    ratios = [float(x).as_integer_ratio() for x in values.ravel() if x != 0.]
    # The largest binary64 denominator is a common multiple of the others.
    denominator = max((d for _, d in ratios), default=1)
    return Fraction(sum((num * (denominator // den))**2 for num, den in ratios),
                    denominator**2)


def certify_eight(a, b, sigma, selected):
    candidates = {(i, j) for i in range(8) for j in range(8) if i != j}
    edges = set(selected)
    if len(edges) != 12 or not edges.issubset(candidates):
        raise ValueError("The five-step ranking must select twelve direct links.")
    lower = Fraction(0)
    upper = Fraction(0)
    max_squared_norm = Fraction(0)
    for j in range(8):
        receivers = sorted(i for i, src in candidates if src == j)
        _, full, _, _ = column_responses(a, b, 22., .35, j, receivers, HORIZON, np.zeros(7))
        lb, _ = certify_column(a, b, sigma[j], j, receivers, full, multipliers=None, cap=None)
        lower += Fraction.from_float(float(lb))

        receivers = sorted(i for i, src in edges if src == j)
        _, control, _, _, multipliers = optimize_column(a, b, 22., .35, j, receivers, HORIZON, 5.)
        # Apply to each remote binary64 coefficient. Local coefficients remain
        # free. The verifier propagates the state response for this witness.
        control = feasible_voltage_inputs(control)
        for row in range(1, control.shape[1]):
            energy = exact_squared_norm(control[:, row, :])
            if energy > 25:
                raise ArithmeticError("The selected binary64 witness violates its group bound.")
            max_squared_norm = max(max_squared_norm, energy)
        _, ub = certify_column(a, b, sigma[j], j, receivers, control, multipliers=multipliers, cap=5)
        upper += Fraction.from_float(float(ub))

    assert 0 < lower <= upper
    # If the verified cost of the selected controller is J, then J <= upper.
    # J-J* <= upper-lower and (J-J*)/J <= 1-lower/upper for lower>0.
    absolute = upper - lower
    percent = 100 * absolute / upper
    return {
        "horizon": HORIZON,
        "budget": 12,
        "model": "Original eight-bus residual-covariance experiment with direct delayed links",
        "selection": "Original Perspective graph selected at horizon 5, controller refitted at horizon 50",
        "selection_horizon": 5,
        "selected_links_source_to_receiver_one_based": sorted([j+1, i+1] for i, j in edges),
        "lower_problem": "All 56 links allowed and all group balls relaxed, retaining the one-period remote delay",
        "upper_witness": "Refit the budget-12 graph, contract every remote binary64 response coefficient by 1-2^(-36), round each product to binary64, propagate states in the plant, and verify every group norm <= 5.",
        "coefficient_scale": WITNESS_SCALE,
        "maximum_group_squared_norm_ceiling": directed_decimal(max_squared_norm, 12, up=True),
        "lower_floor": directed_decimal(lower, 12),
        "upper_ceiling": directed_decimal(upper, 12, up=True),
        "maximum_absolute_loss": directed_decimal(absolute, 12, up=True),
        "maximum_percent_of_selected_cost": directed_decimal(percent, 9, up=True),
        "labels": {
            "lower": directed_decimal(lower, 7),
            "upper": directed_decimal(upper, 7, up=True),
            "gap": directed_decimal(absolute, 6, up=True),
            "percent": directed_decimal(percent, 3, up=True),
        },
    }
