"""Reproduce §5.3 and the supplementary voltage topology from the feeder parameters.

Run python run_voltage.py. The numerical run uses CVXPY/ECOS, NumPy, SciPy,
and Matplotlib. Generated reports and figures go in output/.
"""
import argparse
import json
from pathlib import Path

from contextlib import nullcontext

try:
    from threadpoolctl import threadpool_limits
except ImportError:
    threadpool_limits = None

from certify_eight_horizon import certify_eight
from certify_five_horizon import certify_five
from plot_section53 import plot_results, plot_topology
from voltage_horizon import simulate_voltage
from voltage_model import feeder_model, rank_voltage_links


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "output")
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    with (threadpool_limits(limits=1) if threadpool_limits else nullcontext()):
        a, b, sigma, parent = feeder_model(8)
        selected, scores = rank_voltage_links(a, b, sigma)
        five = certify_five()
        eight = certify_eight(a, b, sigma, selected)
        voltage = simulate_voltage(a, b, sigma, selected)
    ranking = [{"receiver": i+1, "source": j+1, "z": score, "installed": (i, j) in selected}
               for (i, j), score in sorted(scores.items(), key=lambda item: -item[1])]
    reports = {"voltage_selection": ranking, "five_horizon50": five,
               "eight_horizon50": eight, "voltage_horizon50": voltage}
    for name, report in reports.items():
        (out/f"{name}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    plot_results(five, eight, voltage, out)
    plot_topology(parent, selected, out)
    print("Five-bus optimal links (source -> receiver):",
          [(j+1, i+1) for i, j in five["unique_optimal_graph"]])
    print("Minimum verified opposite-decision margin:", five["minimum_opposite_branch_margin_lower"])
    print("Eight-bus optimal cost interval:", eight["lower_floor"], eight["upper_ceiling"])
    print("Maximum gap as percentage of selected controller cost:", eight["labels"]["percent"])


if __name__ == "__main__":
    main()
