"""Write Table 1(a), then benchmark the two Table 1(b) networks."""
import argparse
import csv
from functools import partialmethod
import json
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
from time import perf_counter_ns
from unittest.mock import patch

# Set limits before importing numerical libraries. Clarabel also gets an explicit
# one-thread solver option when invoking the unchanged original SLS routine.
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
             "MKL_NUM_THREADS", "RAYON_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"

import clarabel
import cvxpy
import numpy as np

import theorem as experiment
from benchmark_table_search import select_graph
from figure_bounds_data import DEFAULT_ARCHIVE, full_graph_weights, load_bounds


METHODS = ("edge", "path", "zero", "bound")
Q, CAP, BUDGET = 1, 0.1, 4
HERE = Path(__file__).resolve().parent


def write_cost_table(archive, output):
    """Reproduce Table 1(a) from the exhaustive graph solves."""
    if not archive.is_file():
        experiment.run(archive.parent)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["q", "M_g", "V_full", "optimal_graph_cost", "J_star",
                         "selected_graph_cost", "V_selected", "V_selected_minus_J_star"])
        for q in (0, 1):
            for cap, label in ((2, "loose"), (0.1, "active")):
                data = load_bounds(archive, case=f"q{q}_{label}")
                optimum = data.optimal_id[BUDGET]
                selected = data.selected_id[BUDGET]
                writer.writerow([
                    q, cap, data.full_value, data.deployment[optimum],
                    data.full_value + data.graph_loss[optimum], data.deployment[selected],
                    data.full_value + data.graph_loss[selected],
                    data.graph_loss[selected] - data.graph_loss[optimum],
                ])


def model_for(experiment, edges):
    model = experiment.model()
    if edges == 6:
        # Only 2 -> 1 is missing from the complete three-node directed graph.
        model.links = np.vstack([model.links, [1, 0, 1, 2]])
    assert len(model.links) == edges
    return model


def mask_for(experiment, model, graph_id):
    installed = (graph_id >> np.arange(len(model.links))) & 1
    return experiment.mask(model, experiment.reachability(model, installed), Q)


def fit(experiment, model, available):
    response, dual, diagnostics = experiment.solve(model, available, CAP)
    assert diagnostics["stationarity"] < 1e-5 and diagnostics["complementarity"] < 1e-5
    return response, dual


def full_weights(experiment, model):
    response, dual = fit(experiment, model, mask_for(experiment, model, (1 << len(model.links)) - 1))
    return full_graph_weights(model.D, model.B_lift, model.Q, model.R,
                              model.Sigma, response, dual)[2]


def benchmark_once(experiment, edge_count, method):
    start = perf_counter_ns()
    model = model_for(experiment, edge_count)
    weights = full_weights(experiment, model)
    search_start = perf_counter_ns()
    graph, nodes = select_graph(method=method, links=model.links, weights=weights,
                                q=Q, budget=BUDGET)
    search_end = perf_counter_ns()
    mask = mask_for(experiment, model, graph)
    response, _ = fit(experiment, model, mask)
    value = experiment.cost(model, response)
    end = perf_counter_ns()
    return {"graph_id": int(graph), "popped_nodes": nodes, "sls_solves": 2,
            "V": value, "U": float(weights[~mask].sum()),
            "total_ms": (end-start)/1e6, "search_ms": (search_end-search_start)/1e6}


def enumerate_reference(experiment, edge_count):
    model = model_for(experiment, edge_count)
    weights = full_weights(experiment, model)
    available = {}
    for graph in range(1 << edge_count):
        installed = (graph >> np.arange(edge_count)) & 1
        price = int(installed @ model.links[:, 3])
        if price > BUDGET:
            continue
        mask = mask_for(experiment, model, graph)
        response, _ = fit(experiment, model, mask)
        available[graph] = {"price": price, "V": experiment.cost(model, response),
                            "U": float(weights[~mask].sum())}
    return available


def cpu_name():
    if platform.system() == "Darwin":
        info = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                              check=False, capture_output=True, text=True)
        if info.returncode == 0 and info.stdout.strip():
            return info.stdout.strip()
    return platform.processor() or platform.machine()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=9)
    parser.add_argument("--out", type=Path, default=HERE/"output/table52_benchmark.json")
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("--repetitions must be positive")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_cost_table(DEFAULT_ARCHIVE, args.out.parent / "table52a.csv")
    records = {}
    rng = np.random.default_rng(2026)
    settings = {"q": Q, "M": CAP, "C": BUDGET,
                "repetitions": args.repetitions, "warmups": 1, "threads": 1,
                "cpu": cpu_name(), "system": platform.system(), "machine": platform.machine(),
                "python": platform.python_version(), "cvxpy": cvxpy.__version__,
                "clarabel": clarabel.__version__, "numpy": np.__version__,
                "model": "Original three-node, four-period system; the sixth link is 2->1 (delay 1, cost 2).",
                "time_scope": "Model construction, full SLS solve and weights, graph selection, final SLS refit and objective. Separate process setup, reference enumeration and verification excluded."}
    # Limit the original experiment's CVXPY/Clarabel call to a single solver
    # thread. Its model, solver, tolerances and all other options stay identical.
    one_thread = partialmethod(cvxpy.Problem.solve, max_threads=1)
    with patch.object(cvxpy.Problem, "solve", one_thread):
        for edge_count in (5, 6):
            samples = {method: [] for method in METHODS}
            for method in METHODS:
                benchmark_once(experiment, edge_count, method)
            for _ in range(args.repetitions):
                for method in rng.permutation(METHODS):
                    samples[method].append(benchmark_once(experiment, edge_count, method))

            reference = enumerate_reference(experiment, edge_count)
            min_u = min(row["U"] for row in reference.values())
            min_v = min(row["V"] for row in reference.values())
            summary = {"feasible_graphs": len(reference), "min_U": min_u, "J_star": min_v,
                       "methods": {}}
            for method, results in samples.items():
                initial = results[0]
                graph = initial["graph_id"]
                assert all(x["graph_id"] == graph and x["popped_nodes"] == initial["popped_nodes"]
                           for x in results)
                assert np.allclose([x["V"] for x in results],reference[graph]["V"],rtol=0,atol=1e-8)
                assert np.allclose([x["U"] for x in results],reference[graph]["U"],rtol=0,atol=1e-9)
                if method in ("zero", "bound"):
                    assert abs(reference[graph]["U"] - min_u) < 1e-9
                wall = [x["total_ms"] for x in results]
                search = [x["search_ms"] for x in results]
                summary["methods"][method] = dict(graph_id=graph, price=reference[graph]["price"],
                    V=initial["V"],U=initial["U"], sls_solves=initial["sls_solves"],
                    popped_nodes=initial["popped_nodes"], median_total_ms=median(wall),
                    median_search_ms=median(search), total_ms=wall, search_ms=search)
            records[str(edge_count)] = summary
    args.out.write_text(json.dumps({"settings": settings,"cases": records},indent=2)+"\n",
                        encoding="utf-8")
    with (args.out.parent / "table52b.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["candidate_links", "method", "sls_solves", "V_selected",
                         "popped_nodes", "median_total_ms"])
        for edge_count, case in records.items():
            for method, result in case["methods"].items():
                writer.writerow([edge_count, method, result["sls_solves"], result["V"],
                                 result["popped_nodes"], result["median_total_ms"]])
    for key,case in records.items():
        print(key,"links, J* =",round(case["J_star"],8))
        for method,m in case["methods"].items():
            print(f"{method:>5s} z={m['graph_id']:2d}  U={m['U']:.6f}  V={m['V']:.6f} "
                  f"nodes={m['popped_nodes']}  total={m['median_total_ms']:.2f} ms")


if __name__ == "__main__":
    main()
