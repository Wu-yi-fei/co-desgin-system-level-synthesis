"""Reproduce Section 5.1 (four-node relay network) and Figure experiments_1.

Run python plot_shared_routes.py. Results are written to output/ beside this file.
"""
from fractions import Fraction
from functools import lru_cache
from itertools import combinations
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch
import numpy as np

OUTPUT = Path(__file__).resolve().parent / "output"
# Each row gives the source, receiver, delay, and installation cost.
EDGES = ((1, 2, 1, 1), (2, 3, 1, 1), (2, 4, 1, 1), (1, 3, 1, 2), (1, 4, 1, 2))
RELAY_TREE = frozenset((0, 1, 2))
START, TERMINAL = 2, 10
HORIZON = TERMINAL - START
DECAY, COUPLING, EFFORT = Fraction(4, 5), Fraction(2, 5), Fraction(1, 10)
BUDGET = 3
MAX_BUDGET, BUDGET_STEP = Fraction(16, 5), Fraction(1, 10)
INK, BLUE, COPPER = "#171717", "#245F87", "#AC532E"
GRID, PALE = "#DFE4E7", "#CDD4D8"
CURVE_WIDTH = .95
SERIES = [(BLUE, "o", "-"), ("#69AADB", "s", "--"), ("#007963", "^", "-.")]


@lru_cache(maxsize=None)
def receiver_response(arrival):
    """Solve the scalar problem in Appendix E.1 exactly; HORIZON means no input."""
    # P*x^2 + 2*f*x + constant is the cost to go for unit source amplitude.
    P, f = Fraction(1), Fraction(0)
    policy = []
    for k in reversed(range(HORIZON)):
        offset = P * COUPLING * DECAY**k + f
        if k >= arrival:
            policy.append((-P * DECAY / (EFFORT + P), -offset / (EFFORT + P)))
            scale = EFFORT / (EFFORT + P)
        else:
            policy.append((0, 0))
            scale = 1
        P, f = 1 + scale * P * DECAY**2, scale * DECAY * offset

    states, inputs = [Fraction(0)], []
    for k, (gain, offset) in enumerate(reversed(policy)):
        inputs.append(gain * states[-1] + offset)
        states.append(DECAY * states[-1] + COUPLING * DECAY**k + inputs[-1])
    return states, inputs


def deployment_cost(graph):
    return sum(EDGES[e][3] for e in graph)


def receiver_delays(graph):
    # Bellman-Ford, capped at the horizon: a later signal cannot change an input.
    dist = {i: HORIZON for i in range(1, 5)}
    dist[1] = 0
    for _ in range(3):
        for e in graph:
            j, i, delay, _ = EDGES[e]
            dist[i] = min(dist[i], dist[j] + delay)
    return [dist[i] for i in (3, 4)]


def graph_response(graph, q):
    """Compute variance of each input and both receivers' expected stage costs."""
    total_stages = [Fraction(0)] * (HORIZON + 1)
    input_variances = []
    for delay in receiver_delays(graph):
        # A disconnected receiver cannot receive a prediction at any release time.
        predicted_delay = HORIZON if delay == HORIZON else max(0, delay - q)
        x_err, u_err = receiver_response(delay)
        x_pred, u_pred = receiver_response(predicted_delay)
        # In (xi,p) coordinates the gains are g_err and g_pred - g_err.
        assert all(abs(ue) <= 2 and abs(up - ue) <= 2 for ue, up in zip(u_err, u_pred))
        u2 = [(3 * up**2 + ue**2) / 4 for ue, up in zip(u_err, u_pred)]
        x2 = [(3 * xp**2 + xe**2) / 4 for xe, xp in zip(x_err, x_pred)]
        for k, (state_variance, input_variance) in enumerate(zip(x2, u2 + [0])):
            total_stages[k] += state_variance + EFFORT * input_variance
        input_variances.append(u2)
    return total_stages, input_variances


def read_results():
    graphs = [frozenset(edges) for n in range(len(EDGES) + 1)
              for edges in combinations(range(len(EDGES)), n) if deployment_cost(edges) <= BUDGET]
    fees = {z: deployment_cost(z) for z in graphs}
    costs = {z: sum(graph_response(z, 0)[0]) for z in graphs}
    assert len(graphs) == 16
    curves = []
    row_values = []
    for q in range(3):
        values = {z: sum(graph_response(z, q)[0]) for z in graphs}
        assert [z for z in graphs if values[z] == min(values.values())] == [RELAY_TREE]
        stages, variances = graph_response(RELAY_TREE, q)
        assert variances[0] == variances[1]
        first = START + next(k for k, value in enumerate(variances[0]) if value)
        assert first == 4 - q
        actions = [0] * START + variances[0]
        cumulative = np.cumsum(np.array([0] * START + stages, dtype=float))
        curves.append((q, np.arange(len(actions)), np.sqrt(np.array(actions, dtype=float)),
                       first, np.arange(len(cumulative)), cumulative))
        row_values.append({"q": q, "first_nonzero_input": first, "control_cost": str(sum(stages))})

    prefixes = [frozenset(range(k)) for k in range(4)]
    budgets, relay, greedy = [], [], []
    for tick in range(MAX_BUDGET // BUDGET_STEP + 1):
        C = tick * BUDGET_STEP
        budgets.append(float(C))
        prefix = max((z for z in prefixes if fees[z] <= C), key=len)
        relay.append(float(costs[prefix]))
        z = frozenset()
        while True:
            choices = [g for g in costs if z < g and len(g) == len(z) + 1
                       and fees[g] <= C and costs[g] < costs[z]]
            if not choices:
                break
            z = min(choices, key=lambda g: (costs[g], fees[g], sorted(g)))
        greedy.append(float(costs[z]))
    assert z == frozenset((3,))
    records = {"terminal_state_time": TERMINAL, "budget": BUDGET,
               "edges_source_receiver_latency_cost": EDGES, "edge_indices_start_at": 0,
               "graphs_without_predictions": [
                   {"edges": sorted(z), "installation_cost": fees[z], "control_cost": str(costs[z])}
                   for z in graphs],
               "shared_tree_predictions": row_values}
    return np.array(budgets), np.array(greedy), np.array(relay), curves, fees, costs, records


def draw_network(ax, edges, selected, color, name, marker):
    ax.set_xlim(-.18, 2.18)
    ax.set_ylim(-.64, .80)
    ax.set_aspect("equal")
    ax.axis("off")
    xy = {1: (0, 0), 2: (.93, 0), 3: (1.94, .43), 4: (1.94, -.43)}
    selected = set(selected)
    for (j, i, _, _) in sorted(edges, key=lambda e: (e[0], e[1]) in selected):
        active = (j, i) in selected
        ax.add_patch(FancyArrowPatch(
            xy[j], xy[i], shrinkA=5.8, shrinkB=6.1,
            connectionstyle=f"arc3,rad={-.26 if (j,i)==(1,3) else .26 if (j,i)==(1,4) else 0}",
            arrowstyle="-|>", mutation_scale=8 if active else 6,
            linewidth=1.25 if active else .55, color=color if active else PALE,
            alpha=1 if active else .86, zorder=2 if active else 1))
    for node, (x, y) in xy.items():
        ax.add_patch(Circle((x, y), radius=.145, facecolor="white",
                            edgecolor=INK, lw=.75, zorder=3))
        ax.text(x, y, str(node), fontsize=8, ha="center", va="center", zorder=4)
    ax.plot(.09, 1.0, marker=marker, ms=4.5, color=color, transform=ax.transAxes, clip_on=False)
    ax.text(.155, 1.0, name, ha="left", va="center", fontsize=8, color=color,
            fontweight="normal", transform=ax.transAxes)


def axes_style(ax):
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(.6)
    ax.tick_params(length=3, width=.65, pad=3)
    ax.grid(axis="y", color=GRID, linewidth=.5)
    ax.set_axisbelow(True)


def make_figure(results):
    budgets, greedy, relay, curves, fees, costs, _ = results
    terminal = TERMINAL
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "font.weight": "normal", "font.size": 9,
        "axes.labelsize":9.2, "xtick.labelsize":8.2, "ytick.labelsize":8.2,
        "text.color":INK, "axes.labelcolor":INK, "axes.edgecolor":INK,
        "axes.linewidth":.65, "xtick.color":INK, "ytick.color":INK,
        "mathtext.fontset":"cm", "pdf.fonttype":42, "savefig.facecolor":"white",
    })
    fig = plt.figure(figsize=(7.50, 3.20), facecolor="white")
    for x, title in [(.016, "(a)  Direct and shared routes under a budget"),
                     (.520, "(b)  Earlier predictions on the shared tree")]:
        fig.text(x, .963, title, fontsize=11, va="top")
    edges = EDGES
    draw_network(fig.add_axes([.045,.529,.192,.248]), edges, [(1,3)],
                 COPPER, "Greedy direct link", "s")
    draw_network(fig.add_axes([.257,.529,.199,.248]), edges, [(1,2),(2,3),(2,4)],
                 BLUE, "Shared relay tree", "o")
    plot_height = .297
    bottom = .150
    left = fig.add_axes([.081,bottom,.383,plot_height])
    axes_style(left)
    tree_cost = fees[RELAY_TREE]
    left.axvspan(tree_cost, budgets[-1], color=BLUE, alpha=.10, lw=0, zorder=0)
    cloud = sorted(set((fees[z],float(costs[z])) for z in costs))
    left.scatter(*zip(*cloud),s=18,marker="x",lw=.7,color="#AAB4B6",zorder=2)
    for arr, color, marker, line, hollow in [
            (relay, BLUE, "o", "-", True), (greedy, COPPER, "s", "--", False)]:
        left.step(budgets, arr, where="post", lw=CURVE_WIDTH, ls=line, color=color, zorder=3)
        left.plot(budgets, arr, linestyle="none", marker=marker,
                  markersize=3.65 if hollow else 2.1, mfc="white" if hollow else color,
                  mec=color, mew=.65, zorder=4, clip_on=False)
    left.plot(tree_cost, relay[-1], linestyle="none", marker="o", ms=4.6,
              mfc=BLUE, mec="white", mew=.6, zorder=5)
    left.set(xlim=(-.04,budgets[-1]),ylim=(0,max(greedy)*1.11),
             xlabel=r"Installation budget $C$",ylabel=r"Optimized control cost $J$")
    ticks = [*np.arange(0,budgets[-1],.5),budgets[-1]]
    left.set_xticks(ticks, labels=[f"{v:g}" for v in ticks])
    left.set_xticks(budgets,minor=True)
    left.tick_params(axis="x",which="minor",length=1.7)
    left.annotate(f"{greedy[-1]:.3f}",(tree_cost-.32,greedy[-1]),xytext=(0,-5),
                  textcoords="offset points",ha="center",va="top",fontsize=8,color=COPPER)
    left.annotate(f"{relay[-1]:.3f}",(tree_cost,relay[-1]),xytext=(-5,0),
                  textcoords="offset points",ha="right",va="center",fontsize=8,color=BLUE)
    ax_u = fig.add_axes([.601,.526,.365,plot_height])
    ax_j = fig.add_axes([.601,bottom,.365,plot_height], sharex=ax_u)
    arrival = curves[0][3]  # At q=0 both signals arrive at the first nonzero input.
    arrival_color = "#919C9E"
    for ax in [ax_u,ax_j]:
        axes_style(ax)
        ax.set_xlim(-.15,terminal+.20)
        ax.set_xticks(np.arange(0,terminal+1,2))
        ax.set_xticks(np.arange(0,terminal+1), minor=True)
        ax.axvline(arrival,color=arrival_color,ls=(0,(2,2)),lw=.6,zorder=1)
    ax_u.tick_params(axis="x",labelbottom=False)
    ax_u.set(ylabel=r"$\sqrt{\mathrm{E}[u_{i,t}^{2}]}$",yticks=[0,.35,.70],ylim=(-.06,.83))
    label_left = terminal - arrival < 3
    ax_u.annotate("Disturbance signal arrives", xy=(arrival,.76),
                  xytext=(arrival + (-.70 if label_left else .70),.69),
                  ha="right" if label_left else "left", va="center", fontsize=8, color=arrival_color,
                  arrowprops=dict(arrowstyle="->",lw=.6,color=arrival_color,shrinkA=2,shrinkB=0))
    ax_j.set(ylabel="Cumulative cost",yticks=[0,.4,.8,1.2],ylim=(-.06,1.55),xlabel=r"Time $t$")
    handles = []
    for (q,t_u,rms,_,t_x,cumulative), (color,marker,ls) in zip(curves,SERIES):
        style = dict(color=color, marker=marker, ls=ls, lw=CURVE_WIDTH,
                     ms=3.2, mew=.65, mfc="white")
        line, = ax_u.plot(t_u,rms,label=rf"$q={q}$",**style)
        handles.append(line)
        ax_j.plot(t_x,cumulative,**style)
        ax_j.annotate(f"{cumulative[-1]:.3f}",(t_x[-1],cumulative[-1]),xytext=(-2,2),
                      textcoords="offset points",ha="right",va="bottom",fontsize=8,color=color)

    end_values = [f"{rms[-1]:.3f}" for _,_,rms,_,_,_ in curves]
    if len(set(end_values)) == 1:
        end_label = rf"{end_values[0]}  ($q=0,1,2$)"
    else:
        end_label = "\n".join(rf"$q={q}$   {value}" for q,value in enumerate(end_values))
    last_time, last_rms = curves[0][1][-1], curves[0][2][-1]
    ax_u.annotate(end_label, (last_time,last_rms), xytext=(10,10), textcoords="offset points",
                  fontsize=8, color=INK, ha="right", va="bottom",
                  arrowprops=dict(arrowstyle="-", color="#687377", lw=.5, shrinkB=2))
    fig.legend(handles=handles,loc="center",bbox_to_anchor=(.770,.870),ncol=3,
               frameon=False,handlelength=2,handletextpad=.4,columnspacing=1.45,fontsize=8.8)
    return fig


def main():
    results = read_results()
    OUTPUT.mkdir(exist_ok=True)
    records = results[-1]
    (OUTPUT / "shared_routes.json").write_text(json.dumps(records, indent=2) + "\n")
    fig = make_figure(results)
    for ext in ("pdf", "png"):
        fig.savefig(OUTPUT / f"experiments_1.{ext}", dpi=320)
    plt.close(fig)
    for row in records["shared_tree_predictions"]:
        print(f'q={row["q"]}: first input at t={row["first_nonzero_input"]}, '
              f'expected cost={float(Fraction(row["control_cost"])):.9f}')


if __name__ == "__main__":
    main()
