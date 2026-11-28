"""Main-text voltage figure and supplementary feeder/topology diagram."""
from decimal import Decimal, ROUND_FLOOR

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch, Rectangle
from matplotlib.ticker import FormatStrFormatter
import numpy as np

BLUE, GREEN = "#245F87", "#007963"
INK, GRAY, GRID = "#171717", "#677479", "#DFE4E7"


def style():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"], "font.size": 9, "font.weight": "normal",
        "axes.linewidth": .60, "axes.edgecolor": INK, "text.color": INK,
        "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
        "xtick.labelsize": 8.2, "ytick.labelsize": 8.2, "axes.labelsize": 9.2,
        "mathtext.fontset": "cm", "pdf.fonttype": 42, "savefig.facecolor": "white",
    })


def draw_line_graph(fig, installed, bounds=(.107, .715, .335, .132)):
    diagram = fig.add_axes(bounds)
    diagram.set(xlim=(.55, 5.45), ylim=(-.5, .5))
    diagram.axis("off")
    diagram.plot([1, 5], [0, 0], color="#A8B0B3", lw=.85, zorder=1)
    for receiver, source in sorted(installed):
        start, end = source + 1, receiver + 1
        arc = FancyArrowPatch((start, 0), (end, 0), connectionstyle="arc3,rad=.53",
                              arrowstyle="-|>", mutation_scale=7.7, shrinkA=6.7,
                              shrinkB=7.0, color=BLUE, lw=.95, zorder=2)
        diagram.add_patch(arc)
    for node in range(1, 6):
        diagram.plot(node, 0, "o", ms=12.8, mfc="white", mec=INK, mew=.62, zorder=3)
        diagram.text(node, 0, str(node), ha="center", va="center", fontsize=8.7, zorder=4)


def link_tests(ax, installed, margins, floor):
    # Show the two directions for each feeder segment together.
    edges = sorted(margins, key=lambda edge: (min(edge), edge[1], edge[0]))
    for row, edge in enumerate(edges):
        color, marker = (BLUE, "o") if edge in installed else (GRAY, "s")
        distance = 1e3 * float(margins[edge])
        ax.hlines(row, 0, distance, color=color, lw=.85)
        ax.plot(distance, row, marker=marker, ms=3.7, mew=.8,
                color=color, mfc="white", ls="none")
    ax.axvline(float(floor), color=GREEN, lw=.65, ls=(0, (3, 2)))
    ax.set(xlim=(0, 11.4), ylim=(7.65, -.65), xticks=[0, 2, 4, 6, 8, 10],
           xlabel=r"Lower bound minus $\overline{J}_5$ ($10^{-3}$)")
    ax.set_yticks(range(8), [rf"${s+1}\to{r+1}$" for r,s in edges])
    ax.grid(axis="x", color=GRID, lw=.45)
    symbols = [
        Line2D([], [], ls="none", marker=m, mfc="white", mec=c, mew=.8,
               ms=3.7, label=label)
        for m, c, label in [("o", BLUE, "Force off"), ("s", GRAY, "Force on")]
    ]
    ax.legend(handles=symbols, loc="lower center", bbox_to_anchor=(.5, 1.005),
              ncol=2, fontsize=8, frameon=False, borderaxespad=.1, borderpad=.1,
              handlelength=.75, handletextpad=.32, columnspacing=1.1)
    ax.annotate(rf'Min. $\geq {floor}$', (float(floor), 4.55), (6.50, 5.38),
                color=GREEN, ha="left", va="center", fontsize=8.1,
                arrowprops=dict(arrowstyle="->", color=GREEN, lw=.55, shrinkA=1, shrinkB=1))


def controller_certificate(ax, low, high, label):
    width = high - low
    ax.set(xlim=(low-.20*width, high+.20*width), ylim=(0, 1), yticks=[],
           xticks=[2.34, 2.36, 2.38], xlabel="Expected control cost")
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    y = .55
    ax.plot([low,high], [y,y], lw=1.05, color=BLUE)
    for x, marker, col, pos, ha, title, value in (
        (low,"^",GREEN,low-.12*width,"left","Lower bound",label["lower"]),
        (high,"o",BLUE,high+.12*width,"right","12-link cost",label["upper"]),
    ):
        ax.vlines(x, y, .685, color=col, lw=.6)
        ax.plot(x,y, ls="none", marker=marker, ms=4.6, mfc="white", mec=col, mew=.95)
        ax.text(pos, .925, title+"\n"+value, ha=ha, va="top", linespacing=1.12,
                color=col, fontsize=8.4)
    center = (low+high)/2
    ax.text(center, .605, r"Bounds on $J^\star_{8,12}$", ha="center", fontsize=8.7)
    ax.text(center, .265,
            rf'$(\overline{{J}}_{{12}}-J^\star_{{8,12}})/\overline{{J}}_{{12}}\leq {label["percent"]}\%$',
            ha="center", va="center", fontsize=8.6)


def voltage_trace(ax, report):
    assert (report["horizon"], report["draws"], report["selection_horizon"]) == (50,400,5)
    for name, label, count, color, ls in [
        ("Local", "Local", 0, GRAY, "--"),
        ("Perspective", "12 links", 12, BLUE, "-"),
        ("Full", "Full", 56, GREEN, "-."),
    ]:
        row = report["curves"][name]
        y = np.asarray(row["p90_percent"])
        assert row["link_count"] == count and y.shape == (51,) and np.isfinite(y).all()
        ax.plot(np.arange(len(y)), y, color=color, lw=.92, label=label, ls=ls)
    ax.set(xlim=(-.8,50.8), xticks=[0,10,20,30,40,50], xlabel=r"Time $t$",
           ylim=(3.6, 4.4), yticks=[3.6, 3.8, 4.0, 4.2, 4.4],
           ylabel=r"90th percentile of $\max_i|x_{i,t}|$ (%)")
    ax.grid(axis="y", color=GRID, lw=.45)
    ax.legend(loc="lower center", bbox_to_anchor=(.5,.014), ncol=3, frameon=False,
              fontsize=8.1, handlelength=1.3, handletextpad=.28, columnspacing=.52,
              borderpad=0, borderaxespad=.3)


def plot_results(five, eight, report, out):
    assert five["horizon"] == eight["horizon"] == 50
    assert five["budget"] == 3 and eight["budget"] == 12
    assert five["edge_order"] == ["receiver", "source"] and five["feasible_graphs"] == 93
    installed = set(map(tuple, five["unique_optimal_graph"]))
    margins = {tuple(item["edge"]): Decimal(item["margin_lower_floor"])
               for item in five["branches"]}
    assert len(margins) == 8 and min(margins.values()) > 0
    floor = (1000*min(margins.values())).quantize(Decimal("0.01"), rounding=ROUND_FLOOR)
    low, high = float(eight["lower_floor"]), float(eight["upper_ceiling"])
    style()
    fig = plt.figure(figsize=(7.5, 2.66))
    fig.text(.008,.976,r"(a)  Five-bus optimal graph, $C=3$",va="top",fontsize=10.4)
    fig.text(.340,.976,"(b)  Eight-bus cost bound",va="top",fontsize=10.4)
    fig.text(.669,.976,"(c)  Eight-bus voltage response",va="top",fontsize=10.4)
    draw_line_graph(fig, installed, (.051,.716,.254,.171))
    left=fig.add_axes([.063,.190,.254,.475])
    middle=fig.add_axes([.355,.190,.250,.706])
    right=fig.add_axes([.710,.190,.278,.706])
    for ax in (left,middle,right):
        ax.set_axisbelow(True)
        ax.tick_params(length=2.8,width=.6,pad=2, labelsize=8.0)
        ax.xaxis.label.set_size(8.8)
        for side in ax.spines.values():
            side.set_color(INK)
    link_tests(left, installed, margins, floor)
    controller_certificate(middle, low, high, eight["labels"])
    voltage_trace(right, report)
    out.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf","png"):
        fig.savefig(out/f"experiments_4.{suffix}",dpi=320)
    plt.close(fig)


def plot_topology(parent, selected, out):
    """Appendix figure: physical branches and directed communication links."""
    style()
    fig, (feeder, matrix) = plt.subplots(1, 2, figsize=(7.3, 2.8),
                                         gridspec_kw={"width_ratios": [1, 1.35]})
    coords = np.array([[.55, 2.65], [1.8, 4.2], [1.8, 1.1], [3.05, 4.2],
                       [3.05, 3.25], [3.05, 2.05], [3.05, 1.1], [4.4, 2.05]])
    for bus, par in enumerate(parent):
        if par >= 0:
            feeder.plot(*coords[[bus, par]].T, color=GRAY, lw=.8)
    for bus, (x, y) in enumerate(coords, 1):
        feeder.plot(x, y, "o", ms=13, mfc="white", mec=INK, mew=.7)
        feeder.text(x, y, str(bus), ha="center", va="center")
    feeder.set_aspect("equal")
    feeder.margins(.12)
    feeder.axis("off")
    feeder.set_title("(a)  Radial electrical feeder", loc="left", fontsize=10)
    matrix.set_title(r"(b)  Selected communication graph, $C=12$", loc="left", fontsize=10)
    buses = np.arange(1, len(parent) + 1)
    for bus in buses:
        matrix.add_patch(Rectangle((bus-.4, bus-.4), .8, .8, fc="#DCDCDC", ec="none"))
    for i, j in selected:
        matrix.plot(j+1, i+1, "s", ms=4, color=INK)
    matrix.set(xlim=(.5, 8.5), ylim=(8.5, .5), aspect="equal",
               xticks=buses, yticks=buses, xlabel=r"Source bus $j$", ylabel=r"Receiver bus $i$")
    matrix.set_xticks(np.arange(.5, 9), minor=True)
    matrix.set_yticks(np.arange(.5, 9), minor=True)
    matrix.grid(which="minor", lw=.4, color=GRAY)
    matrix.tick_params(which="both", length=0)
    matrix.legend(handles=[Line2D([], [], color=INK, marker="s", markersize=4,
                                  ls="none", label=r"Installed $j\to i$"),
                           Patch(color="#DCDCDC", label="Free local information")],
                  bbox_to_anchor=(1.03, 0), loc="lower left", frameon=False, fontsize=8)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(out/f"topology.{suffix}", dpi=320, bbox_inches="tight")
    plt.close(fig)
