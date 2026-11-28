"""Build the two figures for Section 5.2 from the four-horizon theorem archive.

Run: python plot_section52.py. The default archive is generated on first use.
"""
import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

_cache = TemporaryDirectory(prefix="sls-fig52-")
os.environ.setdefault("MPLCONFIGDIR", _cache.name)
os.environ.setdefault("XDG_CACHE_HOME", _cache.name)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FixedLocator, NullLocator
import numpy as np

from figure_bounds_data import DEFAULT_ARCHIVE, load_bounds
from figure_search_data import run_search


HERE = Path(__file__).resolve().parent
INK = "#171717"
BLUE = "#245F87"
SKY = "#69AADB"
GREEN = "#007963"
GRAY = "#6E797D"
GRID = "#DFE4E7"
LW = .95
MS = 3.2


def configure_fonts():
    font = font_manager.FontProperties(
        family=["Times New Roman", "Liberation Serif", "DejaVu Serif"])
    family = font_manager.FontProperties(fname=font_manager.findfont(font)).get_name()
    plt.rcParams.update({
        "font.family": family, "font.weight": "normal", "font.size": 9,
        "axes.labelsize": 9.2, "xtick.labelsize": 8.2, "ytick.labelsize": 8.2,
        "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK,
        "axes.linewidth": .60, "xtick.color": INK, "ytick.color": INK,
        "mathtext.fontset": "cm", "pdf.fonttype": 42,
        "savefig.facecolor": "white",
    })


def format_axes(ax):
    for spine in ax.spines.values():
        spine.set_visible(True)
    ax.tick_params(length=3, width=.65, pad=3)
    ax.grid(axis="y", color=GRID, lw=.5)
    ax.set_axisbelow(True)


def staircase(ax, x, y, color, marker, label, linestyle="-"):
    line, = ax.step(x, y, where="post", color=color, ls=linestyle, lw=LW,
                    marker=marker, ms=MS, mfc="white", mec=color, mew=.65,
                    label=label, zorder=3)
    return line


def upper_legend(ax, handles, ncol):
    return ax.legend(handles=handles, loc="lower center",
                     bbox_to_anchor=(.5,1.025), ncol=ncol, frameon=False,
                     handlelength=1.35, handletextpad=.38, columnspacing=.85,
                     borderaxespad=0, borderpad=.15, fontsize=8.1)


def label_arrow(ax, text, point, position, *, align="left"):
    return ax.annotate(text, xy=point, xytext=position,
                       fontsize=8.2, ha=align, va="center", color=GRAY,
                       arrowprops=dict(arrowstyle="->", color=GRAY, lw=.55,
                                       shrinkA=2, shrinkB=2))


def budget_plot(data):
    fig = plt.figure(figsize=(7.50,2.85))
    left = fig.add_axes([.079,.205,.375,.588])
    right = fig.add_axes([.588,.205,.382,.588])
    fig.text(.014,.956,"(a)  Graph selection under a budget",fontsize=11,va="top")
    fig.text(.519,.956,"(b)  Bounds on the optimal cost gap",fontsize=11,va="top")
    for ax in (left,right):
        format_axes(ax)
        ax.set_xlim(-.15,8.20)
        ax.set_xticks(data.budgets)
        ax.set_xlabel(r"Installation budget $C$")
    # Each gray cross is positioned at the graph's actual installation cost.
    cloud, = left.plot(data.deployment, data.graph_loss, ls="none", marker="x",
                       color="#99A5AB", mew=.75, ms=MS, label="Fixed graph")
    optimum = staircase(left,data.budgets,data.optimum,BLUE,None,"Optimum")
    refit, = left.plot(data.budgets,data.selected_loss,ls="none",marker="o",ms=MS,
                       mew=.75,mfc="white",mec=GREEN,label=r"Refit after $\min\,U$",zorder=4)
    upper_legend(left,[cloud,optimum,refit],3)
    left.set(ylim=(-.11,2.59),yticks=[0,.5,1,1.5,2,2.5],
             ylabel=r"$V(z)-V(\mathbf{1})$")
    left.set_xlabel("Installation cost or budget")
    label_arrow(left,"All links",(data.deployment[-1],0),(7.95,.33),align="right")

    # Display both small positive lower bounds and actual zeros.
    hinge = .002
    right.set_yscale("symlog",linthresh=hinge,linscale=.65)
    right.set_ylim(-.00022,9)
    ticks = [0,.002,.01,.1,1,5]
    right.yaxis.set_major_locator(FixedLocator(ticks))
    right.set_yticklabels(["0","0.002","0.01","0.1","1","5"])
    right.yaxis.set_minor_locator(NullLocator())
    right.set_ylabel(r"$J^\star-V(\mathbf{1})$")
    right.axvspan(data.kappa, data.budgets[-1], lw=0, color=BLUE, alpha=.065, zorder=0)
    right.axvline(data.kappa,color="#919C9E",ls=(0,(2,2)),lw=.65,zorder=1)
    upper = staircase(right,data.budgets,data.upper,SKY,"s",r"$\min\, U$","--")
    exact = staircase(right,data.budgets,data.optimum,BLUE,"o",r"$J^\star-V(\mathbf{1})$")
    lower = staircase(right,data.budgets,data.lower,GREEN,"^",r"$\mu\,\min\,E$","-.")
    upper_legend(right,[upper,exact,lower],3)
    label_arrow(right,rf"$\kappa_{{\mathcal{{H}}}}={data.kappa}$",
                (data.kappa,.22),(5.65,.40))
    return fig


def search_plot(archive):
    c3 = run_search(archive,q=1,cap=.1,budget=3)
    c4 = run_search(archive,q=1,cap=.1,budget=4)
    no_preview = run_search(archive,q=0,cap=.1,budget=4)
    fig = plt.figure(figsize=(7.50,2.62))
    first = fig.add_axes([.069,.210,.249,.573])
    second = fig.add_axes([.365,.210,.249,.573],sharey=first)
    third = fig.add_axes([.720,.210,.253,.573])
    for x,title in ((.014,r"(a)  Search at $C=3$"),(.331,r"(b)  Search at $C=4$"),
                    (.661,r"(c)  Control loss at $C=4$")):
        fig.text(x,.960,title,fontsize=10.8,va="top")
    for ax,trace in ((first,c3),(second,c4)):
        format_axes(ax)
        v = trace.expanded
        ax.set_xlim(-.10,int(v[-1])+.16)
        ax.set_xticks(v)
        ax.set_ylim(-.048,1.02)
        ax.set_yticks([0,.25,.5,.75,1])
        ax.fill_between(v,trace.lower,trace.upper,step="post",color=BLUE,alpha=.075,lw=0,zorder=0)
        inc = staircase(ax,v,trace.upper,SKY,"s",r"Incumbent $U(\widehat z)$","--")
        b = staircase(ax,v,trace.lower,GREEN,"^",r"Lower bound $b$","-.")
        q_text = rf"$\min \,U={trace.min_upper:.3f}$"
        label_arrow(ax,q_text,(v[-1],trace.min_upper),
                    (v[-1]-.26,trace.min_upper+.10),align="right")
    first.set_ylabel(r"Bounds on $\min_{z\in\mathcal{Z}_C} U(z)$", labelpad=0)
    second.tick_params(labelleft=False)
    fig.legend([inc,b],[inc.get_label(),b.get_label()],loc="center",
               bbox_to_anchor=(.344,.828),ncol=2,frameon=False,fontsize=8.1,
               handlelength=1.6,handletextpad=.4,columnspacing=1.6)

    format_axes(third)
    for trace,color,marker,style in ((no_preview,BLUE,"o","-"),(c4,SKY,"s","--")):
        gap = trace.values - trace.j_star
        assert np.min(gap) >= -1e-10
        staircase(third,trace.expanded,gap,color,marker,rf"$q={trace.q}$",style)
    third.set_xlim(-.10,c4.expanded[-1]+.16)
    third.set_xticks(c4.expanded)
    third.set_ylim(-.00043,.00935)
    third.set_yticks([0,.002,.004,.006,.008],labels=["0","0.002","0.004","0.006","0.008"])
    third.set_ylabel(r"$V(\widehat z)-J^\star$")
    upper_legend(third,third.lines,2)
    label_arrow(third,f"{no_preview.values[-1]-no_preview.j_star:.6f}",
                (no_preview.expanded[-1],no_preview.values[-1]-no_preview.j_star),
                (no_preview.expanded[-1]-.29,.00255),align="right")
    fig.text(.5,.045,r"Expanded search nodes $v$",ha="center",fontsize=9.2)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,default=DEFAULT_ARCHIVE)
    parser.add_argument("--out",type=Path,default=HERE/"output")
    args=parser.parse_args()
    if args.archive == DEFAULT_ARCHIVE and not args.archive.is_file():
        from theorem import run
        run(DEFAULT_ARCHIVE.parent)
    configure_fonts()
    args.out.mkdir(parents=True,exist_ok=True)
    data = load_bounds(args.archive,case="q1_active")
    for name,fig in (("experiments_2",budget_plot(data)),("experiments_3",search_plot(args.archive))):
        for suffix in (".png",".pdf"):
            fig.savefig(args.out/(name+suffix),dpi=320)
        plt.close(fig)


if __name__ == "__main__":
    main()
