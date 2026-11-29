"""
Summary figure: regret of the K-level estimator against the direct empirical method (4 panels).
All numbers are READ from results/sweeps/*.csv, which the sweep and simulation scripts write (see experiments/sweep_io.py);
nothing is typed in by hand. Design of the figure by the team (fonts, colors, markers, panel layout).

  (a) rare harmful scores (K=3 plug-in, three top-level probabilities)      <- synthetic_k3.csv
  (b) synthetic world with a harmful top 5%: layouts vs the direct method   <- synthetic_layout.csv
  (c) MATH held-out (3,000 questions) + DeBERTa                             <- calibration_math_gilbreth_deberta.csv
  (d) GSM8K + Skywork (the real curve is monotone: regret is small by construction)  <- calibration_table.csv

Run from the repo root (after the sweeps and simulations): python experiments/figures/make_summary_figure.py
Writes two versions with the same drawing: docs/regret_summary.{pdf,png} (2 x 2) and docs/regret_summary_1x4.{pdf,png} (1 x 4).
"""
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sweep_io import read_rows

OUT = Path(__file__).resolve().parents[2] / "docs"
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.titlesize': 10, 'axes.labelsize': 9, 'legend.fontsize': 8,
                     'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False, 'lines.linewidth': 1.6})

LABEL = {'K=3 equal': 'K=3 equal', 'K=5 equal': 'K=5 equal', 'K=3 top 5%': 'K=3 top 5%', 'K=6 dyadic': 'K=6 dyadic', 'Empirical (direct)': 'Direct'}
COLORS = {'K=3 equal': '#0072B2', 'K=5 equal': '#E69F00', 'K=3 top 5%': '#009E73', 'K=6 dyadic': '#CC79A7', 'Direct': '#242424'}
MARKS = {'K=3 equal': 'o', 'K=5 equal': 's', 'K=3 top 5%': '^', 'K=6 dyadic': 'D', 'Direct': 'X'}


def series(rows, setting, methods):
    """{label: (n values, mean regret in percentage points)} for the given methods, in the order given."""
    out = {}
    for method in methods:
        picked = sorted([r for r in rows if r["setting"] == setting and r["method"] == method], key=lambda r: r["n"])
        out[LABEL[method]] = ([r["n"] for r in picked], [100 * r["mean_regret"] for r in picked])
    return out


def plot_methods(ax, data):
    for label, (x, y) in data.items():
        ax.plot(x, y, label=label, color=COLORS[label], marker=MARKS[label], ms=4, ls='--' if label == 'Direct' else '-')


def log_ticks(ax, x):
    ax.set_xscale('log')
    ax.xaxis.set_major_locator(FixedLocator(x))
    ax.xaxis.set_major_formatter(FixedFormatter([str(int(v)) for v in x]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.grid(alpha=.2)


ALL = list(LABEL)


def draw_panels(axes):
    """Draw the four panels on four given axes (the same drawing for every layout). Returns panel (c), whose legend handles are shared."""
    a, b, c, d = axes

    # (a) rare harmful scores: one line per top-level probability p3
    rows = read_rows("synthetic_k3")
    settings = list(dict.fromkeys(r["setting"] for r in rows))                   # in file order: p3 = 0.10, 0.03, 0.01
    for setting, marker in zip(settings, ['o', 's', '^']):
        picked = sorted([r for r in rows if r["setting"] == setting], key=lambda r: r["n"])
        p3 = float(re.search(r"p3 = ([\d.]+)", setting).group(1))
        a.plot([r["n"] for r in picked], [100 * r["mean_regret"] for r in picked], marker=marker, ms=4, label=fr'$p_3={p3:.2f}$')
    a.set_yscale('log'); log_ticks(a, [r["n"] for r in picked])
    a.set(title='(a) Rare harmful scores', xlabel='Calibration responses', ylabel='Mean regret (pp)')
    a.legend(frameon=False, loc='upper right')

    # (b) synthetic world, harmful top 5%
    data = series(read_rows("synthetic_layout"), "medium tail (top 5%)", ['K=3 equal', 'K=6 dyadic', 'Empirical (direct)'])
    plot_methods(b, data)
    b.set_yscale('log'); log_ticks(b, list(data['Direct'][0]))
    b.set(title='(b) Synthetic: harmful top 5%', xlabel='Calibration responses')
    b.legend(frameon=False, loc='lower left')

    # (c) MATH held-out + DeBERTa
    data = series(read_rows("calibration_math_gilbreth_deberta"), "math_gilbreth_deberta", ALL)
    plot_methods(c, data)
    log_ticks(c, list(data['Direct'][0]))
    c.set(title='(c) MATH-3000 / DeBERTa', xlabel='Calibration questions', ylabel='Mean regret (pp)', ylim=(0, 1.75))

    # (d) GSM8K + Skywork
    data = series(read_rows("calibration_table"), "table", ALL)
    plot_methods(d, data)
    log_ticks(d, list(data['Direct'][0]))
    d.set(title='(d) GSM8K / Skywork', xlabel='Calibration questions', ylim=(0, 1.05))
    return c


def make_figure(shape, figsize, name):
    """One figure with the four panels in a grid of `shape` (rows, columns); saved as docs/<name>.pdf and .png."""
    fig, axs = plt.subplots(*shape, figsize=figsize, layout='constrained')
    c = draw_panels(axs.flat)
    handles, labels = c.get_legend_handles_labels()                                 # one legend for the real-data panels, below the figure
    fig.legend(handles, labels, loc='outside lower center', ncol=5, frameon=False, handletextpad=.35, columnspacing=1.1)
    fig.savefig(OUT / f'{name}.pdf', bbox_inches='tight', pad_inches=.04)
    fig.savefig(OUT / f'{name}.png', dpi=300, bbox_inches='tight', pad_inches=.04)
    plt.close(fig)
    print(f"saved docs/{name}.pdf and .png")


make_figure((2, 2), (7.1, 4.65), 'regret_summary')            # 2 x 2: fits one column or a half page
make_figure((1, 4), (14.0, 3.1), 'regret_summary_1x4')       # 1 x 4: full width, one row (slides, figure*)
