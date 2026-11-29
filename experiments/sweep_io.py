"""
The numbers behind the regret figures, in one CSV format shared by the sweep and the simulation scripts.

One row per (experiment, setting, method, n):
  experiment   which script wrote it (calibration, synthetic_k3, synthetic_k_level_a, synthetic_k_level_b, synthetic_layout)
  setting      the table (calibration) or the synthetic world
  method       a level layout, the plug-in estimator, or "Empirical (direct)"
  n            calibration size (questions or labeled answers)
  mean_regret, std_err   mean regret over the random calibration sets and its standard error
  mean_N_hat, median_N_hat
  floor        regret with unlimited calibration data (blank when not defined)
  best_N       the real (calibration) or true (synthetic) best N: median over the splits, or exact

Files: results/sweeps/<name>.csv. Figures are rebuilt from them by experiments/figures/make_summary_figure.py.
"""
import csv
from pathlib import Path

COLUMNS = ["experiment", "setting", "method", "n", "mean_regret", "std_err", "mean_N_hat", "median_N_hat", "floor", "best_N"]
SWEEPS_DIR = Path(__file__).resolve().parents[1] / "results" / "sweeps"


def write_rows(name, rows):
    """rows: tuples in COLUMNS order (floor may be None). Returns the path written."""
    SWEEPS_DIR.mkdir(parents=True, exist_ok=True)
    out = SWEEPS_DIR / f"{name}.csv"
    cell = lambda v: "" if v is None else (f"{v:.6g}" if isinstance(v, float) else str(v))
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        w.writerows([[cell(v) for v in row] for row in rows])
    return out


def read_rows(name):
    """The rows of results/sweeps/<name>.csv as dicts; numeric columns as floats (None when blank)."""
    numeric = COLUMNS[3:]
    with open(SWEEPS_DIR / f"{name}.csv") as f:
        return [{k: (None if k in numeric and v == "" else float(v) if k in numeric else v) for k, v in row.items()} for row in csv.DictReader(f)]
