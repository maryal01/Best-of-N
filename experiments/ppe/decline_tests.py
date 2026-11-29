"""
Is the decline after the peak real? Tests on the PPE tables that respect that the SAME question can appear in several rows
(answered by different generators): MATH 430 distinct questions in 512 rows, MMLU-Pro 500, GPQA 303.

Two ways of weighting: PER QUESTION (primary: the rows of a repeated question are averaged first, so every distinct question counts once)
and PER ROW (every row counts once, repeated questions count several times). All bootstraps resample QUESTIONS (clusters of rows)
with replacement, not rows. decline = accuracy at N0 minus accuracy at N=32.
  in-sample        N0 = the best N of the same table (optimistic: the peak is picked on the data it is tested on)
  leave-one-pair-out  N0 = the best N of the mean curve of the OTHER pairs (selection-free)
  fixed N0=8       the same N0 for all pairs
  pooled           the three pairs together (clusters of all three tables resampled jointly)
  power            questions needed for 80% power at the observed mean decline (per-question standard deviation)

Run from the repo root:  python experiments/ppe/decline_tests.py
Needs results/ppe_<dataset>_<scorer>.csv and results/ppe_<dataset>_groups.csv (question_id -> distinct question).
"""
import csv
from math import comb
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parents[2] / "results"
PAIRS = {"MATH + InternLM": ("MATH", "internlm"), "MMLU-Pro + InternLM": ("MMLU-Pro", "internlm"), "GPQA + Skywork-Llama": ("GPQA", "skywork_llama")}
L = 32
REPS = 20000
rng = np.random.default_rng(0)


def row_curves(dataset, scorer):
    """Exact accuracy of the kept answer for N = 1..32, one row per question row; plus the distinct-question id of each row."""
    q = {}
    for r in csv.DictReader(open(RESULTS / f"ppe_{dataset}_{scorer}.csv")):
        q.setdefault(r["question_id"], []).append((float(r["score"]), int(r["correct"])))
    S = np.array([[y for _, y in sorted(g)] for g in q.values()], float)          # correctness sorted by score
    W = np.array([[comb(j, N - 1) / comb(L, N) for j in range(L)] for N in range(1, L + 1)])
    groups = np.array([int(r["group"]) for r in csv.DictReader(open(RESULTS / f"ppe_{dataset}_groups.csv"))])
    return S @ W.T, groups                                                          # (rows, 32), (rows,)


def cluster_ci(d, groups):
    """Mean of d over rows and its 95% interval, resampling the distinct questions (all rows of a question together)."""
    G = groups.max() + 1
    sums = np.bincount(groups, weights=d, minlength=G)
    counts = np.bincount(groups, minlength=G)
    idx = rng.integers(0, G, size=(REPS, G))
    means = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    return d.mean(), *np.percentile(means, [2.5, 97.5])


def question_means(d, groups):
    """Average a per-row quantity over the rows of each distinct question: one value per question."""
    return np.bincount(groups, weights=d, minlength=groups.max() + 1) / np.bincount(groups)


def question_ci(d, groups):
    """Mean over distinct questions (each counts once) and its 95% interval (bootstrap over questions)."""
    dq = question_means(d, groups)
    idx = rng.integers(0, len(dq), size=(REPS, len(dq)))
    return dq.mean(), *np.percentile(dq[idx].mean(axis=1), [2.5, 97.5])


def power_questions(d, groups):
    """Distinct questions needed for 80% power at the observed mean (two-sided 5%): ((1.96+0.84) sd / mean)^2, sd over question means."""
    G = groups.max() + 1
    per_question = np.bincount(groups, weights=d, minlength=G) / np.bincount(groups, minlength=G)
    mean = per_question.mean()
    return int(np.ceil(((1.96 + 0.84) * per_question.std() / mean) ** 2)) if mean > 0 else None


data = {name: row_curves(*spec) for name, spec in PAIRS.items()}
mean_curve = {name: np.array([question_means(c[:, n], g).mean() for n in range(L)]) for name, (c, g) in data.items()}   # per question
print("rows / distinct questions: " + ", ".join(f"{n}: {len(g)} / {g.max() + 1}" for n, (_, g) in data.items()))


def report(label, declines):
    print(f"\n{label}")
    offsets = np.cumsum([0] + [g.max() + 1 for _, (_, g) in list(declines.items())[:-1]])
    d_all = np.concatenate([d for d, _ in declines.values()])
    g_all = np.concatenate([g + o for (_, g), o in zip(declines.values(), offsets)])           # pooled: own question ids per table
    for name, (d, groups) in list(declines.items()) + [("pooled", (d_all, g_all))]:
        m, lo, hi = question_ci(d, groups)
        rm, rlo, rhi = cluster_ci(d, groups)
        print(f"  {name:<22} per question: {m:+.4f} [{lo:+.4f}, {hi:+.4f}] {'SIGNIFICANT' if lo > 0 else 'not significant':<15}"
              f"| per row: {rm:+.4f} [{rlo:+.4f}, {rhi:+.4f}] | questions for 80% power: {power_questions(d, groups)} (have {groups.max() + 1})")


best = {n: int(np.argmax(c)) + 1 for n, c in mean_curve.items()}
report("A) in-sample best N (optimistic): N0 = " + ", ".join(f"{n}: {b}" for n, b in best.items()),
       {n: (data[n][0][:, best[n] - 1] - data[n][0][:, 31], data[n][1]) for n in data})

n0 = {n: int(np.argmax(np.mean([mean_curve[o] for o in data if o != n], axis=0))) + 1 for n in data}
report("B) leave-one-pair-out N0 (selection-free): " + ", ".join(f"{n}: {v}" for n, v in n0.items()),
       {n: (data[n][0][:, n0[n] - 1] - data[n][0][:, 31], data[n][1]) for n in data})

report("C) fixed N0 = 8 for all pairs", {n: (data[n][0][:, 7] - data[n][0][:, 31], data[n][1]) for n in data})
