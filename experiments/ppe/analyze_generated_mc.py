"""
Pre-registered analysis of the PPE extension beyond N = 32 (own generation, 256 answers per question; see docs/EXPERIMENTS.md).

For every table: exact Best-of-N accuracy for N = 1..256 (N answers drawn without replacement from the question's 256), every
question counted once; the decline "accuracy at N0 minus accuracy at N" with a 95% bootstrap interval over questions; the best N;
the accuracy by score rank. PRIMARY tests: N0 = 8 vs N = 256 for the primary tables and both pooled (their questions resampled
jointly). SECONDARY: N0 = 8 vs N = 32 (comparable with the PPE tables). A table shows over-optimization if the lower bound is above 0.

Run from the repo root:
  python experiments/ppe/analyze_generated_mc.py --primary results/gen_mmlupro_internlm.csv results/gen_gpqa_skywork_llama.csv \
      --controls results/gen_mmlupro_skywork_llama.csv results/gen_gpqa_internlm.csv
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.special import gammaln

REPS = 20000
N0 = 8
SHOW = [1, 2, 4, 8, 16, 32, 64, 128, 256]
rng = np.random.default_rng(0)

parser = argparse.ArgumentParser()
parser.add_argument("--primary", nargs="+", required=True)
parser.add_argument("--controls", nargs="*", default=[])
args = parser.parse_args()


def question_curves(path):
    """(questions, 256): exact accuracy of the kept answer for N = 1..256, plus the correctness sorted by score (best answer last)."""
    q = {}
    for r in csv.DictReader(open(path)):
        q.setdefault(int(r["question_id"]), []).append((float(r["score"]), int(r["correct"])))
    S = []
    for qid in sorted(q):
        s = np.array([x for x, _ in q[qid]]); c = np.array([y for _, y in q[qid]], float)
        order = np.argsort(s); s, c = s[order], c[order]
        _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)          # answers with equal scores share their mean
        S.append((np.bincount(inv, weights=c) / cnt)[inv])
    S = np.array(S)
    L = S.shape[1]
    j = np.arange(L)[None, :]
    N = np.arange(1, L + 1)[:, None]
    log_c = lambda n, k: gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)
    W = np.where(j >= N - 1, np.exp(log_c(j, N - 1) - log_c(L, N)), 0.0)            # P(answer j is the top-scored of N drawn)
    return S @ W.T, S


def ci(d):
    """Mean and 95% interval of per-question values d, resampling questions."""
    idx = rng.integers(0, len(d), size=(REPS, len(d)))
    return d.mean(), *np.percentile(d[idx].mean(axis=1), [2.5, 97.5])


def fmt(d):
    m, lo, hi = ci(d)
    return f"{m:+.4f} [{lo:+.4f}, {hi:+.4f}] {'SIGNIFICANT' if lo > 0 else 'not significant'}"


tables = {Path(p).stem: question_curves(p) for p in args.primary + args.controls}
print(f"{'table':<30} {'Q':>4} " + " ".join(f"N={n}".rjust(6) for n in SHOW) + " | best N (acc)")
for name, (curves, S) in tables.items():
    mean = curves.mean(axis=0)
    tag = "primary" if any(Path(p).stem == name for p in args.primary) else "control"
    print(f"{name + ' (' + tag + ')':<30} {len(curves):>4} " + " ".join(f"{mean[n - 1]:>6.3f}" for n in SHOW) + f" | {int(np.argmax(mean)) + 1} ({mean.max():.3f})")
    top = S[:, ::-1].mean(axis=0)
    print(f"{'':<30}      accuracy by score rank from the top: top-1 {top[0]:.3f} | 2-4 {top[1:4].mean():.3f} | 5-16 {top[4:16].mean():.3f} | 17-64 {top[16:64].mean():.3f}")

print(f"\nPRIMARY: accuracy at N={N0} minus accuracy at N=256 (positive = accuracy falls)")
prim = {Path(p).stem: tables[Path(p).stem][0][:, N0 - 1] - tables[Path(p).stem][0][:, 255] for p in args.primary}
for name, d in prim.items():
    print(f"  {name:<30} {fmt(d)}")
print(f"  {'pooled (' + str(len(prim)) + ' tables)':<30} {fmt(np.concatenate(list(prim.values())))}")

print(f"\nSECONDARY: accuracy at N={N0} minus accuracy at N=32 (comparable with the PPE tables)")
for name, (curves, _) in tables.items():
    print(f"  {name:<30} {fmt(curves[:, N0 - 1] - curves[:, 31])}")

if args.controls:
    print(f"\nCONTROLS (expected: no decline): accuracy at N={N0} minus accuracy at N=256")
    for p in args.controls:
        curves = tables[Path(p).stem][0]
        print(f"  {Path(p).stem:<30} {fmt(curves[:, N0 - 1] - curves[:, 255])}")
