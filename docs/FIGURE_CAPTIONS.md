# Suggested captions for the regret figures

Figures are rebuilt from `results/sweeps/*.csv` by `experiments/figures/make_summary_figure.py` (no hand-typed numbers).
Regret = accuracy lost by using the estimated best N instead of the real best N on held-out questions, in percentage points (pp); mean over 1,000 random splits.

## Main figure (`regret_summary.pdf` 2 x 2, `regret_summary_1x4.pdf` 1 x 4)

**Figure 1: Estimating the optimal sampling budget from finite calibration data.** Mean regret of the estimated best N against the number of calibration responses or questions, for equal-mass levels (K=3, K=5), levels with a thin top slice (K=3 top 5%), the dyadic layout (K=6, level masses halving towards the top) and the direct empirical method. (a) Synthetic worlds with a rare harmful top score level (p3 = 0.10, 0.03, 0.01): a rare level is often missed in small samples and regret grows sharply. (b) Synthetic world whose accuracy falls over the top 5% of the scores: equal-mass levels cannot resolve the tail and keep a regret of about 27 pp however much data is used, whereas the dyadic layout falls below the direct method. (c) MATH held-out (3,000 questions) with the DeBERTa reward model, a real peak at N = 3: the level layouts are better than the direct method with up to about 100 calibration questions, the direct method wins from about 400. The layouts were fixed before this table was scored. (d) PPE-MATH with InternLM-2-1.8B (430 distinct questions, one randomly chosen generator row per question, N <= 32, calibration pool of 86 questions): three equal levels keep a full-data regret of 2.61 pp, the dyadic layout 0.05 pp. **The dyadic layout was proposed after the PPE tables had been inspected, so panel (d) is exploratory.** The decline of accuracy after the peak is not statistically significant on PPE-MATH (2.58 pp, 95% interval [-0.6, 5.7] pp).

## Appendix figure (`regret_appendix.pdf`)

**Figure A1: The other real-data tables.** Same layouts and method as Figure 1. The title of each panel gives the real best N (median over the evaluation splits). Equal-mass levels win where the peak is wide or flat (MATH-3000 with Skywork or InternLM at small n), the direct method wins on PPE-MMLU-Pro at every size, and on GSM8K and Skywork, where the real curve is monotone (best N = 256), regret is small for all methods. The dyadic layout is therefore competitive but not uniformly best.

## Control version with GSM8K (`regret_summary_gsm8k.pdf`, `regret_summary_gsm8k_1x4.pdf`)

Panel (d) is GSM8K with Skywork-0.6B, a monotone setting: the layout with a thin top slice has the lowest regret there because it concludes that accuracy keeps rising, which is true (best N = 256), not because its bin placement is better.
