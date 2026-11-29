# When Does More Sampling Hurt? Estimating the Optimal N in Best-of-N Selection from Finite Data

Baris Sarper Tezcan, Merve Rabia Barin, Manish Aryal · CS578 Statistical Machine Learning · **draft**

## Abstract

Best-of-N (BoN) samples N answers, scores them with an imperfect verifier and keeps the best-scored one. If the verifier is imperfect, accuracy can first rise and then fall as N grows (reward over-optimization), so there is an optimal N. We study how well this optimal N can be estimated from a finite calibration set that has verifier scores and true correctness. We use a discrete K-level verifier model with an exact formula for the accuracy of BoN, estimate its parameters from calibration data, and measure the **regret** of the estimated N against the true optimum. In synthetic worlds a rare, harmful top score level is often missed in small samples, which sends the estimate to the largest N and costs up to 0.25 accuracy. On real data (GSM8K, MATH, MATH-500, PPE benchmarks and code, 6 reward models), over-optimization exists but is usually small (about 0.01 to 0.05 accuracy), clearly significant only with the weakest scorer (a pre-registered replication on 3,000 new questions confirms it) and otherwise at most borderline when pooled. The K-level model beats a direct empirical estimate when there are very few calibration questions, **provided its levels resolve the top tail of the scores**; equal-mass levels fail there, and a "dyadic" layout (one level per power of two N) matches the empirical method.

## 1. Question and model

BoN keeps the candidate with the highest verifier score S. Let the score take K ordered levels `s_1 < ... < s_K` with probabilities `p_j = P(S = s_j)` and let `m_j = E[U | S = s_j]` be the expected true utility (U in {0,1}: correct) at level j. With `F_j = p_1 + ... + p_j`, the probability that the winner of N answers is at level j is `F_j^N - F_{j-1}^N`, so

`V(N) = E[U of the kept answer] = sum_j m_j (F_j^N - F_{j-1}^N)`.

For K = 3 this is `m_3 + (m_2 - m_3) a^N + (m_1 - m_2) b^N` with `a = p_1 + p_2`, `b = p_1` (checked by Monte Carlo; monotonicity and the optimal N are analysed in `proof/`). Over-optimization is the case `m_K < m_{K-1}`: the top scores are less reliable than the next ones.

**Estimation.** From n labeled answers we estimate `p_j` (fractions) and `m_j` (mean utility per level), plug them into V(N) and take `N_hat = argmax`. **Regret** = `V(N*) - V(N_hat)` on the true curve, so it measures the accuracy lost, not the distance between N values. On real tables the levels are **rank bins within each question** (reward scores are not comparable across questions); with equal bin sizes `p_j` is known and only `m_j` is estimated.

**Baseline.** The direct empirical method uses the same calibration questions to compute the real BoN curve (exact, without replacement) and takes its argmax.

## 2. Data and setup

| Data | Questions x answers | Generator, scorers |
|---|---|---|
| GSM8K | 1,319 x 256 | Qwen2.5-Math-1.5B-Instruct (T=0.8, top-p 0.95); Skywork-Reward-V2-Qwen3-0.6B |
| MATH-500 | 500 x 256 | same generator; Skywork-0.6B and DeBERTa (OpenAssistant reward-model-deberta-v3-large-v2, weakest) |
| MATH held-out | 3,000 x 256 (two independent runs: ours and Manish's) | same; Skywork-0.6B, re-scored with InternLM-2-1.8B |
| PPE Best-of-K | MATH, MMLU-Pro, GPQA: 512 rows x 32 each (430 / 500 / 303 distinct questions), four generators | InternLM-2-1.8B, Skywork-Reward-Llama-3.1-8B (the pairs of Khalaf et al.) |
| Code (own generation) | HumanEval+ 164 x 256, MBPP+ 378 x 256 | Qwen2.5-Coder-1.5B-Instruct; EvalPlus base + plus tests in a sandbox; 6 reward models |

Correctness: number match (GSM8K), symbolic comparison with `math_verify` (MATH), unit tests (code). Details of every table: `results/README.md`.

## 3. Results

### 3.1 Synthetic: estimating N from finite data (K = 3)

Fixed `m = (0.2, 0.7, 0.3)`, three regimes of the rare top level, 1,000 random calibration sets per cell, mean regret ([`SIMULATION_RESULTS.md`](SIMULATION_RESULTS.md)):

| n calibration samples | p3 = 0.10 (N* = 4) | p3 = 0.03 (N* = 5) | p3 = 0.01 (N* = 7) |
|---|---|---|---|
| 50 | 0.028 | 0.125 | 0.251 |
| 100 | 0.010 | 0.051 | 0.188 |
| 500 | 0.001 | 0.003 | 0.022 |
| 1000 | 0.001 | 0.001 | 0.004 |

![synthetic](simulation.png)

**Mechanism.** If the top level is not in the sample (p3 = 0.01, n = 50: 61% of the sets), its estimated mass is 0, the estimated curve is increasing, N_hat goes to the largest N, which is worse than N = 1 on the true curve. With K = 3, 5, 10, 20 true levels, more levels need more data (K = 20 needs about twice the data of K = 3 for the same regret); merging the levels of a 20-level world into 3 or 5 groups hides the harmful top level and leaves a regret of 0.28 that more data cannot remove ([`K_LEVEL_SIMULATION_RESULTS.md`](K_LEVEL_SIMULATION_RESULTS.md)).

### 3.2 Does BoN over-optimize on real data?

| Setting | Best N | Accuracy N=1 / best / N=max | Decline after the best N (95% CI) |
|---|---|---|---|
| GSM8K + Skywork-0.6B | 256 | 0.853 / 0.909 / 0.909 | none, monotone |
| MATH-500 + Skywork-0.6B | 70 | 0.749 / 0.810 / 0.798 | 0.012 [-0.001, 0.026] |
| **MATH-500 + DeBERTa** | **2** | 0.749 / 0.751 / 0.702 | **0.049 [0.026, 0.073]** |
| **MATH held-out + DeBERTa (replication)** | **3** | 0.758 / 0.764 / 0.728 | **pre-registered N=2 to 256: 0.0357 [0.026, 0.046]** |
| MATH held-out (3,000) + Skywork-0.6B, ours | 29 | 0.758 / 0.814 / 0.810 | pre-registered N=64 to 256: 0.0024 [-0.003, 0.008] |
| MATH held-out (3,000) + Skywork-0.6B, Manish's run | 24 | 0.758 / 0.812 / 0.808 | 0.0028 [-0.003, 0.009] |
| Own generation, MMLU-Pro + InternLM-2-1.8B (500 questions, N <= 256) | 256 | 0.543 / 0.594 / 0.594 | pre-registered N=8 to 256: -0.022 [-0.052, +0.009] (accuracy rises, no decline) |
| Own generation, GPQA + Skywork-Llama-3.1-8B (303 questions, N <= 256) | 256 | 0.341 / 0.442 / 0.442 | -0.054 [-0.094, -0.015] (accuracy rises) |
| MATH held-out + InternLM-2-1.8B | 15 | 0.758 / 0.783 / 0.776 | pre-registered N=11 to 256: 0.0077 [-0.0004, 0.0158] |
| PPE MATH + InternLM-2-1.8B (430 questions, N <= 32) | 7 | 0.346 / 0.397 / 0.371 | 0.026 [-0.006, 0.057] |
| PPE MMLU-Pro + InternLM-2-1.8B (500 questions) | 13 | 0.477 / 0.518 / 0.500 | 0.018 [-0.005, 0.042] |
| PPE GPQA + Skywork-Llama-3.1-8B (303 questions) | 12 | 0.405 / 0.458 / 0.448 | 0.009 [-0.016, 0.034] |
| Code (HumanEval+, MBPP+), 6 scorers, N <= 256 | 26 to 256 (DeBERTa: 2, uninformative) | rising, flat after N of about 30 to 100 | pooled N=32 to 256: no scorer significant (CodeScaler +0.006 [-0.013, 0.025]) |

- **A clear, significant peak only with the weakest scorer** (MATH-500 + DeBERTa). It **replicates on 3,000 new questions** (pre-registered test, section 5).
- **The three pairs of Khalaf et al. all rise and fall within N <= 32** (GPQA only slightly: 0.009), but no decline is significant alone (430, 500 and 303 distinct questions; about 1,300 to 9,500 would be needed). Pooled over the three pairs, counting every distinct question once and choosing N on the other pairs, the decline is **+0.016, 95% CI [-0.0001, +0.033]: borderline**; with N = 8 fixed it is +0.018 [+0.0002, +0.035] ([`PPE_RESULTS.md`](PPE_RESULTS.md)). The PPE tables have 512 rows but repeat questions (MATH 430, MMLU-Pro 500, GPQA 303 distinct); an earlier version of this analysis counted rows and found a clearer effect.
- **Strong scorers show no measurable over-optimization:** Skywork on MATH and GSM8K (two independent runs agree), and six reward models on code up to N = 256 ([`CODING_RESULTS.md`](CODING_RESULTS.md)). On the same 3,000 answers the weaker scorer (InternLM) falls more than Skywork (0.0077 vs 0.0014), as expected, but the difference is not significant.
- **The stakes are small:** choosing a wrong N costs at most about 0.02 to 0.05 accuracy in these settings.

### 3.3 Calibration sweep on real data: K-level model vs the direct empirical method

Split the questions 80% (truth) / 20% (calibration pool), use the first n questions of the pool, 1,000 random splits; mean regret ([`CALIBRATION_SWEEP_RESULTS.md`](CALIBRATION_SWEEP_RESULTS.md), [`PPE_RESULTS.md`](PPE_RESULTS.md)):

| Table (real best N) | Layout | n = 10 | 25 | 50 | 100 | Floor |
|---|---|---|---|---|---|---|
| MATH-500 + DeBERTa (2) | K=3 equal | 0.0105 | 0.0093 | 0.0079 | 0.0063 | 0.0004 |
| | K=5 equal | 0.0107 | 0.0082 | 0.0062 | 0.0042 | 0.0000 |
| | K=6 dyadic | 0.0156 | 0.0115 | 0.0089 | 0.0048 | 0.0004 |
| | Empirical | 0.0170 | 0.0112 | 0.0070 | 0.0033 | |
| MATH held-out + DeBERTa (3) | K=3 equal | 0.0127 | 0.0121 | 0.0109 | 0.0103 | 0.0019 |
| | K=5 equal | 0.0113 | 0.0097 | 0.0076 | 0.0050 | 0.0000 |
| | K=3 top 5% | 0.0129 | 0.0095 | 0.0067 | 0.0036 | 0.0007 |
| | K=6 dyadic | 0.0122 | 0.0089 | 0.0061 | 0.0034 | 0.0004 |
| | Empirical | 0.0161 | 0.0118 | 0.0079 | 0.0046 | |
| PPE MATH + InternLM (7; 430 distinct questions, pool 86) | K=3 equal | 0.0252 | 0.0237 | 0.0247 | | 0.0261 |
| | K=5 equal | 0.0209 | 0.0185 | 0.0186 | | 0.0257 |
| | K=3 top 5% | 0.0196 | 0.0147 | 0.0131 | | 0.0002 |
| | K=6 dyadic | 0.0182 | 0.0132 | 0.0111 | | 0.0005 |
| | Empirical | 0.0183 | 0.0141 | 0.0121 | | |

![calibration sweep](calibration_sweep.png)
![PPE sweep](ppe_sweep.png)

- **With very few calibration questions (10 to 25) the K-level model beats the empirical method** (MATH-500 + DeBERTa: 0.0105 vs 0.0170 at n = 10): pooling answers into a few levels smooths a noisy argmax. With more data the empirical method catches up (n = 100: 0.0033 vs 0.0042 to 0.0063).
- **Equal-mass levels fail on tables with a peak** when their top level is wider than the tail where accuracy falls (PPE MATH and MMLU-Pro: floors 0.016 to 0.026, the loss from always using N = 32), because they merge the harmful tail into a level that looks good.
- **The dyadic layout** (bottom 50%, 25%, 12.5%, 6.25%, 3.1%, 3.1%: one level per power of two N) has a floor of 0.0005 to 0.0007 on the two peaked PPE tables (MATH, MMLU-Pro) and is on par with the empirical method (slightly better on MATH, 0.0111 vs 0.0121 at n = 50; slightly worse on MMLU-Pro, 0.0110 vs 0.0094 at n = 100).

### 3.4 Synthetic test of the layout

World with a continuous score and an over-optimized tail covering the top 20%, 5% or 1% (N* = 3, 7, 16), exact true curve ([`LAYOUT_SIMULATION_RESULTS.md`](LAYOUT_SIMULATION_RESULTS.md)). Floors (regret with unlimited data): K=3 equal 0.22 to 0.27 in every world; K=5 equal 0.003 / 0.27 / 0.22; K=3 top 5% 0.003 / 0.001 / 0.22; **dyadic at most 0.003 everywhere**. The dyadic layout also beats the empirical method with few data (for example 0.0073 vs 0.0251 at n = 1000 for the 5% tail), but when the tail (1%) is narrower than its finest level (3.1%) it converges slowly and the empirical method wins from about n = 300.

![layout simulation](layout_simulation.png)

## 4. Discussion

1. **When does more sampling hurt?** With a weak scorer (DeBERTa on MATH) clearly; with the reasoning-benchmark pairs of Khalaf et al. by about 0.01 to 0.03 on the pre-generated PPE answers (borderline when pooled), but not with our own generation of the same questions, where accuracy keeps rising to N = 256 (pre-registered test); with strong scorers hardly measurably. The effect is largest when the scorer is weak and the questions are hard.
2. **Estimating the best N from little data is hard exactly when the harmful part of the scores is rare:** it is missed in small samples, and the estimate then runs to the largest N.
3. **The model is useful, but its levels matter more than its K.** It must resolve the part of the score distribution that BoN looks at (the top 1/N). A rule that does so without knowing the tail width (dyadic levels) removes most of the floor.
4. **Honest framing:** over-optimization effects are small in most real settings and often need pooling to be significant; the contribution is the finite-data analysis and the layout result, not a claim that reward hacking is large.

**Limitations.** One generator family per setting (the PPE rows mix four generators and repeat questions; our own PPE extension uses a single open generator, Qwen2.5-7B-Instruct, and finds no peak, so the PPE peaks may depend on the PPE generators); discrete correctness (0/1); rank levels need many answers per question (the top 3% of 32 answers is one answer); calibration questions share their 256 answers, so the effective sample size is smaller than the number of answers; the dyadic layout was proposed after seeing that coarse levels fail on the PPE tables (a post hoc but generic rule, tested afterwards on independent synthetic worlds); declines are mostly not significant by themselves.

## 5. Replication of the MATH-500 + DeBERTa peak

The only clearly significant peak (N* = 2, loss 0.049 on MATH-500) was tested on new questions. **Pre-registered** before any score existed (commit `ad5aeb5`): accuracy at N = 2 minus accuracy at N = 256 on our 3,000 held-out MATH questions scored with DeBERTa; the peak replicates if the lower bound of the 95% interval is above 0.

**Result: replicated.** The decline is **+0.0357, 95% CI [+0.026, +0.046]**; the curve rises to N = 3 (0.764) and falls to 0.728 at N = 256 (MATH-500: 0.751 and 0.702). The rank profile falls towards the top of the ranking (top-ranked answer 0.728, ranks 2 to 4 0.744, ranks 5 to 16 0.755, ranks 17 to 64 0.766). On the same answers the stronger scorers (Skywork-0.6B, InternLM-2-1.8B) do not fall from N = 2, so it is the weakest scorer that over-optimizes. The calibration sweep on this table (K-level layouts vs the empirical method, 600 calibration questions at most) repeats the MATH-500 finding: the K-level layouts are better with 10 to 100 questions (dyadic 0.0122 vs 0.0161 at n = 10) and the empirical method wins slightly with 200 or more (0.0002 vs 0.0005 at n = 600) ([`CALIBRATION_SWEEP_RESULTS.md`](CALIBRATION_SWEEP_RESULTS.md)).

## 6. Reproducibility

Everything is in the repository: `docs/EXPERIMENTS.md` (index and status), one `*_RESULTS.md` per experiment, `results/README.md` (every table), `experiments/` (code), `jobs/` (chunked generation and scoring), `scorers.py` (reward models). All random draws are seeded; the tables are the `question_id,score,correct` files in `results/`, so every figure is recomputed in minutes from them with `experiments/real_data/calibration_sweep.py` and the synthetic scripts.
