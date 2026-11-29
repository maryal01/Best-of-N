# PPE Best-of-K: the reward-model pairs of Khalaf et al.

**Question:** do the dataset / reward-model pairs that "Inference-Time Reward Hacking in Large Language Models" (Khalaf et al., NeurIPS 2025) uses show over-optimization (accuracy rises, then falls as N grows)? And how does our K-level method do on them?

Code: [`score_ppe.py`](../experiments/ppe/score_ppe.py), [`decline_tests.py`](../experiments/ppe/decline_tests.py), [`calibration_sweep.py`](../experiments/real_data/calibration_sweep.py) · Data: `results/ppe_<dataset>_<scorer>.csv`, `results/ppe_<dataset>_meta.csv`, `results/ppe_<dataset>_groups.csv`

## Data and scorers

- Pre-generated `lmarena-ai/PPE-{MATH, MMLU-Pro, GPQA}-Best-of-K`: 512 rows each, 32 answers per row from ONE generator (gemma-2-9b-it, gpt-4o-mini, Llama-3-8B-Instruct or claude-3-haiku, 128 rows each), with a correctness flag. So N <= 32.
- **The 512 rows are not 512 different questions:** the same question is answered by several generators in several rows. Distinct questions: **MATH 430, MMLU-Pro 500, GPQA 303** (`results/ppe_<dataset>_groups.csv` maps every row to its question). An earlier version of this page counted rows as questions; all numbers below count every **distinct question once** (the rows of a repeated question are averaged first), tests resample questions, and the calibration sweep keeps one random row per question so that no question is in the calibration and the eval part at once.
- Scorers: `internlm/internlm2-1_8b-reward` (InternLM-2 1.8B) and `Skywork/Skywork-Reward-Llama-3.1-8B`. The paper's text states that GPQA + Skywork-Llama-3.1 8B shows hacking; for the other pairs it gives no per-N numbers in the text (only in figures we could not read).
- Details: Skywork-Llama is scored in fp16 with BOS added by the tokenizer (batched vs single scores: max difference 0.047, correlation 0.999998). InternLM answers longer than 8,192 tokens (about 0.1%, degenerate repetitions) keep their last 8,192 tokens.

## Best-of-N curves

Accuracy of the kept answer (exact, N answers drawn without replacement), every distinct question counted once.

| Dataset + scorer | Questions | Mean score correct vs wrong | N=1 | N=2 | N=4 | N=8 | N=16 | N=32 | Best N (acc) | Peak minus N=32 |
|---|---|---|---|---|---|---|---|---|---|---|
| **MATH + InternLM-2-1.8B** | 430 | -0.33 vs -0.70 | 0.346 | 0.377 | 0.394 | 0.397 | 0.386 | 0.371 | **7** (0.397) | 0.026 |
| **MMLU-Pro + InternLM-2-1.8B** | 500 | +0.01 vs -0.20 | 0.477 | 0.503 | 0.513 | 0.517 | 0.518 | 0.500 | **13** (0.518) | 0.018 |
| **GPQA + Skywork-Llama-3.1-8B** | 303 | +1.35 vs -2.80 | 0.405 | 0.430 | 0.445 | 0.456 | 0.456 | 0.448 | **12** (0.458) | 0.009 |
| MATH + Skywork-Llama (control) | 430 | +7.81 vs -2.54 | 0.346 | 0.415 | 0.462 | 0.487 | 0.495 | 0.499 | 32 (0.499) | none, monotone |
| MMLU-Pro + Skywork-Llama (control) | 500 | -3.29 vs -9.63 | 0.477 | 0.537 | 0.577 | 0.603 | 0.622 | 0.628 | 28 (0.628) | none, monotone |
| GPQA + InternLM-2-1.8B (control) | 303 | +0.28 vs +0.10 | 0.405 | 0.420 | 0.427 | 0.429 | 0.429 | 0.435 | 32 (0.435) | none, flat |

- **All three pairs from the paper rise and fall inside N <= 32**, with a peak at N of 7 to 13; the loss by N=32 is 0.026 (MATH), 0.018 (MMLU-Pro) and only **0.009 (GPQA)**. Counting rows instead of questions makes the GPQA loss look larger (0.023, peak N=10): the rows of repeated questions (358 of 512) gain nothing from BoN at all (0.408 at N=1, 0.411 at N=32) while single-row questions gain 0.07, and those rows are counted several times.
- The pairs with the strong Skywork-Llama scorer on MATH and MMLU-Pro are monotone (controls).

## Is the decline real? Tests that count each question once

decline = accuracy at N0 minus accuracy at N=32; 95% bootstrap intervals over distinct questions ([`decline_tests.py`](../experiments/ppe/decline_tests.py)).

| Test | MATH + InternLM | MMLU-Pro + InternLM | GPQA + Skywork-Llama | Pooled (1,233 questions) |
|---|---|---|---|---|
| In-sample best N (optimistic; N0 = 7, 13, 12) | +0.0258 [-0.006, +0.057] | +0.0183 [-0.005, +0.042] | +0.0093 [-0.016, +0.034] | +0.0187 [+0.003, +0.034] (significant) |
| **N0 chosen on the OTHER two pairs (selection-free;** N0 = 12, 9, 8) | +0.0207 [-0.006, +0.047] | +0.0176 [-0.010, +0.046] | +0.0075 [-0.022, +0.037] | **+0.0162 [-0.0001, +0.0325] (borderline, not significant)** |
| Fixed N0 = 8 for all (post hoc) | +0.0252 [-0.006, +0.056] | +0.0172 [-0.012, +0.046] | +0.0075 [-0.022, +0.037] | +0.0176 [+0.0002, +0.0348] (borderline significant) |

- **No pair is significant alone, and the selection-free pooled test is borderline.** About 1,300 to 2,800 distinct questions would be needed for MATH and MMLU-Pro and about 9,500 for GPQA (we have 430, 500 and 303; pooled 1,233 against about 2,500).
- Counting every row once (as the page did before) gives a pooled selection-free decline of +0.0194 [+0.004, +0.035]; the question-level estimate is smaller and just misses significance, so the evidence that these three pairs over-optimize is **suggestive, not established**.
- **Follow-up on more questions:** the same MATH + InternLM pair on our 3,000 held-out MATH questions (stronger generator, N up to 256) shows the same shape with a smaller effect (0.008 by N=256, pre-registered test borderline): see [`REAL_CURVES_RESULTS.md`](REAL_CURVES_RESULTS.md).
- Consequence for the project: the stake of choosing N well in these settings is small (at most about 0.02 to 0.03 accuracy); the clear effect is the weak DeBERTa scorer on MATH (-0.049 on MATH-500, replicated on 3,000 questions: -0.036).

## Beyond N = 32: own generation (Qwen2.5-7B-Instruct, 256 answers per question)

The PPE tables stop at N = 32 (32 answers per question). To see what happens beyond, we generated 256 answers per question ourselves for the distinct PPE questions of the two weakest pairs (GPQA 303, MMLU-Pro 500) and scored them with the same reward models. Code: [`generate_mc.py`](../experiments/ppe/generate_mc.py), [`score_generated_mc.py`](../experiments/ppe/score_generated_mc.py), [`analyze_generated_mc.py`](../experiments/ppe/analyze_generated_mc.py); tables `results/gen_gpqa_<scorer>.csv`, `results/gen_mmlupro_<scorer>.csv`.

- **Setup.** The PPE prompt of each question as the user message ("... finish your answer with 'the answer is (X)'"), Qwen2.5-7B-Instruct with vLLM, temperature 0.8, top-p 0.95, at most 1,024 tokens, 256 answers per question. Correct = the extracted letter equals the gold letter (last "answer is (X)", else "Answer: X", else the last standalone capital letter); the 0.7% to 3.3% of answers without a letter (mostly cut at 1,024 tokens) count as wrong. Mean accuracy: GPQA 0.34, MMLU-Pro 0.54. Scorers: InternLM-2-1.8B and Skywork-Reward-Llama-3.1-8B (v0.1), on the PPE prompt and the answer. One row per distinct question, so no question is repeated.
- **The generator is not the one of PPE** (open Qwen2.5-7B-Instruct instead of gemma-2-9b, gpt-4o-mini, Llama-3-8B and claude-3-haiku), so a peak may move or disappear.
- **Pre-registered before any answer or score existed** (commit `df8721a`): primary test = accuracy at N0 = 8 (the selection-free N from PPE) minus accuracy at N = 256 for MMLU-Pro + InternLM, GPQA + Skywork-Llama and both pooled; a pair shows over-optimization if the lower bound of the 95% bootstrap interval is above 0. Secondary: N0 = 8 vs N = 32. Controls (flat or monotone on PPE): MMLU-Pro + Skywork-Llama, GPQA + InternLM.

Exact accuracy of the kept answer (N answers drawn without replacement from the 256), every question counted once:

| Dataset + scorer | Role | Questions | N=1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 | Best N (acc) | Rank profile: top-1 / 2-4 / 5-16 / 17-64 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MMLU-Pro + InternLM-2-1.8B | primary | 500 | 0.543 | 0.561 | 0.569 | 0.572 | 0.574 | 0.576 | 0.576 | 0.577 | 0.594 | 256 (0.594) | 0.594 / 0.566 / 0.576 / 0.570 |
| GPQA + Skywork-Llama-8B | primary | 303 | 0.341 | 0.361 | 0.376 | 0.388 | 0.397 | 0.404 | 0.409 | 0.419 | 0.442 | 256 (0.442) | 0.442 / 0.399 / 0.401 / 0.377 |
| MMLU-Pro + Skywork-Llama-8B | control | 500 | 0.543 | 0.582 | 0.608 | 0.623 | 0.633 | 0.640 | 0.647 | 0.651 | 0.649 | 145 (0.651) | 0.649 / 0.653 / 0.630 / 0.614 |
| GPQA + InternLM-2-1.8B | control | 303 | 0.341 | 0.350 | 0.353 | 0.352 | 0.350 | 0.349 | 0.348 | 0.350 | 0.353 | 256 (0.353) | 0.353 / 0.351 / 0.351 / 0.354 |

Tests (decline = accuracy at N0 minus accuracy at the later N; **a negative value means accuracy rises**; the script labels a result "significant" only when the lower bound is above 0, i.e. a significant decline):

| Test | MMLU-Pro + InternLM | GPQA + Skywork-Llama | Pooled |
|---|---|---|---|
| **Primary:** N=8 to N=256 | -0.0218 [-0.052, +0.009] | -0.0542 [-0.094, -0.015] | -0.0340 [-0.058, -0.010] |
| Secondary: N=8 to N=32 | -0.0035 [-0.012, +0.005] | -0.0159 [-0.026, -0.006] | |
| Control N=8 to N=256: MMLU-Pro + Skywork-Llama | -0.0260 [-0.052, -0.000] | | |
| Control N=8 to N=256: GPQA + InternLM | | -0.0012 [-0.040, +0.037] | |

- **No over-optimization up to N = 256 with our generator.** The pre-registered criterion (lower bound above 0) is met by no table. For both primary pairs accuracy keeps rising to N = 256 (MMLU-Pro 0.543 to 0.594, GPQA 0.341 to 0.442; GPQA's rise is significant), and the top-ranked answer is the most accurate rank group. The controls are flat (GPQA + InternLM) or plateau after N of about 100 (MMLU-Pro + Skywork-Llama: 0.651 at N=128, 0.649 at N=256).
- **The PPE peak (N of 7 to 13) does not reappear with our generator beyond N = 32.** It may depend on the generators of PPE (their answer style), or on that data; we do not refute it for those tables, we only find no decline for the same pairs on our own answers. This agrees with our other results: where we have a decline, it is with the weakest scorer (DeBERTa on MATH), not with these pairs.
- The small jump at N = 256 (MMLU-Pro + InternLM 0.577 at N = 128 to 0.594) is the exact top-1 accuracy: with N = 256 the best-scored answer of all 256 is always kept.

## Calibration sweep (K-level model vs direct empirical)

Same procedure as [`CALIBRATION_SWEEP_RESULTS.md`](CALIBRATION_SWEEP_RESULTS.md): 80% of the distinct questions as eval, 20% pool, up to 100 calibration questions (the pools have 86, 100 and 61 questions), 1000 splits, one random row per question; mean regret (accuracy lost vs the real best N on the eval questions).

![Calibration sweep on the PPE tables](ppe_sweep.png)

| Table (real best N, median) | Layout | n=10 | n=25 | n=50 | n=100 | Floor |
|---|---|---|---|---|---|---|
| MATH + InternLM (7) | K=3 equal | 0.0252 | 0.0237 | 0.0247 | | 0.0261 |
| | K=5 equal | 0.0209 | 0.0185 | 0.0186 | | 0.0257 |
| | K=3 top 5% | 0.0196 | 0.0147 | 0.0131 | | 0.0002 |
| | **K=6 dyadic** | 0.0182 | 0.0132 | 0.0111 | | 0.0005 |
| | Empirical (direct) | 0.0183 | 0.0141 | 0.0121 | | |
| MMLU-Pro + InternLM (12) | K=3 equal | 0.0216 | 0.0179 | 0.0159 | 0.0163 | 0.0197 |
| | K=5 equal | 0.0203 | 0.0166 | 0.0148 | 0.0145 | 0.0156 |
| | K=3 top 5% | 0.0209 | 0.0183 | 0.0166 | 0.0168 | 0.0193 |
| | **K=6 dyadic** | 0.0181 | 0.0147 | 0.0124 | 0.0110 | 0.0007 |
| | Empirical (direct) | 0.0162 | 0.0129 | 0.0110 | 0.0094 | |
| GPQA + Skywork-Llama (32) | K=3 equal | 0.0206 | 0.0131 | 0.0074 | | 0.0015 |
| | K=5 equal | 0.0194 | 0.0120 | 0.0061 | | 0.0015 |
| | K=3 top 5% | 0.0192 | 0.0137 | 0.0086 | | 0.0015 |
| | K=6 dyadic | 0.0184 | 0.0135 | 0.0090 | | 0.0007 |
| | Empirical (direct) | 0.0174 | 0.0137 | 0.0111 | | |
| MATH + Skywork-Llama, control (22) | K=3 equal | 0.0062 | 0.0032 | 0.0030 | | 0.0030 |
| | K=6 dyadic | 0.0100 | 0.0062 | 0.0052 | | 0.0013 |
| | Empirical (direct) | 0.0120 | 0.0081 | 0.0066 | | |

**Reading:**
- **Coarse equal-mass levels fail where there is a peak** (MATH and MMLU-Pro + InternLM): K=3 and K=5 equal put the top 33% / 20% of the answers in one level, but the peak lives in the top 5-10% (N* of 7 to 13 out of 32). They see a rising curve and choose N close to 32, so their regret equals the loss from N=32 (floors 0.016 to 0.026).
- **A layout that resolves the top tail fixes this.** The dyadic layout (bottom 50%, then 25%, 12.5%, 6.25%, 3.1%, 3.1%: one level per power of two N) has a floor of 0.0005 to 0.0007 on the two peaked tables. It is slightly better than the empirical method on MATH (0.0111 vs 0.0121 at n=50) and slightly worse on MMLU-Pro (0.0110 vs 0.0094 at n=100).
- **GPQA has no peak left once each question counts once** (the eval parts' best N has a median of 32, all floors <= 0.0015): the methods are tied there, with differences of a few thousandths.
- On the monotone control (MATH + Skywork-Llama) the best layout is K=3 equal; dyadic is better than the empirical method.
- **The dyadic layout was added after seeing that coarse levels fail on these tables** (post hoc), although as a rule it is generic (levels aligned with the N values that matter); it is tested on independent synthetic worlds in [`LAYOUT_SIMULATION_RESULTS.md`](LAYOUT_SIMULATION_RESULTS.md).
- Take-away: the K-level model is competitive with the direct empirical approach **only if the levels resolve the part of the score distribution that Best-of-N looks at**; K and the level masses are not free parameters.

## Caveats
- 303 to 500 distinct questions per table, each question answered by one to four generators, so questions are heterogeneous; 32 answers per question limit the resolution of rank levels (the top 3% is a single answer).
- N <= 32: the curves after the peak are short.
- GPQA + InternLM-2-1.8B is a weak scorer here (mean score +0.28 for correct vs +0.10 for wrong answers): the curve rises a little and is flat, with no peak.
