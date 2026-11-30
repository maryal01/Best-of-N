# Data tables

All tables have the columns `question_id,score,correct`: one row per generated answer, `score` from a reward
model, `correct` = 1 if the answer is right. The analysis scripts group rows by `question_id`, so the row order
does not matter. Every math table has 256 answers per question.

| File | Content | Used by |
|---|---|---|
| `gsm8k_skywork.csv` | GSM8K, 1,319 questions, Skywork-Reward-V2-Qwen3-0.6B | `run_experiment.py` (default), `docs/` GSM8K results |
| `math500_Skywork-Reward-V2-Qwen3-0.6B.csv` | MATH-500, 500 questions, Skywork scorer | `experiments/real_data/`, `docs/` |
| `math500_reward-model-deberta-v3-large-v2.csv` | MATH-500, same answers, DeBERTa (weakest) scorer: the only table with a significant peak (N*=2) | `experiments/real_data/`, `docs/` |
| `math_skywork.csv` | Held-out MATH, 3,000 questions, Skywork scorer; **Manish's run** (Scholar) | README results table, `proof/verify_proof.py` |
| `math_skywork_gilbreth.csv` | The **same 3,000 questions, an independent second run** (Gilbreth, porsche, ferrari) | `docs/REAL_CURVES_RESULTS.md`, `docs/CALIBRATION_SWEEP_RESULTS.md` |
| `math_gilbreth_internlm.csv` | The same 3,000 held-out questions and answers as `math_skywork_gilbreth.csv`, re-scored with InternLM-2-1.8B (rows and `correct` flags identical) | `docs/REAL_CURVES_RESULTS.md`, `docs/CALIBRATION_SWEEP_RESULTS.md` |
| `math_gilbreth_deberta.csv` | The same 3,000 held-out questions and answers, re-scored with the DeBERTa reward model (rows and `correct` flags identical): replication of the MATH-500 + DeBERTa peak | `docs/REAL_CURVES_RESULTS.md`, `docs/CALIBRATION_SWEEP_RESULTS.md` |
| `mbpp_plus_*.csv`, `mbpp_plus_meta.csv` | Coding feasibility: PPE MBPP+ (32 answers per row), CodeScaler and DeBERTa scorers; meta = row to task and generator | `docs/REAL_CURVES_RESULTS.md` |
| `ppe_<dataset>_<scorer>.csv`, `ppe_<dataset>_meta.csv`, `ppe_<dataset>_groups.csv` | PPE Best-of-K MATH, MMLU-Pro, GPQA (512 questions x 32 answers) with InternLM-2-1.8B and Skywork-Reward-Llama-3.1-8B; meta = generator of each row, groups = which distinct question a row belongs to (512 rows are 430 / 500 / 303 distinct questions) | `docs/PPE_RESULTS.md` |
| `gen_{gpqa,mmlupro}_{internlm,skywork_llama}.csv` | Our own generation for the distinct PPE questions (GPQA 303, MMLU-Pro 500): 256 answers per question from Qwen2.5-7B-Instruct, correct = extracted letter equals the gold letter; the PPE extension beyond N = 32 | `docs/PPE_RESULTS.md` |
| `gen_{mbpp,humaneval}_<scorer>.csv` (all 12 combinations present; scorers: codescaler, deberta, skywork_v2_0.6b, skywork_v2_1.7b, internlm, skywork_llama) | Our own generation: 256 solutions per MBPP+ / HumanEval+ problem (Qwen2.5-Coder-1.5B), correct = passes EvalPlus base and plus tests | `docs/CODING_RESULTS.md` |
| `default64_table.csv`, `weak_*64_table.csv`, `table256.csv` | Early 100-question explorations | `proof/verify_proof.py` only |
| `*_accuracy_curve.png` | Plots written by `run_experiment.py` | none (derived) |

The two held-out files are two valid samples of the same experiment (same questions, generator, prompt, grader and
scorer; different random generations and hardware). They agree (best N 24 vs 29, no significant decline after N=64
in either), neither is "the correct one"; see `docs/REAL_CURVES_RESULTS.md`.

## Sweep and simulation numbers (`results/sweeps/`)

The calibration sweep and the synthetic simulations write the numbers behind their figures to `results/sweeps/<name>.csv` (one row per method and calibration size: mean regret, standard error, mean and median `N_hat`, floor, best N; format in `experiments/sweep_io.py`). They are deterministic (fixed seeds); rerun the sweeps with the same table order to get the documented numbers. Figures are rebuilt from these files, nothing is typed in by hand: `python experiments/figures/make_summary_figure.py` writes `docs/regret_summary.pdf` / `.png`.

Raw chunk outputs (`*_part<k>.csv`, 100 questions each) are intermediate results of the chunked jobs. They are not
tracked (`.gitignore`); the chunked jobs write them locally and the job header shows how to merge them
(`head -n 1` of one part, then `tail -n +2` of all parts). They can also be recovered from a merged table by
splitting on `question_id // 100`.
