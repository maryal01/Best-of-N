"""
Score the answers written by generate_mc.py with a reward model; output in the usual question_id,score,correct format.

The reward model sees the same text as on the PPE tables: the PPE prompt of the question and the answer.
Output: <out-dir>/gen_<gpqa|mmlupro>_<scorer>.csv with question_id (= the id of the distinct question), score, correct.

Run from the repo root on a GPU:
  python experiments/ppe/score_generated_mc.py --dataset GPQA --scorer internlm --answers gen/gpqa_shard0.jsonl gen/gpqa_shard1.jsonl ...
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from datasets import load_dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scorers import MODELS, load_scorer

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", required=True, choices=["GPQA", "MMLU-Pro"])
parser.add_argument("--scorer", required=True, choices=list(MODELS))
parser.add_argument("--answers", nargs="+", required=True)             # shard files, together covering every question
parser.add_argument("--start", type=int, default=0)                    # score only the questions START..END-1 (to split the work over GPUs)
parser.add_argument("--end", type=int, default=10**9)
parser.add_argument("--out-dir", default=str(Path(__file__).resolve().parents[2] / "results"))
args = parser.parse_args()

ds = load_dataset(f"lmarena-ai/PPE-{args.dataset}-Best-of-K", split="train")
prompts = list(dict.fromkeys(ds["prompt"]))                              # distinct questions, same order as in generate_mc.py
rows = sorted((r for path in args.answers for r in map(json.loads, open(path)) if args.start <= r["qid"] < args.end), key=lambda r: r["qid"])
end = min(args.end, len(prompts))
per_question = np.bincount([r["qid"] - args.start for r in rows])
assert len(per_question) == end - args.start and per_question.min() == per_question.max(), f"questions {len(per_question)} of {end - args.start}; answers per question {per_question.min()}-{per_question.max()}"
print(f"{len(rows)} answers, questions {args.start}..{end - 1} x {per_question[0]}; fraction correct {np.mean([r['correct'] for r in rows]):.3f}", flush=True)

score = load_scorer(args.scorer)
scores = score([(prompts[r["qid"]], r["answer"]) for r in rows])

tag = {"GPQA": "gpqa", "MMLU-Pro": "mmlupro"}[args.dataset]
part = f"_part{args.start}" if (args.start or args.end < len(prompts)) else ""            # a slice is saved as a part, to be merged
out = Path(args.out_dir) / f"gen_{tag}_{args.scorer}{part}.csv"
correct = np.array([r["correct"] for r in rows])
with open(out, "w") as f:
    f.write("question_id,score,correct\n")
    f.writelines(f"{r['qid']},{s},{r['correct']}\n" for r, s in zip(rows, scores))
print(f"saved {out.name}; mean score correct {scores[correct == 1].mean():.3f} vs wrong {scores[correct == 0].mean():.3f}", flush=True)
