"""
Generate many answers to the multiple-choice questions of PPE-GPQA / PPE-MMLU-Pro, to look at Best-of-N beyond N = 32.

The questions are the DISTINCT prompts of lmarena-ai/PPE-<dataset>-Best-of-K (GPQA 303, MMLU-Pro 500), in order of first
appearance (the same order as results/ppe_<dataset>_groups.csv), with the PPE prompt as the user message ("... finish your
answer with 'the answer is (X)'"), so the format is the one the PPE answers were written for. Correct = the extracted
letter equals the gold letter.

One JSON line per answer: {"qid", "answer", "pred", "correct"}. Run from the repo root on a GPU, in slices of the question list:
  python experiments/ppe/generate_mc.py --dataset GPQA --start 0 --end 76 --out gen/gpqa_shard0.jsonl
"""
import argparse
import json
import re
from pathlib import Path

from datasets import load_dataset
from vllm import LLM, SamplingParams

LETTERS = "ABCDEFGHIJ"


def extract_letter(text):
    """The answer letter of a reply: last 'answer is (X)', else last 'Answer: X', else the last standalone capital letter A-J."""
    for pattern in [r"answer is \(?([A-J])\)?", r"[Aa]nswer:\s*\(?([A-J])\)?", r"\b([A-J])\b"]:
        found = re.findall(pattern, text)
        if found:
            return found[-1]
    return None


parser = argparse.ArgumentParser()
parser.add_argument("--dataset", required=True, choices=["GPQA", "MMLU-Pro"])
parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
parser.add_argument("--start", type=int, default=0)
parser.add_argument("--end", type=int, default=10**9)
parser.add_argument("--n", type=int, default=256)
parser.add_argument("--max-tokens", type=int, default=1024)
parser.add_argument("--gpu-mem", type=float, default=0.5)
parser.add_argument("--out", required=True)
args = parser.parse_args()

# ---------- the distinct questions, in order of first appearance, with their gold letters ----------
ds = load_dataset(f"lmarena-ai/PPE-{args.dataset}-Best-of-K", split="train")
gold_of = ds["correct_choice"] if args.dataset == "GPQA" else ds["answer"]
seen = {}
for prompt, gold in zip(ds["prompt"], gold_of):
    seen.setdefault(prompt, gold)
questions = list(seen.items())[args.start:args.end]                       # [(prompt, gold letter), ...]
first_qid = args.start
print(f"{args.dataset}: {len(seen)} distinct questions; this shard {len(questions)} (ids {first_qid}..{first_qid + len(questions) - 1}) x {args.n}", flush=True)

# ---------- generate ----------
llm = LLM(args.model, dtype="bfloat16", gpu_memory_utilization=args.gpu_mem, max_model_len=4096)
tok = llm.get_tokenizer()
prompts = [tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True) for q, _ in questions]
outputs = llm.generate(prompts, SamplingParams(n=args.n, temperature=0.8, top_p=0.95, max_tokens=args.max_tokens))

Path(args.out).parent.mkdir(parents=True, exist_ok=True)
rows = [{"qid": first_qid + i, "answer": o.text, "pred": extract_letter(o.text), "correct": int(extract_letter(o.text) == gold)}
        for i, ((_, gold), out) in enumerate(zip(questions, outputs)) for o in out.outputs]
with open(args.out, "w") as f:
    f.writelines(json.dumps(r) + "\n" for r in rows)
unparsed = sum(r["pred"] is None for r in rows)
print(f"saved {args.out}: {len(rows)} answers, fraction correct {sum(r['correct'] for r in rows) / len(rows):.3f}, no letter found in {unparsed}", flush=True)
