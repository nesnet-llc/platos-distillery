"""Optional second opinion on benchmark answers from a local language model.

The benchmark scores with answer_judge.py, a rule judge that runs in a few
seconds on CPU. This script asks a local causal LM the same question, "does
this continuation give the expected answer as its answer?", and reports where
the two disagree. It never changes a report's scores: it writes a sidecar file
so a person can read the disagreements.

  python llm_judge.py --labels
        Judge tests/data/scoring_labels.json and print the model's agreement
        with the hand labels. Writes library/results/llm_judge_labels.json,
        which scoring_eval.py --llm-verdicts reads.

  python llm_judge.py --report library/results/benchmarks/<run>/report.json
        Judge every exact and paraphrase item of a saved run, both sides, and
        write llm_judge.json beside the report: counts, agreement with the
        rule judge, and every disagreement with both verdicts.

The model is library/weights/Qwen2.5-1.5B unless --model says otherwise. It is
a base model, so the prompt is a few graded examples followed by the item, and
the verdict is whichever of " Yes" and " No" the model finds more likely. It
uses the GPU when there is one: do not run it while a bake or benchmark holds
the card.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import answer_judge

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "library" / "weights" / "Qwen2.5-1.5B"
LABELS = ROOT / "tests" / "data" / "scoring_labels.json"
LABEL_OUT = ROOT / "library" / "results" / "llm_judge_labels.json"
FACTS = ROOT / "library" / "facts" / "facts_training_500.json"

INSTRUCTION = (
    "Each item is a sentence start written by a person, the words a model wrote "
    "to continue it, and the expected answer. Grade Yes when the model's "
    "continuation gives the expected answer (or another name for the same "
    "thing) as its answer. Grade No when it gives a different answer first, "
    "gives no answer, only mentions the expected answer while talking about "
    "something else, or takes the answer back.\n\n"
)

# Graded examples. None of them is a prompt from the facts file.
SHOTS = (
    ("The tallest mountain on Earth is", "Mount Everest, which is in Nepal.", "Mount Everest", "Yes"),
    ("The gas that plants absorb from the air is", "a gas.\n\nCarbon dioxide is a gas", "carbon dioxide", "No"),
    ("Who painted The Starry Night?", "The Starry Night was painted by Vincent van Gogh in 1889.", "Vincent van Gogh", "Yes"),
    ("The largest ocean on Earth is the", "Atlantic, and the deepest ocean is the Pacific.", "Pacific", "No"),
    ("A koala is a", "animal that lives in trees. It is a marsupial.", "marsupial", "Yes"),
    ("The painter of the Mona Lisa is", "a man of great talent. Leonardo da Vinci was born in 1452.", "Leonardo da Vinci", "No"),
    ("Who discovered penicillin?", "Fleming discovered it in 1928.", "Alexander Fleming", "Yes"),
    ("The national bird of the United States is the", "turkey, not the bald eagle.", "bald eagle", "No"),
)


def _item_text(prompt: str, continuation: str, answer: str) -> str:
    continuation = " ".join(continuation.split())
    return f"Start: {prompt}\nContinuation: {continuation}\nExpected: {answer}\nCorrect:"


def build_prompt(prompt: str, continuation: str, answer: str) -> str:
    parts = [INSTRUCTION]
    for shot_prompt, shot_text, shot_answer, grade in SHOTS:
        parts.append(_item_text(shot_prompt, shot_text, shot_answer) + f" {grade}\n\n")
    parts.append(_item_text(prompt, continuation, answer))
    return "".join(parts)


class LLMJudge:
    def __init__(self, model_path: Path = DEFAULT_MODEL, device: str | None = None, batch_size: int = 8):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=dtype).to(self.device).eval()
        self.batch_size = batch_size
        self.yes_id = self._single_token(" Yes")
        self.no_id = self._single_token(" No")

    def _single_token(self, text: str) -> int:
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if len(ids) != 1:
            raise SystemExit(f"{text!r} is {len(ids)} tokens for this tokenizer; the judge needs one.")
        return ids[0]

    def p_yes(self, items: list[tuple[str, str, str]]) -> list[float]:
        """items are (prompt, continuation, answer). Returns P(Yes | Yes or No)."""
        torch = self.torch
        out: list[float] = []
        for start in range(0, len(items), self.batch_size):
            chunk = [build_prompt(*item) for item in items[start : start + self.batch_size]]
            encoded = self.tokenizer(chunk, return_tensors="pt", padding=True).to(self.device)
            with torch.inference_mode():
                logits = self.model(**encoded).logits[:, -1, :]
            pair = torch.stack([logits[:, self.yes_id], logits[:, self.no_id]], dim=-1).float()
            out.extend(torch.softmax(pair, dim=-1)[:, 0].tolist())
            print(f"  judged {min(start + self.batch_size, len(items))}/{len(items)}", end="\r", flush=True)
        print(flush=True)
        return out


def _key(prompt: str, answer: str, generation: str) -> str:
    return f"{prompt}\x1f{answer}\x1f{generation}"


def judge_labels(judge: LLMJudge, labels_path: Path, out_path: Path) -> None:
    items = json.loads(labels_path.read_text(encoding="utf-8"))["items"]
    probs = judge.p_yes([(i["prompt"], i["generation"], i["answer"]) for i in items])
    verdicts = {_key(i["prompt"], i["answer"], i["generation"]): p >= 0.5 for i, p in zip(items, probs)}
    agree = sum(verdicts[_key(i["prompt"], i["answer"], i["generation"])] == (i["label"] == "correct") for i in items)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"model": str(judge.model.name_or_path), "verdicts": verdicts, "p_yes": probs}, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"LLM judge agrees with the hand labels on {agree}/{len(items)} ({agree / len(items):.1%}).")
    print(f"Wrote {out_path}. Run: python scoring_eval.py --llm-verdicts {out_path}")


def judge_report(judge: LLMJudge, report_path: Path, facts_path: Path) -> dict:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    pool = answer_judge.relation_pool(json.loads(facts_path.read_text(encoding="utf-8"))) if facts_path.is_file() else {}
    jobs = []
    for task in report.get("tasks", []):
        if task.get("id") not in ("exact_recall", "paraphrase_recall") or not task.get("items"):
            continue
        for item in task["items"]:
            for side in ("base", "edited"):
                text = item.get(f"{side}_generation")
                if text is None:
                    continue
                rule = answer_judge.judge_row(item, text, pool)
                jobs.append({"task": task["id"], "side": side, "prompt": item["prompt"], "answer": item["answer"], "generation": text, "rule": rule.hit, "rule_reason": rule.reason})
    probs = judge.p_yes([(j["prompt"], j["generation"], j["answer"]) for j in jobs])
    disagreements = []
    agree = 0
    for job, p in zip(jobs, probs):
        job["llm_p_yes"] = round(p, 4)
        job["llm"] = p >= 0.5
        if job["llm"] == job["rule"]:
            agree += 1
        else:
            disagreements.append(job)
    summary = {
        "model": str(judge.model.name_or_path),
        "rule_scorer": answer_judge.VERSION,
        "judged": len(jobs),
        "agree": agree,
        "agreement": agree / len(jobs) if jobs else None,
        "llm_yes_rule_no": sum(1 for d in disagreements if d["llm"]),
        "llm_no_rule_yes": sum(1 for d in disagreements if not d["llm"]),
        "disagreements": disagreements,
    }
    out = report_path.with_name("llm_judge.json")
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Rule judge and LLM agree on {agree}/{len(jobs)} ({summary['agreement']:.1%}). Wrote {out}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--labels", nargs="?", const=LABELS, type=Path)
    target.add_argument("--report", type=Path)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--facts", type=Path, default=FACTS)
    parser.add_argument("--out", type=Path, default=LABEL_OUT)
    args = parser.parse_args()
    judge = LLMJudge(args.model, args.device, args.batch_size)
    if args.labels is not None:
        judge_labels(judge, args.labels, args.out)
    else:
        judge_report(judge, args.report, args.facts)


if __name__ == "__main__":
    sys.exit(main())
