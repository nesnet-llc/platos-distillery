"""Measure the benchmark's answer scorers against hand-labelled generations.

Run: python scoring_eval.py
     python scoring_eval.py --llm-verdicts library/results/llm_judge_labels.json

tests/data/scoring_labels.json holds real generations from saved benchmark
reports with a person's verdict on each. This prints, for each scorer, how
often it agrees with that verdict, how many wrong answers it passes (false
pass) and how many right answers it fails (false fail). "truncated" labels
count as wrong, the benchmark's default; --truncated-correct counts them right.

Pure Python. No torch, so it runs on CPU next to a bake.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import answer_judge
from answer_match import asserts_answer, contains_bounded

ROOT = Path(__file__).resolve().parent
LABELS = ROOT / "tests" / "data" / "scoring_labels.json"
FACTS = ROOT / "library" / "facts" / "facts_training_500.json"


def load_labels(path: Path = LABELS) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["items"]


def pool_for(items: list[dict]) -> dict[str, list[str]]:
    rows = list(items)
    if FACTS.is_file():
        rows += json.loads(FACTS.read_text(encoding="utf-8"))
    return answer_judge.relation_pool(rows)


def scorers(pool: dict[str, list[str]]) -> dict:
    return {
        "loose (contains_bounded)": lambda item: contains_bounded(item["generation"], item["answer"]),
        "legacy strict (asserts_answer)": lambda item: asserts_answer(item["generation"], item["answer"]),
        f"judge ({answer_judge.VERSION})": lambda item: answer_judge.judge_row(item, item["generation"], pool).hit,
    }


def confusion(items: list[dict], predict, truncated_correct: bool = False) -> dict:
    tp = fp = fn = tn = 0
    for item in items:
        gold = item["label"] == "correct" or (truncated_correct and item["label"] == "truncated")
        guess = bool(predict(item))
        if guess and gold:
            tp += 1
        elif guess:
            fp += 1
        elif gold:
            fn += 1
        else:
            tn += 1
    n = len(items)
    return {
        "n": n,
        "agree": (tp + tn) / n if n else 0.0,
        "false_pass": fp,
        "false_fail": fn,
        "false_pass_rate": fp / (fp + tn) if fp + tn else 0.0,
        "false_fail_rate": fn / (tp + fn) if tp + fn else 0.0,
        "scored_accuracy": (tp + fp) / n if n else 0.0,
        "true_accuracy": (tp + fn) / n if n else 0.0,
    }


def slices(items: list[dict]) -> dict[str, list[dict]]:
    return {
        "held-out, uniform": [i for i in items if i["set"] == "heldout" and i["stratum"] == "uniform"],
        "held-out, all": [i for i in items if i["set"] == "heldout"],
        "dev, uniform": [i for i in items if i["set"] == "dev" and i["stratum"] == "uniform"],
        "dev, all": [i for i in items if i["set"] == "dev"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--labels", type=Path, default=LABELS)
    parser.add_argument("--truncated-correct", action="store_true")
    parser.add_argument(
        "--llm-verdicts",
        type=Path,
        default=None,
        help="Output of llm_judge.py --labels, to add the LLM judge as a column.",
    )
    args = parser.parse_args()
    items = load_labels(args.labels)
    table = scorers(pool_for(items))
    if args.llm_verdicts:
        verdicts = json.loads(args.llm_verdicts.read_text(encoding="utf-8"))["verdicts"]
        table["local LLM judge"] = lambda item, v=verdicts: v.get(llm_key(item), False)
    for name, rows in slices(items).items():
        print(f"\n{name} (n={len(rows)})")
        print(f"  {'scorer':34s} {'agree':>7s} {'false pass':>11s} {'false fail':>11s} {'scored acc':>11s} {'true acc':>9s}")
        for label, fn in table.items():
            c = confusion(rows, fn, args.truncated_correct)
            print(
                f"  {label:34s} {c['agree']:7.1%} {c['false_pass']:4d} ({c['false_pass_rate']:4.1%}) "
                f"{c['false_fail']:4d} ({c['false_fail_rate']:4.1%}) {c['scored_accuracy']:10.1%} {c['true_accuracy']:9.1%}"
            )


def llm_key(item: dict) -> str:
    return f"{item['prompt']}\x1f{item['answer']}\x1f{item['generation']}"


if __name__ == "__main__":
    main()
