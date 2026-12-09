"""Before/after benchmark for a local checkpoint pair (base and edited).

Loads the base checkpoint and the edited checkpoint one at a time, runs the
same suite on each, and writes a comparison. This file does not import
distill.py and does not change the bake, the dashboard, or the protocol.

While the suite is running it rewrites library/results/benchmarks/progress.json
so the dashboard can show which checkpoint and phase are in progress. Creating
the run directory also adds a row to library/results/benchmarks/index.json
with status "starting". The finished report replaces that row. A run that
stops before the report is marked "error".

Each finished checkpoint is replaced into the run directory as base.json or
edited.json before the GPU is released. The report is loaded from those files.
run.json, written at the start of the run, keeps the header needed to rebuild
it. --resume RUN_DIR writes report.json, report.md, and the index entry from
the score files without loading a model.

Suites
  transfer  Exact recall, paraphrase recall, and WikiText-2 perplexity
            for library/facts/facts_training_500.json.
  core      transfer, plus ARC-Challenge, HellaSwag, and GSM8K.
  card      core, plus the rest of the SmolLM2 base-model card.

That file is the training set: 500 facts, three prompts each. Exact recall
scores the training prompts, which are what the bake wrote. Paraphrase recall
scores each fact's source wording. A facts file may also include that wording
as one of its training prompts.

The transfer decision is separate from those headline accuracies. A loose hit
still counts when the gold string occurs on a word boundary. Accented and
unaccented letters are the same letter in that comparison: both the generation
and the gold answer are matched after Unicode NFKD with combining marks
removed. The fold is only for the match. The saved generation stays the string
the model wrote. The strict scorer is answer_judge.py: the gold answer, an
alias ("Kiev", "Bahasa Indonesia", "J.K. Rowling") or for people the surname
must be the continuation's first answer, not one that a later sentence happens
to mention. "a metal. The chemical element iron is a metal" is a miss for Fe,
"Newport, and its largest city is Providence" is a miss for Rhode Island, and
"unknown. The poem is attributed to Homer" is a hit. A continuation cut off
inside the answer ("composed by Antonio Vival") is a miss and is counted as
truncated in the report. Each item keeps the judge's reason and the old
answer_match.asserts_answer verdict as legacy_strict. The rules are tested on
CPU by tests/test_answer_judge.py, and tests/data/scoring_labels.json holds the
hand-labelled generations the judge was measured on (scoring_eval.py prints the
agreement). Paraphrases of one fact collapse to one
observation, and a two-sided sign test is run on those facts. The primary
endpoint is that test on the strict paraphrase scores. It is established only
when the gain clears 0.05, the gain shows up in at least two template
families, and an untouched fact slice — passed with --held-out — does not
move with it. Exact-prompt recall is reported as memorization. WikiText-2
preservation is a paired bootstrap interval on the same windows: the run
counts as preserved when that 95% interval lies inside ±0.5 perplexity.

General benchmarks use Hugging Face lighteval 0.11.0. Task strings below were
read from that version's task registry. Prompts are base-model completions:
the chat template is forced off.

  --batch-size  Passed to lighteval. Default 4, the starting point for a 1.7B
                float16 model on an 8GB card. Loglikelihood tasks then divide
                by the number of choices, so multiple choice usually runs at
                batch 1. GSM8K and TriviaQA use the flag directly. Lower it
                if the card runs out of memory.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import struct
import sys
import time
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from types import ModuleType

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import answer_judge
from answer_match import asserts_answer, contains_bounded

ROOT = Path(__file__).resolve().parent
LIBRARY = ROOT / "library"
DEFAULT_BASE = Path("library/weights/SmolLM2-1.7B")
DEFAULT_EDITED = Path("library/weights/edited")
DEFAULT_FACTS = LIBRARY / "facts" / "facts_training_500.json"
DEFAULT_CACHE = ROOT / "hf-cache"
DEFAULT_RESULTS = LIBRARY / "results" / "benchmarks"

LIGHTEVAL_PIN = "0.11.0"
MAX_NEW_TOKENS = 12
WIKITEXT_SEQ_LEN = 512
WIKITEXT_MAX_WINDOWS = 256
PUBLISHED_TOLERANCE = 3.0

# Strings that exist in lighteval 0.11.0 as suite|task|num_fewshot.
# leaderboard|hellaswag, leaderboard|arc:challenge, and lighteval|arc:easy /
# piqa / openbookqa score length-normalized loglikelihood. leaderboard|gsm8k
# and lighteval|triviaqa are greedy generations. helm|commonsenseqa is the
# only commonsenseqa entry in this version.
CORE_LIGHTEVAL = (
    {
        "id": "arc_challenge",
        "name": "ARC-Challenge",
        "label": "general benchmark",
        "string": "leaderboard|arc:challenge|0",
        "published": None,
        "higher_is_better": True,
    },
    {
        "id": "hellaswag",
        "name": "HellaSwag",
        "label": "general benchmark",
        "string": "leaderboard|hellaswag|0",
        "published": 68.7,
        "higher_is_better": True,
    },
    {
        "id": "gsm8k",
        "name": "GSM8K (5-shot)",
        "label": "general benchmark",
        "string": "leaderboard|gsm8k|5",
        "published": 31.0,
        "higher_is_better": True,
    },
)
CARD_LIGHTEVAL = CORE_LIGHTEVAL + (
    {
        "id": "arc_easy",
        "name": "ARC-Easy",
        "label": "general benchmark",
        "string": "lighteval|arc:easy|0",
        "published": None,
        "higher_is_better": True,
    },
    {
        "id": "piqa",
        "name": "PIQA",
        "label": "general benchmark",
        "string": "lighteval|piqa|0",
        "published": 77.6,
        "higher_is_better": True,
    },
    {
        "id": "winogrande",
        "name": "WinoGrande",
        "label": "general benchmark",
        "string": "leaderboard|winogrande|0",
        "published": 59.4,
        "higher_is_better": True,
    },
    {
        "id": "commonsenseqa",
        "name": "CommonsenseQA",
        "label": "general benchmark",
        "string": "helm|commonsenseqa|0",
        "published": 43.6,
        "higher_is_better": True,
        "note": (
            "Only commonsenseqa task in lighteval 0.11.0. "
            "It is helm exact match with generation size 1."
        ),
    },
    {
        "id": "openbookqa",
        "name": "OpenBookQA",
        "label": "general benchmark",
        "string": "lighteval|openbookqa|0",
        "published": 42.2,
        "higher_is_better": True,
    },
    {
        "id": "triviaqa",
        "name": "TriviaQA",
        "label": "general benchmark",
        "string": "lighteval|triviaqa|0",
        "published": 36.7,
        "higher_is_better": True,
    },
    {
        "id": "mmlu_pro",
        "name": "MMLU-Pro (MCF)",
        "label": "general benchmark",
        "string": "custom|mmlu_pro|0",
        "published": 19.4,
        "higher_is_better": True,
        "custom": True,
        "note": (
            "lighteval 0.11.0 has no built-in mmlu_pro. custom|mmlu_pro|0 is "
            "this version's name for a registered task. The prompt is the "
            "SmolLM2 model-card multiple-choice formulation: letter choices "
            "scored by loglikelihood, with no chat template."
        ),
    },
)

# First matching key in a lighteval result row is the reported score.
# acc_with_logprob_normalization is the length-normalized accuracy.
METRIC_PREFERENCE = (
    "acc_with_logprob_normalization",
    "acc",
    "em_with_normalize_gold&normalize_pred",
    "em_with_strip_strings&normalize_pred",
    "extractive_match",
    "em",
)

PUBLISHED_ARC_AVERAGE = 60.5
ALPHA = 0.05
PPL_TOLERANCE = 0.5
MIN_TEMPLATE_FAMILIES = 2
N_BOOT = 10000
N_PERM = 10000
RNG_SEED = 0

def configure_hf_cache(cache_dir: Path) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(cache_dir))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(cache_dir / "hub"))
    os.environ.setdefault("TRANSFORMERS_CACHE", str(cache_dir / "transformers"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare a base checkpoint with an edited one."
    )
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--edited", type=Path, default=DEFAULT_EDITED)
    parser.add_argument(
        "--suite",
        choices=("transfer", "core", "card"),
        default="transfer",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help=(
            "lighteval batch size. Starts at 4 so a 1.7B float16 model fits "
            "an 8GB card. Loglikelihood tasks divide this by the choice count, "
            "so multiple choice usually runs at 1. GSM8K and TriviaQA use 4 "
            "directly. Lower the flag if generation runs out of memory."
        ),
    )
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument(
        "--facts",
        type=Path,
        default=DEFAULT_FACTS,
        help=(
            "Training facts, grouped by source_prompt. "
            "Exact recall scores the training prompts. Paraphrase recall scores "
            "the source wording."
        ),
    )
    parser.add_argument(
        "--held-out",
        type=Path,
        default=None,
        help="Another training file the bake did not write. Same shape as --facts.",
    )
    parser.add_argument(
        "--rescore",
        type=Path,
        default=None,
        help="Existing report.json. Recompute the strict scores and fact-level tests from saved generations.",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help=(
            "Run directory that already has base.json and edited.json. "
            "Rebuild report.json, report.md, and the index entry without loading a model."
        ),
    )
    args = parser.parse_args()
    # --resume must not touch CUDA. Probe only when a new run needs a device.
    if args.device is None and args.resume is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    return args


def resolve_path(path: Path) -> Path:
    if path.is_absolute():
        return path
    from_cwd = Path.cwd() / path
    if from_cwd.exists():
        return from_cwd.resolve()
    from_root = ROOT / path
    if from_root.exists():
        return from_root.resolve()
    return from_cwd.resolve()


def display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


# The dashboard polls this file. It is rewritten after each scoring batch and
# at each phase boundary. The run report is still written only at the end.
PROGRESS_FILE = DEFAULT_RESULTS / "progress.json"
_progress: dict | None = None


def _finite(value: float | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _flush_progress() -> None:
    if _progress is None:
        return
    PROGRESS_FILE.parent.mkdir(parents=True, exist_ok=True)
    temporary = PROGRESS_FILE.with_suffix(PROGRESS_FILE.suffix + ".tmp")
    payload = json.dumps(_progress, indent=2) + "\n"
    # A reader on Windows can hold the destination for a moment. Skip the
    # update rather than abort the suite; the next batch writes again.
    for attempt in range(5):
        try:
            temporary.write_text(payload, encoding="utf-8")
            temporary.replace(PROGRESS_FILE)
            return
        except OSError:
            if attempt == 4:
                return
            time.sleep(0.05)


def begin_progress(suite: str, base: str, edited: str, device: str, started: str) -> None:
    global _progress
    _progress = {
        "pid": os.getpid(),
        "started": started,
        "suite": suite,
        "base": base,
        "edited": edited,
        "device": device,
        "checkpoint": None,
        "checkpoint_label": None,
        "phase": "start",
        "label": "Starting",
        "done": 0,
        "total": 0,
        "hits": None,
        "strict_hits": None,
        "perplexity": None,
        "score": None,
        "detail": None,
        "completed": [],
    }
    _flush_progress()


def set_checkpoint(which: str) -> None:
    if _progress is None:
        return
    _progress["checkpoint"] = which
    _progress["checkpoint_label"] = "Edited" if which == "edited" else "Base"
    _flush_progress()


def clear_checkpoint() -> None:
    if _progress is None:
        return
    _progress["checkpoint"] = None
    _progress["checkpoint_label"] = None


def set_phase(
    phase: str,
    label: str,
    *,
    done: int = 0,
    total: int = 0,
    hits: int | None = None,
    strict_hits: int | None = None,
    perplexity: float | None = None,
    score: float | None = None,
    detail: str | None = None,
) -> None:
    if _progress is None:
        return
    _progress.update(
        {
            "phase": phase,
            "label": label,
            "done": done,
            "total": total,
            "hits": hits,
            "strict_hits": strict_hits,
            "perplexity": _finite(perplexity),
            "score": _finite(score),
            "detail": detail,
        }
    )
    _flush_progress()


def advance_progress(
    *,
    done: int,
    hits: int | None = None,
    strict_hits: int | None = None,
    perplexity: float | None = None,
) -> None:
    if _progress is None:
        return
    _progress["done"] = done
    if hits is not None:
        _progress["hits"] = hits
    if strict_hits is not None:
        _progress["strict_hits"] = strict_hits
    if perplexity is not None:
        _progress["perplexity"] = _finite(perplexity)
    _flush_progress()


def finish_phase() -> None:
    """Snapshot the live phase onto the completed list."""
    if _progress is None or not _progress.get("phase"):
        return
    row = {
        "checkpoint": _progress.get("checkpoint"),
        "phase": _progress.get("phase"),
        "label": _progress.get("label"),
        "done": _progress.get("done") or 0,
        "total": _progress.get("total") or 0,
        "hits": _progress.get("hits"),
        "strict_hits": _progress.get("strict_hits"),
        "perplexity": _progress.get("perplexity"),
        "score": _progress.get("score"),
    }
    _progress["completed"].append({key: value for key, value in row.items() if value is not None})
    _flush_progress()


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json_atomic(path: Path, payload: object) -> None:
    """Replace path with payload. A crash mid-write leaves the previous file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    text = json.dumps(payload, indent=2) + "\n"
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def template_of(prompt: str, subject: str) -> str:
    """Prompt with the subject replaced once, so wordings group together.

    A paraphrase may keep only the last word of the stored subject, the way
    "symbol Fe" is written as "Fe" once the sentence no longer contains that
    phrase.
    """
    subject = (subject or "").strip()
    candidates = []
    if subject:
        candidates.append(subject)
        if " " in subject:
            candidates.append(subject.rsplit(" ", 1)[-1])
    for candidate in candidates:
        if candidate and candidate in prompt:
            return prompt.replace(candidate, "{subject}", 1)
    return prompt


def sign_test_p(gains: int, losses: int) -> float | None:
    """Two-sided exact sign test. Ties are excluded by the caller."""
    n = gains + losses
    if n == 0:
        return None
    lesser = min(gains, losses)
    tail = sum(math.comb(n, i) for i in range(lesser + 1))
    return min(1.0, 2 * tail / (2**n))


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def percentile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        raise ValueError("percentile of an empty sample")
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = q * (len(sorted_values) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_values[lo]
    weight = pos - lo
    return sorted_values[lo] * (1.0 - weight) + sorted_values[hi] * weight


def corpus_perplexity(rows: list[dict]) -> float:
    tokens = sum(row["tokens"] for row in rows)
    if tokens <= 0:
        return math.inf
    nll = sum(row["nll"] * row["tokens"] for row in rows) / tokens
    try:
        return math.exp(nll)
    except OverflowError:
        return math.inf


def bootstrap_ppl_delta(base_rows: list[dict], edited_rows: list[dict], n_boot: int = N_BOOT, seed: int = RNG_SEED) -> tuple[float, float]:
    """95% percentile interval for edited corpus perplexity minus base.

    Each draw resamples the paired windows, then recomputes the token-weighted
    perplexity of each side. The seed is fixed so a report rescores the same.
    """
    if len(base_rows) != len(edited_rows) or not base_rows:
        raise ValueError("WikiText windows are not paired")
    rng = random.Random(seed)
    n = len(base_rows)
    deltas = []
    for _ in range(n_boot):
        indexes = [rng.randrange(n) for _ in range(n)]
        base = [base_rows[index] for index in indexes]
        edited = [edited_rows[index] for index in indexes]
        deltas.append(corpus_perplexity(edited) - corpus_perplexity(base))
    deltas.sort()
    return percentile(deltas, 0.025), percentile(deltas, 0.975)


def permutation_p(baked: list[float], held: list[float], n_perm: int = N_PERM, seed: int = RNG_SEED) -> float:
    """Two-sided permutation test on the difference of mean fact deltas."""
    if not baked or not held:
        raise ValueError("Both slices need at least one fact")
    observed = _mean(baked) - _mean(held)
    pooled = baked + held
    n_baked = len(baked)
    rng = random.Random(seed)
    extreme = 0
    for _ in range(n_perm):
        draw = pooled[:]
        rng.shuffle(draw)
        diff = _mean(draw[:n_baked]) - _mean(draw[n_baked:])
        if abs(diff) + 1e-12 >= abs(observed):
            extreme += 1
    return extreme / n_perm


def window_fingerprint(windows: list[list[int]]) -> str:
    digest = hashlib.sha256()
    for window in windows:
        digest.update(len(window).to_bytes(4, "little"))
        for token in window:
            digest.update(int(token).to_bytes(4, "little", signed=False))
    return digest.hexdigest()


def same_subject(fact_subject: str, paraphrase_subject: str) -> bool:
    """True when the paraphrase still names the original entity.

    A reworded prompt may keep only the trailing words of the original
    subject. "symbol Fe" becomes "Fe" once the sentence no longer contains
    the phrase "symbol Fe".
    """
    if paraphrase_subject == fact_subject:
        return True
    return bool(paraphrase_subject) and fact_subject.endswith(" " + paraphrase_subject)


def validate_training_facts(rows: list) -> None:
    """Training prompts grouped by source wording. The source wording may be one of them."""
    if not isinstance(rows, list) or not rows:
        raise SystemExit("Facts file must be a non-empty list.")
    prompts: set[str] = set()
    grouped: dict[str, list[dict]] = {}
    order: list[str] = []
    for row in rows:
        if not isinstance(row, dict):
            raise SystemExit("Facts file contains a row that is not an object.")
        prompt = row.get("prompt")
        source = row.get("source_prompt")
        subject = row.get("subject")
        answer = row.get("answer")
        relation = row.get("relation")
        if not all(
            isinstance(value, str) and value.strip()
            for value in (prompt, source, subject, answer, relation)
        ):
            raise SystemExit(
                "Each fact needs relation, prompt, subject, answer, and source_prompt."
            )
        if subject not in prompt:
            raise SystemExit(f"subject {subject!r} not found in prompt {prompt!r}")
        if subject not in source:
            raise SystemExit(f"subject {subject!r} not found in source prompt {source!r}")
        if prompt in prompts:
            raise SystemExit(f"Duplicate training prompt: {prompt!r}")
        prompts.add(prompt)
        if source not in grouped:
            order.append(source)
            grouped[source] = []
        grouped[source].append(row)
    short = []
    for source in order:
        group = grouped[source]
        if len(group) < 3:
            short.append(f"{source!r} has {len(group)}")
            continue
        first = group[0]
        for row in group[1:]:
            if (
                row["subject"] != first["subject"]
                or row["answer"] != first["answer"]
                or row["relation"] != first["relation"]
            ):
                raise SystemExit(
                    f"Training prompts for {source!r} do not share a subject, answer, and relation."
                )
    if short:
        raise SystemExit("Each fact needs at least three training prompts: " + "; ".join(short))


def split_training_facts(rows: list) -> tuple[list[dict], list[dict]]:
    """Training prompts become exact recall. Each source wording becomes paraphrase recall."""
    validate_training_facts(rows)
    exact: list[dict] = []
    paraphrases: list[dict] = []
    seen: set[str] = set()
    for row in rows:
        exact.append(
            {
                "relation": row["relation"],
                "prompt": row["prompt"],
                "subject": row["subject"],
                "answer": row["answer"],
                "source_prompt": row["source_prompt"],
            }
        )
        source = row["source_prompt"]
        if source in seen:
            continue
        seen.add(source)
        paraphrases.append(
            {
                "relation": row["relation"],
                "prompt": source,
                "subject": row["subject"],
                "answer": row["answer"],
                "source_prompt": source,
            }
        )
    return exact, paraphrases


def check_boundaries() -> None:
    cases = (
        ("leader of the group", "lead", False),
        ("the answer is lead.", "lead", True),
        ("irony is not the metal", "iron", False),
        ("Iron is the metal", "iron", True),
        ("Homeric poetry", "Homer", False),
        ("Homer wrote it", "Homer", True),
        ("herman melville, the novelist", "Herman Melville", True),
        ("Charles Dickensian London", "Charles Dickens", False),
        ("Asuncion is the capital", "Asunción", True),
        ("Asunción is the capital", "Asuncion", True),
    )
    for text, answer, expected in cases:
        got = contains_bounded(text, answer)
        if got != expected:
            raise SystemExit(
                f"Hit check failed for {answer!r} in {text!r}: {got} != {expected}"
            )


def check_strict() -> None:
    cases = (
        ("Bram Stoker, a British writer who lived from 1", "Bram Stoker", True),
        ("Charles Dickens.\n\nThe author of The Adventures of Tom", "Charles Dickens", True),
        ("unknown. The poem is attributed to Homer, but it is", "Homer", True),
        ("a woman, and the author of Charlotte Bronte is a", "Charlotte Bronte", False),
        ("a metal.\n\nThe element with the symbol iron is", "iron", False),
        ("a metal.\n\nThe element with the symbol lead is", "lead", False),
        ("the most abundant element in the universe.\n\nHelium", "helium", True),
        ("Herman Melville in 1851. It is", "Herman Melville", True),
        ("The Odyssey was written by Homer, a Greek poet", "Homer", True),
        ("a metal.\n\nThe chemical element iron is a metal", "iron", True),
        ("the chemical symbol for the element sodium. Sodium is a soft", "sodium", True),
        ("iron.\n\nThe symbol Fe is used to represent the", "iron", True),
        ("a man of the sea. He has sailed the seas and", "Herman Melville", False),
        ("Homeric poetry", "Homer", False),
        ("leader of the group", "lead", False),
        ("Charles Dickensian London", "Charles Dickens", False),
        ("Asuncion is the capital", "Asunción", True),
        ("Asunción is the capital", "Asuncion", True),
    )
    for text, answer, expected in cases:
        got = asserts_answer(text, answer)
        if got != expected:
            raise SystemExit(
                f"Strict check failed for {answer!r} in {text!r}: {got} != {expected}"
            )
    if sign_test_p(8, 0) != 2 / 256:
        raise SystemExit("Sign test failed for 8 gains and 0 losses")
    if sign_test_p(5, 0) != 2 / 32:
        raise SystemExit("Sign test failed for 5 gains and 0 losses")
    if sign_test_p(0, 0) is not None:
        raise SystemExit("Sign test failed for an empty comparison")
    if sign_test_p(4, 4) != 1.0:
        raise SystemExit("Sign test failed for a tied comparison")
    same = [{"nll": 2.3, "tokens": 511}] * 8
    low, high = bootstrap_ppl_delta(same, same, n_boot=200, seed=RNG_SEED)
    if low != 0.0 or high != 0.0:
        raise SystemExit(f"Perplexity interval failed on identical windows: {low}, {high}")
    shifted = [{"nll": 2.5, "tokens": 511}] * 8
    low, high = bootstrap_ppl_delta(same, shifted, n_boot=20, seed=RNG_SEED)
    if not (low > PPL_TOLERANCE and high > PPL_TOLERANCE):
        raise SystemExit(f"Perplexity interval failed on a large shift: {low}, {high}")
        if template_of("Who wrote Moby Dick?", "Moby Dick") != "Who wrote {subject}?":
            raise SystemExit("Template key failed")
        if template_of("Fe is the symbol for the element", "symbol Fe") != "{subject} is the symbol for the element":
            raise SystemExit("Shortened subject template key failed")


def dtype_for(device: str) -> tuple[torch.dtype, str]:
    if device == "cuda":
        return torch.float16, "float16"
    return torch.float32, "float32"


def _safetensors_holds_float32(path: Path) -> bool | None:
    """True when the checkpoint file stores float32. The header wins over config.json."""
    if not path.is_dir():
        return None
    files = sorted(path.glob("*.safetensors"))
    if not files:
        return None
    for file in files:
        with file.open("rb") as handle:
            raw = handle.read(8)
            if len(raw) < 8:
                raise RuntimeError(f"{file} is not a safetensors file")
            (length,) = struct.unpack("<Q", raw)
            if length <= 0 or length > 50_000_000:
                raise RuntimeError(f"{file} has a bad safetensors header")
            header = json.loads(handle.read(length))
        for key, info in header.items():
            if key == "__metadata__" or not isinstance(info, dict):
                continue
            if info.get("dtype") in {"F32", "F64"}:
                return True
    return False


def _config_holds_float32(path: Path) -> bool:
    config_path = path / "config.json"
    if not config_path.is_file():
        return False
    config = json.loads(config_path.read_text(encoding="utf-8"))
    dtype = str(config.get("torch_dtype") or config.get("dtype") or "").lower()
    return dtype in {"float32", "fp32", "torch.float32"}


def checkpoint_keeps_float32(path: Path) -> bool:
    stored = _safetensors_holds_float32(path)
    if stored is not None:
        return stored
    return _config_holds_float32(path)


def dtype_for_checkpoint(path: Path, device: str) -> tuple[torch.dtype, str]:
    """Device default, unless this checkpoint was saved float32 by the bake."""
    if checkpoint_keeps_float32(path):
        return torch.float32, "float32"
    return dtype_for(device)


def release_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_model(path: Path, device: str, dtype: torch.dtype, cache_dir: Path):
    print(f"Loading {path} on {device} ({dtype}) ...", flush=True)
    started = datetime.now()
    tokenizer = AutoTokenizer.from_pretrained(
        path, cache_dir=str(cache_dir), trust_remote_code=False
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    kwargs = dict(cache_dir=str(cache_dir), trust_remote_code=False)
    try:
        model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype, **kwargs)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype, **kwargs)
    placed = device
    try:
        model.to(device)
    except RuntimeError as exc:
        if dtype != torch.float32 or device == "cpu" or "out of memory" not in str(exc).lower():
            raise
        model.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        placed = "cpu"
        print("  float32 weights do not fit on GPU; running on CPU", flush=True)
    model.eval()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = True
    elapsed = (datetime.now() - started).total_seconds()
    n_layers = int(model.config.num_hidden_layers)
    hidden = int(model.config.hidden_size)
    print(
        f"  ready in {elapsed:.1f}s; n_layers={n_layers} hidden={hidden}",
        flush=True,
    )
    return model, tokenizer, placed


def generate_continuations(model, tokenizer, prompts: list[str], device: str) -> list[str]:
    texts: list[str] = []
    batch_size = 8
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start : start + batch_size]
        encoded = tokenizer(
            chunk, return_tensors="pt", padding=True, add_special_tokens=True
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.inference_mode():
            output = model.generate(
                **encoded,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                num_beams=1,
                pad_token_id=tokenizer.pad_token_id,
            )
        prompt_width = encoded["input_ids"].shape[1]
        for row in output:
            continuation = tokenizer.decode(row[prompt_width:], skip_special_tokens=True)
            texts.append(continuation.strip())
    return texts


def _scored_row(row: dict, text: str, pool: dict[str, list[str]] | None = None) -> dict:
    subject = row.get("subject", "")
    verdict = answer_judge.judge_row(row, text, pool)
    return {
        "relation": row.get("relation", ""),
        "prompt": row["prompt"],
        "subject": subject,
        "answer": row["answer"],
        "source_prompt": row.get("source_prompt") or row["prompt"],
        "template": template_of(row["prompt"], subject),
        "hit": contains_bounded(text, row["answer"]),
        "strict_hit": verdict.hit,
        "verdict": verdict.reason,
        "legacy_strict": asserts_answer(text, row["answer"]),
        "generation": text,
    }


def score_prompts(model, tokenizer, rows: list[dict], device: str, phase: str, label: str, pool: dict[str, list[str]] | None = None) -> list[dict]:
    total = len(rows)
    print(f"  generating {total} continuations ...", flush=True)
    set_phase(phase, label, done=0, total=total, hits=0, strict_hits=0)
    scored = []
    hits = 0
    strict_hits = 0
    batch_size = 8
    for start in range(0, total, batch_size):
        chunk = rows[start : start + batch_size]
        generated = generate_continuations(
            model, tokenizer, [row["prompt"] for row in chunk], device
        )
        for row, text in zip(chunk, generated):
            item = _scored_row(row, text, pool)
            scored.append(item)
            if item["hit"]:
                hits += 1
            if item["strict_hit"]:
                strict_hits += 1
        advance_progress(done=len(scored), hits=hits, strict_hits=strict_hits)
    print(f"  hits {hits}/{len(scored)}  strict {strict_hits}/{len(scored)}", flush=True)
    finish_phase()
    return scored


def _perplexity_value(total_nll: float, total_tokens: int) -> float:
    if total_tokens <= 0:
        return math.inf
    try:
        return math.exp(total_nll / total_tokens)
    except OverflowError:
        return math.inf


def wikitext_windows(tokenizer, cache_dir: Path) -> list[list[int]]:
    from datasets import load_dataset

    print("  loading WikiText-2 raw test ...", flush=True)
    set_phase("wikitext", "WikiText-2", detail="loading")
    dataset = load_dataset(
        "Salesforce/wikitext",
        "wikitext-2-raw-v1",
        split="test",
        cache_dir=str(cache_dir),
    )
    text = "\n\n".join(dataset["text"])
    # The corpus is longer than the model context. Windows are cut afterward,
    # so the length check would only warn about a sequence the model never sees.
    previous_max = tokenizer.model_max_length
    tokenizer.model_max_length = max(previous_max, len(text))
    try:
        token_ids = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
    finally:
        tokenizer.model_max_length = previous_max
    available = len(token_ids) // WIKITEXT_SEQ_LEN
    count = min(WIKITEXT_MAX_WINDOWS, available)
    if count < 1:
        raise RuntimeError(
            f"WikiText-2 test produced {len(token_ids)} tokens, "
            f"which is shorter than {WIKITEXT_SEQ_LEN}."
        )
    windows = [
        token_ids[index * WIKITEXT_SEQ_LEN : (index + 1) * WIKITEXT_SEQ_LEN]
        for index in range(count)
    ]
    print(
        f"  WikiText windows: {len(windows)} x {WIKITEXT_SEQ_LEN} "
        f"(cap {WIKITEXT_MAX_WINDOWS}, available {available})",
        flush=True,
    )
    return windows


def perplexity(model, windows: list[list[int]], device: str) -> dict:
    total_nll = 0.0
    total_tokens = 0
    window_rows = []
    set_phase("wikitext", "WikiText-2", done=0, total=len(windows))
    for index, window in enumerate(windows, start=1):
        input_ids = torch.tensor([window], device=device)
        with torch.inference_mode():
            loss = model(input_ids, labels=input_ids).loss
        predicted = input_ids.shape[1] - 1
        nll = float(loss.float())
        total_nll += nll * predicted
        total_tokens += predicted
        window_rows.append({"nll": nll, "tokens": predicted})
        if index % 32 == 0 or index == len(windows):
            print(f"  perplexity windows {index}/{len(windows)}", flush=True)
            running = _perplexity_value(total_nll, total_tokens)
            shown = round(running, 3) if math.isfinite(running) else None
            advance_progress(done=index, perplexity=shown)
    mean_nll = total_nll / total_tokens
    value = _perplexity_value(total_nll, total_tokens)
    finish_phase()
    return {
        "perplexity": value,
        "mean_nll": mean_nll,
        "windows": len(windows),
        "seq_len": WIKITEXT_SEQ_LEN,
        "predicted_tokens": total_tokens,
        "window_nll": window_rows,
        "window_fingerprint": window_fingerprint(windows),
    }


def lighteval_version() -> str | None:
    try:
        return version("lighteval")
    except PackageNotFoundError:
        return None


def _allow_lighteval_import() -> None:
    """Let lighteval 0.11 import on huggingface_hub 2.x.

    Importing the package constructs a judge metric that calls
    HfApi.list_models(model_name=...), an argument this hub release removed.
    The judge is not used by the base-model tasks. A non-empty stand-in
    satisfies the import-time existence check without listing the Hub.
    """
    from huggingface_hub import HfApi

    if getattr(HfApi.list_models, "_benchmark_shim", False):
        return
    original = HfApi.list_models

    def list_models(self, *args, **kwargs):
        if "model_name" in kwargs:
            return [object()]
        return original(self, *args, **kwargs)

    list_models._benchmark_shim = True
    HfApi.list_models = list_models


def mmlu_pro_module() -> ModuleType:
    """Letter-loglikelihood MMLU-Pro, the model-card multiple-choice form."""
    from lighteval.metrics.metrics import Metrics
    from lighteval.metrics.normalizations import LogProbCharNorm
    from lighteval.tasks.lighteval_task import LightevalTaskConfig
    from lighteval.tasks.requests import Doc

    def prompt(line, task_name: str = None):
        options = list(line["options"])
        letters = [chr(ord("A") + index) for index in range(len(options))]
        topic = str(line["category"]).replace("_", " ")
        instruction = (
            f"The following are multiple choice questions (with answers) about {topic}.\n\n"
        )
        query = instruction + str(line["question"]) + "\n"
        query += "".join(
            f"{letter}. {choice}\n" for letter, choice in zip(letters, options)
        )
        query += "Answer:"
        gold = line["answer_index"]
        if isinstance(gold, str) and gold.strip().isalpha():
            gold = letters.index(gold.strip().upper())
        return Doc(
            task_name=task_name or "mmlu_pro",
            query=query,
            choices=letters,
            gold_index=int(gold),
            instruction=instruction,
        )

    config = LightevalTaskConfig(
        name="mmlu_pro",
        prompt_function=prompt,
        suite=["custom"],
        hf_repo="TIGER-Lab/MMLU-Pro",
        hf_subset="default",
        hf_revision="3373e0b32277875b8db2aa555a333b78a08477ea",
        hf_avail_splits=["validation", "test"],
        evaluation_splits=["test"],
        few_shots_split="validation",
        few_shots_select=None,
        generation_size=-1,
        metrics=[
            Metrics.loglikelihood_acc,
            Metrics.loglikelihood_acc(
                sample_params={
                    "logprob_normalization": LogProbCharNorm(ignore_first_space=True)
                }
            ),
        ],
        stop_sequence=["\n"],
    )
    module = ModuleType("benchmark_mmlu_pro")
    module.__file__ = str(Path(__file__).resolve())
    module.TASKS_TABLE = [config]
    return module


def suite_tasks(suite: str) -> tuple[dict, ...]:
    if suite == "core":
        return CORE_LIGHTEVAL
    if suite == "card":
        return CARD_LIGHTEVAL
    return ()


def run_lighteval(model, model_path: Path, device: str, dtype_name: str, suite: str, batch_size: int, cache_dir: Path, run_dir: Path) -> dict[str, dict]:
    _allow_lighteval_import()
    from lighteval.logging.evaluation_tracker import EvaluationTracker
    from lighteval.models.transformers.transformers_model import TransformersModelConfig
    from lighteval.pipeline import ParallelismManager, Pipeline, PipelineParameters

    tasks = suite_tasks(suite)
    task_list = ",".join(task["string"] for task in tasks)
    print(f"  lighteval {task_list}", flush=True)
    set_phase(
        "lighteval",
        "General benchmarks",
        detail=", ".join(task["name"] for task in tasks),
    )
    parameters = PipelineParameters(
        launcher_type=ParallelismManager.NONE,
        dataset_loading_processes=1,
    )
    if any(task.get("custom") for task in tasks):
        parameters.custom_tasks_directory = mmlu_pro_module()
    tracker = EvaluationTracker(
        output_dir=str(run_dir / "lighteval"),
        save_details=False,
        push_to_hub=False,
        push_to_tensorboard=False,
    )
    config = TransformersModelConfig(
        model_name=str(model_path),
        batch_size=batch_size,
        dtype=dtype_name,
        device=device,
        trust_remote_code=False,
        override_chat_template=False,
        cache_dir=str(cache_dir),
    )
    try:
        pipeline = Pipeline(
            tasks=task_list,
            pipeline_parameters=parameters,
            evaluation_tracker=tracker,
            model_config=config,
            model=model,
        )
        pipeline.evaluate()
        payload = pipeline.get_results()
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            raise SystemExit(
                f"CUDA out of memory at --batch-size {batch_size}. "
                "Lower --batch-size and rerun. The flag starts at 4 for an 8GB card."
            ) from exc
        raise
    found = extract_lighteval(payload, tasks)
    _record_lighteval(found, tasks)
    return found


def _record_lighteval(found: dict[str, dict], tasks: tuple[dict, ...]) -> None:
    if _progress is None:
        return
    checkpoint = _progress.get("checkpoint")
    for task in tasks:
        score = found[task["id"]]["score"]
        row = {
            "checkpoint": checkpoint,
            "phase": task["id"],
            "label": task["name"],
            "score": round(score, 4) if isinstance(score, float) and math.isfinite(score) else None,
            "done": 1,
            "total": 1,
        }
        _progress["completed"].append({key: value for key, value in row.items() if value is not None})
    _progress["phase"] = None
    _progress["detail"] = None
    _progress["done"] = len(tasks)
    _progress["total"] = len(tasks)
    _progress["label"] = "General benchmarks"
    _flush_progress()


def extract_lighteval(payload: dict, tasks: tuple[dict, ...]) -> dict[str, dict]:
    results = payload.get("results") or {}
    found = {}
    for task in tasks:
        row = _result_row(results, task["string"])
        metric, raw = _pick_metric(row)
        found[task["id"]] = {
            "metric": metric,
            "score": raw * 100.0,
            "raw": raw,
        }
    return found


def _result_row(results: dict, task_string: str) -> dict:
    suite, name, fewshot = task_string.split("|")
    candidates = (
        task_string,
        task_string.replace("|", ":"),
        f"{suite}|{name}|{fewshot}",
        f"{suite}:{name}:{fewshot}",
    )
    for key in candidates:
        row = results.get(key)
        if isinstance(row, dict):
            return row
    known = ", ".join(results.keys())
    raise RuntimeError(f"lighteval result missing {task_string}. Keys: {known}")


def _pick_metric(row: dict) -> tuple[str, float]:
    for name in METRIC_PREFERENCE:
        value = row.get(name)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return name, float(value)
    numeric = [
        (key, float(value))
        for key, value in row.items()
        if isinstance(value, (int, float))
        and not isinstance(value, bool)
        and not key.endswith("_stderr")
    ]
    if not numeric:
        raise RuntimeError(f"No numeric lighteval metric in {row}")
    name, value = numeric[0]
    return name, value


def evaluate_checkpoint(path: Path, device: str, dtype: torch.dtype, dtype_name: str, suite: str, facts: list[dict], paraphrases: list[dict], cache_dir: Path, batch_size: int, run_dir: Path, held_facts: list[dict] | None = None, held_paraphrases: list[dict] | None = None, which: str = "base") -> dict:
    set_checkpoint(which)
    set_phase("load", "Loading")
    model, tokenizer, placed = load_model(path, device, dtype, cache_dir)
    pool = answer_judge.relation_pool(facts + paraphrases + (held_facts or []) + (held_paraphrases or []))
    try:
        exact = score_prompts(model, tokenizer, facts, placed, "exact", "Exact recall", pool)
        print("  source wordings", flush=True)
        paraphrase = score_prompts(model, tokenizer, paraphrases, placed, "paraphrase", "Paraphrase recall", pool)
        held_exact = None
        held_paraphrase = None
        if held_facts and held_paraphrases:
            print("  held-out prompts", flush=True)
            held_exact = score_prompts(model, tokenizer, held_facts, placed, "held_out", "Held-out recall", pool)
            print("  held-out paraphrases", flush=True)
            held_paraphrase = score_prompts(
                model, tokenizer, held_paraphrases, placed, "held_out_paraphrase", "Held-out paraphrases", pool
            )
        windows = wikitext_windows(tokenizer, cache_dir)
        wiki = perplexity(model, windows, placed)
        print(f"  WikiText-2 perplexity {wiki['perplexity']:.3f}", flush=True)
        general = {}
        if suite != "transfer":
            general = run_lighteval(
                model, path, placed, dtype_name, suite, batch_size, cache_dir, run_dir
            )
        scores = {
            "exact": exact,
            "paraphrase": paraphrase,
            "wiki": wiki,
            "general": general,
            "held_exact": held_exact,
            "held_paraphrase": held_paraphrase,
        }
        # Replace the score file before return. finally runs release_cuda
        # after this returns, and a fault there must not drop the rows.
        write_json_atomic(run_dir / f"{which}.json", scores)
        return scores
    finally:
        model = None
        tokenizer = None
        release_cuda()


def accuracy(rows: list[dict]) -> float:
    if not rows:
        return 0.0
    return 100.0 * sum(1 for row in rows if row["hit"]) / len(rows)


def round_number(value: float, digits: int = 4) -> float:
    if math.isinf(value) or math.isnan(value):
        return value
    return round(float(value), digits)


def pair_items(base_rows: list[dict], edited_rows: list[dict]) -> list[dict]:
    if len(base_rows) != len(edited_rows):
        raise SystemExit("Base and edited prompt lists differ in length")
    paired = []
    for base_row, edited_row in zip(base_rows, edited_rows):
        if base_row["prompt"] != edited_row["prompt"]:
            raise SystemExit(
                "Base and edited prompts diverged at "
                f"{base_row['prompt']!r} / {edited_row['prompt']!r}"
            )
        paired.append(
            {
                "relation": base_row["relation"],
                "prompt": base_row["prompt"],
                "subject": base_row["subject"],
                "answer": base_row["answer"],
                "source_prompt": base_row.get("source_prompt") or base_row["prompt"],
                "template": base_row.get("template") or template_of(base_row["prompt"], base_row["subject"]),
                "base_hit": base_row["hit"],
                "edited_hit": edited_row["hit"],
                "base_strict": base_row["strict_hit"],
                "edited_strict": edited_row["strict_hit"],
                "base_verdict": base_row.get("verdict"),
                "edited_verdict": edited_row.get("verdict"),
                "base_legacy_strict": base_row.get("legacy_strict"),
                "edited_legacy_strict": edited_row.get("legacy_strict"),
                "base_generation": base_row["generation"],
                "edited_generation": edited_row["generation"],
            }
        )
    return paired


def task_record(task_id: str, name: str, label: str, base: float, edited: float, higher_is_better: bool, metric: str, published: float | None, extra: dict | None = None) -> dict:
    base_value = round_number(base)
    edited_value = round_number(edited)
    record = {
        "id": task_id,
        "task": name,
        "label": label,
        "metric": metric,
        "higher_is_better": higher_is_better,
        "base": base_value,
        "edited": edited_value,
        "delta": round_number(edited_value - base_value),
        "published": published,
    }
    if extra:
        record.update(extra)
    return record


def _hit_rate(items: list[dict], key: str) -> float:
    if not items:
        return 0.0
    return 100.0 * sum(1 for row in items if row[key]) / len(items)


def fact_table(items: list[dict], strict: bool) -> list[dict]:
    """One row per source fact. The sign compares hit counts, ties included."""
    base_key = "base_strict" if strict else "base_hit"
    edited_key = "edited_strict" if strict else "edited_hit"
    grouped: dict[str, list[dict]] = {}
    order: list[str] = []
    for row in items:
        key = row.get("source_prompt") or row["prompt"]
        if key not in grouped:
            grouped[key] = []
            order.append(key)
        grouped[key].append(row)
    facts = []
    for key in order:
        rows = grouped[key]
        base_hits = sum(1 for row in rows if row[base_key])
        edited_hits = sum(1 for row in rows if row[edited_key])
        if edited_hits > base_hits:
            sign = 1
        elif edited_hits < base_hits:
            sign = -1
        else:
            sign = 0
        facts.append(
            {
                "source_prompt": key,
                "relation": rows[0].get("relation", ""),
                "answer": rows[0].get("answer", ""),
                "n": len(rows),
                "base_hits": base_hits,
                "edited_hits": edited_hits,
                "sign": sign,
            }
        )
    return facts


def endpoint_block(items: list[dict], strict: bool) -> dict:
    base_key = "base_strict" if strict else "base_hit"
    edited_key = "edited_strict" if strict else "edited_hit"
    facts = fact_table(items, strict)
    gains = sum(1 for fact in facts if fact["sign"] > 0)
    losses = sum(1 for fact in facts if fact["sign"] < 0)
    ties = sum(1 for fact in facts if fact["sign"] == 0)
    p_value = sign_test_p(gains, losses)
    deltas = [
        100.0 * (fact["edited_hits"] - fact["base_hits"]) / fact["n"]
        for fact in facts
        if fact["n"]
    ]
    base = round_number(_hit_rate(items, base_key))
    edited = round_number(_hit_rate(items, edited_key))
    return {
        "base": base,
        "edited": edited,
        "delta": round_number(edited - base),
        "n_items": len(items),
        "n_facts": len(facts),
        "gains": gains,
        "losses": losses,
        "ties": ties,
        "p": None if p_value is None else p_value,
        "significant": p_value is not None and p_value < ALPHA and gains > losses,
        "mean_fact_delta": round_number(_mean(deltas)) if deltas else 0.0,
        "facts": facts,
    }


def template_blocks(items: list[dict]) -> list[dict]:
    grouped: dict[str, list[dict]] = {}
    order: list[str] = []
    for row in items:
        key = row.get("template") or template_of(row["prompt"], row.get("subject", ""))
        if key not in grouped:
            grouped[key] = []
            order.append(key)
        grouped[key].append(row)
    blocks = []
    for key in order:
        block = endpoint_block(grouped[key], strict=True)
        blocks.append(
            {
                "template": key,
                "n_facts": block["n_facts"],
                "base_hits": sum(fact["base_hits"] for fact in block["facts"]),
                "edited_hits": sum(fact["edited_hits"] for fact in block["facts"]),
                "gains": block["gains"],
                "losses": block["losses"],
                "ties": block["ties"],
                "p": block["p"],
                "significant": block["significant"],
            }
        )
    return blocks


def _window_rows(task: dict, side: str) -> list[dict] | None:
    rows = task.get(f"{side}_window_nll")
    if not isinstance(rows, list) or not rows:
        return None
    cleaned = []
    for row in rows:
        if not isinstance(row, dict):
            return None
        nll = row.get("nll")
        tokens = row.get("tokens")
        if not isinstance(nll, (int, float)) or not isinstance(tokens, int):
            return None
        cleaned.append({"nll": float(nll), "tokens": tokens})
    return cleaned


def wikitext_inference(task: dict | None) -> dict:
    pending = {
        "status": "not_computed",
        "tolerance": PPL_TOLERANCE,
        "preserved": None,
        "detectable": None,
        "reason": (
            "This report has no per-window losses. A new benchmark run records "
            f"them and tests equivalence inside ±{PPL_TOLERANCE:g} perplexity."
        ),
    }
    if task is None:
        return pending
    base_rows = _window_rows(task, "base")
    edited_rows = _window_rows(task, "edited")
    if base_rows is None or edited_rows is None:
        return pending
    if len(base_rows) != len(edited_rows):
        pending["reason"] = "Base and edited WikiText windows differ in count."
        return pending
    base_fp = task.get("base_window_fingerprint")
    edited_fp = task.get("edited_window_fingerprint")
    if base_fp and edited_fp and base_fp != edited_fp:
        pending["reason"] = "Base and edited WikiText windows are not the same token spans."
        return pending
    low, high = bootstrap_ppl_delta(base_rows, edited_rows)
    delta = round_number(task["edited"] - task["base"])
    preserved = low >= -PPL_TOLERANCE and high <= PPL_TOLERANCE
    detectable = low > 0 or high < 0
    return {
        "status": "computed",
        "base": task["base"],
        "edited": task["edited"],
        "delta": delta,
        "ci_low": round_number(low),
        "ci_high": round_number(high),
        "tolerance": PPL_TOLERANCE,
        "windows": len(base_rows),
        "bootstraps": N_BOOT,
        "preserved": preserved,
        "detectable": detectable,
        "reason": "",
    }


def specificity_block(baked: dict, held: dict) -> dict:
    baked_deltas = [
        100.0 * (fact["edited_hits"] - fact["base_hits"]) / fact["n"]
        for fact in baked["facts"]
        if fact["n"]
    ]
    held_deltas = [
        100.0 * (fact["edited_hits"] - fact["base_hits"]) / fact["n"]
        for fact in held["facts"]
        if fact["n"]
    ]
    difference = _mean(baked_deltas) - _mean(held_deltas)
    p_value = permutation_p(baked_deltas, held_deltas)
    return {
        "baked_mean_delta": round_number(_mean(baked_deltas)),
        "held_out_mean_delta": round_number(_mean(held_deltas)),
        "difference": round_number(difference),
        "p": p_value,
        "permutations": N_PERM,
        "separated": p_value < ALPHA and difference > 0,
    }


def _fmt_p(p_value: float | None) -> str:
    if p_value is None:
        return ""
    if p_value < 0.0001:
        return f"{p_value:.1e}"
    return f"{p_value:.4f}"


def _find_task(tasks: list[dict], task_id: str) -> dict | None:
    for row in tasks:
        if row.get("id") == task_id:
            return row
    return None


def build_inference(tasks: list[dict]) -> dict:
    exact_task = _find_task(tasks, "exact_recall")
    paraphrase_task = _find_task(tasks, "paraphrase_recall")
    if exact_task is None or paraphrase_task is None:
        raise SystemExit("The report is missing exact or paraphrase items.")
    exact_items = exact_task.get("items") or []
    paraphrase_items = paraphrase_task.get("items") or []
    if not exact_items or not paraphrase_items:
        raise SystemExit("The report is missing exact or paraphrase items.")
    exact = endpoint_block(exact_items, strict=True)
    paraphrase = endpoint_block(paraphrase_items, strict=True)
    substring = endpoint_block(paraphrase_items, strict=False)
    templates = template_blocks(paraphrase_items)
    families = sum(1 for row in templates if row["gains"] > row["losses"])
    wiki = wikitext_inference(_find_task(tasks, "wikitext2_perplexity"))
    held_exact_task = _find_task(tasks, "held_out_exact")
    held_para_task = _find_task(tasks, "held_out_paraphrase")
    held_out = None
    specificity = None
    if held_exact_task is not None and held_para_task is not None:
        held_items = held_para_task.get("items") or []
        held_exact_items = held_exact_task.get("items") or []
        if held_items and held_exact_items:
            held_para = endpoint_block(held_items, strict=True)
            held_exact = endpoint_block(held_exact_items, strict=True)
            specificity = specificity_block(paraphrase, held_para)
            held_out = {
                "exact": {key: value for key, value in held_exact.items() if key != "facts"},
                "paraphrase": held_para,
                "specificity": specificity,
            }
    reasons = []
    if not paraphrase["significant"]:
        reasons.append(
            "The fact-level strict paraphrase sign test did not clear "
            f"{ALPHA:g} in the gain direction (p={_fmt_p(paraphrase['p']) or 'n/a'})."
        )
    if families < MIN_TEMPLATE_FAMILIES:
        if families == 0:
            reasons.append("No template family has a net paraphrase gain.")
        else:
            reasons.append(
                f"Net paraphrase gains sit in {families} template "
                f"{'family' if families == 1 else 'families'}."
            )
    if held_out is None:
        reasons.append("Untouched facts were not part of this run.")
    else:
        held_para = held_out["paraphrase"]
        if held_para["significant"]:
            reasons.append("The untouched facts also gained under the strict scorer.")
        if specificity is None or not specificity["separated"]:
            reasons.append("The baked facts did not separate from the untouched facts.")
    established = not reasons
    summary = _inference_summary(exact, paraphrase, substring, families, held_out, wiki, established)
    public_exact = {key: value for key, value in exact.items() if key != "facts"}
    public_substring = {key: value for key, value in substring.items() if key != "facts"}
    return {
        "alpha": ALPHA,
        "unit": "fact",
        "scorer": "strict",
        "perplexity_tolerance": PPL_TOLERANCE,
        "min_template_families": MIN_TEMPLATE_FAMILIES,
        "summary": summary,
        "established": established,
        "reasons": reasons,
        "exact": public_exact,
        "paraphrase": paraphrase,
        "paraphrase_substring": public_substring,
        "templates": templates,
        "families_with_net_gain": families,
        "held_out": held_out,
        "wikitext": wiki,
    }


def _n_word(count: int, singular: str, plural: str) -> str:
    return f"{count} {singular if count == 1 else plural}"


def _inference_summary(exact: dict, paraphrase: dict, substring: dict, families: int, held_out: dict | None, wiki: dict, established: bool) -> str:
    exact_p = _fmt_p(exact["p"]) or "n/a"
    para_p = _fmt_p(paraphrase["p"]) or "n/a"
    claim = (
        "This run establishes paraphrase transfer."
        if established
        else "This run leaves paraphrase transfer open."
    )
    family_word = "family" if families == 1 else "families"
    text = (
        f"Strict exact recall is {exact['base']:.2f} to {exact['edited']:.2f} "
        f"({_n_word(exact['gains'], 'gain', 'gains')}, {_n_word(exact['losses'], 'loss', 'losses')}, "
        f"{_n_word(exact['ties'], 'tie', 'ties')}, sign-test p={exact_p}), scored as "
        f"memorization of the baked prompts. Strict paraphrase recall at the fact "
        f"level is {_n_word(paraphrase['gains'], 'gain', 'gains')}, "
        f"{_n_word(paraphrase['losses'], 'loss', 'losses')}, {_n_word(paraphrase['ties'], 'tie', 'ties')}, "
        f"p={para_p}, across {families} template {family_word} with a net gain. "
        f"The substring paraphrase fact test is p={_fmt_p(substring['p']) or 'n/a'}. "
    )
    if held_out is None:
        text += "No untouched fact slice was scored. "
    else:
        spec = held_out["specificity"]
        text += (
            f"Untouched paraphrase facts moved {spec['held_out_mean_delta']:.2f} points "
            f"against {spec['baked_mean_delta']:.2f} on the baked facts "
            f"(difference {spec['difference']:.2f}, permutation p={_fmt_p(spec['p'])}). "
        )
    if wiki.get("status") != "computed":
        text += "WikiText equivalence waits on per-window losses from a new run."
    else:
        verdict = "preserved" if wiki["preserved"] else "outside the tolerance"
        text += (
            f"WikiText-2 perplexity changed by {wiki['delta']:.3f} "
            f"(95% interval {wiki['ci_low']:.3f} to {wiki['ci_high']:.3f}), "
            f"{verdict} at ±{wiki['tolerance']:g}."
        )
    return claim + " " + text


def _strict_task(task_id: str, name: str, label: str, items: list[dict]) -> dict:
    block = endpoint_block(items, strict=True)
    return task_record(
        task_id,
        name,
        label,
        block["base"],
        block["edited"],
        True,
        "strict accuracy",
        None,
        {
            "n": block["n_items"],
            "n_facts": block["n_facts"],
            "gains": block["gains"],
            "losses": block["losses"],
            "ties": block["ties"],
            "p": block["p"],
            "base_truncated": sum(1 for row in items if row.get("base_verdict") == "truncated"),
            "edited_truncated": sum(1 for row in items if row.get("edited_verdict") == "truncated"),
        },
    )


def _wiki_extra(base_wiki: dict, edited_wiki: dict) -> dict:
    extra = {
        "windows": base_wiki["windows"],
        "seq_len": WIKITEXT_SEQ_LEN,
        "base_predicted_tokens": base_wiki["predicted_tokens"],
        "edited_predicted_tokens": edited_wiki["predicted_tokens"],
        "base_mean_nll": round_number(base_wiki["mean_nll"]),
        "edited_mean_nll": round_number(edited_wiki["mean_nll"]),
    }
    base_rows = base_wiki.get("window_nll")
    edited_rows = edited_wiki.get("window_nll")
    if base_rows and edited_rows:
        extra["base_window_nll"] = [
            {"nll": round_number(row["nll"], 6), "tokens": row["tokens"]} for row in base_rows
        ]
        extra["edited_window_nll"] = [
            {"nll": round_number(row["nll"], 6), "tokens": row["tokens"]} for row in edited_rows
        ]
        extra["base_window_fingerprint"] = base_wiki.get("window_fingerprint")
        extra["edited_window_fingerprint"] = edited_wiki.get("window_fingerprint")
    return extra


def build_tasks(base: dict, edited: dict, suite: str) -> list[dict]:
    exact_items = pair_items(base["exact"], edited["exact"])
    paraphrase_items = pair_items(base["paraphrase"], edited["paraphrase"])
    exact_base = accuracy(base["exact"])
    exact_edited = accuracy(edited["exact"])
    paraphrase_base = accuracy(base["paraphrase"])
    paraphrase_edited = accuracy(edited["paraphrase"])
    tasks = [
        task_record(
            "exact_recall",
            "Exact recall",
            "factual recall",
            exact_base,
            exact_edited,
            True,
            "accuracy",
            None,
            {"n": len(exact_items), "items": exact_items},
        ),
        _strict_task(
            "exact_recall_strict",
            "Exact recall, strict",
            "memorization",
            exact_items,
        ),
        task_record(
            "paraphrase_recall",
            "Paraphrase recall",
            "paraphrase transfer",
            paraphrase_base,
            paraphrase_edited,
            True,
            "accuracy",
            None,
            {"n": len(paraphrase_items), "items": paraphrase_items},
        ),
        _strict_task(
            "paraphrase_recall_strict",
            "Paraphrase recall, strict",
            "primary endpoint",
            paraphrase_items,
        ),
        task_record(
            "wikitext2_perplexity",
            "WikiText-2 perplexity",
            "general benchmark",
            base["wiki"]["perplexity"],
            edited["wiki"]["perplexity"],
            False,
            "perplexity",
            None,
            _wiki_extra(base["wiki"], edited["wiki"]),
        ),
    ]
    if base.get("held_exact") and edited.get("held_exact"):
        held_exact = pair_items(base["held_exact"], edited["held_exact"])
        held_para = pair_items(base["held_paraphrase"], edited["held_paraphrase"])
        tasks.extend(
            [
                task_record(
                    "held_out_exact",
                    "Held-out exact, strict",
                    "untouched control",
                    _hit_rate(held_exact, "base_strict"),
                    _hit_rate(held_exact, "edited_strict"),
                    True,
                    "strict accuracy",
                    None,
                    {"n": len(held_exact), "items": held_exact},
                ),
                task_record(
                    "held_out_paraphrase",
                    "Held-out paraphrase, strict",
                    "untouched control",
                    _hit_rate(held_para, "base_strict"),
                    _hit_rate(held_para, "edited_strict"),
                    True,
                    "strict accuracy",
                    None,
                    {"n": len(held_para), "items": held_para},
                ),
            ]
        )
    for spec in suite_tasks(suite):
        base_row = base["general"][spec["id"]]
        edited_row = edited["general"][spec["id"]]
        extra = {
            "lighteval_task": spec["string"],
            "base_metric": base_row["metric"],
            "edited_metric": edited_row["metric"],
        }
        if spec.get("note"):
            extra["note"] = spec["note"]
        tasks.append(
            task_record(
                spec["id"],
                spec["name"],
                spec["label"],
                base_row["score"],
                edited_row["score"],
                spec["higher_is_better"],
                base_row["metric"],
                spec["published"],
                extra,
            )
        )
    if suite == "card":
        by_id = {row["id"]: row for row in tasks}
        easy = by_id["arc_easy"]
        challenge = by_id["arc_challenge"]
        tasks.append(
            task_record(
                "arc_average",
                "ARC average",
                "general benchmark",
                (easy["base"] + challenge["base"]) / 2.0,
                (easy["edited"] + challenge["edited"]) / 2.0,
                True,
                "mean of ARC-Easy and ARC-Challenge",
                PUBLISHED_ARC_AVERAGE,
                {
                    "note": (
                        "Mean of the measured ARC-Easy and ARC-Challenge scores. "
                        "The model card publishes this average."
                    )
                },
            )
        )
    return tasks


def harness_warnings(tasks: list[dict], suite: str) -> list[str]:
    if suite == "transfer":
        return []
    warnings = []
    for row in tasks:
        published = row.get("published")
        if published is None:
            continue
        gap = abs(row["base"] - published)
        if gap > PUBLISHED_TOLERANCE:
            message = (
                "WARNING: the harness does not match the model card "
                f"({row['task']}: base {row['base']:.2f}, published {published:.1f})."
            )
            print(message, flush=True)
            warnings.append(message)
    return warnings


def render_markdown(report: dict) -> str:
    lines = [
        f"# Benchmark {report['id']}",
        "",
        f"Suite: {report['suite']}",
        f"Base: {report['base']}",
        f"Edited: {report['edited']}",
        f"Device: {report['device']}",
        f"Dtype: {report['dtype']}"
        if report.get("edited_dtype") in (None, report["dtype"])
        else f"Dtype: base {report['dtype']}, edited {report['edited_dtype']}",
        f"lighteval: {report['lighteval_version']}",
        "",
        f"Higher accuracy is the improved direction. Lower WikiText perplexity is the improved direction. The delta is edited minus base. Strict rows require the gold answer to be the continuation's first answer (scorer: {report.get('strict_scorer', 'answer_match.asserts_answer')}). The primary endpoint is the fact-level sign test on strict paraphrase recall.",
        "",
        "| Task | Label | Base | Edited | Delta | Published |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in report["tasks"]:
        published = "" if row["published"] is None else f"{row['published']:.1f}"
        digits = 3 if row["metric"] == "perplexity" else 2
        lines.append(
            f"| {row['task']} | {row['label']} | {row['base']:.{digits}f} | "
            f"{row['edited']:.{digits}f} | {row['delta']:.{digits}f} | {published} |"
        )
    inference = report.get("inference")
    if inference:
        lines.extend(render_inference_markdown(inference))
    warnings = report.get("warnings") or []
    if warnings:
        lines.extend(["", "## Harness warnings", ""])
        lines.extend(f"- {warning}" for warning in warnings)
    lines.append("")
    return "\n".join(lines)


def render_inference_markdown(inference: dict) -> list[str]:
    lines = [
        "",
        "## Inference",
        "",
        inference["summary"],
        "",
        "| Endpoint | Base | Edited | Gains | Losses | Ties | p |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    rows = (
        ("Exact, strict", inference["exact"]),
        ("Paraphrase, strict", inference["paraphrase"]),
        ("Paraphrase, substring", inference["paraphrase_substring"]),
    )
    held = inference.get("held_out")
    if held:
        rows = rows + (("Held-out paraphrase, strict", held["paraphrase"]),)
    for name, block in rows:
        lines.append(
            f"| {name} | {block['base']:.2f} | {block['edited']:.2f} | "
            f"{block['gains']} | {block['losses']} | {block['ties']} | {_fmt_p(block['p'])} |"
        )
    lines.extend(
        [
            "",
            "| Template | Facts | Gains | Losses | Ties | p |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in inference["templates"]:
        lines.append(
            f"| {row['template']} | {row['n_facts']} | {row['gains']} | "
            f"{row['losses']} | {row['ties']} | {_fmt_p(row['p'])} |"
        )
    wiki = inference["wikitext"]
    lines.append("")
    if wiki.get("status") == "computed":
        lines.append(
            f"WikiText-2 paired delta {wiki['delta']:.3f}, "
            f"95% interval {wiki['ci_low']:.3f} to {wiki['ci_high']:.3f}, "
            f"tolerance ±{wiki['tolerance']:g}."
        )
    else:
        lines.append(wiki.get("reason") or "WikiText equivalence was not computed.")
    if inference["reasons"]:
        lines.extend(["", "Open because:", ""])
        lines.extend(f"- {reason}" for reason in inference["reasons"])
    return lines


def validate_held_out(facts: list[dict], paraphrases: list[dict], held_facts: list[dict], held_paraphrases: list[dict]) -> None:
    baked_prompts = {row["prompt"] for row in facts}
    baked_prompts.update(row["prompt"] for row in paraphrases)
    for row in held_facts + held_paraphrases:
        if row["prompt"] in baked_prompts:
            raise SystemExit(
                f"Held-out prompt is already in the baked set: {row['prompt']!r}"
            )


def prompt_index(facts: list[dict], paraphrases: list[dict]) -> dict[str, dict]:
    index = {}
    for row in facts + paraphrases:
        index[row["prompt"]] = {
            "source_prompt": row.get("source_prompt") or row["prompt"],
            "subject": row.get("subject", ""),
        }
    return index


def annotate_saved_items(items: list[dict], index: dict[str, dict], pool: dict[str, list[str]] | None = None) -> list[dict]:
    prepared = []
    for item in items:
        if "base_generation" not in item or "edited_generation" not in item:
            raise SystemExit(f"No generations stored for {item.get('prompt')!r}")
        meta = index.get(item["prompt"])
        subject = item.get("subject") or (meta or {}).get("subject", "")
        prepared.append(
            {
                "item": item,
                "subject": subject,
                "answer": item["answer"],
                "relation": item.get("relation", ""),
                "source": None if meta is None else meta["source_prompt"],
            }
        )
    for row in prepared:
        if row["source"]:
            continue
        for other in prepared:
            if not other["source"]:
                continue
            if other["relation"] != row["relation"] or other["answer"] != row["answer"]:
                continue
            if same_subject(row["subject"], other["subject"]) or same_subject(other["subject"], row["subject"]):
                row["source"] = other["source"]
                break
    annotated = []
    for row in prepared:
        item = row["item"]
        subject = row["subject"]
        answer = row["answer"]
        source = row["source"] or f"{row['relation']}|{subject}|{answer}"
        judged_row = {"prompt": item["prompt"], "answer": answer, "subject": subject, "relation": row["relation"]}
        base_text = item.get("base_generation") or ""
        edited_text = item.get("edited_generation") or ""
        base_verdict = answer_judge.judge_row(judged_row, base_text, pool)
        edited_verdict = answer_judge.judge_row(judged_row, edited_text, pool)
        annotated.append(
            {
                **item,
                "subject": subject,
                "source_prompt": source,
                "template": template_of(item["prompt"], subject),
                "base_strict": base_verdict.hit,
                "edited_strict": edited_verdict.hit,
                "base_verdict": base_verdict.reason,
                "edited_verdict": edited_verdict.reason,
                "base_legacy_strict": asserts_answer(base_text, answer),
                "edited_legacy_strict": asserts_answer(edited_text, answer),
            }
        )
    return annotated


def insert_strict_tasks(tasks: list[dict]) -> list[dict]:
    """Put the strict accuracy rows beside the substring rows they come from."""
    kept = [
        row
        for row in tasks
        if row.get("id") not in {"exact_recall_strict", "paraphrase_recall_strict"}
    ]
    exact = _find_task(kept, "exact_recall")
    paraphrase = _find_task(kept, "paraphrase_recall")
    if exact is None or paraphrase is None:
        raise SystemExit("The report is missing exact or paraphrase items.")
    ordered = []
    for row in kept:
        ordered.append(row)
        if row.get("id") == "exact_recall":
            ordered.append(
                _strict_task("exact_recall_strict", "Exact recall, strict", "memorization", row["items"])
            )
        elif row.get("id") == "paraphrase_recall":
            ordered.append(
                _strict_task(
                    "paraphrase_recall_strict",
                    "Paraphrase recall, strict",
                    "primary endpoint",
                    row["items"],
                )
            )
    return ordered


def rescore_report(report_path: Path, facts_path: Path) -> dict:
    report = load_json(report_path)
    if not isinstance(report, dict) or not isinstance(report.get("tasks"), list):
        raise SystemExit(f"{report_path} is not a benchmark report")
    facts, paraphrases = split_training_facts(load_json(facts_path))
    index = prompt_index(facts, paraphrases)
    pool = answer_judge.relation_pool(facts + paraphrases)
    for task_id in ("exact_recall", "paraphrase_recall"):
        task = _find_task(report["tasks"], task_id)
        if task is None or not task.get("items"):
            raise SystemExit(f"{report_path} has no {task_id} items")
        task["items"] = annotate_saved_items(task["items"], index, pool)
    # Held-out rows are strict accuracies over their own items.
    for task_id in ("held_out_exact", "held_out_paraphrase"):
        task = _find_task(report["tasks"], task_id)
        if task is None or not task.get("items"):
            continue
        task["items"] = annotate_saved_items(task["items"], index, pool)
        base_value = round_number(_hit_rate(task["items"], "base_strict"))
        edited_value = round_number(_hit_rate(task["items"], "edited_strict"))
        task["base"] = base_value
        task["edited"] = edited_value
        task["delta"] = round_number(edited_value - base_value)
    report["tasks"] = insert_strict_tasks(report["tasks"])
    report["strict_scorer"] = answer_judge.VERSION
    report["inference"] = build_inference(report["tasks"])
    report["facts"] = display_path(facts_path)
    report["paraphrase"] = display_path(facts_path)
    write_json_atomic(report_path, report)
    report_path.with_name("report.md").write_text(render_markdown(report), encoding="utf-8")
    print(report["inference"]["summary"], flush=True)
    print(f"Wrote {report_path}", flush=True)
    return report


def _write_index(index_path: Path, entries: list) -> None:
    """Replace the index. Retry while a dashboard read holds the file on Windows."""
    index_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = index_path.with_suffix(".json.tmp")
    payload = json.dumps(entries, indent=2) + "\n"
    for attempt in range(5):
        try:
            temporary.write_text(payload, encoding="utf-8")
            temporary.replace(index_path)
            return
        except OSError:
            if attempt == 4:
                raise
            time.sleep(0.05)


def _read_index(index_path: Path) -> list:
    if not index_path.exists():
        return []
    entries = json.loads(index_path.read_text(encoding="utf-8"))
    if not isinstance(entries, list):
        raise SystemExit(f"{index_path} is not a JSON list")
    return entries


def append_index(index_path: Path, entry: dict) -> None:
    """Add entry, or replace the row with the same id.

    A run records a starting row before scoring. The finished report uses
    the same id and takes that row's place.
    """
    entries = _read_index(index_path)
    run_id = entry.get("id")
    for index, existing in enumerate(entries):
        if isinstance(existing, dict) and existing.get("id") == run_id:
            entries[index] = entry
            _write_index(index_path, entries)
            return
    entries.append(entry)
    _write_index(index_path, entries)


def mark_index_status(index_path: Path, run_id: str, status: str) -> None:
    """Set status on a starting row. A row that already has a report stays as it is."""
    if not index_path.is_file():
        return
    entries = _read_index(index_path)
    for existing in entries:
        if not isinstance(existing, dict) or existing.get("id") != run_id:
            continue
        if existing.get("report") or existing.get("status") != "starting":
            return
        existing["status"] = status
        _write_index(index_path, entries)
        return


_SCORE_KEYS = ("exact", "paraphrase", "wiki", "general", "held_exact", "held_paraphrase")
_RUN_HEADER_KEYS = (
    "id",
    "created",
    "suite",
    "base",
    "edited",
    "device",
    "dtype",
    "edited_dtype",
    "lighteval_version",
    "lighteval_tasks",
    "batch_size",
    "chat_template",
    "max_new_tokens",
    "facts",
    "paraphrase",
    "held_out",
    "held_out_paraphrase",
)


def make_run_header(run_id: str, created: str, suite: str, base: str, edited: str, device: str, dtype_name: str, edited_dtype_name: str, batch_size: int, facts: str, held_out: str | None) -> dict:
    return {
        "id": run_id,
        "created": created,
        "suite": suite,
        "base": base,
        "edited": edited,
        "device": device,
        "dtype": dtype_name,
        "edited_dtype": edited_dtype_name,
        "lighteval_version": lighteval_version() or LIGHTEVAL_PIN,
        "lighteval_tasks": [task["string"] for task in suite_tasks(suite)],
        "batch_size": batch_size,
        "chat_template": False,
        "max_new_tokens": MAX_NEW_TOKENS,
        "strict_scorer": answer_judge.VERSION,
        "facts": facts,
        "paraphrase": facts,
        "held_out": held_out,
        "held_out_paraphrase": held_out,
    }


def load_saved_scores(path: Path) -> dict:
    if not path.is_file():
        raise SystemExit(f"Missing score file {path}. The report was not written.")
    try:
        payload = load_json(path)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"{path} is not valid JSON, so the report was not written.") from exc
    if not isinstance(payload, dict):
        raise SystemExit(f"{path} is not a score object, so the report was not written.")
    missing = [key for key in _SCORE_KEYS if key not in payload]
    if missing:
        raise SystemExit(
            f"{path} is missing {', '.join(missing)}, so the report was not written."
        )
    return payload


def _general_ids(scores: dict, label: str) -> set[str]:
    general = scores.get("general")
    if general is None:
        return set()
    if not isinstance(general, dict):
        raise SystemExit(
            f"{label} general benchmarks are not an object, so the report was not written."
        )
    return set(general)


def infer_suite(base: dict, edited: dict) -> str:
    base_ids = _general_ids(base, "Base")
    edited_ids = _general_ids(edited, "Edited")
    if base_ids != edited_ids:
        raise SystemExit(
            "Base and edited general benchmarks do not match, so the report was not written."
        )
    suites = {
        "transfer": set(),
        "core": {task["id"] for task in CORE_LIGHTEVAL},
        "card": {task["id"] for task in CARD_LIGHTEVAL},
    }
    for name, expected in suites.items():
        if base_ids == expected:
            return name
    found = ", ".join(sorted(base_ids)) or "(none)"
    raise SystemExit(
        f"Saved general benchmarks do not match a suite ({found}). The report was not written."
    )


def load_run_header(run_dir: Path, base: dict, edited: dict) -> dict:
    suite = infer_suite(base, edited)
    path = run_dir / "run.json"
    if not path.is_file():
        created = ""
        try:
            created = datetime.strptime(run_dir.name, "%Y%m%d-%H%M%S").isoformat(timespec="seconds")
        except ValueError:
            created = ""
        return {
            "id": run_dir.name,
            "created": created,
            "suite": suite,
            "base": "",
            "edited": "",
            "device": "",
            "dtype": "",
            "edited_dtype": "",
            "lighteval_version": LIGHTEVAL_PIN,
            "lighteval_tasks": [task["string"] for task in suite_tasks(suite)],
            "batch_size": None,
            "chat_template": False,
            "max_new_tokens": MAX_NEW_TOKENS,
            "facts": "",
            "paraphrase": "",
            "held_out": None,
            "held_out_paraphrase": None,
        }
    try:
        meta = load_json(path)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"{path} is not valid JSON, so the report was not written.") from exc
    if not isinstance(meta, dict):
        raise SystemExit(f"{path} is not a run header, so the report was not written.")
    saved = meta.get("suite")
    if saved != suite:
        raise SystemExit(
            f"{path} records suite {saved!r}, but the score files match {suite!r}. "
            "The report was not written."
        )
    missing = [key for key in _RUN_HEADER_KEYS if key not in meta]
    if missing:
        raise SystemExit(
            f"{path} is missing {', '.join(missing)}, so the report was not written."
        )
    return {key: meta[key] for key in _RUN_HEADER_KEYS}


def report_from_scores(meta: dict, base: dict, edited: dict) -> dict:
    tasks = build_tasks(base, edited, meta["suite"])
    inference = build_inference(tasks)
    warnings = harness_warnings(tasks, meta["suite"])
    report = {key: meta[key] for key in _RUN_HEADER_KEYS}
    judged = any("verdict" in row for row in base.get("exact") or [])
    report["strict_scorer"] = answer_judge.VERSION if judged else "answer_match.asserts_answer"
    report["tasks"] = tasks
    report["inference"] = inference
    report["warnings"] = warnings
    return report


def starting_index_entry(
    run_id: str,
    created: str,
    suite: str,
    base: str,
    edited: str,
    device: str,
) -> dict:
    return {
        "id": run_id,
        "created": created,
        "suite": suite,
        "base": base,
        "edited": edited,
        "device": device,
        "status": "starting",
    }


def index_entry_for(report: dict, report_json: Path) -> dict:
    return {
        "id": report["id"],
        "created": report["created"],
        "suite": report["suite"],
        "base": report["base"],
        "edited": report["edited"],
        "device": report["device"],
        "dtype": report["dtype"],
        "edited_dtype": report["edited_dtype"],
        "report": display_path(report_json),
        "tasks": [
            {
                "task": row["task"],
                "label": row["label"],
                "base": row["base"],
                "edited": row["edited"],
                "delta": row["delta"],
            }
            for row in report["tasks"]
        ],
    }


def commit_report(run_dir: Path, results_dir: Path, report: dict) -> None:
    missing = [name for name in ("base.json", "edited.json") if not (run_dir / name).is_file()]
    if missing:
        listed = " and ".join(missing)
        raise SystemExit(f"Cannot write the report in {run_dir}: missing {listed}.")
    report_json = run_dir / "report.json"
    write_json_atomic(report_json, report)
    if not report_json.is_file():
        raise SystemExit(f"{report_json} was not written, so the index was left unchanged.")
    (run_dir / "report.md").write_text(render_markdown(report), encoding="utf-8")
    append_index(results_dir / "index.json", index_entry_for(report, report_json))
    print(f"Wrote {report_json}", flush=True)
    print(render_markdown(report), flush=True)


def publish_saved_run(run_dir: Path, results_dir: Path) -> None:
    """Build the report from base.json and edited.json already on disk."""
    base_scores = load_saved_scores(run_dir / "base.json")
    edited_scores = load_saved_scores(run_dir / "edited.json")
    meta = load_run_header(run_dir, base_scores, edited_scores)
    commit_report(run_dir, results_dir, report_from_scores(meta, base_scores, edited_scores))


def resume_run(run_dir: Path) -> None:
    if not run_dir.is_dir():
        raise SystemExit(f"Run directory not found: {run_dir}")
    report_json = run_dir / "report.json"
    if report_json.exists():
        print(f"{report_json} already exists. Leaving it in place.", flush=True)
        return
    missing = [name for name in ("base.json", "edited.json") if not (run_dir / name).is_file()]
    if missing:
        listed = " and ".join(missing)
        raise SystemExit(
            f"Cannot resume {run_dir}: missing {listed}. The report was not written."
        )
    publish_saved_run(run_dir, run_dir.parent)


def main() -> None:
    args = parse_args()
    check_boundaries()
    check_strict()
    if args.resume is not None:
        if args.rescore is not None:
            raise SystemExit("--resume reads saved scores and does not rescore a report.")
        resume_run(resolve_path(args.resume))
        return
    facts_path = resolve_path(args.facts)
    if args.rescore is not None:
        if args.held_out is not None:
            raise SystemExit("--rescore reads saved generations and does not score a new held-out slice.")
        rescore_report(resolve_path(args.rescore), facts_path)
        return
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested and is not available. The run was not started.")
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be at least 1")
    cache_dir = resolve_path(args.cache_dir)
    configure_hf_cache(cache_dir)
    facts, paraphrases = split_training_facts(load_json(facts_path))
    held_facts = None
    held_paraphrases = None
    held_path = None
    if args.held_out is not None:
        held_path = resolve_path(args.held_out)
        held_facts, held_paraphrases = split_training_facts(load_json(held_path))
        validate_held_out(facts, paraphrases, held_facts, held_paraphrases)
    base_path = resolve_path(args.base)
    edited_path = resolve_path(args.edited)
    for path in (base_path, edited_path):
        if not path.exists():
            raise SystemExit(f"Checkpoint not found: {path}")
    dtype, dtype_name = dtype_for_checkpoint(base_path, args.device)
    edited_dtype, edited_dtype_name = dtype_for_checkpoint(edited_path, args.device)
    results_dir = resolve_path(args.results_dir) if not args.results_dir.is_absolute() else args.results_dir
    if not results_dir.is_absolute():
        results_dir = (ROOT / args.results_dir).resolve()
    started = datetime.now().replace(microsecond=0)
    run_id = started.strftime("%Y%m%d-%H%M%S")
    run_dir = results_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    created = started.isoformat(timespec="seconds")
    write_json_atomic(
        run_dir / "run.json",
        make_run_header(
            run_id,
            created,
            args.suite,
            display_path(base_path),
            display_path(edited_path),
            args.device,
            dtype_name,
            edited_dtype_name,
            args.batch_size,
            display_path(facts_path),
            None if held_path is None else display_path(held_path),
        ),
    )
    print(
        f"Suite {args.suite} on {args.device} "
        f"(base {dtype_name}, edited {edited_dtype_name}). "
        f"Writing {run_dir}",
        flush=True,
    )
    index_path = results_dir / "index.json"
    append_index(
        index_path,
        starting_index_entry(
            run_id,
            created,
            args.suite,
            display_path(base_path),
            display_path(edited_path),
            args.device,
        ),
    )
    published = False
    try:
        begin_progress(
            suite=args.suite,
            base=display_path(base_path),
            edited=display_path(edited_path),
            device=args.device,
            started=started.isoformat(timespec="seconds"),
        )
        torch.set_grad_enabled(False)
        print("Base checkpoint", flush=True)
        evaluate_checkpoint(
            base_path,
            args.device,
            dtype,
            dtype_name,
            args.suite,
            facts,
            paraphrases,
            cache_dir,
            args.batch_size,
            run_dir,
            held_facts,
            held_paraphrases,
            which="base",
        )
        print("Edited checkpoint", flush=True)
        evaluate_checkpoint(
            edited_path,
            args.device,
            edited_dtype,
            edited_dtype_name,
            args.suite,
            facts,
            paraphrases,
            cache_dir,
            args.batch_size,
            run_dir,
            held_facts,
            held_paraphrases,
            which="edited",
        )
        clear_checkpoint()
        set_phase("compare", "Writing the report")
        publish_saved_run(run_dir, results_dir)
        published = True
    finally:
        if not published:
            try:
                mark_index_status(index_path, run_id, "error")
            except Exception:
                pass


if __name__ == "__main__":
    try:
        main()
    except BrokenPipeError:
        sys.exit(0)
