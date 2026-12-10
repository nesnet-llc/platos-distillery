from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import shutil
import string
import struct
import sys
import time
import unicodedata
from string import Formatter
import weakref
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

import answer_judge

ROOT = Path(__file__).resolve().parent
LIBRARY = ROOT / "library"
DEFAULT_FACTS = LIBRARY / "facts" / "facts_training_500.json"
DEFAULT_PROMPTS = LIBRARY / "prompts" / "prompts_all.json"
DEFAULT_CACHE = ROOT / "hf-cache"
DEFAULT_RESULTS = LIBRARY / "results"
DEFAULT_PASSES = 1
MAX_PASSES = 10
# Every trained prompt is patched with the echo of its own gold answer.
PROTOCOL = "correct"


class EventSink:

    def __init__(self, path: Path | None, *, append: bool = False):
        self.path = path
        self._fp = None
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        # Resume appends to the run's existing log. A cut-off last line stays
        # behind a newline so the next record is its own JSON object.
        if append and path.is_file() and path.stat().st_size:
            with path.open("rb") as raw:
                raw.seek(-1, os.SEEK_END)
                needs_nl = raw.read(1) != b"\n"
            self._fp = path.open("a", encoding="utf-8")
            if needs_nl:
                self._fp.write("\n")
                self._fp.flush()
            return
        self._fp = path.open("a" if append else "w", encoding="utf-8")

    def emit(self, typ: str, **payload) -> None:
        if self._fp is None:
            return
        rec = {"ts": time.time(), "type": typ}
        rec.update(payload)
        self._fp.write(json.dumps(rec, ensure_ascii=False, default=_json_default) + "\n")
        self._fp.flush()

    def close(self) -> None:
        if self._fp is not None:
            self._fp.close()
            self._fp = None


def _json_default(obj):
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


# Same as the dashboard's New run form (viz_server.py): late echo reads,
# early recipient writes. The old 5/7/9 cube is LEGACY_LAYERS.
DEFAULT_ECHO_LAYERS = (7, 17, 19, 21)
DEFAULT_RECIPIENT_LAYERS = tuple(range(7))
LEGACY_LAYERS = (5, 7, 9)
# classic is the exact least-squares bake. preserved shrinks the covariance,
# aims the write at the bare prompt, and holds keys already kept.
WEIGHT_UPDATE_MODES = ("classic", "preserved")
DEFAULT_WEIGHT_UPDATE = "preserved"
PRESERVED_COVARIANCE_FLOOR = 0.05
PRESERVED_BARE_RIDGE = 0.05
PRESERVED_KEPT_RIDGE = 0.001
PRESERVED_ALPHAS = (1.0, 0.75, 0.5, 0.25, 0.125)
# The order a fact's cells are tried in the bake: up from the lowest recipient
# layer (R0 -> R6), or down from the highest (R6 -> R0).
LAYER_ORDERS = ("up", "down")
DEFAULT_LAYER_ORDER = "up"
# A write "spills" onto another prompt's first token when it moves that key by
# at least this share of how far it moves its own subject key.
START_SPILL_CUTOFF = 0.5
# --collateral: after the cube, measure how far each candidate write would push
# the prompts the file already answers. Log only: nothing is filtered.
COLLATERAL_MODES = ("off", "log")
DEFAULT_COLLATERAL = "log"
# A prompt is at risk when one of its tokens would move by at least this share
# of how far the write moves its own subject token.
COLLATERAL_CUTOFF = 0.5
COLLATERAL_TOP = 5
COLLATERAL_FILE = "collateral.json"
# --fallback: when every weight step of a bake cell is unbaked, try the same
# cell once more before moving on, as an extra MLP neuron (mlp_neurons.py;
# saved as a plain wider Llama checkpoint). The fallback is required: it cannot
# be turned off. Only a resumed plan saved without one keeps "off".
FALLBACK_MODES = ("neuron",)
DEFAULT_FALLBACK = "neuron"
FALLBACK_MECHANISM = {"neuron": "neuron"}
FALLBACK_NOUN = {"neuron": "MLP neuron"}
# Kept neurons, per loaded model: a hook during the bake, widened matrices once saved.
_NEURON_MEMORY: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _bake_step_stays(stopped_early: bool, impact: int, target_hit: bool) -> bool:
    """A step stays only when the rescored file went up and this fact hit.

    A step that raises the file while missing the fact does not stay. A
    smaller step is tried, and when none remain the cell is unbaked.
    """
    return (not stopped_early) and impact > 0 and target_hit


def parse_layer_list(text: str, flag: str) -> list[int]:
    """Comma-separated layers, 0 or more, no duplicates, sorted ascending.

    Whether each layer exists in the recipient is checked once it is loaded.
    """
    layers: list[int] = []
    for part in str(text or "").split(","):
        part = part.strip()
        if not part:
            continue
        try:
            layer = int(part)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{flag} entry {part!r} is not an integer") from None
        if layer < 0:
            raise argparse.ArgumentTypeError(f"{flag} layer {layer} is below 0")
        if layer in layers:
            raise argparse.ArgumentTypeError(f"{flag} lists layer {layer} twice")
        layers.append(layer)
    if not layers:
        raise argparse.ArgumentTypeError(f"{flag} needs at least one layer")
    return sorted(layers)


def _parse_echo_layers(value: str) -> list[int]:
    return parse_layer_list(value, "--echo-layers")


def _parse_recipient_layers(value: str) -> list[int]:
    return parse_layer_list(value, "--recipient-layers")


def _selected_echo_layers(args) -> list[int]:
    layers = getattr(args, "echo_layers", None)
    return sorted(int(x) for x in (layers or DEFAULT_ECHO_LAYERS))


def _selected_recipient_layers(args) -> list[int]:
    layers = getattr(args, "recipient_layers", None)
    return sorted(int(x) for x in (layers or DEFAULT_RECIPIENT_LAYERS))


def _scored_recipient_layers(rec_layers: list[int]) -> list[int]:
    """Order the selected recipient layers are scored in.

    Highest first, so a tied best cell stays on the higher layer.
    """
    return sorted(rec_layers, reverse=True)


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="One Plato's Distillery run: find the recipient's misses, build echo + Δ "
        "targets, score the cube, bake the hits into the weights and rescore. "
        "See docs/how-it-works.md."
    )
    p.add_argument(
        "--donor",
        default=None,
        help="Optional donor model folder, for example "
        "library/weights/Qwen2.5-1.5B. With a donor, only the facts the donor "
        "answers and the recipient misses are trained. Without one (the "
        "default), every fact the recipient misses is trained toward its gold "
        "answer. Δ is the same either way (see docs/how-it-works.md).",
    )
    p.add_argument(
        "--no-donor",
        action="store_true",
        help="Run without a donor (the default; overrides --donor).",
    )
    p.add_argument(
        "--recipient",
        default="library/weights/SmolLM2-1.7B",
        help="Model folder to edit (default library/weights/SmolLM2-1.7B).",
    )
    p.add_argument(
        "--facts",
        type=Path,
        default=DEFAULT_FACTS,
        help="Facts file (default library/facts/facts_training_500.json).",
    )
    p.add_argument(
        "--delta-facts",
        type=Path,
        default=None,
        help="Average the echo offset Δ over the recipient's hits in this "
        "facts file instead of the --facts file's hits. For a small --facts "
        "file, whose few hits give a poor average. The cube and bake still "
        "use only the --facts file. No-donor runs only.",
    )
    p.add_argument(
        "--prompts",
        type=Path,
        default=DEFAULT_PROMPTS,
        help="JSON prompt library. Each entry is a template containing {answer} "
        "or {subject}. {question} is optional and is filled with that fact's "
        "prompt. {subject} is that fact's subject. A template that uses "
        "{subject} gets one echo per subject and answer.",
    )
    p.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE,
        help="Hugging Face download cache for WikiText (default hf-cache/).",
    )
    p.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS,
        help="Where runs/<id>/ is written (default library/results).",
    )
    p.add_argument(
        "--events",
        type=Path,
        default=None,
        help="JSONL event log (default: library/results/runs/<id>/events.jsonl)",
    )
    p.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="cuda when available, else cpu.",
    )
    p.add_argument(
        "--max-new-tokens",
        type=int,
        default=12,
        help="Greedy tokens generated per prompt (default 12).",
    )
    p.add_argument("--seed", type=int, default=0, help="Random seed (default 0).")
    p.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Max sequences per forward (default 256, as in the dashboard; "
        "lower it if the GPU runs out of memory). 0 sends one cell's echo "
        "prompts in one batch.",
    )
    p.add_argument(
        "--passes",
        type=int,
        choices=range(1, MAX_PASSES + 1),
        default=DEFAULT_PASSES,
        help="How many bakes to run. Bake 1 uses --recipient. Each later "
        "bake reloads the last checkpoint that wrote, or the original "
        "recipient if none has. The run does not stop early. After the "
        "last bake, that checkpoint is scored once more on the full fact "
        "file, and that score is the result.",
    )
    p.add_argument(
        "--echo-layers",
        type=_parse_echo_layers,
        default=list(DEFAULT_ECHO_LAYERS),
        help="Comma-separated echo layers the cube scores, any layer the "
        "recipient has (0 to n-1). Default 7,17,19,21.",
    )
    p.add_argument(
        "--recipient-layers",
        type=_parse_recipient_layers,
        default=list(DEFAULT_RECIPIENT_LAYERS),
        help="Comma-separated recipient layers the cube scores, any layer the "
        "recipient has (0 to n-1), scored highest first. Default 0-6.",
    )
    p.add_argument(
        "--layer-order",
        choices=LAYER_ORDERS,
        default=None,
        help="Order a fact's bake cells are tried in. up (default): lowest "
        "recipient layer first (R0 -> R6). down: highest first (R6 -> R0). "
        "Within a layer, by cube accuracy.",
    )
    p.add_argument(
        "--skip-loss-pct",
        type=float,
        default=2.0,
        help="During a one-key-at-a-time bake, if a try loses more than this "
        "percent of the full fact file (for example more than 30 hits of "
        "1500 at the default 2), that try is unbaked and the fact's "
        "remaining cells at that recipient layer are skipped; its cells at "
        "other recipient layers are still tried. "
        "0 turns this off and tries every cell.",
    )
    p.add_argument(
        "--echo-pool",
        choices=ECHO_POOLS,
        default=DEFAULT_ECHO_POOL,
        help="Which tokens of the answer the echo is read from. last "
        "is the last token of the echo prompt, so a multi-token answer hands "
        "over the state of its final piece only. mean (default) averages the "
        "states of every answer token. first-last averages the first and the last "
        "answer token. A template without {answer} always reads its last token.",
    )
    p.add_argument(
        "--echo-scale",
        type=float,
        default=1.0,
        help="Strength of the answer-specific part of the echo. Each echo is "
        "moved to mean + scale x (echo - mean), where mean is the average "
        "echo over the trained facts, so z* = mean key + scale x (echo - "
        "mean echo). 1 (default) leaves the echo as read.",
    )
    p.add_argument(
        "--weight-update",
        choices=WEIGHT_UPDATE_MODES,
        default=DEFAULT_WEIGHT_UPDATE,
        help="How a bake changes down_proj. preserved (default) shrinks the "
        "covariance, aims the write at the bare prompt, holds keys already "
        "kept, and tries smaller steps when a full step does not raise the "
        "file or raises it without answering the fact. classic is the exact "
        "least-squares bake.",
    )
    p.add_argument(
        "--cov-cache",
        choices=COV_CACHE_MODES,
        default="on",
        help="on (default) saves each layer's eigen-decomposed WikiText key "
        "covariance under <cache-dir>/key_cov, keyed by a hash of the weights "
        "it was read from, so a later run on the same weights loads it instead "
        f"of recomputing it. About 0.5 GB per layer; the newest {COV_DISK_KEEP} "
        "files are kept. off always recomputes.",
    )
    p.add_argument(
        "--collateral",
        choices=COLLATERAL_MODES,
        default=DEFAULT_COLLATERAL,
        help="Collateral score. log (default) measures, after the cube, how "
        "many prompts the file already answers each candidate write would "
        f"move by at least {COLLATERAL_CUTOFF:g} of its own subject push, "
        "prints it, saves collateral.json and adds it to each bake try's "
        "write_step event. It never removes a bake candidate. off skips it.",
    )
    p.add_argument(
        "--fallback",
        choices=FALLBACK_MODES,
        default=None,
        help="neuron (default, the standard bake): in the stacked bake, a cell whose "
        "weight steps are all unbaked is tried once more as one extra MLP neuron at "
        "the same recipient layer (see mlp_neurons.py), under the same keep rule. "
        "The save in library/weights/edited is then a plain Llama checkpoint "
        "with a wider intermediate_size, so any runtime loads it. It cannot be "
        "turned off.",
    )
    p.add_argument(
        "--neuron-threshold",
        type=float,
        default=None,
        help="A fallback neuron fires where its trigger reaches this share of its value "
        "on its own subject token (default 0.8; raised up to 0.97 while it leaks "
        "onto WikiText).",
    )
    p.add_argument(
        "--neuron-beta",
        type=float,
        default=None,
        help="Sharpness of a fallback neuron's gate (default 50).",
    )
    p.add_argument(
        "--bake-subject",
        dest="bake_subjects",
        action="append",
        default=None,
        metavar="SUBJECT",
        help="Only bake facts whose subject is SUBJECT (repeatable). The other "
        "facts still set Δ, but the cube generates trial "
        "answers only for this subject's prompts, and "
        "the whole file is still rescored after each bake try; they are just "
        "never bake targets. Default: bake every fact any cell answered.",
    )
    p.add_argument(
        "--save-dir",
        type=Path,
        default=None,
        help="Where the edited checkpoint is saved. Default "
        "library/weights/edited.",
    )
    p.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Continue a run from its run directory. If the run stopped "
        "before its first bake (while scoring the cube, say), it starts again "
        "in the same folder and reuses every cube cell already saved in "
        "cube_cells/ whose settings, checkpoint, prompts and vectors still "
        "match. If a one-key-at-a-time bake had started, it loads the "
        "original recipient, installs the last kept down_proj, "
        "and tries the next cell that was not kept or unbaked. A fact the "
        "current file already answers is skipped. The cube is "
        "not scored again. Facts, prompts, recipient, echo and recipient layers, "
        "seed, and weight update must match the run.",
    )
    args = p.parse_args(argv)
    if args.skip_loss_pct < 0:
        p.error("--skip-loss-pct must be 0 or more")
    if not args.echo_scale > 0 or not np.isfinite(args.echo_scale):
        p.error("--echo-scale must be a number above 0")
    if args.delta_facts is not None:
        if not args.no_donor:
            p.error("--delta-facts needs --no-donor")
        if not args.delta_facts.is_file():
            p.error(f"--delta-facts {args.delta_facts} not found")
    # Not given: neuron, except that --resume keeps the run's own setting.
    args.fallback_given = args.fallback is not None
    if args.fallback is None:
        args.fallback = DEFAULT_FALLBACK
    # Not given: up, except that --resume keeps the run's own order.
    args.layer_order_given = args.layer_order is not None
    if args.layer_order is None:
        args.layer_order = DEFAULT_LAYER_ORDER
    if args.neuron_threshold is not None and not 0 < args.neuron_threshold < 1:
        p.error("--neuron-threshold must be between 0 and 1")
    if args.neuron_beta is not None and not args.neuron_beta > 0:
        p.error("--neuron-beta must be above 0")
    if args.no_donor:
        args.donor = None
    args.no_donor = args.donor is None
    args.protocol = PROTOCOL
    return args


def configure_hf_cache(cache_dir: Path) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(cache_dir))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(cache_dir / "hub"))
    os.environ.setdefault("TRANSFORMERS_CACHE", str(cache_dir / "transformers"))


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    text = "".join([ch for ch in text if not unicodedata.combining(ch)])
    text = text.lower().strip()
    text = text.replace("’", "'").replace("`", "'")
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"^[\s\"'`]+", "", text)
    return text


def _answer_pool(rows) -> dict[str, list[str]]:
    return answer_judge.relation_pool(rows)


def _judge_hit(
    text: str,
    answer: str,
    *,
    prompt: str = "",
    subject: str = "",
    relation: str = "",
    pool: dict[str, list[str]] | None = None,
) -> bool:
    """Whether the continuation's first answer is the gold one.

    The cube and the bake use this, so an alias counts and a later mention
    of the gold string does not.
    """
    return answer_judge.judge_row(
        {
            "answer": answer,
            "prompt": prompt,
            "subject": subject,
            "relation": relation,
        },
        text,
        pool,
    ).hit


def check_fact_subjects(facts: list[dict]) -> None:
    for fact in facts:
        prompt = fact["prompt"]
        subject = fact["subject"]
        if prompt.rfind(subject) < 0:
            raise ValueError(f"subject {subject!r} not found in prompt {prompt!r}")


def _weight_update_mode(args) -> str:
    """classic when the run never recorded a choice, so an old plan stays put."""
    mode = getattr(args, "weight_update", None)
    if mode in (None, ""):
        return "classic"
    return str(mode)


def _fallback_mode(args) -> str:
    return str(getattr(args, "fallback", None) or "off")


def _fallback_mechanism(args) -> str | None:
    return FALLBACK_MECHANISM.get(_fallback_mode(args))


def edited_save_dir(args) -> Path:
    """Where a stacked bake saves."""
    custom = getattr(args, "save_dir", None)
    if custom:
        return Path(custom)
    return LIBRARY / "weights" / "edited"


def only_subject_pairs(pairs, subjects) -> list:
    """--bake-subject: the cube's trial pairs about those subjects, in order.

    Only those subjects can become bake targets, so the cube need not
    generate the rest. Δ is fitted on every hit either way (no donor)."""
    if not subjects:
        return list(pairs)
    keep = {str(s) for s in subjects}
    return [(query, donor) for query, donor in pairs if str(query.get("subject", "")) in keep]


def only_bake_subjects(by_layer: dict[int, list[dict]], subjects) -> dict[int, list[dict]]:
    """--bake-subject: keep only bake targets about those subjects."""
    if not subjects:
        return by_layer
    keep = {str(s) for s in subjects}
    out = {}
    for layer, targets in by_layer.items():
        kept = [hit for hit in targets if hit.get("subject", "") in keep]
        if kept:
            out[layer] = kept
    return out


def neuron_memory_for(model, create: bool = True):
    """The fallback neurons on this model (made on first use)."""
    memory = _NEURON_MEMORY.get(model)
    if memory is None and create:
        import mlp_neurons

        memory = mlp_neurons.NeuronMemory(model)
        _NEURON_MEMORY[model] = memory
    return memory




def last_subject_index(tokenizer, prompt: str, subject: str) -> int:
    idx = prompt.rfind(subject)
    if idx < 0:
        raise ValueError(f"subject {subject!r} not found in prompt {prompt!r}")
    prefix = prompt[: idx + len(subject)]
    prefix_ids = tokenizer(prefix, add_special_tokens=True)["input_ids"]
    full_ids = tokenizer(prompt, add_special_tokens=True)["input_ids"]
    if full_ids[: len(prefix_ids)] != prefix_ids:
        print(
            f"  [warn] tokenization mismatch for subject {subject!r} in {prompt!r}",
            flush=True,
        )
    return len(prefix_ids) - 1


def _safetensors_holds_float32(path: Path) -> bool | None:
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


def checkpoint_keeps_float32(name: str) -> bool:
    path = Path(name)
    stored = _safetensors_holds_float32(path)
    if stored is not None:
        return stored
    return _config_holds_float32(path)


def _dtype_for_load(name: str, device: str) -> torch.dtype:
    if checkpoint_keeps_float32(name):
        return torch.float32
    if device == "cuda":
        return torch.float16
    return torch.float32


def _module_dtype(model) -> torch.dtype:
    seen = {param.dtype for param in model.parameters()}
    if not seen:
        raise RuntimeError("model has no parameters")
    if torch.float32 in seen or torch.float64 in seen:
        return torch.float32
    if len(seen) == 1:
        return next(iter(seen))
    return torch.float16


def load_model(name: str, device: str, cache_dir: Path):
    dtype = _dtype_for_load(name, device)
    print(f"Loading {name} on {device} ({dtype}) ...", flush=True)
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(
        name, cache_dir=str(cache_dir), trust_remote_code=False
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    kwargs = dict(cache_dir=str(cache_dir), trust_remote_code=False)
    try:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, **kwargs)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype, **kwargs)
    try:
        model.to(device)
    except RuntimeError as exc:
        if dtype != torch.float32 or device == "cpu" or "out of memory" not in str(exc).lower():
            raise
        model.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print("  float32 weights do not fit on GPU; running on CPU", flush=True)
    model.eval()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = True
    print(f"  ready in {time.time() - t0:.1f}s; n_layers={n_layers(model)} hidden={hidden_size(model)}", flush=True)
    return model, tokenizer


def n_layers(model) -> int:
    return int(model.config.num_hidden_layers)


def hidden_size(model) -> int:
    return int(model.config.hidden_size)


def unload_model(model) -> None:
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _written_no_hook_misses(baked: dict) -> list[dict]:
    return [
        row
        for row in baked.get("rows") or []
        if row.get("edited") and not row.get("hit")
    ]


def chunk_spans(n: int, batch_size: int):
    if n <= 0:
        return
    step = n if batch_size is None or batch_size <= 0 else batch_size
    for start in range(0, n, step):
        yield start, min(start + step, n)


def pad_id_of(tokenizer) -> int:
    if tokenizer.pad_token_id is not None:
        return int(tokenizer.pad_token_id)
    return int(tokenizer.eos_token_id)


def collate_prompts(tokenizer, prompts: list[str], device, subjects: list[str] | None = None) -> dict:
    if not prompts:
        raise ValueError("collate_prompts requires at least one prompt")
    encoded = [tokenizer(prompt, add_special_tokens=True)["input_ids"] for prompt in prompts]
    subject_pos = None
    if subjects is not None:
        subject_pos = [
            last_subject_index(tokenizer, prompt, subject) for prompt, subject in zip(prompts, subjects)
        ]
    max_len = max(len(ids) for ids in encoded)
    pad_id = pad_id_of(tokenizer)
    bsz = len(encoded)
    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
    padded_positions: list[int] = []
    for i, ids in enumerate(encoded):
        pad = max_len - len(ids)
        input_ids[i, pad:] = torch.tensor(ids, dtype=torch.long, device=device)
        attention_mask[i, pad:] = 1
        if subject_pos is not None:
            padded_positions.append(pad + subject_pos[i])
    position_ids = attention_mask.cumsum(dim=-1) - 1
    position_ids = position_ids.masked_fill(attention_mask == 0, 0)
    positions = None
    if subject_pos is not None:
        positions = torch.tensor(padded_positions, dtype=torch.long, device=device)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "position_ids": position_ids,
        "positions": positions,
        "prompt_len": max_len,
        "unpadded_positions": subject_pos,
    }


def hook_swap_batch(
    model,
    layer: int,
    positions: torch.Tensor,
    vectors: torch.Tensor,
    prompt_len: int,
):
    block = model.model.layers[layer]

    def hook(module, inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        if hidden.size(1) != prompt_len:
            return output
        hidden = hidden.clone()
        vec = vectors.to(device=hidden.device, dtype=hidden.dtype)
        rows = torch.arange(hidden.size(0), device=hidden.device)
        hidden[rows, positions, :] = vec
        if isinstance(output, tuple):
            return (hidden,) + output[1:]
        return hidden

    return block.register_forward_hook(hook)


def _names_gold_answer(text: str, answer: str, relation: str = "") -> bool:
    """True once text names the gold answer and a character follows it."""
    prepared = answer_judge.prepare(text)
    return any(
        end < len(prepared) for _start, end in answer_judge.find_mentions(prepared, answer, relation)
    )


class _StopAtGoldAnswer(transformers.StoppingCriteria):
    """Stops each row once its continuation names its gold answer."""

    def __init__(self, tokenizer, prompt_len: int, answers: list[tuple[str, str]]):
        self.tokenizer = tokenizer
        self.prompt_len = int(prompt_len)
        self.answers = list(answers)

    def __call__(self, input_ids, scores, **kwargs):
        done = [
            _names_gold_answer(
                self.tokenizer.decode(row[self.prompt_len :], skip_special_tokens=True),
                answer,
                relation,
            )
            for row, (answer, relation) in zip(input_ids, self.answers)
        ]
        return torch.tensor(done, dtype=torch.bool, device=input_ids.device)


def generate_texts(
    model,
    tokenizer,
    prompts: list[str],
    max_new_tokens: int,
    batch_size: int,
    subjects: list[str] | None = None,
    layer: int | None = None,
    vectors: list | None = None,
    layers: list[int] | None = None,
    on_batch=None,
    stop_at_answers: list[tuple[str, str]] | None = None,
) -> list[str]:
    """Greedy continuations of prompts.

    With stop_at_answers ((answer, relation) per prompt), a row stops once
    its text names that gold answer followed by another character, so the
    word is complete. The rest of the 16 tokens is not generated.
    """
    if not prompts:
        return []
    if stop_at_answers is not None and len(stop_at_answers) != len(prompts):
        raise ValueError("stop_at_answers needs one (answer, relation) per prompt")
    write_layers = None
    if vectors is not None:
        if layers is not None:
            write_layers = [int(item) for item in layers]
        elif layer is not None:
            write_layers = [int(layer)]
        if not write_layers or subjects is None:
            raise ValueError("swap generation requires layer and subjects")
    device = next(model.parameters()).device
    texts: list[str] = []
    for start, end in chunk_spans(len(prompts), batch_size):
        chunk_subjects = None if subjects is None else subjects[start:end]
        batch = collate_prompts(tokenizer, prompts[start:end], device, chunk_subjects)
        handles = []
        if vectors is not None:
            vec = torch.as_tensor(np.stack(vectors[start:end]), dtype=torch.float32, device=device)
            for write_layer in write_layers:
                handles.append(
                    hook_swap_batch(
                        model,
                        write_layer,
                        batch["positions"],
                        vec,
                        batch["prompt_len"],
                    )
                )
        stopping = None
        if stop_at_answers is not None:
            stopping = transformers.StoppingCriteriaList(
                [
                    _StopAtGoldAnswer(
                        tokenizer, batch["prompt_len"], stop_at_answers[start:end]
                    )
                ]
            )
        try:
            with torch.inference_mode():
                out = model.generate(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    position_ids=batch["position_ids"],
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=pad_id_of(tokenizer),
                    stopping_criteria=stopping,
                )
        finally:
            for handle in handles:
                handle.remove()
        prompt_len = batch["prompt_len"]
        texts.extend(tokenizer.batch_decode(out[:, prompt_len:], skip_special_tokens=True))
        if on_batch is not None:
            on_batch(end, len(prompts))
    return texts


def extract_for_model(
    model,
    tokenizer,
    facts,
    max_new_tokens: int,
    events: EventSink,
    role: str,
    batch_size: int,
    prior_generations: dict[str, str] | None = None,
    pool: dict[str, list[str]] | None = None,
) -> dict:
    device = next(model.parameters()).device
    layers = n_layers(model)
    prompts = [fact["prompt"] for fact in facts]
    subjects = [fact["subject"] for fact in facts]
    keys_by_fact: list[dict] = []
    unpadded_positions: list[int] = []
    for start, end in chunk_spans(len(facts), batch_size):
        batch = collate_prompts(tokenizer, prompts[start:end], device, subjects[start:end])
        with torch.inference_mode():
            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                position_ids=batch["position_ids"],
                output_hidden_states=True,
                use_cache=False,
            )
        hidden_states = outputs.hidden_states
        cpu_layers = [
            hidden_states[layer + 1].detach().to(dtype=torch.float32, device="cpu").contiguous()
            for layer in range(layers)
        ]
        del outputs, hidden_states
        for local, pos in enumerate(batch["positions"].tolist()):
            keys = {}
            for layer in range(layers):
                keys[str(layer)] = cpu_layers[layer][local, pos, :].numpy().copy()
            keys_by_fact.append(keys)
        unpadded_positions.extend(batch["unpadded_positions"])
        del cpu_layers
    texts: list[str | None] = [None] * len(facts)
    missing = []
    for i, fact in enumerate(facts):
        if prior_generations is not None and fact["prompt"] in prior_generations:
            texts[i] = prior_generations[fact["prompt"]]
        else:
            missing.append(i)
    if missing:
        generated = generate_texts(
            model, tokenizer, [prompts[i] for i in missing], max_new_tokens, batch_size
        )
        for i, text in zip(missing, generated):
            texts[i] = text
    records = []
    n_known = 0
    if pool is None:
        pool = _answer_pool(facts)
    for i, fact in enumerate(facts):
        text = texts[i]
        known = _judge_hit(
            text,
            fact["answer"],
            prompt=fact["prompt"],
            subject=fact["subject"],
            relation=fact.get("relation", ""),
            pool=pool,
        )
        mentioned = known
        n_known += int(known)
        records.append(
            {
                "index": i,
                "relation": fact["relation"],
                "prompt": fact["prompt"],
                "subject": fact["subject"],
                "answer": fact["answer"],
                "position": int(unpadded_positions[i]),
                "generation": text,
                "known": bool(known),
                "mentioned": bool(mentioned),
                "keys": keys_by_fact[i],
            }
        )
        if known:
            flag = "YES "
        else:
            flag = "no  "
        print(
            f"  [{i+1:02d}/{len(facts)}] {flag}  {fact['prompt']} -> {text!r}  (expect {fact['answer']!r})",
            flush=True,
        )
        events.emit(
            "recall",
            role=role,
            index=i,
            n=len(facts),
            prompt=fact["prompt"],
            subject=fact["subject"],
            answer=fact["answer"],
            generation=text,
            known=bool(known),
            mentioned=bool(mentioned),
            known_so_far=n_known,
        )
    print(f"  recall: {n_known}/{len(facts)}", flush=True)
    return {"n_layers": layers, "hidden_size": hidden_size(model), "records": records}


def load_prompt_templates(path: Path) -> list[str]:
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"Could not read prompt library {path}: {exc}") from exc
    if not isinstance(data, list) or not data:
        raise SystemExit(f"Prompt library {path} must be a non-empty JSON list.")
    templates: list[str] = []
    for item in data:
        if isinstance(item, str):
            template = item
        elif isinstance(item, dict) and isinstance(item.get("template"), str):
            template = item["template"]
        else:
            raise SystemExit(f"Prompt library {path} has an entry that is not a template.")
        check_prompt_template(template)
        templates.append(template)
    return templates


_PROMPT_FIELDS = {"answer", "question", "subject"}


def _template_fields(template: str) -> set[str]:
    fields: set[str] = set()
    for _text, name, _spec, _conv in Formatter().parse(template):
        if not name:
            continue
        fields.add(name.split(".")[0].split("[")[0])
    return fields


def _template_uses_subject(template: str) -> bool:
    return "subject" in _template_fields(template)


def check_prompt_template(template: str) -> None:
    try:
        fields = _template_fields(template)
        template.format(answer="answer", question="question", subject="subject")
    except (KeyError, IndexError, ValueError) as exc:
        raise SystemExit(
            "Prompt template can only use {answer}, {question}, and {subject}: "
            f"{template!r} ({exc})"
        ) from exc
    if "answer" not in fields and "subject" not in fields:
        raise SystemExit(
            f"Prompt template must contain {{answer}} or {{subject}}: {template!r}"
        )
    extra = fields - _PROMPT_FIELDS
    if extra:
        names = ", ".join(sorted(extra))
        raise SystemExit(
            "Prompt template can only use {answer}, {question}, and {subject}: "
            f"{template!r} (unknown: {names})"
        )


def fill_prompt_template(template: str, answer: str, question: str, subject: str = "") -> str:
    if _template_uses_subject(template) and not str(subject).strip():
        raise RuntimeError(
            f"Prompt template uses {{subject}} but this fact has no subject: {template!r}"
        )
    return template.format(answer=answer, question=question, subject=subject)


def _echo_cache_key(answer: str, subject: str | None, by_subject: bool) -> str:
    answer_key = normalize_text(answer)
    if not by_subject:
        return answer_key
    return normalize_text(subject or "") + "\x1f" + answer_key


def _echo_map_uses_subject(echo_by_answer) -> bool:
    if not echo_by_answer:
        return False
    row = next(iter(echo_by_answer.values()))
    return bool(isinstance(row, dict) and row.get("by_subject"))


def distinct_echo_rows(records, by_subject: bool = False) -> list[dict]:
    seen: set[str] = set()
    rows: list[dict] = []
    for rec in records:
        subject = str(rec.get("subject") or "")
        key = _echo_cache_key(rec["answer"], subject, by_subject)
        if key in seen:
            continue
        seen.add(key)
        rows.append(
            {
                "answer": rec["answer"],
                "question": str(rec.get("prompt") or ""),
                "subject": subject,
            }
        )
    return rows


def distinct_answers(records) -> list[str]:
    return [row["answer"] for row in distinct_echo_rows(records)]


ECHO_POOLS = ("last", "mean", "first-last")
DEFAULT_ECHO_POOL = "mean"


def _echo_pool(args) -> str:
    return str(getattr(args, "echo_pool", None) or DEFAULT_ECHO_POOL)


def _echo_scale(args) -> float:
    return float(getattr(args, "echo_scale", None) or 1.0)


def fill_prompt_with_answer_span(
    template: str, answer: str, question: str, subject: str = ""
) -> tuple[str, tuple[int, int] | None]:
    """The filled echo prompt and the character span of its last {answer}."""
    prompt = fill_prompt_template(template, answer, question, subject)
    values = {"answer": answer, "question": question, "subject": subject}
    built = ""
    span = None
    try:
        for literal, field, spec, conversion in string.Formatter().parse(template):
            built += literal
            if field is None:
                continue
            if field not in values or spec or conversion:
                return prompt, None
            text = str(values[field])
            if field == "answer" and text:
                span = (len(built), len(built) + len(text))
            built += text
    except ValueError:
        return prompt, None
    if built != prompt:
        return prompt, None
    return prompt, span


def answer_token_indices(tokenizer, prompt: str, span: tuple[int, int] | None) -> list[int] | None:
    """Token indices (in the unpadded prompt) that spell the answer, or None."""
    if span is None:
        return None
    start, end = span
    if end <= start:
        return None
    if getattr(tokenizer, "is_fast", False):
        try:
            enc = tokenizer(prompt, add_special_tokens=True, return_offsets_mapping=True)
        except (NotImplementedError, TypeError, ValueError):
            enc = None
        if enc is not None and enc.get("offset_mapping") is not None:
            found = [
                i
                for i, (tok_start, tok_end) in enumerate(enc["offset_mapping"])
                if tok_end > tok_start and tok_start < end and tok_end > start
            ]
            return found or None
    full = tokenizer(prompt, add_special_tokens=True)["input_ids"]
    head = tokenizer(prompt[:start].rstrip(), add_special_tokens=True)["input_ids"]
    upto = tokenizer(prompt[:end], add_special_tokens=True)["input_ids"]
    if full[: len(head)] != head or full[: len(upto)] != upto or len(upto) <= len(head):
        return None
    return list(range(len(head), len(upto)))


def pooled_token_keys(
    model,
    tokenizer,
    prompts: list[str],
    spans: list[tuple[int, int] | None],
    pool: str,
    batch_size: int,
) -> tuple[list[dict], list[int]]:
    """Per-prompt hidden states at every layer, pooled over the answer tokens.

    Returns the keys and, per prompt, how many tokens were pooled (0 when the
    answer span could not be found and the last prompt token was read).
    """
    if pool not in ECHO_POOLS:
        raise ValueError(f"unknown echo pool {pool!r}")
    if len(spans) != len(prompts):
        raise ValueError("pooled_token_keys needs one answer span per prompt")
    if not prompts:
        return [], []
    device = next(model.parameters()).device
    layers = n_layers(model)
    keys_by_prompt: list[dict] = []
    pooled_counts: list[int] = []
    for start, end in chunk_spans(len(prompts), batch_size):
        chunk = prompts[start:end]
        batch = collate_prompts(tokenizer, chunk, device)
        with torch.inference_mode():
            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                position_ids=batch["position_ids"],
                output_hidden_states=True,
                use_cache=False,
            )
        hidden_states = outputs.hidden_states
        cpu_layers = [
            hidden_states[layer + 1].detach().to(dtype=torch.float32, device="cpu").contiguous()
            for layer in range(layers)
        ]
        lengths = batch["attention_mask"].sum(dim=1).tolist()
        del outputs, hidden_states
        prompt_len = batch["prompt_len"]
        for local, prompt in enumerate(chunk):
            length = int(lengths[local])
            pad = prompt_len - length
            indices = answer_token_indices(tokenizer, prompt, spans[start + local])
            if indices is not None and any(i < 0 or i >= length for i in indices):
                indices = None
            if indices is None:
                picked = [prompt_len - 1]
                pooled_counts.append(0)
            else:
                if pool == "first-last":
                    indices = sorted({indices[0], indices[-1]})
                picked = [pad + i for i in indices]
                pooled_counts.append(len(picked))
            keys = {}
            for layer in range(layers):
                rows = cpu_layers[layer][local, picked, :]
                keys[str(layer)] = rows.mean(dim=0).numpy().copy()
            keys_by_prompt.append(keys)
        del cpu_layers
    return keys_by_prompt, pooled_counts


def scale_echo_answer_part(echo_sets: list[dict], records, scale: float) -> None:
    """Move every echo to mean + scale x (echo - mean), in place.

    The mean is taken over `records`, the facts Δ averages over, so the mean
    echo and therefore Δ stay the same and z* = mean key + scale x (echo -
    mean echo).
    """
    if scale == 1.0 or not records:
        return
    for pack in echo_sets:
        by_answer = pack["by_answer"]
        if not by_answer:
            continue
        layer_names = list(next(iter(by_answer.values()))["keys"])
        for name in layer_names:
            stacked = np.stack(
                [
                    _echo_state(rec["answer"], by_answer, name, rec.get("subject", ""))
                    for rec in records
                ],
                axis=0,
            ).astype(np.float64)
            mean = stacked.mean(axis=0)
            for row in by_answer.values():
                echo = np.asarray(row["keys"][name], dtype=np.float64)
                row["keys"][name] = (mean + scale * (echo - mean)).astype(np.float32)


def last_token_keys(model, tokenizer, prompts: list[str], batch_size: int) -> list[dict]:
    if not prompts:
        return []
    device = next(model.parameters()).device
    layers = n_layers(model)
    keys_by_prompt: list[dict] = []
    for start, end in chunk_spans(len(prompts), batch_size):
        batch = collate_prompts(tokenizer, prompts[start:end], device)
        with torch.inference_mode():
            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                position_ids=batch["position_ids"],
                output_hidden_states=True,
                use_cache=False,
            )
        hidden_states = outputs.hidden_states
        cpu_layers = [
            hidden_states[layer + 1].detach().to(dtype=torch.float32, device="cpu").contiguous()
            for layer in range(layers)
        ]
        del outputs, hidden_states
        last = batch["prompt_len"] - 1
        for local in range(end - start):
            keys = {}
            for layer in range(layers):
                keys[str(layer)] = cpu_layers[layer][local, last, :].numpy().copy()
            keys_by_prompt.append(keys)
        del cpu_layers
    return keys_by_prompt


def extract_echo_keys(
    model,
    tokenizer,
    records: list[dict],
    templates: list[str],
    batch_size: int,
    events: EventSink,
    pool: str = DEFAULT_ECHO_POOL,
) -> list[dict]:
    n_variants = len(templates)
    prompts_by_variant: list[list[str]] = []
    rows_by_variant: list[list[dict]] = []
    flat_prompts: list[str] = []
    flat_spans: list[tuple[int, int] | None] = []
    for variant, template in enumerate(templates):
        by_subject = _template_uses_subject(template)
        rows = distinct_echo_rows(records, by_subject=by_subject)
        rows_by_variant.append(rows)
        filled = [
            fill_prompt_with_answer_span(
                template, row["answer"], row["question"], row["subject"]
            )
            for row in rows
        ]
        prompts = [prompt for prompt, _span in filled]
        prompts_by_variant.append(prompts)
        flat_prompts.extend(prompts)
        flat_spans.extend(span for _prompt, span in filled)
        note = f"  ({len(rows)} subject-answer prompts)" if by_subject else ""
        print(f"  prompt {variant + 1}/{n_variants}: {template}{note}", flush=True)
    if pool == "last":
        key_rows = last_token_keys(model, tokenizer, flat_prompts, batch_size)
    else:
        key_rows, pooled = pooled_token_keys(
            model, tokenizer, flat_prompts, flat_spans, pool, batch_size
        )
        n_fallback = sum(1 for count in pooled if count == 0)
        n_multi = sum(1 for count in pooled if count > 1)
        print(
            f"  echo pool {pool}: {n_multi}/{len(pooled)} echoes read more than one "
            f"answer token; {n_fallback} had no answer span and read the last token",
            flush=True,
        )
    sets: list[dict] = []
    offset = 0
    for variant, template in enumerate(templates):
        rows = rows_by_variant[variant]
        prompts = prompts_by_variant[variant]
        by_subject = _template_uses_subject(template)
        by_norm: dict[str, dict] = {}
        for i, row in enumerate(rows):
            key = _echo_cache_key(row["answer"], row["subject"], by_subject)
            by_norm[key] = {
                "answer": row["answer"],
                "question": row["question"],
                "subject": row["subject"],
                "prompt": prompts[i],
                "template": template,
                "keys": key_rows[offset + i],
                "by_subject": by_subject,
            }
        offset += len(rows)
        sets.append(
            {
                "variant": variant,
                "template": template,
                "by_answer": by_norm,
                "by_subject": by_subject,
            }
        )
        events.emit(
            "echo_prompts",
            attempt=variant + 1,
            n_attempts=n_variants,
            template=template,
            n=len(rows),
        )
    n_answers = len({normalize_text(rec["answer"]) for rec in records})
    print(f"  echo prompts: {n_variants}  answers: {n_answers}", flush=True)
    return sets


CUBE_LAYERS = (5, 7, 9)
ORDINARY_TEXT_TOKENS = 32768
ORDINARY_SEQ_LEN = 128
ORDINARY_BATCH = 4
COV_JITTER = 1e-5
ECHO_DELTA_RTOL = 1e-5
ECHO_DELTA_ATOL = 1e-4


def cube_layers(n: int, role: str, layers=CUBE_LAYERS) -> list[int]:
    missing = [layer for layer in layers if layer < 0 or layer >= n]
    if missing:
        raise SystemExit(f"{role} has {n} layers; cube layers {missing} are out of range.")
    return list(layers)


def fit_procrustes(Z_A: np.ndarray, Z_B: np.ndarray):
    mu_A = Z_A.mean(axis=0)
    mu_B = Z_B.mean(axis=0)
    A = Z_A - mu_A
    B = Z_B - mu_B
    M = B.T @ A
    U, _s, Vt = np.linalg.svd(M, full_matrices=False)
    R = U @ Vt
    denom = np.linalg.norm(A, ord="fro")
    s = float(np.linalg.norm(B, ord="fro") / denom) if denom > 0 else 1.0
    return mu_A.astype(np.float32), mu_B.astype(np.float32), R.astype(np.float32), s


def apply_map(z_A: np.ndarray, mu_A, mu_B, R, s) -> np.ndarray:
    return mu_B + s * (R @ (z_A - mu_A))


def _mapped_donor_keys(record_groups, don_by_idx, donor_layer, mu_A, mu_B, R, s) -> dict[int, np.ndarray]:
    out: dict[int, np.ndarray] = {}
    for records in record_groups:
        for rec in records:
            idx = rec["index"]
            if idx in out:
                continue
            donor_z = don_by_idx[idx]["keys"][str(donor_layer)]
            out[idx] = np.asarray(apply_map(donor_z, mu_A, mu_B, R, s))
    return out


def _own_recipient_keys(record_groups, layer) -> dict[int, np.ndarray]:
    """No-donor target keys: the recipient's own subject key at the write layer.

    With a donor, the Procrustes map is fit on the same facts Δ averages over,
    so mean(mapped donor keys) is exactly the recipient's mean key there and
    Δ = mean(recipient key) − mean(echo). These keys give that same Δ without
    a donor.
    """
    out: dict[int, np.ndarray] = {}
    for records in record_groups:
        for rec in records:
            idx = rec["index"]
            if idx not in out:
                out[idx] = np.asarray(rec["keys"][str(layer)], dtype=np.float32)
    return out


def _echo_state(
    answer: str,
    echo_by_answer,
    echo_layer,
    subject: str | None = None,
) -> np.ndarray:
    by_subject = _echo_map_uses_subject(echo_by_answer)
    key = _echo_cache_key(answer, subject, by_subject)
    try:
        row = echo_by_answer[key]
    except KeyError as exc:
        if by_subject:
            raise KeyError(f"no echo for subject {subject!r} answer {answer!r}") from exc
        raise
    return np.asarray(row["keys"][str(echo_layer)], dtype=np.float32)


def _shifted_vec_getter(echo_by_answer, echo_layer, delta):

    def get_vector(donor_fact, _by=echo_by_answer, _layer=echo_layer, _delta=delta):
        return _echo_plus_delta(
            donor_fact["answer"],
            _by,
            _layer,
            _delta,
            subject=donor_fact.get("subject", ""),
        )

    return get_vector


def _near(a: np.ndarray, b: np.ndarray) -> bool:
    return a.shape == b.shape and bool(np.allclose(a, b, rtol=ECHO_DELTA_RTOL, atol=ECHO_DELTA_ATOL))


# float32 holds about 7 digits, so two float32 vectors that agree up to
# rounding can differ by a few 1e-7 of the largest entry involved. Deep layers
# carry entries in the thousands, where that is more than ECHO_DELTA_ATOL.
SCALED_RTOL = 1e-6


def _near_scaled(a: np.ndarray, b: np.ndarray, *scale_from: np.ndarray) -> bool:
    """Like _near, but the tolerance grows with the largest entry of the
    vectors the two sides were computed from, not with each entry of b."""
    if a.shape != b.shape:
        return False
    scale = max((float(np.max(np.abs(x))) for x in scale_from if np.size(x)), default=0.0)
    return _max_abs(a, b) <= ECHO_DELTA_ATOL + SCALED_RTOL * scale


def _max_abs(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        return float("inf")
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))))


def _better_accuracy(acc, current) -> bool:
    if acc != acc:
        return False
    if current != current:
        return True
    return acc > current


def _echo_plus_delta(
    answer: str,
    echo_by_answer,
    echo_layer: int,
    delta: np.ndarray,
    subject: str | None = None,
) -> np.ndarray:
    echo = _echo_state(answer, echo_by_answer, echo_layer, subject)
    delta = np.asarray(delta, dtype=np.float32)
    z = (echo + delta).astype(np.float32)
    if not _near(z, echo + delta):
        raise RuntimeError(
            f"echo + Δ does not match z* (max abs {_max_abs(z, echo + delta):.3e})"
        )
    return z


def _check_shared_offset(
    echo: np.ndarray,
    mapped: np.ndarray,
    delta: np.ndarray,
    z_star: np.ndarray,
    fact_indices: list[int],
) -> None:
    echo = np.asarray(echo, dtype=np.float32)
    mapped = np.asarray(mapped, dtype=np.float32)
    delta = np.asarray(delta, dtype=np.float32)
    z_star = np.asarray(z_star, dtype=np.float32)
    if echo.ndim != 2 or mapped.shape != echo.shape or z_star.shape != echo.shape:
        raise RuntimeError(
            f"shared-offset shapes echo {echo.shape}, mapped {mapped.shape}, z* {z_star.shape}"
        )
    if delta.shape != echo.shape[1:]:
        raise RuntimeError(f"Δ shape {delta.shape} does not match hidden size {echo.shape[1]}")
    recon = (echo + delta).astype(np.float32)
    if not _near(recon, z_star):
        raise RuntimeError(
            f"echo + Δ does not match z* (max abs {_max_abs(recon, z_star):.3e})"
        )
    mean_z = z_star.astype(np.float64).mean(axis=0)
    mean_mapped = mapped.astype(np.float64).mean(axis=0)
    if not _near_scaled(mean_z, mean_mapped, z_star, mapped):
        raise RuntimeError(
            f"mean(z*) does not match mean(mapped) (max abs {_max_abs(mean_z, mean_mapped):.3e})"
        )
    mean_echo = echo.astype(np.float64).mean(axis=0)
    z_dev = z_star.astype(np.float64) - mean_z
    echo_dev = echo.astype(np.float64) - mean_echo
    if not _near_scaled(z_dev, echo_dev, z_star, echo):
        raise RuntimeError(
            "z* − mean(z*) does not match echo − mean(echo) "
            f"(max abs {_max_abs(z_dev, echo_dev):.3e})"
        )
    for i, fact_index in enumerate(fact_indices):
        at_mean = _near(echo[i], mean_echo) and _near(mapped[i], mean_mapped)
        if at_mean:
            continue
        if _near(z_star[i], mapped[i]):
            raise RuntimeError(
                f"fact {fact_index}: z* equals the mapped donor key, "
                "but this fact is not at the mean"
            )


def mean_donor_echo_delta(
    records, mapped_by_index, echo_by_answer, echo_layer
) -> np.ndarray:
    if not records:
        raise RuntimeError("no facts to average into the donor−echo offset")
    mapped_rows = []
    echo_rows = []
    indices = []
    for rec in records:
        indices.append(rec["index"])
        mapped_rows.append(np.asarray(mapped_by_index[rec["index"]], dtype=np.float32))
        echo_rows.append(
            _echo_state(rec["answer"], echo_by_answer, echo_layer, rec.get("subject", ""))
        )
    mapped = np.stack(mapped_rows, axis=0).astype(np.float32)
    echo = np.stack(echo_rows, axis=0).astype(np.float32)
    delta = (mapped.astype(np.float64) - echo.astype(np.float64)).mean(axis=0).astype(np.float32)
    z_star = (echo + delta).astype(np.float32)
    _check_shared_offset(echo, mapped, delta, z_star, indices)
    return delta


def build_correct_pairs(facts):
    return [(fact, fact) for fact in facts]


def _pairs_to_score(pairs):
    scored = [(query, donor) for query, donor in pairs if not query.get("known")]
    return scored, len(pairs) - len(scored)


def _extend_condition_rows(prompts, subjects, vectors, scored, conditions) -> int:
    start = len(prompts)
    for _label, _condition, get_vector in conditions:
        for query, donor in scored:
            prompts.append(query["prompt"])
            subjects.append(query["subject"])
            vectors.append(get_vector(donor))
    return start


def _generate_condition_texts(
    model,
    tokenizer,
    scored,
    conditions,
    max_new_tokens: int,
    batch_size: int,
    layers: list[int],
) -> list[str]:
    prompts: list[str] = []
    subjects: list[str] = []
    vectors: list = []
    _extend_condition_rows(prompts, subjects, vectors, scored, conditions)
    return _generate_condition_rows(
        model, tokenizer, prompts, subjects, vectors, max_new_tokens, batch_size, layers
    )


def _generate_condition_rows(
    model,
    tokenizer,
    prompts: list[str],
    subjects: list[str],
    vectors: list,
    max_new_tokens: int,
    batch_size: int,
    layers: list[int],
) -> list[str]:
    swap = bool(prompts)
    return generate_texts(
        model,
        tokenizer,
        prompts,
        max_new_tokens,
        batch_size,
        subjects=subjects if swap else None,
        layers=[int(item) for item in layers] if swap else None,
        vectors=vectors if swap else None,
    )


CUBE_CELLS_DIR = "cube_cells"
CUBE_CELL_VERSION = 1
# A resumed run re-extracts the echo keys, so its vectors can differ from the
# crashed attempt's in the last bits on a GPU. Each row is compared through its
# norm and a few fixed projections, within this fraction of the largest norm.
CUBE_PROBE_DIRS = 4
CUBE_PROBE_TOL = 1e-3


def _model_signature(name) -> dict:
    """Name a checkpoint, plus size and mtime of its files when it is a folder.

    Every bake save writes fresh files, so a pass that loads a re-saved
    checkpoint never matches cells scored on the earlier one.
    """
    sig: dict = {"name": str(name)}
    try:
        path = Path(str(name))
        if path.is_dir():
            files = []
            for item in sorted(path.iterdir()):
                if item.is_file() and item.suffix in {".safetensors", ".bin", ".json"}:
                    info = item.stat()
                    files.append([item.name, int(info.st_size), int(info.st_mtime_ns)])
            sig["files"] = files
    except OSError:
        pass
    return sig


def _file_digest_or_none(path) -> str | None:
    try:
        return _sha256_file(Path(path))
    except (RuntimeError, OSError, TypeError):
        return None


def _cube_settings(args) -> dict:
    """The run settings that change which prompts and vectors a cube cell scores."""
    return {
        "facts_sha256": _file_digest_or_none(getattr(args, "facts", None)),
        "prompts_sha256": _file_digest_or_none(getattr(args, "prompts", None)),
        "donor": None if getattr(args, "donor", None) is None else str(args.donor),
        "no_donor": bool(getattr(args, "no_donor", False)),
        "protocol": str(getattr(args, "protocol", "")),
        "seed": int(getattr(args, "seed", 0)),
        "max_test_pairs": getattr(args, "max_test_pairs", None),
        "echo_layers": _selected_echo_layers(args),
        "recipient_layers": _selected_recipient_layers(args),
        "echo_pool": _echo_pool(args),
        "echo_scale": _echo_scale(args),
        "delta_facts_sha256": _file_digest_or_none(getattr(args, "delta_facts", None)),
        # No-donor Δ averages over the recipient's hits (it used its misses).
        "delta_over": "hits" if getattr(args, "no_donor", False) else "train",
    }


def _vector_probe(vectors: list) -> np.ndarray:
    mat = np.stack([np.asarray(v, dtype=np.float64).reshape(-1) for v in vectors])
    dirs = np.random.default_rng(20261206).standard_normal((mat.shape[1], CUBE_PROBE_DIRS))
    dirs /= np.linalg.norm(dirs, axis=0, keepdims=True)
    return np.concatenate([np.linalg.norm(mat, axis=1, keepdims=True), mat @ dirs], axis=1)


class CubeCellStore:
    """Checkpoint each cube cell's swap generations in the run directory.

    A cell's file is named by a hash of everything that decides its texts: the
    run settings, the loaded checkpoint, the pass, the cell's layers, the
    generation settings, and the exact prompts and subjects in order. The file
    also keeps a probe of the swapped vectors. A resumed run reuses a cell only
    when the hash matches and the vectors agree with the probe, so scoring the
    saved texts gives what the crashed attempt would have scored.
    """

    def __init__(self, args, model_label, pass_index: int):
        run_dir = getattr(args, "run_dir", None)
        self.dir = None if run_dir is None else Path(run_dir) / CUBE_CELLS_DIR
        self.reused = 0
        self.written = 0
        # Verdicts saved with the cell that texts() last returned, or None when
        # that cell still has to be judged. _cell_path is the file to add them to.
        self.saved_hits: list[bool] | None = None
        self._cell_path: Path | None = None
        self.base = {
            "version": CUBE_CELL_VERSION,
            "settings": _cube_settings(args),
            "model": _model_signature(model_label),
            "pass_index": int(pass_index),
            "device": str(getattr(args, "device", "")),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        }

    def key(self, cell, layers, prompts, subjects, n_vectors, max_new_tokens, batch_size) -> str:
        header = dict(self.base)
        header.update(
            {
                "cell": [None if item is None else int(item) for item in cell],
                "layers": [int(item) for item in layers],
                "max_new_tokens": int(max_new_tokens),
                "batch_size": int(batch_size),
                "prompts": list(prompts),
                "subjects": list(subjects),
                "n_vectors": int(n_vectors),
            }
        )
        blob = json.dumps(header, sort_keys=True, ensure_ascii=False, default=_json_default)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:32]

    def _load(self, path: Path, key: str, n: int, probe: np.ndarray) -> dict | None:
        if not path.is_file():
            return None
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(saved, dict) or saved.get("key") != key:
            return None
        texts = saved.get("texts")
        if not isinstance(texts, list) or len(texts) != n:
            return None
        if not all(isinstance(text, str) for text in texts):
            return None
        try:
            old = np.asarray(saved.get("probe"), dtype=np.float64)
        except (TypeError, ValueError):
            return None
        if old.shape != probe.shape:
            return None
        scale = float(max(np.max(np.abs(probe[:, 0])), 1e-12))
        if float(np.max(np.abs(old - probe))) > CUBE_PROBE_TOL * scale:
            return None
        return saved

    @staticmethod
    def _saved_verdicts(saved: dict, n: int) -> list[bool] | None:
        """Verdicts stored with a cell, when the same answer judge made them."""
        hits = saved.get("hits")
        if saved.get("judge") != answer_judge.VERSION or not isinstance(hits, list):
            return None
        if len(hits) != n or not all(isinstance(hit, bool) for hit in hits):
            return None
        return hits

    def save_hits(self, results: list[dict]) -> None:
        """Add the verdicts of the cell just judged to its file, so a resume skips judging it."""
        path, self._cell_path = self._cell_path, None
        if path is None or self.saved_hits is not None:
            return
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        hits = [bool(row["hit"]) for result in results for row in result["rows"]]
        if not isinstance(saved, dict) or len(hits) != len(saved.get("texts") or []):
            return
        saved["hits"] = hits
        saved["judge"] = answer_judge.VERSION
        _atomic_write_json(path, saved)

    def texts(
        self,
        cell,
        model,
        tokenizer,
        scored,
        conditions,
        max_new_tokens: int,
        batch_size: int,
        layers: list[int],
    ) -> list[str]:
        prompts: list[str] = []
        subjects: list[str] = []
        vectors: list = []
        _extend_condition_rows(prompts, subjects, vectors, scored, conditions)
        self.saved_hits = None
        self._cell_path = None
        if self.dir is None or not prompts:
            return _generate_condition_rows(
                model, tokenizer, prompts, subjects, vectors, max_new_tokens, batch_size, layers
            )
        key = self.key(cell, layers, prompts, subjects, len(vectors), max_new_tokens, batch_size)
        path = self.dir / f"{key}.json"
        probe = _vector_probe(vectors)
        saved = self._load(path, key, len(prompts), probe)
        self._cell_path = path
        if saved is not None:
            self.reused += 1
            texts = saved["texts"]
            self.saved_hits = self._saved_verdicts(saved, len(texts))
            judged = " and their verdicts" if self.saved_hits is not None else ""
            print(
                f"  reused {len(texts)} generations{judged} from {CUBE_CELLS_DIR}/{path.name}",
                flush=True,
            )
            return texts
        texts = _generate_condition_rows(
            model, tokenizer, prompts, subjects, vectors, max_new_tokens, batch_size, layers
        )
        _atomic_write_json(
            path,
            {
                "key": key,
                "version": CUBE_CELL_VERSION,
                "cell": list(cell),
                "pass_index": self.base["pass_index"],
                "n": len(texts),
                "probe": probe.tolist(),
                "texts": texts,
            },
        )
        self.written += 1
        return texts


def evaluate_conditions(
    scored,
    conditions: list[tuple[str, str, object]],
    texts: list[str],
    layer: int,
    events: EventSink,
    donor_layer: int,
    echo_layer: int,
    n_held: int = 0,
    emit: bool = True,
    pool: dict[str, list[str]] | None = None,
    saved_hits: list[bool] | None = None,
) -> list[dict]:
    """Judge each condition's texts. saved_hits, when given, are the verdicts a
    crashed attempt already made for these same texts: they are used as they
    are, and the per-row lines are not printed again."""
    n = len(scored)
    if len(texts) != len(conditions) * n:
        raise RuntimeError(
            f"cell has {len(texts)} texts for {len(conditions)} conditions × {n} prompts"
        )
    if saved_hits is not None and len(saved_hits) != len(texts):
        saved_hits = None
    if n_held:
        print(f"  not rechecking {n_held} prompts the model already answers", flush=True)
    if pool is None:
        pooled = []
        for query, donor in scored:
            pooled.append(query)
            pooled.append(donor)
        pool = _answer_pool(pooled)
    results = []
    for ci, (label, condition, _get_vector) in enumerate(conditions):
        print(f"  {label}:", flush=True)
        chunk = texts[ci * n : (ci + 1) * n]
        hits = 0
        hits_unknown = 0
        n_unknown = 0
        rows = []
        for i, ((query, donor), text) in enumerate(zip(scored, chunk)):
            if saved_hits is not None:
                hit = bool(saved_hits[ci * n + i])
            else:
                hit = _judge_hit(
                    text,
                    donor["answer"],
                    prompt=query["prompt"],
                    subject=query.get("subject", ""),
                    relation=query.get("relation") or donor.get("relation") or "",
                    pool=pool,
                )
            mentioned = hit
            hits += int(hit)
            recipient_missed_donor = not bool(donor.get("known"))
            n_unknown += int(recipient_missed_donor)
            hits_unknown += int(hit and recipient_missed_donor)
            row = {
                "query": query["prompt"],
                "query_subject": query["subject"],
                "query_answer": query["answer"],
                "query_original": query.get("generation", ""),
                "donor_subject": donor["subject"],
                "donor_answer": donor["answer"],
                "generation": text,
                "hit": bool(hit),
                "mentioned": bool(mentioned),
                "recipient_knew_query_fact": bool(query.get("known")),
                "recipient_knew_donor_fact": bool(donor.get("known")),
            }
            rows.append(row)
            if saved_hits is None:
                mark = "HIT " if hit else "miss"
                print(
                    f"    {mark}  prompt={query['prompt']!r}  gen={text!r}  expect={donor['answer']!r}",
                    flush=True,
                )
            if emit:
                events.emit(
                    "swap",
                    condition=condition,
                    donor_layer=donor_layer,
                    echo_layer=echo_layer,
                    recipient_layer=layer,
                    index=i,
                    n=n,
                    prompt=query["prompt"],
                    query_subject=query["subject"],
                    query_answer=query["answer"],
                    query_original=query.get("generation", ""),
                    donor_subject=donor["subject"],
                    donor_answer=donor["answer"],
                    generation=text,
                    hit=bool(hit),
                    mentioned=bool(mentioned),
                    hits_so_far=hits,
                    recipient_knew_query_fact=bool(query.get("known")),
                    recipient_knew_donor_fact=bool(donor.get("known")),
                )
        if saved_hits is not None:
            print(f"    {hits}/{n} hits (saved verdicts)", flush=True)
        acc = hits / n if n else float("nan")
        results.append(
            {
                "hits": hits,
                "n": n,
                "accuracy": acc,
                "hits_unknown": hits_unknown,
                "n_unknown": n_unknown,
                "rows": rows,
            }
        )
    return results


def keys_matrix(records, layer: int) -> np.ndarray:
    return np.stack([r["keys"][str(layer)] for r in records], axis=0)


def fit_pca_basis(X: np.ndarray, k: int = 2):
    X = np.asarray(X, dtype=np.float64)
    mu = X.mean(axis=0)
    Xc = X - mu
    n_samples, width = Xc.shape
    limit = min(n_samples, width)
    if limit >= 1:
        subspace = min(limit, max(1, int(k)) + 10)
        rng = np.random.default_rng(0)
        draw = rng.standard_normal((width, subspace))
        Q, _r = np.linalg.qr(Xc @ draw, mode="reduced")
        for _ in range(4):
            Q, _r = np.linalg.qr(Xc.T @ Q, mode="reduced")
            Q, _r = np.linalg.qr(Xc @ Q, mode="reduced")
        Xc = Q.T @ Xc
    _u, _s, Vt = np.linalg.svd(Xc, full_matrices=False)
    k = min(k, max(1, Vt.shape[0]))
    return mu.astype(np.float32), Vt[:k].astype(np.float32)


def project_pca(X: np.ndarray, mu, components) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    coords = (X - mu) @ np.asarray(components, dtype=np.float64).T
    if coords.ndim == 1:
        coords = coords[None, :]
    if coords.shape[1] == 1:
        coords = np.column_stack([coords, np.zeros(len(coords))])
    return coords


def capture_subject_hidden(
    model,
    tokenizer,
    prompts: list[str],
    subjects: list[str],
    batch_size: int,
    write_layers: list[int] | None = None,
    vectors: list | None = None,
) -> list[dict[str, np.ndarray]]:
    if not prompts:
        return []
    if vectors is not None and not write_layers:
        raise ValueError("a trial trace needs the recipient layer being written")
    if vectors is not None and len(vectors) != len(prompts):
        raise RuntimeError(f"{len(vectors)} trial vectors for {len(prompts)} prompts")
    device = next(model.parameters()).device
    layers = n_layers(model)
    keys_by_fact: list[dict[str, np.ndarray]] = []
    for start, end in chunk_spans(len(prompts), batch_size):
        batch = collate_prompts(tokenizer, prompts[start:end], device, subjects[start:end])
        handles = []
        if vectors is not None:
            vec = torch.as_tensor(np.stack(vectors[start:end]), dtype=torch.float32, device=device)
            for write_layer in write_layers:
                handles.append(
                    hook_swap_batch(
                        model,
                        int(write_layer),
                        batch["positions"],
                        vec,
                        batch["prompt_len"],
                    )
                )
        try:
            with torch.inference_mode():
                outputs = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    position_ids=batch["position_ids"],
                    output_hidden_states=True,
                    use_cache=False,
                )
        finally:
            for handle in handles:
                handle.remove()
        hidden_states = outputs.hidden_states
        for local, pos in enumerate(batch["positions"].tolist()):
            keys = {}
            for layer in range(layers):
                vec = hidden_states[layer + 1][local, pos, :].detach().to(torch.float32).cpu().numpy()
                keys[str(layer)] = vec
            keys_by_fact.append(keys)
        del outputs, hidden_states
    return keys_by_fact


def project_hidden_traces(rows, keys_by_fact, n_layers: int, mu, comps) -> list[dict]:
    if len(rows) != len(keys_by_fact):
        raise RuntimeError(f"{len(rows)} trace rows and {len(keys_by_fact)} hidden states")
    facts = []
    for row, keys in zip(rows, keys_by_fact):
        layers = []
        for layer in range(n_layers):
            xy = project_pca(np.asarray(keys[str(layer)], dtype=np.float64)[None, :], mu, comps)[0]
            layers.append([float(xy[0]), float(xy[1])])
        fact = {
            "index": None if row.get("index") is None else int(row["index"]),
            "subject": row.get("subject", ""),
            "relation": row.get("relation", ""),
            "prompt": row.get("prompt", ""),
            "layers": layers,
        }
        if row.get("answer"):
            fact["answer"] = row["answer"]
        facts.append(fact)
    return facts


def emit_recipient_trace(
    events: EventSink,
    phase: str,
    rows,
    keys_by_fact,
    n_layers: int,
    mu,
    comps,
    **extra,
) -> None:
    facts = project_hidden_traces(rows, keys_by_fact, n_layers, mu, comps)
    events.emit("recipient_trace", phase=phase, facts=facts, **extra)


def keyspace_for_model(records, n_layers: int) -> tuple[list, np.ndarray, np.ndarray]:
    vecs = [records[i]["keys"][str(layer)] for i in range(len(records)) for layer in range(n_layers)]
    X = np.stack(vecs, axis=0)
    mu, comps = fit_pca_basis(X, 2)
    facts = []
    for rec in records:
        layers = []
        for layer in range(n_layers):
            xy = project_pca(rec["keys"][str(layer)][None, :], mu, comps)[0]
            layers.append([float(xy[0]), float(xy[1])])
        facts.append(
            {
                "index": rec["index"],
                "subject": rec["subject"],
                "relation": rec.get("relation", ""),
                "prompt": rec.get("prompt", ""),
                "known": bool(rec["known"]),
                "layers": layers,
            }
        )
    return facts, mu, comps


def echo_keyspace(echo_sets, n_layers: int) -> list:
    records = []
    extras = []
    for pack in echo_sets:
        for rec in pack["by_answer"].values():
            records.append(
                {
                    "index": len(records),
                    "subject": rec["answer"],
                    "relation": "repeat after me",
                    "known": True,
                    "keys": rec["keys"],
                }
            )
            extras.append(
                {
                    "variant": int(pack["variant"]),
                    "template": pack["template"],
                    "question": rec.get("question", ""),
                    "prompt": rec.get("prompt", ""),
                    "fact_subject": rec.get("subject", ""),
                }
            )
    if not records:
        return []
    facts, _mu, _comp = keyspace_for_model(records, n_layers)
    for fact, extra in zip(facts, extras):
        fact.update(extra)
    return facts


def pca_2d(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    mu = X.mean(axis=0, keepdims=True)
    Xc = X - mu
    _u, _s, Vt = np.linalg.svd(Xc, full_matrices=False)
    k = min(2, Vt.shape[0])
    coords = Xc @ Vt[:k].T
    if k == 1:
        coords = np.column_stack([coords, np.zeros(len(X))])
    return coords


def naive_map_to_recipient(Z_A: np.ndarray, mu_A, mu_B, s) -> np.ndarray:
    d_A = Z_A.shape[1]
    d_B = int(mu_B.shape[0])
    out = []
    for z in Z_A:
        c = s * (z - mu_A)
        if d_A < d_B:
            c = np.pad(c, (0, d_B - d_A))
        elif d_A > d_B:
            c = c[:d_B]
        out.append(mu_B + c)
    return np.stack(out, axis=0)


def pca_event_payload(records, mapped, naive, Z_B, lA, lB) -> dict:
    after = pca_2d(np.vstack([mapped, Z_B]))
    before = pca_2d(np.vstack([naive, Z_B]))
    n = int(mapped.shape[0])
    points = []
    for i, rec in enumerate(records):
        points.append(
            {
                "label": rec["subject"],
                "relation": rec.get("relation", ""),
                "before_donor": [float(before[i, 0]), float(before[i, 1])],
                "before_recipient": [float(before[n + i, 0]), float(before[n + i, 1])],
                "after_donor": [float(after[i, 0]), float(after[i, 1])],
                "after_recipient": [float(after[n + i, 0]), float(after[n + i, 1])],
            }
        )

    def mean_pair_dist(arr, offset):
        d = np.linalg.norm(arr[:n] - arr[n : n + n], axis=1)
        return float(d.mean()) if len(d) else float("nan")

    return {
        "donor_layer": lA,
        "recipient_layer": lB,
        "mean_pair_dist_before": mean_pair_dist(before, n),
        "mean_pair_dist_after": mean_pair_dist(after, n),
        "points": points,
    }


_ORDINARY_WINDOW_CACHE: dict[tuple, list] = {}


def _ordinary_disk_key(tokenizer, max_tokens: int, seq_len: int) -> tuple[str, int, int]:
    return (str(tokenizer.name_or_path), int(max_tokens), int(seq_len))


def _ordinary_windows_path(cache_dir: Path, disk_key: tuple[str, int, int]) -> Path:
    name, max_tokens, seq_len = disk_key
    raw = json.dumps([name, max_tokens, seq_len], ensure_ascii=False, separators=(",", ":"))
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    return cache_dir / "ordinary-windows" / f"{digest}-{max_tokens}x{seq_len}.json"


def _ordinary_windows_match(payload, disk_key: tuple[str, int, int]) -> list[list[int]] | None:
    name, max_tokens, seq_len = disk_key
    if not isinstance(payload, dict):
        return None
    if payload.get("name_or_path") != name:
        return None
    if payload.get("max_tokens") != max_tokens or payload.get("seq_len") != seq_len:
        return None
    windows = payload.get("windows")
    n_win = max_tokens // seq_len
    if not isinstance(windows, list) or len(windows) != n_win:
        return None
    for window in windows:
        if (
            not isinstance(window, list)
            or len(window) != seq_len
            or any(type(token) is not int for token in window)
        ):
            return None
    return windows


def _read_ordinary_windows(path: Path, disk_key: tuple[str, int, int]) -> list[list[int]] | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return _ordinary_windows_match(payload, disk_key)


def _write_ordinary_windows(
    path: Path, disk_key: tuple[str, int, int], windows: list[list[int]]
) -> None:
    name, max_tokens, seq_len = disk_key
    payload = {
        "name_or_path": name,
        "max_tokens": max_tokens,
        "seq_len": seq_len,
        "windows": windows,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    os.replace(tmp, path)


def load_ordinary_windows(tokenizer, cache_dir: Path, max_tokens: int, seq_len: int) -> list[list[int]]:
    disk_key = _ordinary_disk_key(tokenizer, max_tokens, seq_len)
    cached = _ORDINARY_WINDOW_CACHE.get(disk_key)
    if cached is not None:
        print(
            f"  ordinary text: reusing {len(cached)} windows x {seq_len} tokens",
            flush=True,
        )
        return cached
    path = _ordinary_windows_path(cache_dir, disk_key)
    loaded = _read_ordinary_windows(path, disk_key)
    if loaded is not None:
        print(
            f"  ordinary text: read {len(loaded)} cached windows x {seq_len} tokens",
            flush=True,
        )
        _ORDINARY_WINDOW_CACHE[disk_key] = loaded
        return loaded
    if path.is_file():
        print("  ordinary text cache did not match; rebuilding", flush=True)
    from datasets import load_dataset

    print("  loading wikitext-2 for the key covariance ...", flush=True)
    dataset = load_dataset(
        "Salesforce/wikitext",
        "wikitext-2-raw-v1",
        split="train",
        cache_dir=str(cache_dir),
    )
    ids: list[int] = []
    buf: list[str] = []
    buf_chars = 0
    for row in dataset:
        text = row.get("text") or ""
        if not text:
            continue
        buf.append(text)
        buf_chars += len(text)
        if buf_chars >= 12000:
            ids.extend(tokenizer("".join(buf), add_special_tokens=False)["input_ids"])
            buf = []
            buf_chars = 0
    if buf:
        ids.extend(tokenizer("".join(buf), add_special_tokens=False)["input_ids"])
    n_win = max_tokens // seq_len
    if len(ids) < seq_len * n_win:
        raise RuntimeError(
            f"Ordinary text produced {len(ids)} tokens; need {seq_len * n_win} "
            "to estimate the key covariance."
        )
    last = len(ids) - seq_len
    starts = np.linspace(0, last, n_win, dtype=np.int64)
    windows = [ids[int(start) : int(start) + seq_len] for start in starts]
    print(
        f"  ordinary text: {len(windows)} windows x {seq_len} tokens "
        f"from {len(ids)} wikitext tokens",
        flush=True,
    )
    _write_ordinary_windows(path, disk_key, windows)
    _ORDINARY_WINDOW_CACHE[disk_key] = windows
    return windows


def capture_subject_mlp(
    model, tokenizer, prompts: list[str], subjects: list[str], layer: int, batch_size: int
) -> tuple[np.ndarray, np.ndarray]:
    device = next(model.parameters()).device
    block = model.model.layers[layer]
    hs: list[torch.Tensor] = []
    ks: list[torch.Tensor] = []
    for start, end in chunk_spans(len(prompts), batch_size):
        batch = collate_prompts(tokenizer, prompts[start:end], device, subjects[start:end])
        found: dict[str, torch.Tensor] = {}

        def pre_h(module, args, _batch=batch, _found=found):
            hidden = args[0]
            rows = torch.arange(hidden.size(0), device=hidden.device)
            _found["h"] = hidden[rows, _batch["positions"]].detach().to(torch.float32).cpu()

        def pre_k(module, args, _batch=batch, _found=found):
            act = args[0]
            rows = torch.arange(act.size(0), device=act.device)
            _found["k"] = act[rows, _batch["positions"]].detach().to(torch.float32).cpu()

        h_handle = block.post_attention_layernorm.register_forward_pre_hook(pre_h)
        k_handle = block.mlp.down_proj.register_forward_pre_hook(pre_k)
        try:
            with torch.no_grad():
                model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    position_ids=batch["position_ids"],
                    use_cache=False,
                )
        finally:
            h_handle.remove()
            k_handle.remove()
        if "h" not in found or "k" not in found:
            raise RuntimeError(f"layer {layer} did not expose the MLP residual and key")
        hs.append(found["h"])
        ks.append(found["k"])
    return torch.cat(hs, dim=0).numpy(), torch.cat(ks, dim=0).numpy()


def capture_layer_at_subject(
    model, tokenizer, prompts: list[str], subjects: list[str], layer: int, batch_size: int
) -> np.ndarray:
    device = next(model.parameters()).device
    block = model.model.layers[layer]
    chunks: list[torch.Tensor] = []
    for start, end in chunk_spans(len(prompts), batch_size):
        batch = collate_prompts(tokenizer, prompts[start:end], device, subjects[start:end])
        found: dict[str, torch.Tensor] = {}

        def hook(module, inputs, output, _batch=batch, _found=found):
            hidden = output[0] if isinstance(output, tuple) else output
            rows = torch.arange(hidden.size(0), device=hidden.device)
            _found["z"] = hidden[rows, _batch["positions"]].detach().to(torch.float32).cpu()

        handle = block.register_forward_hook(hook)
        try:
            with torch.no_grad():
                model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    position_ids=batch["position_ids"],
                    use_cache=False,
                )
        finally:
            handle.remove()
        chunks.append(found["z"])
    return torch.cat(chunks, dim=0).numpy()


def estimate_key_covariance(model, tokenizer, layer: int, windows: list[list[int]], batch_size: int) -> torch.Tensor:
    device = next(model.parameters()).device
    down = model.model.layers[layer].mlp.down_proj
    state: dict = {"C": None, "n": 0}

    def pre_k(module, args):
        act = args[0].detach()
        flat = act.reshape(-1, act.shape[-1]).to(torch.float32)
        if state["C"] is None:
            state["C"] = torch.zeros(
                flat.shape[-1], flat.shape[-1], dtype=torch.float32, device=flat.device
            )
        state["C"].addmm_(flat.transpose(0, 1).contiguous(), flat)
        state["n"] += int(flat.shape[0])

    handle = down.register_forward_pre_hook(pre_k)
    try:
        n_win = len(windows)
        for start, end in chunk_spans(n_win, batch_size):
            ids = torch.tensor(windows[start:end], dtype=torch.long, device=device)
            attn = torch.ones_like(ids)
            with torch.no_grad():
                model(input_ids=ids, attention_mask=attn, use_cache=False)
            done = state["n"]
            total = n_win * len(windows[0])
            if end == n_win or done == total or (start // batch_size) % 8 == 0:
                print(f"    covariance tokens {done}/{total}", flush=True)
    finally:
        handle.remove()
    if state["C"] is None or state["n"] <= 0:
        raise RuntimeError("key covariance collected no tokens")
    cov = state["C"].to(dtype=torch.float64, device="cpu")
    cov /= state["n"]
    del state["C"]
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"  uncentered covariance from {state['n']} keys, shape {tuple(cov.shape)}", flush=True)
    return cov


def special_prefix_ids(tokenizer) -> list[int]:
    """The tokens the tokenizer puts in front of every prompt (a BOS, or none)."""
    try:
        ids = tokenizer("", add_special_tokens=True)["input_ids"]
    except Exception:
        return []
    return [int(token) for token in ids]


_LAYER_COV: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
# Eigen-decomposed key covariances saved under <cache-dir>/key_cov, keyed by
# a hash of the weights they were read from (embeddings and every layer up
# to the one read), the WikiText windows and the settings. --cov-cache off
# turns it off. Each file holds float64 eigenvectors (about 0.5 GB for an
# 8192-wide MLP); the newest COV_DISK_KEEP files are kept.
COV_DISK_VERSION = 1
COV_DISK_KEEP = 24
COV_CACHE_MODES = ("on", "off")
_COV_DISK = {"on": True}


def _layer_cov_entry(model) -> dict:
    dtype = _module_dtype(model)
    device = next(model.parameters()).device
    identity = (str(dtype), str(device))
    entry = _LAYER_COV.get(model)
    if entry is None or entry["identity"] != identity:
        entry = {"identity": identity, "by_layer": {}}
        _LAYER_COV[model] = entry
    return entry


def _cov_cache_key(layer: int) -> int:
    return int(layer)


def _passive_library_hook(fn) -> bool:
    """transformers' own output-capturing hooks. Recent versions put one on every
    decoder layer and attention module the first time a forward asks for hidden
    states or attentions, and leave it there; it records outputs only while such
    a forward runs and never changes them."""
    return str(getattr(fn, "__module__", "") or "").startswith("transformers.")


def _module_hook_ids(module) -> set[int]:
    """Ids of the forward hooks on module that can change its output."""
    ids: set[int] = set()
    for name in ("_forward_hooks", "_forward_pre_hooks"):
        hooks = getattr(module, name, {}) or {}
        ids.update(hid for hid, fn in hooks.items() if not _passive_library_hook(fn))
    return ids


def _model_has_hooked_memory(model) -> bool:
    """True while any forward hook (neurons, slots, swaps) sits on the model."""
    return any(_module_hook_ids(module) for module in model.model.modules())


def _hooked_module_names(model) -> list[str]:
    return [name or "model" for name, module in model.model.named_modules() if _module_hook_ids(module)]


def _tensor_bytes(t: torch.Tensor) -> bytes:
    flat = t.detach().contiguous().reshape(-1)
    return flat.view(torch.uint8).cpu().numpy().tobytes()


def _cov_disk_digests(model, layers, windows) -> dict[int, str]:
    """One hex digest per layer for the disk cache; empty when it must not be used."""
    if not _COV_DISK["on"]:
        return {}
    hooked = _hooked_module_names(model)
    if hooked:
        print(
            "  key covariance disk cache skipped: forward hooks on "
            + ", ".join(hooked[:6]) + (" ..." if len(hooked) > 6 else ""),
            flush=True,
        )
        return {}
    wanted = sorted({int(layer) for layer in layers})
    if not wanted:
        return {}
    dtype = _module_dtype(model)
    device = next(model.parameters()).device
    head = hashlib.sha256()
    head.update(json.dumps({
        "version": COV_DISK_VERSION,
        "dtype": str(dtype),
        "device": device.type,
        # Prompt starts were removed; these two stay so files saved before
        # then still match.
        "start_weight": 0.0,
        "tokens": ORDINARY_TEXT_TOKENS,
        "seq_len": ORDINARY_SEQ_LEN,
        "batch": ORDINARY_BATCH,
        "start_len": 8,
        "jitter": COV_JITTER,
        "torch": torch.__version__,
        "config": model.config.to_dict() if hasattr(model.config, "to_dict") else str(model.config),
    }, sort_keys=True, default=str).encode("utf-8"))
    head.update(np.asarray(windows, dtype=np.int64).tobytes())
    for name, param in sorted(model.model.embed_tokens.named_parameters()):
        head.update(name.encode("utf-8"))
        head.update(_tensor_bytes(param))
    out: dict[int, str] = {}
    for index in range(wanted[-1] + 1):
        for name, param in sorted(model.model.layers[index].named_parameters()):
            head.update(f"{index}.{name}".encode("utf-8"))
            head.update(_tensor_bytes(param))
        if index in wanted:
            mark = head.copy()
            mark.update(f"layer {index}".encode("utf-8"))
            out[index] = mark.hexdigest()
    return out


def _cov_disk_path(cache_dir: Path, digest: str) -> Path:
    return Path(cache_dir) / "key_cov" / f"{digest[:40]}.pt"


def _cov_disk_load(cache_dir: Path, digest: str | None):
    if not digest:
        return None
    path = _cov_disk_path(cache_dir, digest)
    if not path.is_file():
        return None
    try:
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved.get("digest") != digest:
            return None
        found = ((saved["evals"], saved["evecs"]), int(saved["n_tokens"]))
        os.utime(path, None)
        return found
    except Exception as exc:  # a broken file is recomputed
        print(f"  key covariance cache unreadable ({exc}); recomputing", flush=True)
        return None


def _cov_disk_save(cache_dir: Path, digest: str | None, found) -> None:
    if not digest:
        return
    path = _cov_disk_path(cache_dir, digest)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        (evals, evecs), n_tokens = found
        tmp = path.with_name(path.name + ".tmp")
        torch.save({"digest": digest, "evals": evals, "evecs": evecs, "n_tokens": int(n_tokens)}, tmp)
        tmp.replace(path)
        files = sorted(path.parent.glob("*.pt"), key=lambda item: item.stat().st_mtime, reverse=True)
        for old in files[COV_DISK_KEEP:]:
            old.unlink(missing_ok=True)
    except Exception as exc:  # the cache is only a speedup
        print(f"  key covariance cache not saved ({exc})", flush=True)


def _finish_layer_covariance(cov: torch.Tensor, n_tokens: int, layer: int):
    C = 0.5 * (cov + cov.T)
    del cov
    scale = torch.trace(C) / C.shape[0]
    if not torch.isfinite(scale) or float(scale) <= 0:
        raise RuntimeError("key covariance is not a usable second moment")
    evals, evecs = torch.linalg.eigh(C)
    del C
    evals = evals.clamp_min(COV_JITTER * scale).contiguous()
    evecs = evecs.contiguous()
    print(
        f"  eigendecomposition of the L{layer} key covariance ({n_tokens} tokens)",
        flush=True,
    )
    return ((evals, evecs), n_tokens)


def layer_key_covariance(
    model, tokenizer, layer: int, cache_dir: Path
) -> tuple[tuple[torch.Tensor, torch.Tensor], int]:
    by_layer = _layer_cov_entry(model)["by_layer"]
    layer = int(layer)
    cache_key = _cov_cache_key(layer)
    found = by_layer.get(cache_key)
    if found is None:
        windows = load_ordinary_windows(tokenizer, cache_dir, ORDINARY_TEXT_TOKENS, ORDINARY_SEQ_LEN)
        digest = _cov_disk_digests(model, [layer], windows).get(layer)
        found = _cov_disk_load(cache_dir, digest)
        if found is not None:
            print(f"  L{layer} key covariance from the disk cache", flush=True)
            by_layer[cache_key] = found
            return found
        cov = estimate_key_covariance(model, tokenizer, layer, windows, ORDINARY_BATCH)
        n_tokens = len(windows) * ORDINARY_SEQ_LEN
        found = _finish_layer_covariance(cov, n_tokens, layer)
        del cov
        by_layer[cache_key] = found
        _cov_disk_save(cache_dir, digest, found)
    return found


def _covariance_group_size(model, n_layers: int, copies: int) -> int:
    """How many layers' float32 accumulators fit on the device at once."""
    device = next(model.parameters()).device
    if device.type != "cuda" or not torch.cuda.is_available():
        return max(1, n_layers)
    width = int(model.model.layers[0].mlp.down_proj.in_features)
    per = width * width * 4 * max(1, copies)
    free, _total = torch.cuda.mem_get_info(device)
    return max(1, min(n_layers, int((free - 1.5e9) // per)))


def estimate_key_covariances(
    model, tokenizer, layers: list[int], windows: list[list[int]], batch_size: int
) -> dict[int, torch.Tensor]:
    """Uncentered down_proj key covariance at several layers from one pass.

    The same sums as estimate_key_covariance, one per layer, with the forward
    stopped after the highest layer. Returns float32 sums on the device and
    keeps them there; _covariance_from_sum turns one into the float64 average.
    """
    layers = sorted({int(layer) for layer in layers})
    device = next(model.parameters()).device
    top = layers[-1]
    states: dict[int, dict] = {layer: {"C": None, "n": 0} for layer in layers}
    handles = []

    def make_hook(layer):
        state = states[layer]

        def pre_k(module, args):
            act = args[0].detach()
            flat = act.reshape(-1, act.shape[-1]).to(torch.float32)
            if state["C"] is None:
                state["C"] = torch.zeros(
                    flat.shape[-1], flat.shape[-1], dtype=torch.float32, device=flat.device
                )
            state["C"].addmm_(flat.transpose(0, 1).contiguous(), flat)
            state["n"] += int(flat.shape[0])
            if layer == top:
                raise _StopAtLayer

        return pre_k

    for layer in layers:
        handles.append(model.model.layers[layer].mlp.down_proj.register_forward_pre_hook(make_hook(layer)))
    try:
        n_win = len(windows)
        total = n_win * len(windows[0])
        names = ", ".join(f"L{layer}" for layer in layers)
        for start, end in chunk_spans(n_win, batch_size):
            ids = torch.tensor(windows[start:end], dtype=torch.long, device=device)
            attn = torch.ones_like(ids)
            try:
                with torch.no_grad():
                    model(input_ids=ids, attention_mask=attn, use_cache=False)
            except _StopAtLayer:
                pass
            done = states[top]["n"]
            if end == n_win or done == total or (start // batch_size) % 8 == 0:
                print(f"    covariance tokens {done}/{total} ({names})", flush=True)
    finally:
        for handle in handles:
            handle.remove()
    for layer in layers:
        if states[layer]["C"] is None or states[layer]["n"] <= 0:
            raise RuntimeError(f"key covariance collected no tokens at L{layer}")
    return {layer: states[layer] for layer in layers}


def _covariance_from_sum(state: dict) -> torch.Tensor:
    cov = state["C"].to(dtype=torch.float64, device="cpu")
    cov /= state["n"]
    n = state["n"]
    state["C"] = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"  uncentered covariance from {n} keys, shape {tuple(cov.shape)}", flush=True)
    return cov


def ensure_key_covariances(model, tokenizer, layers, cache_dir: Path) -> None:
    """Fill layer_key_covariance's cache for every layer at once.

    Only for layers that would be computed now anyway, from the weights now
    installed: each layer comes from the disk cache when it holds those
    weights, and the rest are read together, as many layers per WikiText
    pass as fit on the device, each pass stopped after its highest layer.
    The numbers match layer_key_covariance's one-layer reads.
    """
    by_layer = _layer_cov_entry(model)["by_layer"]
    missing = sorted({int(layer) for layer in layers if _cov_cache_key(layer) not in by_layer})
    if not missing:
        return
    windows = load_ordinary_windows(tokenizer, cache_dir, ORDINARY_TEXT_TOKENS, ORDINARY_SEQ_LEN)
    digests = _cov_disk_digests(model, missing, windows)
    todo = []
    for layer in missing:
        found = _cov_disk_load(cache_dir, digests.get(layer))
        if found is None:
            todo.append(layer)
            continue
        print(f"  L{layer} key covariance from the disk cache", flush=True)
        by_layer[_cov_cache_key(layer)] = found
    if not todo:
        return
    group = _covariance_group_size(model, len(todo), 1)
    for first in range(0, len(todo), group):
        part = todo[first : first + group]
        sums = estimate_key_covariances(model, tokenizer, part, windows, ORDINARY_BATCH)
        for layer in part:
            cov = _covariance_from_sum(sums[layer])
            n_tokens = len(windows) * ORDINARY_SEQ_LEN
            found = _finish_layer_covariance(cov, n_tokens, layer)
            del cov
            by_layer[_cov_cache_key(layer)] = found
            _cov_disk_save(cache_dir, digests.get(layer), found)
        del sums


def _lower_layers_stamp(model, layer: int, neurons=None) -> tuple | None:
    """What a layer's MLP input depends on that a bake can change.

    A bake edits only down_proj weights and adds MLP neurons, so the input
    at `layer` is fixed by the down_proj weights and neurons below it. The
    stamp holds float64 sums of each of those, so a read cached under one
    stamp is reused only while nothing below the layer changed. Pass the
    model's NeuronMemory as neurons when calling from another module. None
    (do not cache) while any other forward hook sits below the layer.
    """
    if neurons is None:
        neurons = _NEURON_MEMORY.get(model)
    allowed = (
        {handle.id for handle in neurons._hooks.values()} if neurons is not None else set()
    )
    lower = [model.model.embed_tokens] + [model.model.layers[i] for i in range(int(layer))]
    for block in lower:
        for module in block.modules():
            if _module_hook_ids(module) - allowed:
                return None
    parts: list = []
    for index in range(int(layer)):
        weight = model.model.layers[index].mlp.down_proj.weight.detach().to(torch.float64)
        ramp = torch.arange(1, weight.shape[1] + 1, dtype=torch.float64, device=weight.device)
        parts.append((
            float(weight.sum()),
            float((weight * weight).sum()),
            float((weight.sum(dim=0) * ramp).sum()),
        ))
        del weight, ramp
    if neurons is not None:
        for index in sorted(neurons.neurons):
            if index >= int(layer):
                continue
            for item in neurons.neurons[index]:
                parts.append((
                    index,
                    float(item["gate"].double().sum()),
                    float(item["up"].double().sum()),
                    float(item["down"].double().sum()),
                    float((item["down"].double() ** 2).sum()),
                ))
    return tuple(parts)


_FIRST_KEYS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def first_token_keys(
    model, tokenizer, prompts: list[str], layer: int, batch_size: int
) -> tuple[list[int], np.ndarray]:
    """The down_proj key at the first real token of each distinct first token.

    That key depends only on the special tokens and that one token, so one
    short sequence per distinct first token covers every prompt.
    """
    prefix = special_prefix_ids(tokenizer)
    firsts: list[int] = []
    seen: set[int] = set()
    for prompt in prompts:
        ids = tokenizer(prompt, add_special_tokens=True)["input_ids"]
        if len(ids) <= len(prefix):
            continue
        token = int(ids[len(prefix)])
        if token not in seen:
            seen.add(token)
            firsts.append(token)
    if not firsts:
        return [], np.zeros((0, 0), dtype=np.float32)
    # The same tokens at the same layer give the same keys while nothing
    # below the layer changed (_lower_layers_stamp).
    stamp = _lower_layers_stamp(model, layer)
    cache_key = (int(layer), tuple(prefix), tuple(firsts), int(batch_size))
    held = _FIRST_KEYS.setdefault(model, {})
    if stamp is not None and cache_key in held and held[cache_key][0] == stamp:
        return list(firsts), held[cache_key][1].copy()
    device = next(model.parameters()).device
    down = model.model.layers[layer].mlp.down_proj
    chunks: list[torch.Tensor] = []
    for start, end in chunk_spans(len(firsts), max(1, batch_size)):
        ids = torch.tensor([prefix + [token] for token in firsts[start:end]], dtype=torch.long, device=device)
        found: dict[str, torch.Tensor] = {}

        def pre_k(module, args, _found=found):
            _found["k"] = args[0][:, -1].detach().to(torch.float32).cpu()
            raise _StopAtLayer

        handle = down.register_forward_pre_hook(pre_k)
        try:
            with torch.no_grad():
                model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
        except _StopAtLayer:
            pass
        finally:
            handle.remove()
        chunks.append(found["k"])
    keys = torch.cat(chunks, dim=0).numpy()
    if stamp is not None:
        held[cache_key] = (stamp, keys.copy())
    return firsts, keys


def start_spill(
    delta: torch.Tensor,
    own_keys: np.ndarray,
    other_keys: np.ndarray,
) -> dict | None:
    """How far a weight change moves other prompts' first-token keys, per unit of its own push.

    own_keys are the written subject keys; other_keys the first-token keys of
    prompts that start with a different token. Returns the median, 90th
    percentile and how many reach START_SPILL_CUTOFF.
    """
    if other_keys is None or len(other_keys) == 0 or own_keys is None or len(own_keys) == 0:
        return None
    D = torch.as_tensor(delta, dtype=torch.float64).cpu()
    own = torch.as_tensor(np.asarray(own_keys, dtype=np.float64))
    other = torch.as_tensor(np.asarray(other_keys, dtype=np.float64))
    own_push = float((own @ D.T).norm(dim=1).mean())
    if not np.isfinite(own_push) or own_push <= 0.0:
        return None
    ratios = ((other @ D.T).norm(dim=1) / own_push).numpy()
    return {
        "median": float(np.median(ratios)),
        "p90": float(np.percentile(ratios, 90)),
        "over_cutoff": int((ratios >= START_SPILL_CUTOFF).sum()),
        "n": int(len(ratios)),
    }


def predicted_block_output(h: np.ndarray, k: np.ndarray, new_weight, bias) -> np.ndarray:
    """h + new_W k (+ bias) in float64: the block output the solve gives key k."""
    W = torch.as_tensor(new_weight, dtype=torch.float64).cpu().numpy()
    out = h.astype(np.float64) + k.astype(np.float64) @ W.T
    if bias is not None:
        out = out + bias.detach().to(torch.float64).cpu().numpy()
    return out.astype(np.float32)


def memit_least_squares(
    weight, bias, keys, values, eigenpair, factors_out: dict | None = None
) -> tuple[torch.Tensor, float, list[int]]:
    W = weight.detach().to(dtype=torch.float64, device="cpu").contiguous()
    K = torch.as_tensor(keys, dtype=torch.float64, device="cpu").T.contiguous()
    V = torch.as_tensor(values, dtype=torch.float64, device="cpu").T.contiguous()
    evals, evecs = eigenpair
    coeffs = evecs.T @ K
    whitened = coeffs / evals.sqrt().unsqueeze(1)
    kept, dropped = _independent_key_columns(whitened)
    if not kept:
        raise RuntimeError("no usable subject keys")
    index = torch.tensor(kept, dtype=torch.long)
    K = K[:, index]
    V = V[:, index]
    target = V
    if bias is not None:
        target = V - bias.detach().to(dtype=torch.float64, device="cpu").unsqueeze(1)
    residual = target - W @ K
    coeffs = coeffs[:, index]
    inv_k = evecs @ (coeffs / evals.unsqueeze(1))
    gram = K.T @ inv_k
    gram = 0.5 * (gram + gram.T)
    gram_scale = torch.trace(gram) / gram.shape[0]
    gram = gram + (1e-8 * gram_scale) * torch.eye(gram.shape[0], dtype=gram.dtype)
    solved = torch.linalg.solve(gram, inv_k.T)
    delta = residual @ solved
    new_W = W + delta
    if factors_out is not None:
        import edit_log

        u, v = edit_log.compact_factors(residual, solved)
        factors_out.update(u=u, v=v, alpha=1.0)
    got = new_W @ K
    if bias is not None:
        got = got + bias.detach().to(dtype=torch.float64, device="cpu").unsqueeze(1)
    rel = float(torch.linalg.norm(got - V) / torch.linalg.norm(V))
    if not torch.isfinite(new_W).all() or rel > 1e-4:
        raise RuntimeError(f"MEMIT update failed to map keys to v (relative error {rel:.3e}).")
    return new_W, rel, dropped


def preserved_eigenvalues(evals: torch.Tensor) -> torch.Tensor:
    """A copy of the covariance eigenvalues, floored for the preserved update.

    The cached pair used by the classic solve is left as it was.
    """
    values = evals.detach().to(dtype=torch.float64, device="cpu").clone()
    floor = PRESERVED_COVARIANCE_FLOOR * float(values.mean())
    return values.clamp_min(floor)


def preserved_weight_update(
    weight, keys, residuals, ridges, eigenpair
) -> tuple[torch.Tensor, dict]:
    """Δ = R (diag(λ kᵀ C⁻¹ k) + Kᵀ C⁻¹ K)⁻¹ Kᵀ C⁻¹.

    keys is (n, d_in), residuals is (n, d_out), ridges is (n,). Kept columns
    are never dropped. The keys are not required to land on the residual.
    """
    W = weight.detach().to(dtype=torch.float64, device="cpu")
    K = torch.as_tensor(np.asarray(keys, dtype=np.float64), dtype=torch.float64)
    R = torch.as_tensor(np.asarray(residuals, dtype=np.float64), dtype=torch.float64)
    ridge = torch.as_tensor(np.asarray(ridges, dtype=np.float64), dtype=torch.float64).reshape(-1)
    if K.ndim != 2 or R.ndim != 2 or K.shape[0] != R.shape[0] or K.shape[0] != ridge.shape[0]:
        raise RuntimeError(
            f"preserved update shapes keys {tuple(K.shape)}, "
            f"residuals {tuple(R.shape)}, ridges {tuple(ridge.shape)}"
        )
    if K.shape[0] == 0:
        raise RuntimeError("preserved update needs a subject key")
    evals, evecs = eigenpair
    evals = preserved_eigenvalues(evals)
    evecs = evecs.detach().to(dtype=torch.float64, device="cpu")
    if evecs.shape[0] != K.shape[1] or evecs.shape[1] != K.shape[1]:
        raise RuntimeError(
            f"preserved update key width {K.shape[1]} does not match covariance {tuple(evecs.shape)}"
        )
    K_cols = K.T.contiguous()
    R_cols = R.T.contiguous()
    coeffs = evecs.T @ K_cols
    inv_k = evecs @ (coeffs / evals.unsqueeze(1))
    energy = (K_cols * inv_k).sum(dim=0)
    gram = K_cols.T @ inv_k
    gram = 0.5 * (gram + gram.T)
    gram = gram + torch.diag(ridge * energy.clamp_min(1e-12))
    try:
        solved = torch.linalg.solve(gram, inv_k.T)
    except RuntimeError as exc:
        raise RuntimeError(f"preserved update could not solve the key gram ({exc})") from exc
    delta = R_cols @ solved
    if not torch.isfinite(delta).all() or tuple(delta.shape) != tuple(W.shape):
        raise RuntimeError(
            f"preserved update shape {tuple(delta.shape)} is not a finite {tuple(W.shape)} change"
        )
    import edit_log

    u, v = edit_log.compact_factors(R_cols, solved)
    return delta, {"achieved": (delta @ K_cols).T, "u": u, "v": v}


def _max_key_movement(delta: torch.Tensor, keys) -> float:
    if keys is None or len(keys) == 0:
        return 0.0
    K = torch.as_tensor(np.asarray(keys, dtype=np.float64), dtype=torch.float64)
    moved = (delta @ K.T).norm(dim=0)
    value = float(moved.max())
    if not np.isfinite(value):
        return float("inf")
    return value


def _bare_residual_rel(delta: torch.Tensor, alpha: float, bare_k, bare_r) -> float:
    K = torch.as_tensor(np.asarray(bare_k, dtype=np.float64), dtype=torch.float64)
    R = torch.as_tensor(np.asarray(bare_r, dtype=np.float64), dtype=torch.float64)
    achieved = (float(alpha) * delta @ K.T).T
    denom = float(torch.linalg.norm(R))
    if denom == 0.0:
        return 0.0
    return float(torch.linalg.norm(achieved - R) / denom)


KEY_NEW_DIRECTION = 1e-3


def _independent_key_columns(whitened: torch.Tensor) -> tuple[list[int], list[int]]:
    kept: list[int] = []
    dropped: list[int] = []
    basis: list[torch.Tensor] = []
    for i in range(whitened.shape[1]):
        vector = whitened[:, i]
        length = float(torch.linalg.vector_norm(vector))
        if length < 1e-12:
            dropped.append(i)
            continue
        residual = vector
        for direction in basis:
            residual = residual - torch.dot(direction, residual) * direction
        if float(torch.linalg.vector_norm(residual)) / length < KEY_NEW_DIRECTION:
            dropped.append(i)
            continue
        basis.append(residual / torch.linalg.vector_norm(residual))
        kept.append(i)
    return kept, dropped


def _subject_output_error(z_hat: np.ndarray, z_star: np.ndarray) -> float:
    err = np.linalg.norm(z_hat - z_star, axis=1).mean()
    denom = np.linalg.norm(z_star, axis=1).mean()
    return float(err / denom) if denom else float("inf")


def install_down_proj(model, layer: int, new_weight: torch.Tensor) -> str:
    linear = model.model.layers[layer].mlp.down_proj
    stored = new_weight.to(dtype=linear.weight.dtype)
    if linear.weight.dtype.is_floating_point and (
        not torch.isfinite(stored).all()
        or float(stored.abs().max()) > float(torch.finfo(linear.weight.dtype).max) * 0.9
    ):
        raise RuntimeError(
            f"edited down_proj does not fit in {linear.weight.dtype} "
            f"(max abs {float(new_weight.abs().max()):.4g})"
        )
    with torch.no_grad():
        linear.weight.copy_(stored.to(device=linear.weight.device))
    return str(linear.weight.dtype).replace("torch.", "")


def move_model_for_dtype(model, dtype, prefer_device: torch.device) -> torch.device:
    model.to(device="cpu")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    model.to(dtype=dtype)
    if prefer_device.type == "cpu":
        return prefer_device
    try:
        model.to(device=prefer_device)
        return prefer_device
    except RuntimeError as exc:
        if "out of memory" not in str(exc).lower():
            raise
        model.to(device="cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print("  float32 weights do not fit on GPU; scoring on CPU", flush=True)
        return torch.device("cpu")


def _echo_delta_hit(
    scored_row: dict,
    donor_layer: int,
    echo_layer: int,
    recipient_layer: int,
    pack: dict,
    delta: np.ndarray,
    accuracy: float,
) -> dict:
    return {
        "prompt": scored_row["query"],
        "answer": scored_row["donor_answer"],
        "donor_layer": donor_layer,
        "echo_layer": echo_layer,
        "recipient_layer": recipient_layer,
        "variant": pack["variant"],
        "template": pack["template"],
        "accuracy": accuracy,
        "delta": np.array(delta, dtype=np.float32, copy=True),
        "by_answer": pack["by_answer"],
        "subject": scored_row.get("donor_subject", ""),
    }


def _layer_or_none(layer):
    return None if layer is None else int(layer)


def _donor_bit(layer, prefix: str = "donor L", sep: str = " · ") -> str:
    """Text for a donor layer, or nothing in a no-donor run."""
    if layer is None:
        return ""
    return f"{prefix}{layer}{sep}"


def _cell_identity(hit: dict) -> tuple:
    return (
        _layer_or_none(hit["donor_layer"]),
        int(hit["echo_layer"]),
        int(hit["recipient_layer"]),
        int(hit["variant"]),
    )


def _cell_phrase(hit: dict) -> str:
    return (
        f"{_donor_bit(hit['donor_layer'])}"
        f"echo L{int(hit['echo_layer'])} · "
        f"recipient L{int(hit['recipient_layer'])} · "
        f"prompt {int(hit['variant']) + 1}: {hit['template']}"
    )


def _layer_order(args) -> str:
    """up when the run never recorded a choice (every bake before it was up)."""
    return str(getattr(args, "layer_order", None) or DEFAULT_LAYER_ORDER)


def _hit_rank_key(hit: dict, down: bool = False) -> tuple:
    """Bake try order for one fact: lowest recipient layer first (highest
    with down), then the cell's cube accuracy, then lower echo layer, prompt
    and donor layer."""
    layer = int(hit["recipient_layer"])
    return (
        -layer if down else layer,
        -float(hit["accuracy"]),
        int(hit["echo_layer"]),
        int(hit["variant"]),
        -1 if hit["donor_layer"] is None else int(hit["donor_layer"]),
    )


def _ordered_fact_attempts(winning: dict, hits: list[dict], down: bool = False) -> list[dict]:
    """Every cell and prompt that hit this fact, the winning one included,
    lowest recipient layer first (highest first with down).

    The sort is stable and the winning cell goes in first, so it leads any
    exact tie.
    """
    prompt = winning["prompt"]
    seen = {_cell_identity(winning)}
    cells: list[dict] = [winning]
    for hit in hits:
        if hit["prompt"] != prompt:
            continue
        key = _cell_identity(hit)
        if key in seen:
            continue
        seen.add(key)
        cells.append(hit)
    cells.sort(key=lambda hit: _hit_rank_key(hit, down))
    return cells


def _best_cell_facts(best: dict) -> dict[int, list[dict]]:
    hits = []
    for row in best.get("echo_delta_rows") or []:
        if not row.get("hit"):
            continue
        hits.append(
            {
                "prompt": row["query"],
                "answer": row["donor_answer"],
                "donor_layer": best["donor_layer"],
                "echo_layer": best["echo_layer"],
                "recipient_layer": best["recipient_layer"],
                "variant": best["echo_delta_variant"],
                "template": best["echo_delta_template"],
                "accuracy": best["echo_delta_accuracy"],
                "delta": np.array(best["delta"], dtype=np.float32, copy=True),
                "by_answer": best["echo_by_answer"],
                "subject": row.get("donor_subject", ""),
            }
        )
    if not hits:
        return {}
    return {int(best["recipient_layer"]): hits}


def _all_hit_facts(best: dict, hits: list[dict]) -> dict[int, list[dict]]:
    """Every fact any cube cell and prompt answered, as bake targets.

    The winning cell's hits come first, in their order. Then each other fact
    that some cell hit, led by its most accurate cell, ordered by that cell's
    accuracy. Each fact's bake tries every cell and prompt that hit it,
    lowest recipient layer first. All targets sit under the winning recipient layer, which only
    labels the stack: every write goes to the layer of the cell being tried.
    """
    by_layer = _best_cell_facts(best)
    if not by_layer:
        targets: list[dict] = []
        layer = int(best["recipient_layer"])
    else:
        layer = next(iter(by_layer))
        targets = list(by_layer[layer])
    seen = {hit["prompt"] for hit in targets}
    lead: dict[str, dict] = {}
    for hit in hits:
        prompt = hit["prompt"]
        if prompt in seen:
            continue
        old = lead.get(prompt)
        if old is None or float(hit["accuracy"]) > float(old["accuracy"]):
            lead[prompt] = hit
    extra = sorted(lead.values(), key=lambda hit: -float(hit["accuracy"]))
    targets.extend(extra)
    if not targets:
        return {}
    return {layer: targets}


def _baked_layer_bit(item: dict) -> str:
    other = int(item.get("n_context_keys") or 0)
    extra = f" + {other} other tokens" if other else ""
    return f"L{item['recipient_layer']} ({item['n_keys']}{extra})"


def _copied_fact_line(hit: dict) -> str:
    write_layers = hit.get("write_layers")
    if write_layers and len(write_layers) > 1:
        where = "L" + "+".join(str(int(layer)) for layer in write_layers)
    else:
        where = f"L{hit['recipient_layer']}"
    cell = []
    if hit["donor_layer"] is not None:
        cell.append(f"donor L{hit['donor_layer']}")
    if hit.get("map_layer") is not None:
        cell.append(f"map L{int(hit['map_layer'])}")
    cell.append(f"echo L{hit['echo_layer']}")
    return (
        f"{where}  {hit['prompt']!r}  ({hit['answer']})  "
        f"{' · '.join(cell)} · "
        f"prompt {int(hit['variant']) + 1}: {hit['template']}  "
        f"echo+Δ {float(hit['accuracy']):.3f}"
    )


def _copied_fact_meta(hit: dict) -> dict:
    meta = {
        "prompt": hit["prompt"],
        "answer": hit["answer"],
        "donor_layer": _layer_or_none(hit["donor_layer"]),
        "echo_layer": int(hit["echo_layer"]),
        "recipient_layer": int(hit["recipient_layer"]),
        "variant": int(hit["variant"]),
        "template": hit["template"],
        "accuracy": float(hit["accuracy"]),
    }
    if hit.get("map_layer") is not None:
        meta["map_layer"] = int(hit["map_layer"])
    if hit.get("write_layers"):
        meta["write_layers"] = [int(layer) for layer in hit["write_layers"]]
    return meta


def _save_edited(model, tokenizer, save_dir: Path) -> str:
    dtype = _module_dtype(model)
    if hasattr(model.config, "dtype"):
        model.config.dtype = dtype
    elif hasattr(model.config, "torch_dtype"):
        model.config.torch_dtype = dtype
    # Write beside the target and swap it in only once the save finishes, so
    # a run stopped mid-save never leaves half-written weights in save_dir.
    partial = save_dir.with_name(save_dir.name + ".partial")
    old = save_dir.with_name(save_dir.name + ".old")
    if old.is_dir() and not save_dir.exists():
        old.replace(save_dir)
    for stale in (partial, old):
        if stale.exists():
            shutil.rmtree(stale)
    save_dir.parent.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(partial)
    tokenizer.save_pretrained(partial)
    neurons = _NEURON_MEMORY.get(model)
    if neurons is not None and neurons.n_neurons():
        import mlp_neurons

        extra = mlp_neurons.widen_saved_checkpoint(partial, neurons)
        print(
            f"  wrote {neurons.n_neurons()} MLP neuron(s) into the weights "
            f"(+{extra} per layer in intermediate_size)",
            flush=True,
        )
    if save_dir.exists():
        save_dir.replace(old)
    partial.replace(save_dir)
    shutil.rmtree(old, ignore_errors=True)
    name = str(dtype).replace("torch.", "")
    print(f"  saved {save_dir} ({name})", flush=True)
    return str(save_dir)


def _score_no_hook(
    model,
    tokenizer,
    pairs,
    prompts: list[str],
    answers: list[str],
    edited_prompts: set[str],
    max_new_tokens: int,
    batch_size: int,
    events: EventSink,
    donor_layer: int | None,
    echo_layer: int | None,
    recipient_layer: int | None,
    sources_by_prompt: dict[str, list[dict]] | None = None,
    preserved: dict[str, dict] | None = None,
    pool: dict[str, list[str]] | None = None,
) -> dict:
    texts = generate_texts(model, tokenizer, prompts, max_new_tokens, batch_size)
    if pool is None:
        pooled = []
        for query, donor in pairs:
            pooled.append(query)
            pooled.append(donor)
        pool = _answer_pool(pooled)
    hits = 0
    rows = []
    kept_prompts: set[str] = set()
    print("  no-hook generate:", flush=True)
    for i, ((_query, _donor), prompt, answer, text) in enumerate(zip(pairs, prompts, answers, texts)):
        hit = _judge_hit(
            text,
            answer,
            prompt=prompt,
            subject=_query.get("subject", ""),
            relation=_query.get("relation") or _donor.get("relation") or "",
            pool=pool,
        )
        mentioned = hit
        hits += int(hit)
        edited = prompt in edited_prompts
        rows.append(
            {
                "prompt": prompt,
                "answer": answer,
                "generation": text,
                "hit": bool(hit),
                "mentioned": bool(mentioned),
                "edited": edited,
            }
        )
        mark = "HIT " if hit else "miss"
        print(f"    {mark}  prompt={prompt!r}  gen={text!r}  expect={answer!r}", flush=True)
        payload = {
            "index": i,
            "n": len(prompts),
            "prompt": prompt,
            "answer": answer,
            "generation": text,
            "hit": bool(hit),
            "mentioned": bool(mentioned),
            "hits_so_far": hits,
            "donor_layer": donor_layer,
            "echo_layer": echo_layer,
            "recipient_layer": recipient_layer,
        }
        if sources_by_prompt is not None:
            writes = sources_by_prompt.get(prompt, [])
            if writes:
                payload["writes"] = [
                    {
                        "donor_layer": item["donor_layer"],
                        "echo_layer": item["echo_layer"],
                        "recipient_layer": item["recipient_layer"],
                        "variant": item["variant"],
                        "template": item["template"],
                    }
                    for item in writes
                ]
        kept = None if preserved is None else preserved.get(prompt)
        if kept is not None:
            kept_prompts.add(prompt)
            payload["generation"] = kept["generation"]
            payload["hit"] = bool(kept["hit"])
            payload["mentioned"] = bool(kept["hit"])
            payload["full_before_hits"] = int(kept["full_before_hits"])
            payload["full_before_n"] = int(kept["full_before_n"])
            payload["full_after_hits"] = int(kept["full_after_hits"])
            payload["full_after_n"] = int(kept["full_after_n"])
            payload["impact"] = int(kept["impact"])
            print(
                f"      retest {'HIT' if kept['hit'] else 'miss'} kept  "
                f"impact {int(kept['impact']):+d}  "
                f"full file {int(kept['full_before_hits'])}/{int(kept['full_before_n'])} -> "
                f"{int(kept['full_after_hits'])}/{int(kept['full_after_n'])}",
                flush=True,
            )
        events.emit("baked_score", **payload)
    if preserved:
        missing = set(preserved) - kept_prompts
        if missing:
            raise RuntimeError(
                f"{len(missing)} stacked facts were not in the no-hook score"
            )
    accuracy = hits / len(prompts) if prompts else float("nan")
    print(f"  baked no-hook score: {hits}/{len(prompts)} ({accuracy:.3f})", flush=True)
    return {"hits": hits, "n": len(prompts), "accuracy": accuracy, "rows": rows}


def _partition_bake_pairs(
    pairs,
    write_prompts: set[str] | None,
    z_by_prompt: dict[str, np.ndarray] | None,
    pin_prompts: set[str] | None,
):
    extra_pins = set(pin_prompts or ())
    if z_by_prompt is None and not extra_pins:
        edit_pairs = [
            (query, donor)
            for query, donor in pairs
            if not query.get("known")
            and (write_prompts is None or query["prompt"] in write_prompts)
        ]
        pin_pairs = [(query, donor) for query, donor in pairs if query.get("known")]
        declined = [
            query
            for query, _donor in pairs
            if not query.get("known")
            and write_prompts is not None
            and query["prompt"] not in write_prompts
        ]
        return edit_pairs, pin_pairs, declined

    new_keys = None if z_by_prompt is None else set(z_by_prompt)
    if new_keys is not None and write_prompts is not None:
        new_keys &= set(write_prompts)
    edit_pairs = []
    pin_pairs = []
    declined = []
    seen: set[str] = set()
    for query, donor in pairs:
        prompt = query["prompt"]
        if prompt in seen:
            continue
        seen.add(prompt)
        if new_keys is None:
            is_new = (not query.get("known")) and (
                write_prompts is None or prompt in write_prompts
            )
        else:
            is_new = (not query.get("known")) and prompt in new_keys
        if is_new:
            edit_pairs.append((query, donor))
        elif query.get("known") or prompt in extra_pins:
            pin_pairs.append((query, donor))
        else:
            declined.append(query)
    return edit_pairs, pin_pairs, declined


def _mlp_output_change(weight, bias, keys, values) -> np.ndarray:
    """How far Wk + bias is from the desired MLP output. keys (n, d_in), values (n, d_out)."""
    W = weight.detach().to(dtype=torch.float64, device="cpu")
    K = torch.as_tensor(np.asarray(keys, dtype=np.float64), dtype=torch.float64)
    V = torch.as_tensor(np.asarray(values, dtype=np.float64), dtype=torch.float64)
    pred = K @ W.T
    if bias is not None:
        pred = pred + bias.detach().to(dtype=torch.float64, device="cpu")
    return (V - pred).numpy()


def _collect_preserved_terms(
    model,
    tokenizer,
    layer: int,
    batch_size: int,
    linear,
    bare_k: np.ndarray,
    bare_v: np.ndarray,
    pin_pairs,
) -> dict:
    """Bare keys, then a frozen column per kept prompt."""
    residual = _mlp_output_change(linear.weight, linear.bias, bare_k, bare_v)
    keys = [np.asarray(row, dtype=np.float64) for row in bare_k]
    residuals = [np.asarray(row, dtype=np.float64) for row in residual]
    ridges = [PRESERVED_BARE_RIDGE] * len(keys)
    held = [query for query, _donor in pin_pairs if not query.get("known")]
    k_kept = None
    if held:
        _h_pin, k_pin = capture_subject_mlp(
            model,
            tokenizer,
            [query["prompt"] for query in held],
            [query["subject"] for query in held],
            layer,
            batch_size,
        )
        if not np.isfinite(k_pin).all():
            raise RuntimeError("non-finite MLP key on a kept prompt")
        k_kept = np.asarray(k_pin, dtype=np.float64)
        zero = np.zeros(residual.shape[1], dtype=np.float64)
        for row in k_kept:
            keys.append(np.asarray(row, dtype=np.float64))
            residuals.append(zero.copy())
            ridges.append(PRESERVED_KEPT_RIDGE)
    return {
        "keys": np.stack(keys, axis=0),
        "residuals": np.stack(residuals, axis=0),
        "ridges": np.asarray(ridges, dtype=np.float64),
        "bare_r": np.asarray(residual, dtype=np.float64),
        "k_kept": k_kept,
        "n_kept": 0 if k_kept is None else int(len(k_kept)),
    }


def _install_scaled_update(model, layer: int, base_weight: torch.Tensor, delta: torch.Tensor, alpha: float) -> dict:
    new_weight = base_weight.detach().to(dtype=torch.float64, device="cpu") + float(alpha) * delta
    linear = model.model.layers[layer].mlp.down_proj
    stored_dtype = str(linear.weight.dtype).replace("torch.", "")
    try:
        weight_dtype = install_down_proj(model, layer, new_weight)
        rejected = False
    except RuntimeError as exc:
        print(f"  {exc}", flush=True)
        weight_dtype = stored_dtype
        rejected = True
    return {
        "new_weight": new_weight,
        "weight_dtype": weight_dtype,
        "weight_max_abs": float(new_weight.abs().max()),
        "rejected": rejected,
    }


def _preserved_readout(
    model,
    tokenizer,
    layer: int,
    batch_size: int,
    state: dict,
    alpha: float,
    new_weight: torch.Tensor,
    *,
    measure_forward: bool,
) -> dict:
    """Bare-prompt error, kept-key movement, and the forward check at this step."""
    algebraic_rel = _bare_residual_rel(state["delta"], 1.0, state["bare_k"], state["bare_r"])
    z_pred = predicted_block_output(state["h"], state["k"], new_weight, state["bias"])
    bare_target_rel = _subject_output_error(z_pred, state["z_star"])
    movement = _max_key_movement(float(alpha) * state["delta"], state["k_kept"])
    pin_output_rel = None
    if state["k_kept"] is not None and len(state["k_kept"]):
        scale = float(np.linalg.norm(state["k_kept"], axis=1).mean()) or 1.0
        pin_output_rel = movement / scale
    forward_rel = None
    if measure_forward:
        z_hat = capture_layer_at_subject(
            model,
            tokenizer,
            state["edit_prompts"],
            state["edit_subjects"],
            layer,
            batch_size,
        )
        forward_rel = _subject_output_error(z_hat, state["z_star"])
        if not np.isfinite(forward_rel):
            forward_rel = float("inf")
    return {
        "algebraic_rel": algebraic_rel,
        "bare_target_rel": bare_target_rel,
        "pin_output_rel": pin_output_rel,
        "movement": movement,
        "forward_rel": forward_rel,
    }


def _reinstall_preserved(model, tokenizer, state: dict, layer: int, alpha: float, batch_size: int) -> dict:
    """Install W + αΔ from a solve already done, and measure that step."""
    installed = _install_scaled_update(model, layer, state["base_weight"], state["delta"], alpha)
    readout = _preserved_readout(
        model,
        tokenizer,
        layer,
        batch_size,
        state,
        alpha,
        installed["new_weight"],
        measure_forward=not installed["rejected"],
    )
    rejected = installed["rejected"] or readout["forward_rel"] == float("inf")
    forward_rel = readout["forward_rel"] if readout["forward_rel"] is not None else float("inf")
    print(
        f"  preserved step α={float(alpha):g}  "
        f"||Δk - r|| / ||r|| = {readout['algebraic_rel']:.3e}  "
        f"bare vs z* = {readout['bare_target_rel']:.4f}",
        flush=True,
    )
    if state["k_kept"] is not None and len(state["k_kept"]):
        print(
            f"  largest kept-key movement ||Δk|| = {readout['movement']:.4f}",
            flush=True,
        )
    if rejected:
        print(
            f"  rejected L{layer} down_proj: "
            f"{installed['weight_dtype']}, max abs {installed['weight_max_abs']:.4g}",
            flush=True,
        )
    else:
        print(
            f"  subject output vs z* relative error ({installed['weight_dtype']}) = {forward_rel:.4f}",
            flush=True,
        )
    return {
        "alpha": float(alpha),
        "algebraic_rel_error": readout["algebraic_rel"],
        "bare_target_rel_error": readout["bare_target_rel"],
        "pin_output_rel_error": readout["pin_output_rel"],
        "subject_output_rel_error": forward_rel,
        "weight_dtype": installed["weight_dtype"],
        "weight_max_abs": installed["weight_max_abs"],
        "rejected": rejected,
        "wrote": not rejected,
        **(
            {"edit_factors": {"u": state["edit_u"], "v": state["edit_v"], "alpha": float(alpha)}}
            if not rejected and "edit_u" in state
            else {}
        ),
    }


def _start_spill_readout(
    model,
    tokenizer,
    layer: int,
    batch_size: int,
    all_prompts: list[str],
    edit_prompts: list[str],
    edit_subjects: list[str],
    edit_keys: np.ndarray,
    delta: torch.Tensor,
) -> dict | None:
    """Log how much this write moves the first-token key of the file's other prompts.

    A readout only: it never changes the write, and a failure is printed and
    skipped.
    """
    try:
        prefix = special_prefix_ids(tokenizer)
        own_first: set[int] = set()
        subject_at = []
        for prompt, subject in zip(edit_prompts, edit_subjects):
            ids = tokenizer(prompt, add_special_tokens=True)["input_ids"]
            if len(ids) > len(prefix):
                own_first.add(int(ids[len(prefix)]))
            subject_at.append(last_subject_index(tokenizer, prompt, subject) - len(prefix))
        firsts, keys = first_token_keys(model, tokenizer, all_prompts, layer, batch_size)
        keep = [i for i, token in enumerate(firsts) if token not in own_first]
        spill = start_spill(delta, edit_keys, keys[keep] if keep else None)
    except Exception as exc:  # readout only
        print(f"  start spill: not measured ({exc})", flush=True)
        return None
    if spill is None:
        return None
    spill["subject_token"] = int(min(subject_at)) if subject_at else None
    where = (
        "the first token"
        if spill["subject_token"] == 0
        else f"token {spill['subject_token']}"
    )
    print(
        f"  start spill (subject is {where}): other prompts' first-token keys move "
        f"median {spill['median']:.3f}, p90 {spill['p90']:.3f} of the subject's push; "
        f"{spill['over_cutoff']}/{spill['n']} first tokens at {START_SPILL_CUTOFF:g} or more",
        flush=True,
    )
    return spill


class _StopAtLayer(Exception):
    """Ends a forward pass once the layer being read has its keys."""


def collateral_directions(keys, eigenpair, preserved: bool) -> torch.Tensor:
    """C⁻¹k for each subject key, scaled so the key's own push is 1.

    A one-fact write changes down_proj by r (C⁻¹k)ᵀ / s for a scalar s, in
    the classic and the preserved solve alike, so any other key k' moves by
    (C⁻¹k · k') / (C⁻¹k · k) of what the subject key moves. Returns (n, d).
    """
    evals, evecs = eigenpair
    if preserved:
        evals = preserved_eigenvalues(evals)
    else:
        evals = evals.detach().to(dtype=torch.float64, device="cpu")
    evecs = evecs.detach().to(dtype=torch.float64, device="cpu")
    K = torch.as_tensor(np.asarray(keys, dtype=np.float64), dtype=torch.float64)
    if K.ndim != 2 or K.shape[1] != evecs.shape[0]:
        raise RuntimeError(f"collateral keys {tuple(K.shape)} do not match covariance {tuple(evecs.shape)}")
    U = ((K @ evecs) / evals.unsqueeze(0)) @ evecs.T
    own = (U * K).sum(dim=1)
    if not torch.isfinite(own).all() or bool((own <= 0).any()):
        raise RuntimeError("a subject key has no positive push under the covariance")
    return U / own.unsqueeze(1)


def collateral_ratios(
    model, tokenizer, texts: list[str], layer: int, batch_size: int, directions: torch.Tensor
) -> np.ndarray:
    """(len(texts), n_directions): the largest |k' · u| over each text's tokens.

    With directions from collateral_directions this is how far a write moves
    that text's most-moved key, as a share of its own subject push. The pass
    stops at the layer, so it costs part of one prefill per batch.
    """
    device = next(model.parameters()).device
    U = directions.to(device=device, dtype=torch.float32)
    down = model.model.layers[layer].mlp.down_proj
    chunks: list[torch.Tensor] = []
    for start, end in chunk_spans(len(texts), max(1, batch_size)):
        batch = collate_prompts(tokenizer, texts[start:end], device)
        found: dict[str, torch.Tensor] = {}

        def pre_k(module, args, _found=found, _mask=batch["attention_mask"]):
            act = args[0].to(torch.float32)
            proj = (act @ U.T).abs()
            proj = proj.masked_fill(_mask.unsqueeze(-1) == 0, 0.0)
            _found["max"] = proj.amax(dim=1).cpu()
            raise _StopAtLayer

        handle = down.register_forward_pre_hook(pre_k)
        try:
            with torch.no_grad():
                model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    position_ids=batch["position_ids"],
                    use_cache=False,
                )
        except _StopAtLayer:
            pass
        finally:
            handle.remove()
        if "max" not in found:
            raise RuntimeError(f"layer {layer} did not expose the MLP key")
        chunks.append(found["max"])
    if not chunks:
        return np.zeros((0, int(U.shape[0])), dtype=np.float32)
    return torch.cat(chunks, dim=0).numpy()


def summarize_collateral(ratios: np.ndarray, prompts: list[str], own_prompt: str) -> dict:
    """At-risk count, spread and the most-moved prompts for one write."""
    keep = [i for i, prompt in enumerate(prompts) if prompt != own_prompt]
    values = np.asarray(ratios, dtype=np.float64)[keep] if keep else np.zeros(0)
    if not len(values):
        return {"at_risk": 0, "n": 0, "median": None, "p90": None, "max": None, "top": []}
    order = np.argsort(-values)[:COLLATERAL_TOP]
    return {
        "at_risk": int((values >= COLLATERAL_CUTOFF).sum()),
        "n": int(len(values)),
        "median": float(np.median(values)),
        "p90": float(np.percentile(values, 90)),
        "max": float(values.max()),
        "top": [
            {"prompt": prompts[keep[int(i)]], "ratio": float(values[int(i)])}
            for i in order
        ],
    }


def score_collateral(
    model,
    tokenizer,
    fact_hits: list[dict],
    bake_pairs,
    baseline_rows: list[dict],
    *,
    batch_size: int,
    cache_dir: Path,
    preserved: bool,
    keep_ratios: dict | None = None,
) -> dict[tuple[str, int], dict]:
    """Collateral of each (fact, recipient layer) the cube hit, before any write.

    Every prompt the file answers now is read with its saved generation, and
    a prompt counts as at risk when the fact's one-key write would move one of
    its tokens by COLLATERAL_CUTOFF or more of the subject's own push. The
    direction depends only on the fact's subject key and the layer, so all
    cells of a fact at one layer share a score. It is measured from the
    current weights, without the keys earlier writes will hold.
    """
    answered = [row for row in baseline_rows if row.get("hit")]
    answered_prompts = [row["prompt"] for row in answered]
    texts = [row["prompt"] + (row.get("generation") or "") for row in answered]
    by_layer: dict[int, list[str]] = {}
    for hit in fact_hits:
        layer = int(hit["recipient_layer"])
        prompts = by_layer.setdefault(layer, [])
        if hit["prompt"] not in prompts:
            prompts.append(hit["prompt"])
    out: dict[tuple[str, int], dict] = {}
    ensure_key_covariances(model, tokenizer, sorted(by_layer), cache_dir)
    for layer in sorted(by_layer):
        prompts = by_layer[layer]
        subjects = [_subject_for_prompt(bake_pairs, prompt) for prompt in prompts]
        _h, keys = capture_subject_mlp(model, tokenizer, prompts, subjects, layer, batch_size)
        eigenpair, _n_tokens = layer_key_covariance(model, tokenizer, layer, cache_dir)
        directions = collateral_directions(keys, eigenpair, preserved)
        ratios = (
            collateral_ratios(model, tokenizer, texts, layer, batch_size, directions)
            if texts
            else np.zeros((0, len(prompts)), dtype=np.float32)
        )
        for j, prompt in enumerate(prompts):
            out[(prompt, layer)] = summarize_collateral(ratios[:, j], answered_prompts, prompt)
            if keep_ratios is not None:
                keep_ratios[(prompt, int(layer))] = (answered_prompts, np.array(ratios[:, j], dtype=np.float32))
        del directions, ratios
    return out


# Per (fact prompt, recipient layer): (answered prompts, collateral ratio of
# each) from this pass's collateral score. Bake tries score the prompts most
# at risk first (_try_score_order); the order never changes a decision.
_COLLATERAL_RISK: dict[tuple[str, int], tuple[list[str], np.ndarray]] = {}


def _collateral_risk(prompt: str, layer) -> dict[str, float] | None:
    found = _COLLATERAL_RISK.get((prompt, int(layer)))
    if found is None:
        return None
    prompts, ratios = found
    return dict(zip(prompts, ratios.tolist()))


def _collateral_fields(hit: dict) -> dict:
    """write_step fields for a try's collateral score, when it was measured."""
    found = hit.get("collateral")
    if not isinstance(found, dict):
        return {}
    return {
        "collateral_at_risk": found.get("at_risk"),
        "collateral_n": found.get("n"),
        "collateral_median": found.get("median"),
        "collateral_p90": found.get("p90"),
    }


def _log_collateral(
    args,
    events: EventSink,
    model,
    tokenizer,
    fact_hits: list[dict],
    bake_pairs,
    baseline_rows: list[dict],
    pass_index: int,
) -> None:
    """Score, print, save and attach collateral. A readout: a failure is printed and skipped."""
    if getattr(args, "collateral", DEFAULT_COLLATERAL) != "log" or not fact_hits:
        return
    n_answered = sum(1 for row in baseline_rows if row.get("hit"))
    print(
        f"\n=== Collateral (log only): of {n_answered} prompts the file answers, how many "
        f"each write would move by {COLLATERAL_CUTOFF:g} or more of its own push ===",
        flush=True,
    )
    started = time.time()
    _COLLATERAL_RISK.clear()
    try:
        found = score_collateral(
            model,
            tokenizer,
            fact_hits,
            bake_pairs,
            baseline_rows,
            batch_size=args.batch_size,
            cache_dir=args.cache_dir,
            preserved=_weight_update_mode(args) == "preserved",
            keep_ratios=_COLLATERAL_RISK,
        )
    except Exception as exc:  # readout only
        _COLLATERAL_RISK.clear()
        print(f"  collateral: not measured ({exc})", flush=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return
    for hit in fact_hits:
        score = found.get((hit["prompt"], int(hit["recipient_layer"])))
        if score is not None:
            hit["collateral"] = score
    entries = []
    for (prompt, layer), score in sorted(
        found.items(), key=lambda item: (-item[1]["at_risk"], item[0][1], item[0][0])
    ):
        median = score["median"]
        p90 = score["p90"]
        spread = (
            f"median {median:.3f}  p90 {p90:.3f}"
            if median is not None and p90 is not None
            else "no answered prompts"
        )
        print(
            f"  R{layer}  at risk {score['at_risk']:4d}/{score['n']}  {spread}  {prompt!r}",
            flush=True,
        )
        events.emit(
            "collateral",
            pass_index=pass_index,
            prompt=prompt,
            recipient_layer=int(layer),
            at_risk=score["at_risk"],
            n=score["n"],
            median=median,
            p90=p90,
            max=score["max"],
            top=score["top"],
        )
        entries.append({"prompt": prompt, "recipient_layer": int(layer), **score})
    print(f"  collateral took {time.time() - started:.1f} s", flush=True)
    run_dir = getattr(args, "run_dir", None)
    if run_dir is not None:
        path = Path(run_dir) / COLLATERAL_FILE
        saved = {}
        if path.is_file():
            try:
                saved = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                saved = {}
        saved[str(int(pass_index))] = {
            "cutoff": COLLATERAL_CUTOFF,
            "n_answered": n_answered,
            "entries": entries,
        }
        _atomic_write_json(path, saved)


def bake_echo_delta(
    model,
    tokenizer,
    pairs,
    echo_by_answer=None,
    delta: np.ndarray | None = None,
    *,
    donor_layer: int | None,
    echo_layer: int | None,
    recipient_layer: int,
    max_new_tokens: int,
    batch_size: int,
    cache_dir: Path,
    save_dir: Path,
    events: EventSink,
    write_prompts: set[str] | None = None,
    z_by_prompt: dict[str, np.ndarray] | None = None,
    pin_prompts: set[str] | None = None,
    save: bool = True,
    score: bool = True,
    pool: dict[str, list[str]] | None = None,
    weight_update: str = "classic",
    alpha: float = 1.0,
    keep_retry: bool = False,
) -> dict:
    prompts = [query["prompt"] for query, _donor in pairs]
    spill = None
    answers = [donor["answer"] for _query, donor in pairs]
    retry_state = None
    edit_factors = None
    n_key_contexts = 1
    key_context_cos = None
    bare_target_rel = None
    edit_pairs, pin_pairs, declined = _partition_bake_pairs(
        pairs, write_prompts, z_by_prompt, pin_prompts
    )
    if z_by_prompt is not None:
        got = {query["prompt"] for query, _donor in edit_pairs}
        expected = set(z_by_prompt)
        if write_prompts is not None:
            expected &= set(write_prompts)
        absent = expected - got
        if absent:
            raise RuntimeError(
                f"{len(absent)} echo+Δ facts are not new keys at L{recipient_layer}"
            )
    kept = [query for query, _donor in pin_pairs if query.get("known")]
    held_pins = [query for query, _donor in pin_pairs if not query.get("known")]
    rejected = False
    n_pinned = 0
    n_context_keys = 0
    pin_output_rel = None
    context_output_rel = None
    if not edit_pairs:
        print("  no missed facts to write", flush=True)
        linear = model.model.layers[recipient_layer].mlp.down_proj
        algebraic_rel = None
        forward_rel = None
        weight_dtype = str(linear.weight.dtype).replace("torch.", "")
        weight_max_abs = float(linear.weight.detach().abs().max())
        n_ordinary_tokens = 0
        mean_h_norm = mean_k_norm = mean_v_norm = None
    else:
        if kept:
            print(
                f"  leaving {len(kept)} facts unchanged; this model already answers them:",
                flush=True,
            )
            for query in kept:
                print(f"    keep  {query['prompt']!r}  ({query['answer']})", flush=True)
        if held_pins:
            if weight_update == "preserved":
                print(
                    f"  holding {len(held_pins)} already-kept keys at L{recipient_layer}:",
                    flush=True,
                )
            else:
                print(
                    f"  leaving {len(held_pins)} facts out of the L{recipient_layer} solve:",
                    flush=True,
                )
            for query in held_pins:
                print(f"    keep  {query['prompt']!r}  ({query['answer']})", flush=True)
        if declined:
            print(
                f"  not writing {len(declined)} facts that missed at L{recipient_layer}:",
                flush=True,
            )
            for query in declined:
                print(f"    miss  {query['prompt']!r}  ({query['answer']})", flush=True)
        edit_prompts = [query["prompt"] for query, _donor in edit_pairs]
        edit_subjects = [query["subject"] for query, _donor in edit_pairs]
        n_edit = len(edit_pairs)
        if z_by_prompt is None:
            if echo_by_answer is None or delta is None or echo_layer is None:
                raise RuntimeError("echo+Δ bake needs one echo prompt and its Δ, or a z* per key")
            z_rows = [
                _echo_plus_delta(
                    donor["answer"],
                    echo_by_answer,
                    echo_layer,
                    delta,
                    subject=donor.get("subject", ""),
                )
                for _query, donor in edit_pairs
            ]
        else:
            missing = [query["prompt"] for query, _donor in edit_pairs if query["prompt"] not in z_by_prompt]
            if missing:
                raise RuntimeError(
                    f"no z* for {len(missing)} new keys at L{recipient_layer}"
                )
            z_rows = [
                np.asarray(z_by_prompt[query["prompt"]], dtype=np.float32)
                for query, _donor in edit_pairs
            ]
        z_star = np.stack(z_rows, axis=0)
        print(f"  collecting h and k at {n_edit} subject tokens", flush=True)
        h, k = capture_subject_mlp(
            model, tokenizer, edit_prompts, edit_subjects, recipient_layer, batch_size
        )
        if h.shape[0] != z_star.shape[0] or h.shape[1] != z_star.shape[1]:
            raise RuntimeError(f"residual shape {h.shape} does not match z* shape {z_star.shape}")
        if not np.isfinite(h).all() or not np.isfinite(k).all():
            raise RuntimeError("non-finite MLP state at a subject token")
        v = z_star - h
        neurons = _NEURON_MEMORY.get(model)
        if neurons is not None and neurons.neurons.get(int(recipient_layer)):
            # Fallback neurons at this layer add to the MLP output too.
            import mlp_neurons

            x_in = mlp_neurons.mlp_inputs_at_subjects(
                model, tokenizer, edit_prompts, edit_subjects, recipient_layer, batch_size
            )
            v = v - neurons.output_at(recipient_layer, x_in).cpu().numpy()
        if not np.isfinite(v).all():
            raise RuntimeError("non-finite MEMIT target")
        mean_h_norm = float(np.linalg.norm(h, axis=1).mean())
        mean_k_norm = float(np.linalg.norm(k, axis=1).mean())
        mean_v_norm = float(np.linalg.norm(v, axis=1).mean())
        print(
            f"  mean ||h||={mean_h_norm:.3f}  "
            f"mean ||k||={mean_k_norm:.3f}  "
            f"mean ||v||={mean_v_norm:.3f}",
            flush=True,
        )

        eigenpair, n_ordinary_tokens = layer_key_covariance(model, tokenizer, recipient_layer, cache_dir)
        linear = model.model.layers[recipient_layer].mlp.down_proj
        old_max = float(linear.weight.detach().abs().max())
        retry_state = None
        prior_weight = linear.weight.detach().clone()
        if weight_update == "preserved":
            terms = _collect_preserved_terms(
                model,
                tokenizer,
                recipient_layer,
                batch_size,
                linear,
                k,
                v,
                pin_pairs,
            )
            base_weight = linear.weight.detach().to(dtype=torch.float64, device="cpu")
            delta_w, update_info = preserved_weight_update(
                base_weight,
                terms["keys"],
                terms["residuals"],
                terms["ridges"],
                eigenpair,
            )
            spill = _start_spill_readout(
                model, tokenizer, recipient_layer, batch_size,
                prompts, edit_prompts, edit_subjects, k, delta_w,
            )
            installed = _install_scaled_update(
                model, recipient_layer, base_weight, delta_w, alpha
            )
            state = {
                "delta": delta_w,
                "edit_u": update_info["u"],
                "edit_v": update_info["v"],
                "base_weight": base_weight,
                "h": h,
                "k": k,
                "z_star": z_star,
                "bare_k": np.asarray(k, dtype=np.float64),
                "bare_r": terms["bare_r"],
                "k_kept": terms["k_kept"],
                "edit_prompts": edit_prompts,
                "edit_subjects": edit_subjects,
                "bias": None
                if linear.bias is None
                else linear.bias.detach().to(dtype=torch.float64, device="cpu").clone(),
            }
            readout = _preserved_readout(
                model,
                tokenizer,
                recipient_layer,
                batch_size,
                state,
                alpha,
                installed["new_weight"],
                measure_forward=not installed["rejected"],
            )
            algebraic_rel = readout["algebraic_rel"]
            bare_target_rel = readout["bare_target_rel"]
            pin_output_rel = readout["pin_output_rel"]
            weight_dtype = installed["weight_dtype"]
            weight_max_abs = installed["weight_max_abs"]
            rejected = installed["rejected"] or readout["forward_rel"] == float("inf")
            forward_rel = readout["forward_rel"] if readout["forward_rel"] is not None else float("inf")
            print(
                f"  preserved step α={float(alpha):g}  "
                f"||Δk - r|| / ||r|| = {algebraic_rel:.3e}  "
                f"bare vs z* = {bare_target_rel:.4f}  "
                f"|W| max {old_max:.4f} -> {weight_max_abs:.4f}  "
                f"keys={n_edit} bare + {terms['n_kept']} kept",
                flush=True,
            )
            if readout["movement"] and terms["n_kept"]:
                print(
                    f"  largest kept-key movement ||Δk|| = {readout['movement']:.4f}",
                    flush=True,
                )
            if not rejected:
                print(
                    f"  subject output vs z* relative error ({weight_dtype}) = {forward_rel:.4f}",
                    flush=True,
                )
            else:
                print(
                    f"  rejected L{recipient_layer} down_proj: "
                    f"{weight_dtype}, max abs {weight_max_abs:.4g}",
                    flush=True,
                )
            if rejected:
                with torch.no_grad():
                    linear.weight.copy_(prior_weight)
            if keep_retry:
                retry_state = state
            if not rejected:
                edit_factors = {"u": state["edit_u"], "v": state["edit_v"], "alpha": float(alpha)}
        else:
            solve_k, solve_v = k, v
            classic_factors: dict = {}
            new_weight, algebraic_rel, dropped_keys = memit_least_squares(
                linear.weight, linear.bias, solve_k, solve_v, eigenpair, factors_out=classic_factors
            )
            if dropped_keys:
                print(
                    f"  omitted {len(dropped_keys)} facts whose subject key matched an earlier one:",
                    flush=True,
                )
                for index in dropped_keys:
                    query, donor = edit_pairs[index]
                    print(f"    same key  {query['prompt']!r}  ({donor['answer']})", flush=True)
            weight_max_abs = float(new_weight.abs().max())
            spill = _start_spill_readout(
                model, tokenizer, recipient_layer, batch_size,
                prompts, edit_prompts, edit_subjects, k,
                new_weight - linear.weight.detach().to(dtype=torch.float64, device="cpu"),
            )
            print(
                f"  least-squares residual ||(W+Δ)K - V|| / ||V|| = {algebraic_rel:.3e}  "
                f"|W| max {old_max:.4f} -> {weight_max_abs:.4f}  "
                f"keys={n_edit - len(dropped_keys)} subject tokens",
                flush=True,
            )

            z_expected = z_star

            def _subject_error() -> float:
                z_hat = capture_layer_at_subject(
                    model, tokenizer, edit_prompts, edit_subjects, recipient_layer, batch_size
                )
                return _subject_output_error(z_hat, z_expected)

            stored_dtype = str(linear.weight.dtype).replace("torch.", "")
            try:
                weight_dtype = install_down_proj(model, recipient_layer, new_weight)
            except RuntimeError as exc:
                print(f"  {exc}", flush=True)
                weight_dtype = stored_dtype
                forward_rel = float("inf")
                rejected = True
            else:
                forward_rel = _subject_error()
                print(
                    f"  subject output vs z* relative error ({weight_dtype}) = {forward_rel:.4f}",
                    flush=True,
                )
                if forward_rel > 0.05 and weight_dtype != "float32":
                    rejected = True
            if not rejected:
                edit_factors = classic_factors
            if rejected:
                with torch.no_grad():
                    linear.weight.copy_(prior_weight)
                print(
                    f"  rejected L{recipient_layer} down_proj: "
                    f"{weight_dtype}, max abs {weight_max_abs:.4g}",
                    flush=True,
                )

    wrote = bool(edit_pairs) and not rejected
    save_path = None
    if wrote and save:
        save_path = _save_edited(model, tokenizer, save_dir)
    elif wrote:
        print(f"  installed L{recipient_layer} down_proj", flush=True)
    else:
        print("  no successful adjustment to write; weights left unchanged", flush=True)

    if score and not rejected:
        scored = _score_no_hook(
            model,
            tokenizer,
            pairs,
            prompts,
            answers,
            {query["prompt"] for query, _donor in edit_pairs},
            max_new_tokens,
            batch_size,
            events,
            donor_layer,
            echo_layer,
            recipient_layer,
            pool=pool,
        )
    else:
        scored = {"hits": None, "n": len(prompts), "accuracy": None, "rows": []}
    hits = scored["hits"]
    accuracy = scored["accuracy"]
    rows = scored["rows"]
    return {
        "donor_layer": donor_layer,
        "echo_layer": echo_layer,
        "recipient_layer": recipient_layer,
        "n_keys": len(edit_pairs),
        "n_pinned": n_pinned,
        "n_context_keys": n_context_keys,
        "n_key_contexts": n_key_contexts,
        "key_context_cos": key_context_cos,
        "bare_target_rel_error": bare_target_rel,
        "n_already_correct": len(kept),
        "n_ordinary_tokens": n_ordinary_tokens,
        "mean_h_norm": mean_h_norm,
        "mean_k_norm": mean_k_norm,
        "mean_v_norm": mean_v_norm,
        "algebraic_rel_error": algebraic_rel,
        "subject_output_rel_error": forward_rel,
        "pin_output_rel_error": pin_output_rel,
        "context_output_rel_error": context_output_rel,
        "weight_dtype": weight_dtype,
        "weight_max_abs": weight_max_abs,
        "rejected": rejected,
        "wrote": wrote,
        "save_path": save_path,
        "hits": hits,
        "n": len(prompts),
        "accuracy": accuracy,
        "rows": rows,
        "start_spill": spill,
        **({"alpha": float(alpha)} if weight_update == "preserved" else {}),
        **({"update_retry": retry_state} if retry_state is not None else {}),
        **({"edit_factors": edit_factors} if wrote and edit_factors else {}),
    }


def _run_id_stamp(when: datetime) -> str:
    return when.strftime("%Y%m%d-%H%M%S")


def _allocate_run_id(runs_dir: Path, when: datetime, taken: set[str] | None = None) -> str:
    used = set(taken or ())
    if runs_dir.is_dir():
        used.update(path.name for path in runs_dir.iterdir() if path.is_dir())
    base = _run_id_stamp(when)
    candidate = base
    suffix = 2
    while candidate in used or (runs_dir / candidate).exists():
        candidate = f"{base}-{suffix}"
        suffix += 1
    return candidate


def _index_path(results_dir: Path) -> Path:
    return results_dir / "runs" / "index.json"


def _read_run_index(results_dir: Path) -> list:
    path = _index_path(results_dir)
    if not path.is_file():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise RuntimeError(f"Expected a list in {path}")
    return data


def _write_run_index(results_dir: Path, entries: list) -> None:
    path = _index_path(results_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(entries, indent=2, ensure_ascii=False, default=_json_default) + "\n"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(payload, encoding="utf-8")
    tmp.replace(path)


def _index_events_path(results_dir: Path, events_path: Path) -> str:
    try:
        rel = events_path.resolve().relative_to(results_dir.resolve())
    except ValueError:
        return str(events_path)
    return rel.as_posix()


def _events_file(results_dir: Path, events: str | None) -> Path | None:
    if not events:
        return None
    path = Path(events)
    if not path.is_absolute():
        path = results_dir / path
    return path


def _run_entry(
    run_id: str,
    started: str,
    donor: str,
    recipient: str,
    protocol: str,
    n_facts,
    status: str,
    events: str,
) -> dict:
    return {
        "id": run_id,
        "started": started,
        "donor": donor,
        "recipient": recipient,
        "protocol": protocol,
        "n_facts": n_facts,
        "status": status,
        "events": events,
        "hits": None,
        "n": None,
        "accuracy": None,
    }


def _bake_reports(result: dict) -> list[dict]:
    reports: list[dict] = []
    baked = result.get("baked")
    if isinstance(baked, dict):
        reports.append(baked)
    later = result.get("later_bakes")
    if isinstance(later, list) and later:
        for item in later:
            if isinstance(item, dict) and isinstance(item.get("baked"), dict):
                reports.append(item["baked"])
        return reports
    second = result.get("second_pass")
    if isinstance(second, dict) and isinstance(second.get("baked"), dict):
        reports.append(second["baked"])
    return reports


def _bake_score(baked: dict) -> tuple[int, int] | None:
    rows = baked.get("rows")
    if isinstance(rows, list) and rows:
        hits = sum(1 for row in rows if isinstance(row, dict) and row.get("hit"))
        return hits, len(rows)
    hits = baked.get("hits")
    n = baked.get("n")
    if isinstance(hits, int) and isinstance(n, int) and n > 0:
        return hits, n
    return None


def _run_result_score(result: dict) -> dict:
    final = _accuracy_counts(result.get("final_accuracy"))
    hits = None if final is None else final.get("hits")
    n = None if final is None else final.get("n")
    if isinstance(hits, int) and isinstance(n, int) and n > 0:
        return final
    return _final_no_hook(result)


def _final_no_hook(result: dict) -> dict:
    hits = 0
    n = 0
    found = False
    for baked in _bake_reports(result):
        pair = _bake_score(baked)
        if pair is None:
            continue
        bake_hits, bake_n = pair
        if not found or bake_n >= n:
            hits = bake_hits
            n = bake_n
        else:
            hits += bake_hits
        found = True
    if not found:
        return {}
    return {"hits": hits, "n": n, "accuracy": (hits / n) if n else None}


def _mark_run_index(
    results_dir: Path,
    run_id: str,
    status: str,
    result: dict | None = None,
) -> None:
    entries = _read_run_index(results_dir)
    found = False
    for entry in entries:
        if entry.get("id") != run_id:
            continue
        entry["status"] = status
        if status == "done":
            baked = _run_result_score(result or {})
            entry["hits"] = baked.get("hits")
            entry["n"] = baked.get("n")
            entry["accuracy"] = baked.get("accuracy")
        found = True
        break
    if found:
        _write_run_index(results_dir, entries)


def _set_run_index_fields(results_dir: Path, run_id: str, **fields) -> None:
    entries = _read_run_index(results_dir)
    for entry in entries:
        if entry.get("id") == run_id:
            entry.update(fields)
            _write_run_index(results_dir, entries)
            return


def _append_run_index(results_dir: Path, entry: dict) -> None:
    entries = _read_run_index(results_dir)
    entries.append(entry)
    _write_run_index(results_dir, entries)


def _count_facts(path: Path):
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if isinstance(data, list):
        return len(data)
    return None


RUN_SETTINGS_NAME = "run_settings.json"


def _save_run_settings(run_dir: Path) -> None:
    """Keep the dashboard's New run settings with the run, for its Resume dialog."""
    raw = os.environ.get("PLATO_RUN_SETTINGS")
    if not raw:
        return
    try:
        settings = json.loads(raw)
    except json.JSONDecodeError:
        return
    if isinstance(settings, dict):
        _atomic_write_json(run_dir / RUN_SETTINGS_NAME, settings)


def run(args: argparse.Namespace) -> dict:
    configure_hf_cache(args.cache_dir)
    _COV_DISK["on"] = getattr(args, "cov_cache", "on") != "off"
    if args.resume is not None:
        return _resume_run(args)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now().replace(microsecond=0)
    runs_dir = args.results_dir / "runs"
    taken = {entry.get("id") for entry in _read_run_index(args.results_dir)}
    run_id = _allocate_run_id(runs_dir, started_at, taken)
    run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    args.run_dir = run_dir
    args.run_id = run_id
    _save_run_settings(run_dir)
    events_path = args.events if args.events is not None else (run_dir / "events.jsonl")
    _append_run_index(
        args.results_dir,
        _run_entry(
            run_id,
            started_at.isoformat(timespec="seconds"),
            args.donor,
            args.recipient,
            args.protocol,
            _count_facts(args.facts),
            "running",
            _index_events_path(args.results_dir, events_path),
        ),
    )
    return _drive_run(args, args.results_dir, events_path)


def _drive_run(
    args: argparse.Namespace,
    results_dir: Path,
    events_path: Path,
    *,
    append: bool = False,
    first_event: dict | None = None,
) -> dict:
    run_id = args.run_id
    events = None
    completed = False
    try:
        events = EventSink(events_path, append=append)
        if first_event is not None:
            events.emit(**first_event)
        result = _run(args, events)
        completed = True
        _mark_run_index(results_dir, run_id, "done", result)
        return result
    except Exception as exc:
        if events is not None and not completed:
            events.emit("error", message=str(exc))
        raise
    finally:
        if not completed:
            try:
                _mark_run_index(results_dir, run_id, "error")
            except Exception:
                pass
        if events is not None:
            events.close()


def _restart_run(args: argparse.Namespace, run_dir: Path) -> dict:
    """Resume a run that stopped before its first bake wrote a plan.

    Nothing is baked yet, so the run starts again from the top in the same
    run directory and the same events log. Cube cells it already scored are
    read back from cube_cells/ instead of generated again, where the settings,
    checkpoint, prompts and vectors still match.
    """
    if (run_dir / "summary.json").is_file():
        raise RuntimeError(
            f"Cannot resume {run_dir}: the run already finished (summary.json is there)."
        )
    cells_dir = run_dir / CUBE_CELLS_DIR
    n_saved = len(list(cells_dir.glob("*.json"))) if cells_dir.is_dir() else 0
    print(
        f"Resuming {run_dir}: the run stopped before its first bake, so it starts "
        f"again from the top in the same folder. {n_saved} scored cube cells are "
        "saved and are reused where the settings still match.",
        flush=True,
    )
    args.run_dir = run_dir
    args.run_id = run_dir.name
    args.resume = None
    results_dir = run_dir.parent.parent
    events_path = args.events if args.events is not None else (run_dir / "events.jsonl")
    try:
        events_offset = events_path.stat().st_size
    except OSError:
        events_offset = 0
    try:
        # The dashboard starts reading the log here, at the restart marker,
        # instead of replaying every crashed attempt from byte 0.
        _set_run_index_fields(
            results_dir, args.run_id, status="running", events_offset=events_offset
        )
    except Exception:
        pass
    return _drive_run(
        args,
        results_dir,
        events_path,
        append=True,
        first_event={"typ": "resume", "restart": True, "saved_cells": n_saved},
    )


BAKE_PLAN_NAME = "bake_plan.json"
BAKE_CURSOR_NAME = "bake_cursor.json"
BAKE_WEIGHT_NAME = "bake_down_proj.safetensors"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _atomic_write_json(path: Path, payload) -> None:
    _atomic_write_text(
        path,
        json.dumps(payload, indent=2, ensure_ascii=False, default=_json_default) + "\n",
    )


def _sha256_file(path: Path) -> str:
    if not path.is_file():
        raise RuntimeError(f"Cannot resume: {path} is not a file.")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _same_recipient(saved, current) -> bool:
    if saved == current:
        return True
    if not isinstance(saved, str) or not isinstance(current, str):
        return False
    try:
        saved_path = Path(saved)
        current_path = Path(current)
        if saved_path.exists() and current_path.exists():
            return saved_path.resolve() == current_path.resolve()
    except OSError:
        return False
    return False


def _invocation_stamp(args) -> dict:
    facts = Path(args.facts).resolve()
    prompts = Path(args.prompts).resolve()
    return {
        "facts": str(facts),
        "facts_sha256": _sha256_file(facts),
        "prompts": str(prompts),
        "prompts_sha256": _sha256_file(prompts),
        "recipient": str(args.recipient),
        "echo_layers": _selected_echo_layers(args),
        "recipient_layers": _selected_recipient_layers(args),
        "protocol": str(args.protocol),
        "seed": int(args.seed),
        # Bake key prefixes were removed: every plan is bare (0), and a plan
        # saved with prefixes cannot resume.
        "key_prefixes": 0,
        "weight_update": _weight_update_mode(args),
        # Prompt starts were removed: every plan is 0, and a plan saved with
        # them on cannot resume.
        "start_weight": 0.0,
        "fallback": _fallback_mode(args),
        "delta_facts_sha256": _file_digest_or_none(getattr(args, "delta_facts", None)),
        "layer_order": _layer_order(args),
    }


def _cell_plan_record(hit: dict) -> dict:
    echo = _echo_state(
        hit["answer"],
        hit["by_answer"],
        int(hit["echo_layer"]),
        hit.get("subject", ""),
    )
    return {
        "donor_layer": _layer_or_none(hit["donor_layer"]),
        "echo_layer": int(hit["echo_layer"]),
        "recipient_layer": int(hit["recipient_layer"]),
        "variant": int(hit["variant"]),
        "template": hit["template"],
        "accuracy": float(hit["accuracy"]),
        "answer": hit["answer"],
        "echo": np.asarray(echo, dtype=np.float32).reshape(-1).tolist(),
        "delta": np.asarray(hit["delta"], dtype=np.float32).reshape(-1).tolist(),
        **({"collateral": hit["collateral"]} if isinstance(hit.get("collateral"), dict) else {}),
    }


def _hit_from_plan_cell(prompt: str, cell: dict) -> dict:
    echo_layer = int(cell["echo_layer"])
    echo = np.asarray(cell["echo"], dtype=np.float32)
    delta = np.asarray(cell["delta"], dtype=np.float32)
    by_answer = {normalize_text(cell["answer"]): {"keys": {str(echo_layer): echo}}}
    return {
        "prompt": prompt,
        "answer": cell["answer"],
        "donor_layer": cell["donor_layer"],
        "echo_layer": echo_layer,
        "recipient_layer": int(cell["recipient_layer"]),
        "variant": int(cell["variant"]),
        "template": cell["template"],
        "accuracy": float(cell["accuracy"]),
        "delta": delta,
        "by_answer": by_answer,
        **({"collateral": cell["collateral"]} if isinstance(cell.get("collateral"), dict) else {}),
    }


def _make_bake_plan(
    args,
    attempt_lists,
    bake_pairs,
    layer: int,
    pass_index: int,
    n_targets: int,
    before_hits: int,
    before_n: int,
) -> dict:
    facts = []
    for attempts in attempt_lists:
        if not attempts:
            raise RuntimeError("a stacked fact has no cell to write")
        prompt = attempts[0]["prompt"]
        for hit in attempts:
            if hit["prompt"] != prompt:
                raise RuntimeError(
                    f"cell for {hit['prompt']!r} was queued under {prompt!r}"
                )
        facts.append(
            {
                "prompt": prompt,
                "answer": attempts[0]["answer"],
                "subject": _subject_for_prompt(bake_pairs, prompt),
                "cells": [_cell_plan_record(hit) for hit in attempts],
            }
        )
    plan = _invocation_stamp(args)
    plan.update(
        {
            "plan_id": f"p{int(pass_index)}-{time.time_ns()}",
            "layer": int(layer),
            "pass_index": int(pass_index),
            "n_targets": int(n_targets),
            "full_hits": int(before_hits),
            "full_n": int(before_n),
            "facts": facts,
        }
    )
    return plan


def _read_bake_plan(run_dir: Path) -> dict:
    path = run_dir / BAKE_PLAN_NAME
    if not path.is_file():
        raise RuntimeError(
            f"Cannot resume {run_dir}: no bake plan ({BAKE_PLAN_NAME}). "
            "This run never wrote a checkpoint, so there is nothing to continue."
        )
    try:
        plan = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"Cannot resume {run_dir}: {path.name} is unreadable ({exc})."
        ) from exc
    if not isinstance(plan, dict) or not isinstance(plan.get("facts"), list):
        raise RuntimeError(f"Cannot resume {run_dir}: {path.name} is not a bake plan.")
    return plan


def _check_resume_plan(plan: dict, args, run_dir: Path) -> None:
    stamp = _invocation_stamp(args)
    labels = (
        ("facts_sha256", "facts"),
        ("prompts_sha256", "prompts"),
        ("recipient", "recipient"),
        ("echo_layers", "echo layers"),
        ("recipient_layers", "recipient layers"),
        ("protocol", "protocol"),
        ("seed", "seed"),
        ("key_prefixes", "key prefixes"),
        ("weight_update", "weight update"),
        ("start_weight", "prompt-start weight"),
        ("fallback", "fallback"),
        ("delta_facts_sha256", "Δ facts file"),
        ("layer_order", "layer order"),
    )
    mismatched = []
    for key, label in labels:
        saved = plan.get(key)
        current = stamp[key]
        if key in ("echo_layers", "recipient_layers"):
            # A plan saved before these flags existed scored the 5/7/9 cube.
            if saved is None:
                saved = list(LEGACY_LAYERS)
            try:
                saved_norm = sorted(int(layer) for layer in saved)
            except (TypeError, ValueError):
                mismatched.append(label)
                continue
            if saved_norm != list(current):
                mismatched.append(label)
            continue
        if key == "key_prefixes":
            # A plan saved before --key-prefixes existed used the bare key;
            # a plan saved with prefixes cannot resume (they were removed).
            if int(saved or 0) != int(current):
                mismatched.append(label)
            continue
        if key == "fallback":
            # A plan saved before --fallback existed had none. Without
            # --fallback on the command line, resume keeps the run's own.
            saved = saved or "off"
            if saved != current and not getattr(args, "fallback_given", True):
                args.fallback = saved
                print(f"  resume: keeping this run's fallback ({saved})", flush=True)
                continue
            if saved != current:
                mismatched.append(label)
            continue
        if key == "layer_order":
            # A plan saved before --layer-order existed went up. Without
            # --layer-order on the command line, resume keeps the run's own.
            saved = saved or DEFAULT_LAYER_ORDER
            if saved != current and not getattr(args, "layer_order_given", True):
                args.layer_order = saved
                print(f"  resume: keeping this run's layer order ({saved})", flush=True)
                continue
            if saved != current:
                mismatched.append(label)
            continue
        if key == "start_weight":
            # A plan saved before --start-weight existed used wikitext windows
            # only; one saved with prompt starts on cannot resume (removed).
            if float(saved or 0.0) != float(current):
                mismatched.append(label)
            continue
        if key == "weight_update":
            # A plan saved before --weight-update existed used the exact solve.
            if (saved or "classic") != current:
                mismatched.append(label)
            continue
        if key == "recipient":
            if not _same_recipient(saved, current):
                mismatched.append(label)
            continue
        if saved != current:
            mismatched.append(label)
    if mismatched:
        raise RuntimeError(
            f"Cannot resume {run_dir}: the bake plan does not match this invocation "
            f"({', '.join(mismatched)})."
        )


def _attempt_lists_from_plan(plan: dict) -> list[list[dict]]:
    lists = []
    for fact in plan["facts"]:
        prompt = fact["prompt"]
        cells = fact.get("cells") or []
        if not cells:
            raise RuntimeError(f"bake plan has no cell for {prompt!r}")
        lists.append([_hit_from_plan_cell(prompt, cell) for cell in cells])
    return lists


def _bake_pairs_from_plan(plan: dict):
    pairs = []
    for index, fact in enumerate(plan["facts"]):
        query = {
            "index": index,
            "prompt": fact["prompt"],
            "subject": fact["subject"],
            "answer": fact["answer"],
            "known": False,
            "relation": fact.get("relation") or "",
        }
        pairs.append((query, {"answer": fact["answer"], "index": index}))
    return pairs


def _fresh_cursor(plan: dict) -> dict:
    return {
        "plan_id": plan["plan_id"],
        "next_fact": 0,
        "decided": [],
        "pinned": [],
        "full_hits": int(plan["full_hits"]),
        "full_n": int(plan["full_n"]),
        "kept": [],
        "step": 0,
    }


def _cursor_after_cell(
    cursor: dict,
    plan: dict,
    fact_index: int,
    cell_index: int,
    *,
    kept: bool,
    full_hits: int,
    skip_rest: bool = False,
    skip_cells: list[int] | None = None,
    mechanism: str = "mlp",
) -> dict:
    facts = plan["facts"]
    if not 0 <= fact_index < len(facts):
        raise RuntimeError(f"bake cursor fact {fact_index} is outside the plan")
    cells = facts[fact_index]["cells"]
    if not 0 <= cell_index < len(cells):
        raise RuntimeError(
            f"bake cursor cell {cell_index} is outside fact {fact_index}"
        )
    prompt = facts[fact_index]["prompt"]
    pinned = list(cursor["pinned"])
    kept_rows = [dict(item) for item in cursor["kept"]]
    # Cells decided for this fact so far: earlier unbaked tries, this one,
    # and any cells skipped along with it (same recipient layer, big loss).
    decided_now = {int(index) for index in cursor["decided"]} | {cell_index}
    decided_now |= {int(index) for index in (skip_cells or [])}
    finishes = kept or skip_rest or len(decided_now) >= len(cells)
    if kept:
        if prompt not in pinned:
            pinned.append(prompt)
        row = {"fact_index": fact_index, "cell_index": cell_index}
        if mechanism != "mlp":
            row["mechanism"] = mechanism
        kept_rows.append(row)
        decided: list[int] = []
        next_fact = fact_index + 1
        hits = int(full_hits)
    elif finishes:
        decided = []
        next_fact = fact_index + 1
        hits = int(cursor["full_hits"])
    else:
        decided = sorted(decided_now)
        next_fact = fact_index
        hits = int(cursor["full_hits"])
    return {
        "plan_id": cursor["plan_id"],
        "next_fact": next_fact,
        "decided": decided,
        "pinned": pinned,
        "full_hits": hits,
        "full_n": int(cursor["full_n"]),
        "kept": kept_rows,
        "step": int(cursor.get("step", 0)) + 1,
    }


def _cursor_fits(cursor, plan) -> bool:
    if not isinstance(cursor, dict) or not isinstance(plan, dict):
        return False
    if cursor.get("plan_id") != plan.get("plan_id"):
        return False
    facts = plan.get("facts")
    if not isinstance(facts, list):
        return False
    next_fact = cursor.get("next_fact")
    decided = cursor.get("decided")
    kept = cursor.get("kept")
    pinned = cursor.get("pinned")
    if type(next_fact) is not int or not 0 <= next_fact <= len(facts):
        return False
    if not isinstance(decided, list) or not isinstance(kept, list) or not isinstance(pinned, list):
        return False
    if any(type(prompt) is not str for prompt in pinned):
        return False
    if next_fact == len(facts):
        if decided:
            return False
    else:
        n_cells = len(facts[next_fact].get("cells") or [])
        if any(type(index) is not int or not 0 <= index < n_cells for index in decided):
            return False
    for item in kept:
        if not isinstance(item, dict):
            return False
        fact_index = item.get("fact_index")
        cell_index = item.get("cell_index")
        if type(fact_index) is not int or type(cell_index) is not int:
            return False
        if not 0 <= fact_index < len(facts):
            return False
        cells = facts[fact_index].get("cells") or []
        if not 0 <= cell_index < len(cells):
            return False
    if type(cursor.get("full_hits")) is not int or type(cursor.get("full_n")) is not int:
        return False
    return True


def _cursor_step(cursor) -> int:
    if not isinstance(cursor, dict):
        return -1
    try:
        return int(cursor.get("step", 0))
    except (TypeError, ValueError):
        return -1


def _next_bake_cell(plan: dict, cursor: dict) -> tuple[int, int] | None:
    """Fact and cell to try next. None when every planned cell was decided.

    The cursor moves only after a cell is kept or unbaked, or after a fact
    the current file already answers is skipped. A cell that stopped at
    status "scoring" is still the one this returns.
    """
    facts = plan["facts"]
    fact_index = int(cursor["next_fact"])
    if fact_index < 0 or fact_index > len(facts):
        raise RuntimeError(
            f"bake cursor next fact {fact_index} is outside the plan ({len(facts)} facts)"
        )
    if fact_index == len(facts):
        return None
    decided = {int(index) for index in cursor["decided"]}
    cells = facts[fact_index]["cells"]
    for cell_index in range(len(cells)):
        if cell_index not in decided:
            return fact_index, cell_index
    raise RuntimeError(
        f"bake cursor lists every cell of fact {fact_index} as decided "
        "without moving to the next fact"
    )


def _read_cursor_file(run_dir: Path) -> dict | None:
    path = run_dir / BAKE_CURSOR_NAME
    if not path.is_file():
        return None
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"Cannot resume {run_dir}: {BAKE_CURSOR_NAME} is unreadable ({exc})."
        ) from exc
    if not isinstance(loaded, dict):
        raise RuntimeError(f"Cannot resume {run_dir}: {BAKE_CURSOR_NAME} is not a cursor.")
    return loaded


def _drop_other_plan_cursor(run_dir: Path, plan_id: str) -> None:
    path = run_dir / BAKE_CURSOR_NAME
    if not path.is_file():
        return
    try:
        cursor = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        path.unlink()
        return
    if not isinstance(cursor, dict) or cursor.get("plan_id") != plan_id:
        path.unlink()


def _read_kept_down_proj(path: Path) -> tuple[dict[int, torch.Tensor], dict | None]:
    if not path.is_file():
        return {}, None
    from safetensors import safe_open

    tensors: dict[int, torch.Tensor] = {}
    with safe_open(path, framework="pt", device="cpu") as handle:
        meta = handle.metadata() or {}
        for key in handle.keys():
            if not key.startswith("down_proj_"):
                continue
            layer_text = key[len("down_proj_") :]
            if not layer_text.isdigit():
                continue
            tensors[int(layer_text)] = handle.get_tensor(key)
    cursor = None
    raw = meta.get("cursor")
    if raw:
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict):
            cursor = parsed
    return tensors, cursor


def _write_kept_down_proj(path: Path, layer: int, weight: torch.Tensor, cursor: dict) -> None:
    from safetensors.torch import save_file

    tensors, _old_cursor = _read_kept_down_proj(path)
    stored = {f"down_proj_{item}": tensor for item, tensor in tensors.items()}
    stored[f"down_proj_{int(layer)}"] = weight.detach().cpu().contiguous()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        save_file(
            stored,
            str(tmp),
            metadata={"cursor": json.dumps(cursor, ensure_ascii=False, default=_json_default)},
        )
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _kept_matrix(model, layer: int) -> torch.Tensor:
    weight = model.model.layers[int(layer)].mlp.down_proj.weight
    return weight.detach().cpu().contiguous().clone()


def _install_kept_weights(model, tensors: dict[int, torch.Tensor]) -> None:
    for layer in sorted(tensors):
        install_down_proj(model, layer, tensors[layer])


def _load_resume_checkpoint(run_dir: Path, plan: dict) -> tuple[dict, dict[int, torch.Tensor]]:
    """Cursor to continue from, and every kept down_proj by layer.

    The matrix file is replaced before the cursor file and stores the same
    cursor. If the process dies between those two writes, the matrix cursor
    is newer and that kept cell is not tried again.
    """
    file_cursor = _read_cursor_file(run_dir)
    tensors, weight_cursor = _read_kept_down_proj(run_dir / BAKE_WEIGHT_NAME)
    if tensors and weight_cursor is None:
        raise RuntimeError(
            f"Cannot resume {run_dir}: {BAKE_WEIGHT_NAME} has no cursor."
        )
    same_plan = []
    for cursor in (file_cursor, weight_cursor):
        if isinstance(cursor, dict) and cursor.get("plan_id") == plan.get("plan_id"):
            same_plan.append(cursor)
    if not same_plan:
        return _fresh_cursor(plan), tensors
    same_plan.sort(key=_cursor_step)
    cursor = same_plan[-1]
    if not _cursor_fits(cursor, plan):
        raise RuntimeError(
            f"Cannot resume {run_dir}: the bake cursor does not match the bake plan."
        )
    weight_kept = [item for item in cursor["kept"] if item.get("mechanism", "mlp") == "mlp"]
    if weight_kept and not tensors:
        raise RuntimeError(
            f"Cannot resume {run_dir}: the cursor kept {len(weight_kept)} "
            f"{'write' if len(weight_kept) == 1 else 'writes'} "
            f"but {BAKE_WEIGHT_NAME} is missing."
        )
    return cursor, tensors


def _commit_bake_cursor(
    run_dir: Path,
    cursor: dict,
    weight: torch.Tensor | None = None,
    layer: int | None = None,
) -> None:
    # Weight first. Its metadata is the cursor this keep commits, so a crash
    # before the cursor file lands still continues after this cell. Unbaked
    # cells restore the previous matrix and do not replace the weight file.
    if weight is not None:
        if layer is None:
            raise RuntimeError("a kept down_proj needs its layer")
        _write_kept_down_proj(run_dir / BAKE_WEIGHT_NAME, int(layer), weight, cursor)
    _atomic_write_json(run_dir / BAKE_CURSOR_NAME, cursor)


def _record_edit(args, what: str, **fields) -> None:
    """Add one kept edit (or a save) to the run's edit file (edit_log.py).

    A failure here never stops the run: it is printed and the file is marked
    incomplete, so apply_edits.py will not rebuild from it."""
    run_dir = getattr(args, "run_dir", None)
    if run_dir is None:
        return
    import edit_log

    try:
        getattr(edit_log, f"record_{what}")(args, Path(run_dir), **fields)
    except Exception as exc:  # noqa: BLE001 - the bake must go on
        print(
            f"  WARNING: could not save this edit to {edit_log.EDIT_FILE} ({exc}); "
            "that file is now marked incomplete",
            flush=True,
        )
        edit_log.mark_incomplete(Path(run_dir), f"{what}: {exc}")


def _empty_bake_report(model) -> dict:
    return {
        "n_keys": 0,
        "n_pinned": 0,
        "n_context_keys": 0,
        "algebraic_rel_error": None,
        "subject_output_rel_error": None,
        "pin_output_rel_error": None,
        "context_output_rel_error": None,
        "weight_dtype": str(_module_dtype(model)).replace("torch.", ""),
    }


def _remember_kept(
    plan,
    cursor,
    model,
    kept_by_layer,
    last_by_layer,
    installed_facts,
    sources_by_prompt,
    written_prompts,
) -> None:
    for item in cursor["kept"]:
        fact = plan["facts"][int(item["fact_index"])]
        cell = fact["cells"][int(item["cell_index"])]
        hit = _hit_from_plan_cell(fact["prompt"], cell)
        prompt = hit["prompt"]
        if prompt in written_prompts:
            continue
        meta = _copied_fact_meta(hit)
        if item.get("mechanism", "mlp") != "mlp":
            meta["mechanism"] = item["mechanism"]
        layer = int(hit["recipient_layer"])
        kept_by_layer.setdefault(layer, []).append(meta)
        if layer not in last_by_layer:
            last_by_layer[layer] = _empty_bake_report(model)
        installed_facts.append(meta)
        sources_by_prompt.setdefault(prompt, []).append(meta)
        written_prompts.add(prompt)


def _down_proj_snapshot(model, layer: int) -> dict:
    linear = model.model.layers[layer].mlp.down_proj
    return {
        "weight": linear.weight.detach().cpu().clone(),
        "dtype": _module_dtype(model),
        "device": next(model.parameters()).device,
    }


def _restore_down_proj(model, layer: int, snap: dict) -> None:
    dtype = _module_dtype(model)
    device = next(model.parameters()).device
    if dtype != snap["dtype"] or device.type != snap["device"].type:
        move_model_for_dtype(model, snap["dtype"], snap["device"])
    install_down_proj(model, layer, snap["weight"])


def _score_fallback_try(
    args,
    model,
    tokenizer,
    all_facts: list,
    prompt: str,
    before_hits: int,
    before_n: int,
    same_layer_left: bool,
    heading: str,
    on_batch,
    undo,
    noun: str,
    risk: dict[str, float] | None = None,
) -> dict:
    """Score the file with a fallback in place; keep rule as a weight step. Calls undo() if it does not stay."""
    scored = score_bake_try(
        model,
        tokenizer,
        all_facts,
        before_hits,
        prompt,
        args.max_new_tokens,
        args.batch_size,
        heading=heading,
        on_batch=on_batch,
        loss_limit=(
            args.skip_loss_pct / 100.0 * before_n
            if args.skip_loss_pct > 0 and same_layer_left
            else None
        ),
        target_gate=True,
        risk=risk,
    )
    after_hits = int(scored["hits_at_most"])
    impact = after_hits - before_hits
    matched = next((row for row in scored["rows"] if row["prompt"] == prompt), None)
    hit_now = bool(matched and matched["hit"])
    kept = _bake_step_stays(bool(scored["stopped"]), impact, hit_now)
    if not kept:
        undo()
    if scored.get("target_missed"):
        print(
            f"  target missed after {scored['scored']}/{scored['n']} prompts  removed  {noun}  {prompt!r}",
            flush=True,
        )
    else:
        print(
            f"  impact {'at most ' if scored['stopped'] else ''}{impact:+d}  full file "
            f"{before_hits}/{before_n} -> {after_hits}/{scored['n']}  "
            f"{'HIT' if hit_now else 'miss'}  {'kept' if kept else 'removed'}  {noun}  {prompt!r}",
            flush=True,
        )
    return dict(
        status="scored",
        kept=kept,
        impact=impact,
        stopped=bool(scored["stopped"]),
        target_missed=bool(scored.get("target_missed")),
        scored=int(scored["scored"]),
        hit=hit_now,
        generation=matched["generation"] if matched else "",
        after_hits=after_hits,
        after_n=int(scored["n"]),
        rows=scored["rows"],
    )


def try_mlp_neuron(
    args,
    model,
    tokenizer,
    all_facts: list,
    hit: dict,
    prompt: str,
    subject: str,
    z_star,
    before_hits: int,
    before_n: int,
    same_layer_left: bool,
    heading: str,
    label: dict,
    on_batch=None,
    offset: int = 0,
) -> dict:
    """Try one bake cell as one extra MLP neuron at its recipient layer.

    The neuron sends the layer output at the subject token to z* (mlp_neurons.py),
    or with offset 1 at the first token after the subject, then the file is
    scored with the same keep rule as a weight step. A neuron that does not
    stay is removed again. The other weights do not change.
    """
    import mlp_neurons as mn

    layer = int(hit["recipient_layer"])
    memory = neuron_memory_for(model)
    windows = load_ordinary_windows(tokenizer, args.cache_dir, ORDINARY_TEXT_TOKENS, ORDINARY_SEQ_LEN)
    threshold = getattr(args, "neuron_threshold", None) or mn.DEFAULT_THRESHOLD
    beta = getattr(args, "neuron_beta", None) or mn.DEFAULT_BETA
    info = mn.add_neuron(
        memory,
        tokenizer,
        windows[0::2],
        prompt,
        subject,
        layer,
        z_star,
        label,
        beta=beta,
        threshold=threshold,
        batch_size=ORDINARY_BATCH,
        offset=offset,
    )
    where = "" if not offset else " on the token after the subject"
    out = {
        "offset": int(offset),
        "threshold": info.get("threshold_share"),
        "wiki_leak": info.get("wikitext_leak"),
        "solve_rel_error": info.get("rel_error"),
    }
    if info["status"] == "over-leak":
        out.update(
            status="unsolved",
            reason=f"over the WikiText leak budget ({info['leak_budget']:g})",
            kept=False,
            over_leak=True,
        )
        print(
            f"  MLP neuron{where} not added at L{layer}: WikiText leak "
            f"{'n/a' if info.get('wikitext_leak') is None else format(info['wikitext_leak'], '.3f')}"
            f" stays over {info['leak_budget']:g} up to the top threshold; not scored",
            flush=True,
        )
        return out
    if info["status"] != "added":
        out.update(status="unsolved", reason="no room: the trigger is not positive at the subject", kept=False)
        print(f"  MLP neuron{where} not added at L{layer}: {out['reason']}", flush=True)
        return out
    leak = info.get("wikitext_leak")
    print(
        f"  MLP neuron{where} at L{layer}: fires above {info['threshold_share']:.2f} of its token's trigger"
        f" (WikiText leak {'n/a' if leak is None else format(leak, '.3f')}), "
        f"off z* by {100 * info['rel_error']:.2f}%",
        flush=True,
    )
    out.update(
        _score_fallback_try(
            args,
            model,
            tokenizer,
            all_facts,
            prompt,
            before_hits,
            before_n,
            same_layer_left,
            heading,
            on_batch,
            undo=lambda: memory.pop(layer),
            noun="MLP neuron" + where,
            risk=_collateral_risk(prompt, layer),
        )
    )
    return out


def _restore_run_neurons(model, run_dir: Path, plan: dict, cursor: dict) -> int:
    """On resume: put back the neurons this run kept (only cursor-kept ones of this plan)."""
    import mlp_neurons

    if not (run_dir / mlp_neurons.NEURON_FILE).is_file():
        return 0
    memory = neuron_memory_for(model)
    memory.load(run_dir)
    kept = {
        (int(item["fact_index"]), int(item["cell_index"]))
        for item in cursor["kept"]
        if item.get("mechanism") == "neuron"
    }
    memory.keep_only(
        lambda label: label.get("plan_id") != plan["plan_id"]
        or (int(label.get("fact_index", -1)), int(label.get("cell_index", -1))) in kept
    )
    n = memory.n_neurons()
    print(f"  put back {n} kept MLP neuron(s) from {run_dir.name}", flush=True)
    return n


def _stack_one_layer(
    args: argparse.Namespace,
    events: EventSink,
    model,
    tokenizer,
    bake_pairs,
    attempt_lists: list[list[dict]],
    layer: int,
    all_facts: list,
    pass_index: int,
    save_dir: Path,
    n_targets: int,
    pinned: set[str],
    preserved: dict[str, dict],
    written_prompts: set[str],
    installed_facts: list,
    sources_by_prompt: dict[str, list[dict]],
    before_hits: int,
    before_n: int,
    attempted: int,
) -> tuple[list[tuple[int, dict, list]], int, int, int]:
    fallback_mech = _fallback_mechanism(args)
    fallback_noun = FALLBACK_NOUN.get(fallback_mech or "", "")
    run_dir = getattr(args, "run_dir", None)
    if run_dir is None:
        raise RuntimeError("the stacked bake needs a run directory for its checkpoint")
    run_dir = Path(run_dir)
    if getattr(args, "resume", None):
        plan = _read_bake_plan(run_dir)
        cursor, kept_weights = _load_resume_checkpoint(run_dir, plan)
        attempt_lists = _attempt_lists_from_plan(plan)
        bake_pairs = _bake_pairs_from_plan(plan)
        before_hits = int(cursor["full_hits"])
        before_n = int(cursor["full_n"])
        layer = int(plan["layer"])
        pass_index = int(plan["pass_index"])
        n_targets = int(plan["n_targets"])
        if kept_weights:
            _install_kept_weights(model, kept_weights)
            names = ", ".join(f"L{item}" for item in sorted(kept_weights))
            print(f"  installed kept down_proj {names}", flush=True)
        else:
            print("  no kept down_proj; continuing from the original recipient", flush=True)
        _restore_run_neurons(model, run_dir, plan, cursor)
        import edit_log

        dropped = edit_log.prune_to_cursor(
            run_dir,
            plan["plan_id"],
            {(int(item["fact_index"]), int(item["cell_index"])) for item in cursor["kept"]},
        )
        if dropped:
            print(f"  dropped {dropped} edit(s) the cursor did not keep from {edit_log.EDIT_FILE}", flush=True)
    else:
        plan = _make_bake_plan(
            args,
            attempt_lists,
            bake_pairs,
            layer,
            pass_index,
            n_targets,
            before_hits,
            before_n,
        )
        _atomic_write_json(run_dir / BAKE_PLAN_NAME, plan)
        _drop_other_plan_cursor(run_dir, plan["plan_id"])
        import edit_log

        edit_log.start_pass(run_dir, int(pass_index))
        cursor = _fresh_cursor(plan)
        print(f"  wrote {run_dir / BAKE_PLAN_NAME}", flush=True)
    for prompt_text in cursor["pinned"]:
        pinned.add(prompt_text)
    kept_by_layer: dict[int, list] = {}
    last_by_layer: dict[int, dict] = {}
    _remember_kept(
        plan,
        cursor,
        model,
        kept_by_layer,
        last_by_layer,
        installed_facts,
        sources_by_prompt,
        written_prompts,
    )
    finished = False
    for offset, attempts in enumerate(attempt_lists, start=1):
        if not attempts:
            raise RuntimeError("a stacked fact has no cell to write")
        prompt = attempts[0]["prompt"]
        written_index = attempted + offset
        fact_before_hits = before_hits
        fact_before_n = before_n
        fact_index = offset - 1
        # (recipient layer, token offset) where this fact's neuron cannot meet
        # the WikiText leak budget: no more neuron tries of that fit there for
        # this fact (weight cells stay). Offset 0 is the subject token, 1 the
        # token after it; each fit has its own leak result.
        leak_layers: set[tuple[int, int]] = set()
        neuron_has_next = False
        if fallback_mech == "neuron":
            import mlp_neurons

            neuron_has_next = mlp_neurons.has_token_after_subject(
                tokenizer, prompt, _subject_for_prompt(bake_pairs, prompt)
            )
        for attempt_i, hit in enumerate(attempts):
            pending = _next_bake_cell(plan, cursor)
            if pending is None:
                finished = True
                break
            if pending != (fact_index, attempt_i):
                continue
            if hit["prompt"] != prompt:
                raise RuntimeError(
                    f"cell for {hit['prompt']!r} was queued under {prompt!r}"
                )
            answer = hit["answer"]
            # Verdicts are the last full score of the weights now installed.
            # A resumed process has none until this scores the file once.
            if _known_verdicts(model) is None:
                print(
                    "  scoring the file once to see which facts are already solved",
                    flush=True,
                )
                baseline = score_full_fact_accuracy(
                    model,
                    tokenizer,
                    all_facts,
                    args.max_new_tokens,
                    args.batch_size,
                    events,
                    pass_index,
                    heading="Full fact accuracy before the next try",
                    step=True,
                )
                _remember_verdicts(model, baseline["rows"])
                del baseline
            if _fact_already_solved(model, prompt):
                remaining = len(attempts) - attempt_i
                generation = _known_generation(model, prompt)
                said = f"  {generation!r}" if generation else ""
                print(
                    f"  already solved {prompt!r}; skipping {remaining} cell(s){said}",
                    flush=True,
                )
                events.emit(
                    "write_step",
                    status="solved",
                    already_solved=True,
                    hit=True,
                    generation=generation,
                    index=written_index,
                    n=n_targets,
                    pass_index=pass_index,
                    prompt=prompt,
                    answer=answer,
                    full_before_hits=fact_before_hits,
                    full_before_n=fact_before_n,
                    full_after_hits=fact_before_hits,
                    full_after_n=fact_before_n,
                    skipped_rest=remaining,
                )
                cursor = _cursor_after_cell(
                    cursor,
                    plan,
                    fact_index,
                    attempt_i,
                    kept=False,
                    full_hits=fact_before_hits,
                    skip_rest=True,
                )
                _commit_bake_cursor(run_dir, cursor)
                leave = "fact"
                break
            recipient_layer = int(hit["recipient_layer"])
            print(f"  target  {_copied_fact_line(hit)}", flush=True)

            def _emit_write(status: str, **extra) -> None:
                if status in ("unbaked", "done") and isinstance(report, dict):
                    if report.get("start_spill") is not None:
                        extra.setdefault("start_spill", report["start_spill"])
                events.emit(
                    "write_step",
                    status=status,
                    index=written_index,
                    n=n_targets,
                    pass_index=pass_index,
                    prompt=prompt,
                    answer=answer,
                    recipient_layer=recipient_layer,
                    donor_layer=_layer_or_none(hit["donor_layer"]),
                    echo_layer=int(hit["echo_layer"]),
                    variant=int(hit["variant"]),
                    template=hit["template"],
                    full_before_hits=fact_before_hits,
                    full_before_n=fact_before_n,
                    **_collateral_fields(hit),
                    **extra,
                )

            def _emit_step(**extra) -> None:
                """One scored step of this cell (every α step and the fallback)."""
                events.emit(
                    "bake_step",
                    index=written_index,
                    n=n_targets,
                    pass_index=pass_index,
                    prompt=prompt,
                    answer=answer,
                    recipient_layer=recipient_layer,
                    echo_layer=int(hit["echo_layer"]),
                    variant=int(hit["variant"]),
                    full_before_hits=fact_before_hits,
                    full_before_n=fact_before_n,
                    **extra,
                )

            def _emit_attn(status: str, **extra) -> None:
                events.emit(
                    "write_step",
                    status=status,
                    mechanism=fallback_mech,
                    index=written_index,
                    n=n_targets,
                    pass_index=pass_index,
                    prompt=prompt,
                    answer=answer,
                    recipient_layer=recipient_layer,
                    donor_layer=_layer_or_none(hit["donor_layer"]),
                    echo_layer=int(hit["echo_layer"]),
                    variant=int(hit["variant"]),
                    template=hit["template"],
                    full_before_hits=fact_before_hits,
                    full_before_n=fact_before_n,
                    **_collateral_fields(hit),
                    **extra,
                )

            def _fit_open(offset: int) -> bool:
                """This neuron fit can still be tried at this layer for this fact."""
                if offset and not neuron_has_next:
                    return False
                return (recipient_layer, int(offset)) not in leak_layers

            def _neuron_skipped() -> bool:
                """Every neuron fit of this fact already failed the leak budget at this layer."""
                if fallback_mech != "neuron" or _fit_open(0) or _fit_open(1):
                    return False
                print(
                    f"  no MLP neuron for {_cell_phrase(hit)}: L{recipient_layer} is over "
                    "the WikiText leak budget for this fact",
                    flush=True,
                )
                return True

            def _fallback_try(need_loss: bool = True):
                """This cell as a fallback neuron, after its weight steps were unbaked.

                Neuron: the subject-token fit, then, if it does not stay, the
                same fit on the token after the subject (none when the subject
                is the last token). Returns the last fit tried.

                need_loss False: no skip can follow from this try's loss, so its
                scoring stops as soon as it cannot stay."""
                if fallback_mech is None or _neuron_skipped():
                    return None
                found = None
                if _fit_open(0):
                    found = _one_fallback(need_loss, 0)
                else:
                    print(
                        f"  no subject-token MLP neuron for {_cell_phrase(hit)}: L{recipient_layer} "
                        "is over the WikiText leak budget for this fact",
                        flush=True,
                    )
                if found is not None and found.get("kept"):
                    return found
                if not neuron_has_next:
                    return found
                if not _fit_open(1):
                    print(
                        f"  no next-token MLP neuron for {_cell_phrase(hit)}: L{recipient_layer} "
                        "is over the WikiText leak budget for this fact",
                        flush=True,
                    )
                    return found
                if found is not None:
                    _emit_attn("unbaked", **_attn_fields(found))
                return _one_fallback(need_loss, 1)

            def _one_fallback(need_loss: bool, offset: int):
                where = " on the token after the subject" if offset else ""
                print(f"  trying {_cell_phrase(hit)} as an {fallback_noun}{where}", flush=True)
                _emit_attn("writing", **({"neuron_offset": offset} if offset else {}))
                same_left = need_loss and any(
                    int(attempts[j]["recipient_layer"]) == recipient_layer
                    for j in range(attempt_i + 1, len(attempts))
                )
                label = {
                    "prompt": prompt,
                    "answer": answer,
                    "subject": _subject_for_prompt(bake_pairs, prompt),
                    "cell": _cell_phrase(hit),
                    "echo_layer": int(hit["echo_layer"]),
                    "variant": int(hit["variant"]),
                    "recipient_layer": recipient_layer,
                    "plan_id": plan["plan_id"],
                    "pass_index": int(pass_index),
                    "fact_index": int(fact_index),
                    "cell_index": int(attempt_i),
                }
                if offset:
                    label["token_offset"] = int(offset)
                more = {"offset": offset} if offset else {}
                found = try_mlp_neuron(
                    args,
                    model,
                    tokenizer,
                    all_facts,
                    hit,
                    prompt,
                    label["subject"],
                    z_star,
                    fact_before_hits,
                    fact_before_n,
                    same_left,
                    heading=(
                        f"Full fact accuracy after {fallback_noun}{where} {written_index}/{n_targets} "
                        f"({_cell_phrase(hit)})"
                    ),
                    label=label,
                    on_batch=lambda done, total: _emit_attn("scoring", scored=done, score_n=total),
                    **more,
                )
                if found.get("over_leak"):
                    leak_layers.add((recipient_layer, int(offset)))
                if found.get("status") == "scored":
                    missed = bool(found.get("target_missed"))
                    _emit_step(
                        mechanism=fallback_mech,
                        alpha=None,
                        step=len(alphas) + 1 + int(offset),
                        n_steps=len(alphas) + 1 + int(neuron_has_next),
                        **({"neuron_offset": offset} if offset else {}),
                        hit=bool(found["hit"]),
                        impact=None if missed else found["impact"],
                        impact_at_most=bool(found["stopped"]) and not missed,
                        target_missed=missed,
                        scored=int(found["scored"]),
                        score_n=int(found["after_n"]),
                        kept=bool(found.get("kept")),
                    )
                return found

            def _attn_fields(attn: dict) -> dict:
                fields = {
                    "attn_threshold": attn.get("threshold"),
                    "attn_wiki_max_cos": attn.get("wiki_max_cos"),
                }
                if fallback_mech == "neuron":
                    fields = {
                        "neuron_threshold": attn.get("threshold"),
                        "neuron_wiki_leak": attn.get("wiki_leak"),
                    }
                    if attn.get("offset"):
                        fields["neuron_offset"] = int(attn["offset"])
                if attn.get("status") != "scored":
                    fields["attn_unsolved"] = attn.get("reason") or True
                    return fields
                fields.update(
                    hit=bool(attn["hit"]),
                    generation=attn["generation"],
                    impact=attn["impact"],
                    full_after_hits=attn["after_hits"],
                    full_after_n=attn["after_n"],
                )
                if attn["stopped"]:
                    fields.update(impact_at_most=True, scored=attn["scored"], score_n=attn["after_n"])
                if attn.get("target_missed"):
                    fields.update(
                        impact=None, impact_at_most=False, full_after_hits=None, target_missed=True
                    )
                return fields

            def _keep_fallback(attn: dict) -> None:
                nonlocal before_hits, before_n, cursor
                _remember_verdicts(model, attn["rows"])
                preserved[prompt] = {
                    "hit": bool(attn["hit"]),
                    "generation": attn["generation"],
                    "full_before_hits": fact_before_hits,
                    "full_before_n": fact_before_n,
                    "full_after_hits": attn["after_hits"],
                    "full_after_n": attn["after_n"],
                    "impact": attn["impact"],
                    "mechanism": fallback_mech,
                }
                _emit_attn("done", **_attn_fields(attn))
                before_hits = attn["after_hits"]
                before_n = attn["after_n"]
                pinned.add(prompt)
                written_prompts.add(prompt)
                meta = _copied_fact_meta(hit)
                meta["mechanism"] = fallback_mech
                kept_by_layer.setdefault(recipient_layer, []).append(meta)
                installed_facts.append(meta)
                sources_by_prompt.setdefault(prompt, []).append(meta)
                last_by_layer.setdefault(recipient_layer, _empty_bake_report(model))
                # Neurons first, then the cursor (like the kept matrix).
                memory = neuron_memory_for(model)
                _record_edit(
                    args,
                    "neuron",
                    layer=recipient_layer,
                    neuron=memory.neurons[int(recipient_layer)][-1],
                    dtype=_module_dtype(model),
                    pass_index=int(pass_index),
                    plan_id=plan["plan_id"],
                    fact_index=fact_index,
                    cell_index=attempt_i,
                )
                memory.save(run_dir)
                cursor = _cursor_after_cell(
                    cursor,
                    plan,
                    fact_index,
                    attempt_i,
                    kept=True,
                    full_hits=attn["after_hits"],
                    mechanism=fallback_mech,
                )
                _commit_bake_cursor(run_dir, cursor)

            _emit_write("writing")
            snap = _down_proj_snapshot(model, recipient_layer)
            z_star = _echo_plus_delta(
                answer,
                hit["by_answer"],
                hit["echo_layer"],
                hit["delta"],
                subject=hit.get("subject", ""),
            )
            weight_mode = _weight_update_mode(args)
            alphas = PRESERVED_ALPHAS if weight_mode == "preserved" else (1.0,)
            alpha_index = 0
            retry = None
            report = None
            leave = "cell"

            def _advance_alpha(reason: str = "did not stay") -> bool:
                nonlocal alpha_index
                if retry is None or alpha_index + 1 >= len(alphas):
                    return False
                alpha_index += 1
                print(
                    f"  step α={alphas[alpha_index - 1]:g} {reason}; "
                    f"trying α={alphas[alpha_index]:g}",
                    flush=True,
                )
                return True

            while True:
                if report is None:
                    report = bake_echo_delta(
                        model,
                        tokenizer,
                        bake_pairs,
                        donor_layer=None,
                        echo_layer=None,
                        recipient_layer=recipient_layer,
                        max_new_tokens=args.max_new_tokens,
                        batch_size=args.batch_size,
                        cache_dir=args.cache_dir,
                        save_dir=save_dir,
                        events=events,
                        write_prompts={prompt},
                        z_by_prompt={prompt: z_star},
                        pin_prompts=set(pinned),
                        save=False,
                        score=False,
                        weight_update=weight_mode,
                        alpha=alphas[0],
                        keep_retry=weight_mode == "preserved",
                    )
                    retry = report.pop("update_retry", None)
                else:
                    _restore_down_proj(model, recipient_layer, snap)
                    report = {
                        key: value
                        for key, value in report.items()
                        if key not in ("update_retry", "edit_factors")
                    }
                    report.update(
                        _reinstall_preserved(
                            model,
                            tokenizer,
                            retry,
                            recipient_layer,
                            alphas[alpha_index],
                            args.batch_size,
                        )
                    )
                if report.get("rejected"):
                    if _advance_alpha():
                        continue
                    _restore_down_proj(model, recipient_layer, snap)
                    del snap
                    dtype_name = report.get("weight_dtype") or "stored dtype"
                    max_abs = report.get("weight_max_abs")
                    max_text = f"{max_abs:.4g}" if isinstance(max_abs, (int, float)) else "unknown"
                    print(
                        f"  rejected {_cell_phrase(hit)}: {dtype_name} max abs {max_text}",
                        flush=True,
                    )
                    print(f"  restored L{recipient_layer} down_proj", flush=True)
                    _emit_write(
                        "unbaked",
                        rejected=True,
                        weight_dtype=report.get("weight_dtype"),
                        weight_max_abs=max_abs if isinstance(max_abs, (int, float)) else None,
                        **({"alpha": alphas[alpha_index]} if weight_mode == "preserved" else {}),
                    )
                    attn = _fallback_try(need_loss=False)
                    if attn is not None and attn.get("kept"):
                        _keep_fallback(attn)
                        leave = "fact"
                        break
                    if attn is not None:
                        _emit_attn("unbaked", **_attn_fields(attn))
                    cursor = _cursor_after_cell(
                        cursor,
                        plan,
                        fact_index,
                        attempt_i,
                        kept=False,
                        full_hits=fact_before_hits,
                    )
                    _commit_bake_cursor(run_dir, cursor)
                    if attempt_i + 1 < len(attempts):
                        print(
                            f"  next cell for {prompt!r}: {_cell_phrase(attempts[attempt_i + 1])}",
                            flush=True,
                        )
                    else:
                        print(f"  every cell for {prompt!r} was unbaked", flush=True)
                    leave = "cell"
                    break
                if not report["wrote"] or report["n_keys"] != 1:
                    _restore_down_proj(model, recipient_layer, snap)
                    raise RuntimeError(
                        f"{prompt!r} at L{recipient_layer} solved {report['n_keys']} keys"
                    )

                def _on_batch(done: int, total: int) -> None:
                    _emit_write("scoring", scored=done, score_n=total)

                if _known_verdicts(model) is None:
                    # Resumed runs start without the last full score's verdicts.
                    written_weight = _kept_matrix(model, recipient_layer)
                    _restore_down_proj(model, recipient_layer, snap)
                    print("  scoring the file once to order the tries' scoring", flush=True)
                    baseline = score_full_fact_accuracy(
                        model,
                        tokenizer,
                        all_facts,
                        args.max_new_tokens,
                        args.batch_size,
                        events,
                        pass_index,
                        heading="Full fact accuracy before the next try",
                        step=True,
                    )
                    _remember_verdicts(model, baseline["rows"])
                    del baseline
                    install_down_proj(model, recipient_layer, written_weight)
                    del written_weight
                same_layer_left = any(
                    int(attempts[j]["recipient_layer"]) == recipient_layer
                    for j in range(attempt_i + 1, len(attempts))
                )
                # Only the last step's loss feeds the skip-loss rule; an
                # earlier step that cannot stay just moves to the next α.
                last_step = alpha_index + 1 >= len(alphas)
                scored_full = score_bake_try(
                    model,
                    tokenizer,
                    all_facts,
                    fact_before_hits,
                    prompt,
                    args.max_new_tokens,
                    args.batch_size,
                    heading=(
                        f"Full fact accuracy after write {written_index}/{n_targets} "
                        f"({_cell_phrase(hit)})"
                        + (f" α={alphas[alpha_index]:g}" if weight_mode == "preserved" else "")
                    ),
                    on_batch=_on_batch,
                    loss_limit=(
                        args.skip_loss_pct / 100.0 * fact_before_n
                        if args.skip_loss_pct > 0 and same_layer_left and last_step
                        else None
                    ),
                    target_gate=True,
                    risk=_collateral_risk(prompt, recipient_layer),
                )
                stopped_early = bool(scored_full["stopped"])
                target_missed = bool(scored_full.get("target_missed"))
                after_hits = int(scored_full["hits_at_most"])
                after_n = int(scored_full["n"])
                # When scoring stopped early, impact is an upper bound.
                impact = after_hits - fact_before_hits
                matched = None
                for row in scored_full["rows"]:
                    if row["prompt"] == prompt:
                        matched = row
                        break
                if matched is None:
                    _restore_down_proj(model, recipient_layer, snap)
                    raise RuntimeError(f"full-file retest has no row for {prompt!r}")
                kept_write = _bake_step_stays(stopped_early, impact, bool(matched["hit"]))
                _emit_step(
                    mechanism="weight",
                    alpha=alphas[alpha_index] if weight_mode == "preserved" else None,
                    step=alpha_index + 1,
                    n_steps=len(alphas),
                    hit=bool(matched["hit"]),
                    impact=None if target_missed else impact,
                    impact_at_most=stopped_early and not target_missed,
                    target_missed=target_missed,
                    scored=int(scored_full["scored"]),
                    score_n=after_n,
                    kept=kept_write,
                )
                # A miss that still raises the file is not the end of this cell.
                # Smaller steps are scored before the cell is unbaked.
                missed_fact = (not stopped_early) and impact > 0 and not matched["hit"]
                if not kept_write and _advance_alpha(
                    f"missed the fact at {impact:+d}" if missed_fact else "did not stay"
                ):
                    continue
                if target_missed:
                    print(
                        f"  target missed after {scored_full['scored']}/{after_n} prompts  "
                        f"unbaked  {_cell_phrase(hit)}  {prompt!r}",
                        flush=True,
                    )
                elif stopped_early:
                    print(
                        f"  impact at most {impact:+d} after {scored_full['scored']}/{after_n} "
                        f"prompts  full file {fact_before_hits}/{fact_before_n} -> at most "
                        f"{after_hits}/{after_n}  "
                        f"{'HIT' if matched['hit'] else 'miss'}  unbaked  "
                        f"{_cell_phrase(hit)}  {prompt!r}",
                        flush=True,
                    )
                else:
                    print(
                        f"  impact {impact:+d}  full file {fact_before_hits}/{fact_before_n} "
                        f"-> {after_hits}/{after_n}  "
                        f"{'HIT' if matched['hit'] else 'miss'}  "
                        f"{'kept' if kept_write else 'unbaked'}  "
                        f"{_cell_phrase(hit)}  {prompt!r}",
                        flush=True,
                    )
                if not kept_write:
                    _restore_down_proj(model, recipient_layer, snap)
                    del snap
                    print(f"  restored L{recipient_layer} down_proj", flush=True)
                    loss_limit = args.skip_loss_pct / 100.0 * fact_before_n
                    # An early stop knows only an upper bound on the impact, so
                    # it skips only when even that bound is a big loss.
                    big_loss = args.skip_loss_pct > 0 and -impact > loss_limit
                    weight_fields = {
                        "hit": bool(matched["hit"]),
                        "generation": matched["generation"],
                        "impact": impact,
                        "full_after_hits": after_hits,
                        "full_after_n": after_n,
                        **(
                            {
                                "impact_at_most": True,
                                "scored": int(scored_full["scored"]),
                                "score_n": after_n,
                            }
                            if stopped_early
                            else {}
                        ),
                    }
                    if target_missed:
                        # Only the target was settled: no impact to show.
                        weight_fields.update(
                            impact=None,
                            impact_at_most=False,
                            full_after_hits=None,
                            target_missed=True,
                        )
                    attn = None
                    if fallback_mech is not None and not _neuron_skipped():
                        # Close the weight try's row first; the fallback is its own try.
                        _emit_write("unbaked", **weight_fields)
                        # The fallback's loss matters only when the weight step's
                        # was big too (skip needs both).
                        attn = _fallback_try(need_loss=big_loss)
                        if attn.get("kept"):
                            _keep_fallback(attn)
                            leave = "fact"
                            break
                        # Skip the layer's other cells only if the fallback lost big too.
                        if attn.get("status") == "scored":
                            big_loss = big_loss and args.skip_loss_pct > 0 and -attn["impact"] > loss_limit
                    # A big loss skips only this fact's remaining cells at the
                    # same recipient layer; cells at other layers are still tried.
                    skip_cells = (
                        [
                            j
                            for j in range(attempt_i + 1, len(attempts))
                            if int(attempts[j]["recipient_layer"]) == recipient_layer
                        ]
                        if big_loss
                        else []
                    )
                    skip_fields = (
                        {
                            "skipped_rest": len(skip_cells),
                            "skipped_layer": recipient_layer,
                            "skip_loss_pct": args.skip_loss_pct,
                        }
                        if skip_cells
                        else {}
                    )
                    if attn is None:
                        _emit_write("unbaked", **weight_fields, **skip_fields)
                    else:
                        _emit_attn("unbaked", **_attn_fields(attn), **skip_fields)
                    cursor = _cursor_after_cell(
                        cursor,
                        plan,
                        fact_index,
                        attempt_i,
                        kept=False,
                        full_hits=fact_before_hits,
                        skip_cells=skip_cells,
                    )
                    _commit_bake_cursor(run_dir, cursor)
                    if skip_cells:
                        print(
                            f"  impact {impact:+d} is a loss above {args.skip_loss_pct:g}% "
                            f"of {fact_before_n} (limit {loss_limit:.1f}); skipping "
                            f"{len(skip_cells)} remaining L{recipient_layer} cell(s) for {prompt!r}",
                            flush=True,
                        )
                    if int(cursor["next_fact"]) != fact_index:
                        print(f"  no cells left for {prompt!r}", flush=True)
                        leave = "fact"
                        break
                    pending_next = _next_bake_cell(plan, cursor)
                    if pending_next is not None and pending_next[0] == fact_index:
                        print(
                            f"  next cell for {prompt!r}: "
                            f"{_cell_phrase(attempts[pending_next[1]])}",
                            flush=True,
                        )
                    leave = "cell"
                    break
                kept_weight = _kept_matrix(model, recipient_layer)
                factors = report.pop("edit_factors", None) if isinstance(report, dict) else None
                if factors is None:
                    print("  WARNING: this weight step has no saved update factors", flush=True)
                    import edit_log

                    edit_log.mark_incomplete(run_dir, f"no factors for L{recipient_layer} {prompt!r}")
                else:
                    _record_edit(
                        args,
                        "down_proj",
                        layer=recipient_layer,
                        before=snap["weight"],
                        after=kept_weight,
                        factors=factors,
                        pass_index=int(pass_index),
                        plan_id=plan["plan_id"],
                        fact_index=fact_index,
                        cell_index=attempt_i,
                        label={
                            "prompt": prompt,
                            "answer": answer,
                            "cell": _cell_phrase(hit),
                            "recipient_layer": recipient_layer,
                        },
                    )
                del snap
                _remember_verdicts(model, scored_full["rows"])
                preserved[prompt] = {
                    "hit": bool(matched["hit"]),
                    "generation": matched["generation"],
                    "full_before_hits": fact_before_hits,
                    "full_before_n": fact_before_n,
                    "full_after_hits": after_hits,
                    "full_after_n": after_n,
                    "impact": impact,
                }
                _emit_write(
                    "done",
                    hit=bool(matched["hit"]),
                    generation=matched["generation"],
                    impact=impact,
                    full_after_hits=after_hits,
                    full_after_n=after_n,
                )
                before_hits = after_hits
                before_n = after_n
                pinned.add(prompt)
                written_prompts.add(prompt)
                meta = _copied_fact_meta(hit)
                kept_by_layer.setdefault(recipient_layer, []).append(meta)
                installed_facts.append(meta)
                sources_by_prompt.setdefault(prompt, []).append(meta)
                last_by_layer[recipient_layer] = report
                cursor = _cursor_after_cell(
                    cursor, plan, fact_index, attempt_i, kept=True, full_hits=after_hits
                )
                _commit_bake_cursor(
                    run_dir,
                    cursor,
                    weight=kept_weight,
                    layer=recipient_layer,
                )
                del kept_weight
                leave = "fact"
                break
            if leave == "fact":
                break
        if finished:
            break
    attempted += len(attempt_lists)
    if not kept_by_layer:
        return [(layer, _empty_bake_report(model), [])], before_hits, before_n, attempted
    bundles = []
    for written in sorted(kept_by_layer):
        facts = kept_by_layer[written]
        report = dict(last_by_layer[written])
        report["n_keys"] = len(facts)
        bundles.append((written, report, facts))
    return bundles, before_hits, before_n, attempted


def _resume_run(args: argparse.Namespace) -> dict:
    """Continue a stacked bake from its plan, cursor, and last kept down_proj.

    Does not allocate a run id, does not rewrite run_start, and does not score
    the cube again. The original recipient is loaded and the saved matrix is
    installed. After the remaining cells, the usual full-model save still runs.
    """
    run_dir = Path(args.resume).resolve()
    if not run_dir.is_dir():
        raise RuntimeError(f"Cannot resume {run_dir}: not a run directory.")
    if not (run_dir / BAKE_PLAN_NAME).is_file():
        return _restart_run(args, run_dir)
    plan = _read_bake_plan(run_dir)
    _check_resume_plan(plan, args, run_dir)
    cursor, _kept_weights = _load_resume_checkpoint(run_dir, plan)
    events_path = run_dir / "events.jsonl"
    if not events_path.is_file():
        raise RuntimeError(f"Cannot resume {run_dir}: events.jsonl is missing.")
    pending = _next_bake_cell(plan, cursor)
    if pending is None:
        where = "every planned cell is already decided"
    else:
        fact = plan["facts"][pending[0]]
        where = (
            f"fact {pending[0] + 1}/{len(plan['facts'])}, "
            f"cell {pending[1] + 1}/{len(fact['cells'])} ({fact['prompt']!r})"
        )
    print(f"Resuming {run_dir} at {where}.", flush=True)
    args.run_dir = run_dir
    args.run_id = run_dir.name
    results_dir = run_dir.parent.parent
    events = None
    completed = False
    model = None
    tokenizer = None
    try:
        try:
            _mark_run_index(results_dir, args.run_id, "running")
        except Exception:
            pass
        events = EventSink(events_path, append=True)
        events.emit(
            "resume",
            next_fact=None if pending is None else pending[0],
            cell=None if pending is None else pending[1],
            full_hits=int(cursor["full_hits"]),
            full_n=int(cursor["full_n"]),
            kept=len(cursor["kept"]),
        )
        facts = json.loads(Path(args.facts).read_text(encoding="utf-8"))
        check_fact_subjects(facts)
        torch.manual_seed(args.seed)
        model, tokenizer = load_model(str(args.recipient), args.device, args.cache_dir)
        save_dir = edited_save_dir(args)
        bundles, _before_hits, _before_n, _attempted = _stack_one_layer(
            args,
            events,
            model,
            tokenizer,
            [],
            [],
            int(plan["layer"]),
            facts,
            int(plan["pass_index"]),
            save_dir,
            int(plan["n_targets"]),
            set(),
            {},
            set(),
            [],
            {},
            int(cursor["full_hits"]),
            int(cursor["full_n"]),
            0,
        )
        kept_facts = [
            fact for _layer, _report, layer_facts in bundles for fact in layer_facts
        ]
        save_path = None
        if kept_facts:
            save_path = _save_edited(model, tokenizer, save_dir)
            _record_edit(
                args, "pass_end", model=model, pass_index=int(plan["pass_index"]), saved_to=save_path
            )
        else:
            print(
                "\nEvery write had impact zero or worse and was unbaked. "
                "Weights were left unchanged.",
                flush=True,
            )
        if int(args.passes) > int(plan["pass_index"]):
            print(
                "Resumed bake stopped after this pass. Later passes are not started.",
                flush=True,
            )
        events.emit(
            "stage",
            stage="full_accuracy",
            status="start",
            n=len(facts),
            final=True,
        )
        final_accuracy = score_full_fact_accuracy(
            model,
            tokenizer,
            facts,
            args.max_new_tokens,
            args.batch_size,
            events,
            int(plan["pass_index"]),
            final=True,
        )
        events.emit(
            "stage",
            stage="full_accuracy",
            status="done",
            hits=final_accuracy["hits"],
            n=final_accuracy["n"],
            accuracy=final_accuracy["accuracy"],
            final=True,
        )
        result = {
            "donor": args.donor,
            "recipient": args.recipient,
            "protocol": args.protocol,
            "passes": args.passes,
            "seed": args.seed,
            "resumed": str(run_dir),
            "baked": {
                "wrote": bool(kept_facts),
                "save_path": save_path,
                "facts": kept_facts,
                "n_keys": len(kept_facts),
                "hits": final_accuracy["hits"],
                "n": final_accuracy["n"],
                "accuracy": final_accuracy["accuracy"],
                "rows": [],
            },
            "final_accuracy": final_accuracy,
        }
        out_path = run_dir / "summary.json"
        out_path.write_text(
            json.dumps(result, indent=2, default=_json_default) + "\n",
            encoding="utf-8",
        )
        print(f"\nWrote {out_path}", flush=True)
        events.emit(
            "run_complete",
            resumed=True,
            save_path=save_path,
            summary=_summary_for_event(result),
        )
        completed = True
        try:
            _mark_run_index(results_dir, args.run_id, "done", result)
        except Exception:
            pass
        return result
    except Exception as exc:
        if events is not None and not completed:
            events.emit("error", message=str(exc))
        raise
    finally:
        if not completed:
            try:
                _mark_run_index(results_dir, args.run_id, "error")
            except Exception:
                pass
        if events is not None:
            events.close()
        if model is not None:
            held_model, held_tok = model, tokenizer
            del model, tokenizer
            unload_model(held_model)
            del held_model, held_tok
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def _delta_file_hits(args, model, tokenizer, path: Path) -> list[dict]:
    """The recipient's hits in the --delta-facts file, with their subject keys.

    Their indices are this file's own, apart from the run's facts; only Δ uses them.
    """
    facts = json.loads(path.read_text(encoding="utf-8"))
    check_fact_subjects(facts)
    print(f"\nΔ averages over the recipient's hits in {path.name}:", flush=True)
    data = extract_for_model(
        model,
        tokenizer,
        facts,
        args.max_new_tokens,
        EventSink(None),
        "delta",
        args.batch_size,
        pool=_answer_pool(facts),
    )
    hits = [rec for rec in data["records"] if rec["known"]]
    if not hits:
        raise RuntimeError(f"the recipient answers no fact in {path.name}; no Δ to average")
    print(f"  Δ averages over {len(hits)}/{len(facts)} facts it answers", flush=True)
    return hits


def _recipient_transfer(
    args: argparse.Namespace,
    events: EventSink,
    rng: np.random.Generator,
    facts: list,
    donor_data: dict,
    recipient,
    rec_tok,
    recipient_label: str,
    all_facts: list,
    full_baseline: dict,
    pass_index: int,
    pool: dict[str, list[str]] | None = None,
) -> dict:
    if pool is None:
        pool = _answer_pool(all_facts)
    events.emit("stage", stage="extract_recipient_keys", status="start", n=len(facts))
    print(f"\n=== Recipient recall and keys: {recipient_label} ===", flush=True)
    rec_data = extract_for_model(
        recipient,
        rec_tok,
        facts,
        args.max_new_tokens,
        events,
        "recipient",
        args.batch_size,
        {row["prompt"]: row["generation"] for row in full_baseline["rows"]},
        pool=pool,
    )
    events.emit(
        "stage",
        stage="extract_recipient_keys",
        status="done",
        known=sum(r["known"] for r in rec_data["records"]),
        n=len(facts),
        n_layers=rec_data["n_layers"],
    )

    no_donor = donor_data is None
    if no_donor:
        donor_known = {r["index"] for r in rec_data["records"]}
    else:
        donor_known = {r["index"] for r in donor_data["records"] if r["known"]}
    rec_known = {r["index"] for r in rec_data["records"] if r["known"]}
    both = sorted(donor_known & rec_known)
    if no_donor:
        print(
            f"\nNo donor. Recipient answers {len(rec_known)}/{len(facts)}.",
            flush=True,
        )
    else:
        print(
            f"\nRecall intersection {len(both)}/{len(facts)} "
            f"(donor {len(donor_known)}, recipient {len(rec_known)}).",
            flush=True,
        )
    rec_by_idx = {r["index"]: r for r in rec_data["records"]}
    don_by_idx = {} if no_donor else {r["index"]: r for r in donor_data["records"]}
    pin_recs: list[dict] = []

    gap_idx = sorted(donor_known - rec_known)
    neither = sorted(set(rec_by_idx) - donor_known - rec_known)
    only_recipient = sorted(rec_known - donor_known)
    train_recs = [rec_by_idx[i] for i in gap_idx]
    pin_recs = [rec_by_idx[i] for i in sorted(rec_known)]
    test_recs = train_recs
    if no_donor:
        print(
            f"No donor: training {len(train_recs)} facts "
            "the recipient missed, toward each fact's gold answer.",
            flush=True,
        )
    else:
        print(
            f"Training {len(train_recs)} facts the donor answered "
            f"and the recipient missed.",
            flush=True,
        )
        print(
            f"  left out {len(neither)} neither answered, "
            f"{len(both)} both answered, "
            f"{len(only_recipient)} only the recipient answered.",
            flush=True,
        )
    for rec in train_recs:
        print(f"  train  {rec['prompt']!r}  ({rec['answer']})", flush=True)
    if pin_recs:
        print(
            f"  leaving {len(pin_recs)} facts unchanged; this model already answers them:",
            flush=True,
        )
        for rec in pin_recs:
            print(f"  keep   {rec['prompt']!r}  ({rec['answer']})", flush=True)

    test_pairs = build_correct_pairs(test_recs)
    if pin_recs:
        bake_pairs = list(test_pairs) + build_correct_pairs(pin_recs)
    else:
        bake_pairs = test_pairs
    if not test_pairs:
        events.emit("error", message="No pairs. Each relation needs two different answers.")
        raise SystemExit("No pairs. Each relation needs two facts with different answers.")
    covered = {query["index"] for query, _donor in test_pairs}
    donor_answers_used = {normalize_text(donor["answer"]) for _query, donor in test_pairs}
    same_answer = all(
        normalize_text(query["answer"]) == normalize_text(donor["answer"])
        for query, donor in test_pairs
    )
    pair_kind = "correct-answer" if same_answer else "swap"
    print(
        f"Test {pair_kind} pairs: {len(test_pairs)}  "
        f"queries covered: {len(covered)}/{len(test_recs)}  "
        f"target answers used: {len(donor_answers_used)}/{len(distinct_answers(test_recs))}",
        flush=True,
    )

    # No donor: Δ averages over the facts the recipient already answers, whose
    # subject keys do lead to their answer. With a donor, over the trained
    # facts the Procrustes map is fitted on.
    delta_recs = list(pin_recs) if no_donor else list(train_recs)
    delta_path = getattr(args, "delta_facts", None)
    if delta_path is not None:
        delta_recs = _delta_file_hits(args, recipient, rec_tok, Path(delta_path))
    elif no_donor:
        if not delta_recs:
            raise SystemExit("The recipient answers no fact in --facts, so there is no Δ to average.")
        print(f"\nΔ averages over the {len(delta_recs)} facts the recipient answers.", flush=True)
    # Δ's own rows go last, so each --facts answer keeps its own echo prompt.
    echo_records = (
        list(train_recs) + [donor for _query, donor in test_pairs] + delta_recs
    )
    echo_rows = distinct_echo_rows(echo_records)
    echo_answers = [row["answer"] for row in echo_rows]
    templates = list(args.echo_prompts)
    events.emit(
        "stage",
        stage="extract_echo_keys",
        status="start",
        n=len(echo_answers),
        n_templates=len(templates),
    )
    print(
        f"\n=== Echo prompts on recipient copy: {len(echo_answers)} answers "
        f"× {len(templates)} prompts ===",
        flush=True,
    )
    echo_sets = extract_echo_keys(
        recipient,
        rec_tok,
        echo_records,
        templates,
        args.batch_size,
        events,
        pool=_echo_pool(args),
    )
    if _echo_scale(args) != 1.0:
        scale_echo_answer_part(echo_sets, delta_recs, _echo_scale(args))
        print(
            f"  echo scale {_echo_scale(args):g}: z* = mean key + "
            f"{_echo_scale(args):g} x (echo - mean echo)",
            flush=True,
        )
    events.emit(
        "stage",
        stage="extract_echo_keys",
        status="done",
        n=len(echo_answers),
        n_templates=len(echo_sets),
    )

    if no_donor:
        donor_layers = []
    else:
        donor_layers = cube_layers(donor_data["n_layers"], "Donor")
        donor_layers = donor_layers[:1]
    echo_layers = cube_layers(
        rec_data["n_layers"], "Repeat after me", _selected_echo_layers(args)
    )
    rec_layers = cube_layers(
        rec_data["n_layers"], "Recipient", _selected_recipient_layers(args)
    )
    recipient_order = _scored_recipient_layers(rec_layers)
    recipient_axis = [layer for layer in rec_layers if layer in set(recipient_order)]
    donor_labels = ", ".join(f"L{layer}" for layer in donor_layers)
    echo_labels = ", ".join(f"L{layer}" for layer in echo_layers)
    recipient_labels = ", ".join(f"L{layer}" for layer in recipient_axis)
    n_runs = max(1, len(donor_layers)) * len(echo_layers) * len(recipient_order)
    donor_axis = f"donor [{donor_labels}] × " if donor_layers else ""
    print(
        f"Cube: {donor_axis}echo [{echo_labels}] × recipient [{recipient_labels}] = {n_runs} runs, "
        f"each fitting and scoring {len(echo_sets)} echo prompts "
        f"with that prompt's own Δ",
        flush=True,
    )
    print(
        "This pass scores every cell, then bakes every fact any cell "
        "and prompt answered, one at a time, trying that fact's cells "
        + ("highest" if _layer_order(args) == "down" else "lowest")
        + " recipient layer first and retesting the full file "
        "after each write.",
        flush=True,
    )
    held = [query for query, _donor in test_pairs if query.get("known")]
    if held:
        print(
            f"Holding out {len(held)} facts the model already answers; "
            "they are not checked at each layer:",
            flush=True,
        )
        for query in held:
            print(f"  hold  {query['prompt']!r}  ({query['answer']})", flush=True)

    events.emit(
        "setup",
        no_donor=no_donor,
        donor_recall=None if no_donor else sum(r["known"] for r in donor_data["records"]),
        recipient_recall=sum(r["known"] for r in rec_data["records"]),
        protocol=args.protocol,
        mutual_recall=len(both),
        n_facts=len(facts),
        n_train=len(train_recs),
        n_test_facts=len(test_recs),
        n_test_pairs=len(test_pairs),
        donor_layers=donor_layers,
        echo_layers=echo_layers,
        recipient_layers=recipient_axis,
        echo_source_layers=echo_layers,
        donor_n_layers=None if no_donor else donor_data["n_layers"],
        recipient_n_layers=rec_data["n_layers"],
    )

    if no_donor:
        donor_ks, donor_pca_mu, donor_pca_comp = None, None, None
    else:
        donor_ks, donor_pca_mu, donor_pca_comp = keyspace_for_model(
            donor_data["records"], donor_data["n_layers"]
        )
    rec_ks, rec_pca_mu, rec_pca_comp = keyspace_for_model(
        rec_data["records"], rec_data["n_layers"]
    )
    echo_ks = echo_keyspace(echo_sets, rec_data["n_layers"])
    events.emit(
        "keyspace",
        donor=None if no_donor else {"n_layers": donor_data["n_layers"], "facts": donor_ks},
        echo={
            "n_layers": rec_data["n_layers"],
            "n_prompts": len(echo_sets),
            "facts": echo_ks,
        },
        recipient={"n_layers": rec_data["n_layers"], "facts": rec_ks},
    )
    donor_ks_bit = "" if no_donor else f"{donor_data['n_layers']} donor layers, "
    print(
        f"Emitted keyspace PCA ({donor_ks_bit}"
        f"{rec_data['n_layers']} recipient layers, {len(echo_ks)} repeat-after-me traces)",
        flush=True,
    )

    summary_rows = []
    best = None
    fact_hits: list[dict] = []
    run_i = 0
    template_best = [
        {
            "variant": pack["variant"],
            "template": pack["template"],
            "echo_delta_accuracy": float("nan"),
            "echo_delta_hits": 0,
            "echo_delta_n": 0,
            "echo_delta_donor_layer": None,
            "echo_delta_echo_layer": None,
            "echo_delta_recipient_layer": None,
            "delta_norm": None,
        }
        for pack in echo_sets
    ]

    scored_pairs, n_held = _pairs_to_score(test_pairs)
    bake_subjects = getattr(args, "bake_subjects", None)
    if bake_subjects:
        # Only these subjects can be baked, so only their prompts need trial
        # answers in each cell. Δ still averages over all of delta_recs.
        n_all = len(scored_pairs)
        scored_pairs = only_subject_pairs(scored_pairs, bake_subjects)
        print(
            f"\n--bake-subject {', '.join(bake_subjects)}: each cube cell generates trial "
            f"answers for {len(scored_pairs)} of {n_all} missed prompts; "
            f"Δ is still averaged over all {len(delta_recs)}",
            flush=True,
        )
    cube_store = CubeCellStore(args, recipient_label, pass_index)
    for lB in recipient_order:
        for lD in donor_layers or [None]:
            if lD is None:
                s = None
                mapped_by_index = _own_recipient_keys((delta_recs,), lB)
            else:
                Z_A_train = keys_matrix([don_by_idx[r["index"]] for r in train_recs], lD)
                print(f"\n=== Fit donor L{lD} -> recipient L{lB} ===", flush=True)
                events.emit(
                    "stage",
                    stage="fit_procrustes",
                    status="start",
                    donor_layer=lD,
                    recipient_layer=lB,
                )
                Z_B_train = keys_matrix(train_recs, lB)
                mu_A, mu_B, R, s = fit_procrustes(Z_A_train, Z_B_train)
                print(f"  scale s={s:.4f}  R shape={tuple(R.shape)}  train n={len(train_recs)}", flush=True)

                viz_recs = train_recs
                Z_A_viz = keys_matrix([don_by_idx[r["index"]] for r in viz_recs], lD)
                Z_B_viz = keys_matrix(viz_recs, lB)
                mapped_by_index = _mapped_donor_keys(
                    (viz_recs, delta_recs), don_by_idx, lD, mu_A, mu_B, R, s
                )
                mapped = np.stack([mapped_by_index[rec["index"]] for rec in viz_recs], axis=0)
                naive = naive_map_to_recipient(Z_A_viz, mu_A, mu_B, s)
                pca_payload = pca_event_payload(viz_recs, mapped, naive, Z_B_viz, lD, lB)
                events.emit("pca", **pca_payload)
                donor_xy = project_pca(Z_A_viz, donor_pca_mu, donor_pca_comp)
                recip_xy = project_pca(Z_B_viz, rec_pca_mu, rec_pca_comp)
                before_xy = project_pca(naive, rec_pca_mu, rec_pca_comp)
                after_xy = project_pca(mapped, rec_pca_mu, rec_pca_comp)
                map_points = []
                for i, rec in enumerate(viz_recs):
                    map_points.append(
                        {
                            "index": rec["index"],
                            "label": rec["subject"],
                            "answer": rec.get("answer", ""),
                            "relation": rec.get("relation", ""),
                            "known": bool(rec.get("known", True)),
                            "donor_xy": [float(donor_xy[i, 0]), float(donor_xy[i, 1])],
                            "recipient_xy": [float(recip_xy[i, 0]), float(recip_xy[i, 1])],
                            "before_xy": [float(before_xy[i, 0]), float(before_xy[i, 1])],
                            "after_xy": [float(after_xy[i, 0]), float(after_xy[i, 1])],
                        }
                    )
                events.emit(
                    "map_projections",
                    donor_layer=lD,
                    recipient_layer=lB,
                    points=map_points,
                )
                events.emit(
                    "stage",
                    stage="fit_procrustes",
                    status="done",
                    donor_layer=lD,
                    recipient_layer=lB,
                    scale=float(s),
                    r_shape=list(R.shape),
                    mean_pair_dist_before=pca_payload["mean_pair_dist_before"],
                    mean_pair_dist_after=pca_payload["mean_pair_dist_after"],
                )

            for lE in echo_layers:
                run_i += 1
                n_templates = len(echo_sets)
                print(
                    f"\n=== {_donor_bit(lD, 'Donor L')}echo L{lE} -> recipient L{lB} ({run_i}/{n_runs}) ===",
                    flush=True,
                )
                deltas = []
                for pack in echo_sets:
                    delta = mean_donor_echo_delta(
                        delta_recs, mapped_by_index, pack["by_answer"], lE
                    )
                    deltas.append(delta)
                    print(
                        f"  prompt {pack['variant'] + 1}/{n_templates} "
                        f"||Δ||={float(np.linalg.norm(delta)):.4f}  {pack['template']}",
                        flush=True,
                    )
                conditions = [
                    (
                        f"echo+Δ prompt {pack['variant'] + 1}/{n_templates}: {pack['template']}",
                        f"echo_delta_{pack['variant']}",
                        _shifted_vec_getter(pack["by_answer"], lE, delta),
                    )
                    for pack, delta in zip(echo_sets, deltas)
                ]
                events.emit(
                    "stage",
                    stage="swap_and_score",
                    status="start",
                    donor_layer=lD,
                    echo_layer=lE,
                    recipient_layer=lB,
                    pair_index=run_i,
                    n_pairs=n_runs,
                )
                texts = cube_store.texts(
                    (lD, lE, lB),
                    recipient,
                    rec_tok,
                    scored_pairs,
                    conditions,
                    args.max_new_tokens,
                    args.batch_size,
                    [lB],
                )
                scored = evaluate_conditions(
                    scored_pairs,
                    conditions,
                    texts,
                    lB,
                    events,
                    lD,
                    lE,
                    n_held=n_held,
                    pool=pool,
                    saved_hits=cube_store.saved_hits,
                )
                cube_store.save_hits(scored)
                prompt_stats = []
                best_shifted = None
                for pack, delta, shifted in zip(echo_sets, deltas, scored):
                    stat = {
                        "variant": pack["variant"],
                        "template": pack["template"],
                        "delta_norm": float(np.linalg.norm(delta)),
                        "echo_delta_hits": shifted["hits"],
                        "echo_delta_n": shifted["n"],
                        "echo_delta_accuracy": shifted["accuracy"],
                        "echo_delta_hits_unknown": shifted["hits_unknown"],
                        "echo_delta_n_unknown": shifted["n_unknown"],
                    }
                    prompt_stats.append(stat)
                    if best_shifted is None or _better_accuracy(
                        shifted["accuracy"], best_shifted["echo_delta_accuracy"]
                    ):
                        best_shifted = {
                            **stat,
                            "rows": shifted["rows"],
                            "delta": delta,
                            "by_answer": pack["by_answer"],
                        }
                    slot = template_best[pack["variant"]]
                    if shifted["n"] and _better_accuracy(
                        shifted["accuracy"], slot["echo_delta_accuracy"]
                    ):
                        slot["echo_delta_accuracy"] = shifted["accuracy"]
                        slot["echo_delta_hits"] = shifted["hits"]
                        slot["echo_delta_n"] = shifted["n"]
                        slot["echo_delta_donor_layer"] = lD
                        slot["echo_delta_echo_layer"] = lE
                        slot["echo_delta_recipient_layer"] = lB
                        slot["delta_norm"] = stat["delta_norm"]
                    hit_sink = fact_hits
                    if hit_sink is not None:
                        for scored_row in shifted["rows"]:
                            if not scored_row.get("hit"):
                                continue
                            hit_sink.append(
                                _echo_delta_hit(
                                    scored_row,
                                    lD,
                                    lE,
                                    lB,
                                    pack,
                                    delta,
                                    shifted["accuracy"],
                                )
                            )

                if best_shifted is None:
                    raise RuntimeError("No echo prompt to fit Δ on.")
                row = {
                    "donor_layer": lD,
                    "echo_layer": lE,
                    "recipient_layer": lB,
                    "scale": s,
                    "echo_delta_accuracy": best_shifted["echo_delta_accuracy"],
                    "echo_delta_hits": best_shifted["echo_delta_hits"],
                    "echo_delta_variant": best_shifted["variant"],
                    "echo_delta_template": best_shifted["template"],
                    "echo_delta_norm": best_shifted["delta_norm"],
                    "echo_accuracy": None,
                    "echo_hits": None,
                    "echo_prompt_variant": None,
                    "echo_prompt_template": None,
                    "echo_prompts": prompt_stats,
                    "echo_delta_hits_unknown": best_shifted["echo_delta_hits_unknown"],
                    "echo_delta_n_unknown": best_shifted["echo_delta_n_unknown"],
                    "echo_hits_unknown": None,
                    "echo_n_unknown": None,
                    "n_pairs": best_shifted["echo_delta_n"],
                }
                summary_rows.append(row)
                print(
                    f"  scores: echo+Δ={best_shifted['echo_delta_hits']}/{best_shifted['echo_delta_n']} "
                    f"({best_shifted['echo_delta_accuracy']:.3f}) "
                    f"prompt {best_shifted['variant'] + 1}/{n_templates}",
                    flush=True,
                )
                print("  echo+Δ by prompt:", flush=True)
                for stat in prompt_stats:
                    print(
                        f"    [{stat['variant'] + 1}] {stat['echo_delta_hits']}/{stat['echo_delta_n']} "
                        f"({stat['echo_delta_accuracy']:.3f})  ||Δ||={stat['delta_norm']:.4f}  "
                        f"{stat['template']}",
                        flush=True,
                    )
                if best_shifted["echo_delta_n_unknown"]:
                    unknown_label = "echo+Δ corrected facts the recipient had missed"
                    print(
                        f"  {unknown_label}: "
                        f"{best_shifted['echo_delta_hits_unknown']}/{best_shifted['echo_delta_n_unknown']}",
                        flush=True,
                    )
                if scored_pairs:
                    print(
                        f"  reading trial subject keys at L{lB} for {len(scored_pairs)} prompts",
                        flush=True,
                    )
                    getter = _shifted_vec_getter(
                        best_shifted["by_answer"], lE, best_shifted["delta"]
                    )
                    trace_rows = [
                        {
                            "index": query["index"],
                            "subject": query["subject"],
                            "relation": query.get("relation", ""),
                            "prompt": query["prompt"],
                            "answer": donor["answer"],
                        }
                        for query, donor in scored_pairs
                    ]
                    hidden = capture_subject_hidden(
                        recipient,
                        rec_tok,
                        [row["prompt"] for row in trace_rows],
                        [row["subject"] for row in trace_rows],
                        args.batch_size,
                        [lB],
                        [getter(donor) for _query, donor in scored_pairs],
                    )
                    emit_recipient_trace(
                        events,
                        "trial",
                        trace_rows,
                        hidden,
                        rec_data["n_layers"],
                        rec_pca_mu,
                        rec_pca_comp,
                        donor_layer=lD,
                        echo_layer=lE,
                        recipient_layer=lB,
                        variant=int(best_shifted["variant"]),
                    )
                events.emit(
                    "layer_pair",
                    **{k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in row.items()},
                )
                events.emit(
                    "stage",
                    stage="swap_and_score",
                    status="done",
                    donor_layer=lD,
                    echo_layer=lE,
                    recipient_layer=lB,
                    echo_delta_accuracy=row["echo_delta_accuracy"],
                    echo_delta_variant=row["echo_delta_variant"],
                    echo_accuracy=row["echo_accuracy"],
                )
                if best is None or _better_accuracy(
                    row["echo_delta_accuracy"], best["echo_delta_accuracy"]
                ):
                    best = dict(row)
                    best["delta"] = np.array(best_shifted["delta"], dtype=np.float32, copy=True)
                    best["echo_by_answer"] = best_shifted["by_answer"]
                    best["echo_delta_rows"] = best_shifted["rows"]
                    events.emit(
                        "best",
                        donor_layer=best["donor_layer"],
                        echo_layer=best["echo_layer"],
                        recipient_layer=best["recipient_layer"],
                        echo_delta_accuracy=best["echo_delta_accuracy"],
                        echo_delta_hits=best["echo_delta_hits"],
                        echo_delta_variant=best["echo_delta_variant"],
                        echo_delta_template=best["echo_delta_template"],
                        echo_accuracy=best["echo_accuracy"],
                        echo_hits=best["echo_hits"],
                        n_pairs=best["n_pairs"],
                    )

    if cube_store.reused:
        print(
            f"\nCube checkpoint: reused {cube_store.reused} of {n_runs} cells "
            f"from {CUBE_CELLS_DIR}/, generated {cube_store.written}.",
            flush=True,
        )
    if best is None or "delta" not in best:
        raise RuntimeError("No echo+Δ cell to bake.")
    n_best = len(next(iter(_best_cell_facts(best).values()), []))
    by_layer = _all_hit_facts(best, fact_hits)
    bake_subjects = getattr(args, "bake_subjects", None)
    if bake_subjects:
        n_before = sum(len(facts) for facts in by_layer.values())
        by_layer = only_bake_subjects(by_layer, bake_subjects)
        fact_hits = [hit for hit in fact_hits if hit.get("subject", "") in set(bake_subjects)]
        n_after = sum(len(facts) for facts in by_layer.values())
        print(
            f"\n--bake-subject {', '.join(bake_subjects)}: baking {n_after} of "
            f"{n_before} answered facts; the rest only set Δ.",
            flush=True,
        )
    if by_layer:
        _log_collateral(
            args,
            events,
            recipient,
            rec_tok,
            fact_hits,
            bake_pairs,
            full_baseline["rows"],
            pass_index,
        )
    n_all = sum(len(facts) for facts in by_layer.values())
    if n_all > n_best:
        print(
            f"\nBake targets: {n_best} facts the winning cell's prompt answered, "
            f"plus {n_all - n_best} more that another cell or prompt answered.",
            flush=True,
        )
    if not by_layer:
        print(
            "\nNo echo+Δ adjustment succeeded. Model weights were not changed.",
            flush=True,
        )
        events.emit(
            "stage",
            stage="bake_memit",
            status="skipped",
            donor_layer=best["donor_layer"],
            echo_layer=best["echo_layer"],
            recipient_layer=best["recipient_layer"],
            echo_delta_hits=best["echo_delta_hits"],
        )
        baked = {
            "donor_layer": best["donor_layer"],
            "echo_layer": best["echo_layer"],
            "recipient_layer": best["recipient_layer"],
            "layers": [],
            "facts": [],
            "n_keys": 0,
            "n_pinned": 0,
            "wrote": False,
            "save_path": None,
            "hits": 0,
            "n": len(test_pairs),
            "accuracy": 0.0,
            "algebraic_rel_error": None,
            "subject_output_rel_error": None,
            "pin_output_rel_error": None,
            "rows": [],
        }
    else:
        save_dir = edited_save_dir(args)
        n_targets = sum(len(facts) for facts in by_layer.values())
        print(
            f"\n=== Bake {n_targets} echo+Δ facts, each trying every cell and "
            f"prompt that answered it, {'highest' if _layer_order(args) == 'down' else 'lowest'} "
            "recipient layer first ===",
            flush=True,
        )
        events.emit(
            "stage",
            stage="bake_memit",
            status="start",
            donor_layer=best["donor_layer"],
            echo_layer=best["echo_layer"],
            recipient_layer=best["recipient_layer"],
            echo_delta_accuracy=best["echo_delta_accuracy"],
            n_succeeded=n_targets,
            recipient_layers=sorted(by_layer),
        )
        layer_reports = []
        installed_facts = []
        sources_by_prompt: dict[str, list[dict]] = {}
        written_prompts: set[str] = set()
        preserved: dict[str, dict] = {}
        pinned: set[str] = set()
        attempted = 0
        before_hits = 0
        before_n = 0
        if int(full_baseline["n"]) != len(all_facts):
            raise RuntimeError(
                f"full-file baseline is {full_baseline['hits']}/{full_baseline['n']} "
                f"but the fact list has {len(all_facts)}"
            )
        before_hits = int(full_baseline["hits"])
        before_n = int(full_baseline["n"])
        print(
            "  one key at a time: full-file retest after each write; "
            "an impact of zero or worse unbakes that layer, then the next cell "
            "that hit the same fact; a step that raises the file but misses "
            "the fact tries a smaller step, then the next cell; a fact the "
            "current file already answers is skipped"
            + (
                f"; a loss above {args.skip_loss_pct:g}% of the file skips "
                "that fact's remaining cells at the same recipient layer"
                if args.skip_loss_pct > 0
                else ""
            ),
            flush=True,
        )
        update_mode = _weight_update_mode(args)
        print(
            "  weight update: preserved (shrunk covariance, bare prompt, held keys"
            + "; step 1, 3/4, 1/2, 1/4, 1/8"
            + ")"
            if update_mode == "preserved"
            else "  weight update: classic (exact least squares)",
            flush=True,
        )
        prompts = [query["prompt"] for query, _donor in test_pairs]
        answers = [donor["answer"] for _query, donor in test_pairs]
        for layer in sorted(by_layer):
            owned_facts = by_layer[layer]
            if not owned_facts:
                continue
            print(
                f"\n=== Bake echo+Δ into mlp.down_proj ({len(owned_facts)} facts, "
                "one at a time) ===",
                flush=True,
            )
            events.emit(
                "bake_layer",
                status="start",
                recipient_layer=layer,
                n_keys=len(owned_facts),
                prompts=[hit["prompt"] for hit in owned_facts],
                answers=[hit["answer"] for hit in owned_facts],
                stacked=True,
                n_targets=n_targets,
            )
            layer_bundles, before_hits, before_n, attempted = _stack_one_layer(
                args,
                events,
                recipient,
                rec_tok,
                bake_pairs,
                [
                    _ordered_fact_attempts(hit, fact_hits, _layer_order(args) == "down")
                    for hit in owned_facts
                ],
                layer,
                all_facts,
                pass_index,
                save_dir,
                n_targets,
                pinned,
                preserved,
                written_prompts,
                installed_facts,
                sources_by_prompt,
                before_hits,
                before_n,
                attempted,
            )
            for written_layer, report, layer_facts in layer_bundles:
                if written_layer != layer and layer_facts:
                    events.emit(
                        "bake_layer",
                        status="start",
                        recipient_layer=written_layer,
                        n_keys=len(layer_facts),
                        prompts=[fact["prompt"] for fact in layer_facts],
                        answers=[fact["answer"] for fact in layer_facts],
                        stacked=True,
                        n_targets=n_targets,
                    )
                layer_report = {
                    "recipient_layer": written_layer,
                    "n_keys": report["n_keys"],
                    "n_pinned": report["n_pinned"],
                    "n_context_keys": report["n_context_keys"],
                    "algebraic_rel_error": report["algebraic_rel_error"],
                    "subject_output_rel_error": report["subject_output_rel_error"],
                    "pin_output_rel_error": report["pin_output_rel_error"],
                    "context_output_rel_error": report["context_output_rel_error"],
                    "weight_dtype": report["weight_dtype"],
                    "facts": layer_facts,
                }
                if "alpha" in report:
                    layer_report["alpha"] = report["alpha"]
                layer_reports.append(layer_report)
                events.emit(
                    "bake_layer",
                    status="done",
                    recipient_layer=written_layer,
                    n_keys=report["n_keys"],
                    n_pinned=report["n_pinned"],
                    n_context_keys=report["n_context_keys"],
                    subject_output_rel_error=report["subject_output_rel_error"],
                    pin_output_rel_error=report["pin_output_rel_error"],
                    context_output_rel_error=report["context_output_rel_error"],
                )
        kept_keys = sum(item["n_keys"] for item in layer_reports)
        if kept_keys:
            print(
                f"  reading baked subject keys for {len(rec_data['records'])} facts",
                flush=True,
            )
            baked_records = rec_data["records"]
            baked_hidden = capture_subject_hidden(
                recipient,
                rec_tok,
                [rec["prompt"] for rec in baked_records],
                [rec["subject"] for rec in baked_records],
                args.batch_size,
            )
            emit_recipient_trace(
                events,
                "bake",
                baked_records,
                baked_hidden,
                rec_data["n_layers"],
                rec_pca_mu,
                rec_pca_comp,
            )
            save_path = _save_edited(recipient, rec_tok, save_dir)
            _record_edit(args, "pass_end", model=recipient, pass_index=int(pass_index), saved_to=save_path)
            print("\nFacts written:", flush=True)
            for fact in installed_facts:
                print(f"  {_copied_fact_line(fact)}", flush=True)
            scored = _score_no_hook(
                recipient,
                rec_tok,
                test_pairs,
                prompts,
                answers,
                written_prompts,
                args.max_new_tokens,
                args.batch_size,
                events,
                None,
                None,
                None,
                sources_by_prompt,
                preserved,
                pool=pool,
            )
        else:
            print(
                "\nEvery write had impact zero or worse and was unbaked. "
                "Weights were left unchanged.",
                flush=True,
            )
            save_path = None
            scored = {"hits": 0, "n": len(prompts), "accuracy": 0.0, "rows": []}
        baked = {
            "donor_layer": None,
            "echo_layer": None,
            "recipient_layer": None,
            "layers": layer_reports,
            "facts": installed_facts,
            "n_keys": kept_keys,
            "n_pinned": layer_reports[-1]["n_pinned"],
            "wrote": bool(kept_keys),
            "save_path": save_path,
            "hits": scored["hits"],
            "n": scored["n"],
            "accuracy": scored["accuracy"],
            "rows": scored["rows"],
            "algebraic_rel_error": layer_reports[-1]["algebraic_rel_error"],
            "subject_output_rel_error": layer_reports[-1]["subject_output_rel_error"],
            "pin_output_rel_error": layer_reports[-1]["pin_output_rel_error"],
        }
    if baked.get("wrote"):
        bake_status = "done"
    else:
        bake_status = "skipped"
    events.emit(
        "stage",
        stage="bake_memit",
        status=bake_status,
        donor_layer=baked.get("donor_layer"),
        echo_layer=baked.get("echo_layer"),
        recipient_layer=baked.get("recipient_layer"),
        hits=baked["hits"],
        n=baked["n"],
        accuracy=baked["accuracy"],
        save_path=baked["save_path"],
        algebraic_rel_error=baked.get("algebraic_rel_error"),
        subject_output_rel_error=baked.get("subject_output_rel_error"),
        wrote=baked.get("wrote", False),
        layers=[
            {
                "recipient_layer": layer["recipient_layer"],
                "n_keys": layer["n_keys"],
                "n_pinned": layer["n_pinned"],
                "n_context_keys": layer.get("n_context_keys", 0),
                "algebraic_rel_error": layer["algebraic_rel_error"],
                "subject_output_rel_error": layer["subject_output_rel_error"],
                "context_output_rel_error": layer.get("context_output_rel_error"),
            }
            for layer in baked.get("layers", [])
        ],
    )
    return {
        "rec_data": rec_data,
        "both": both,
        "echo_answers": echo_answers,
        "echo_sets": echo_sets,
        "template_best": template_best,
        "train_recs": train_recs,
        "test_recs": test_recs,
        "test_pairs": test_pairs,
        "echo_layers": echo_layers,
        "donor_layers": donor_layers,
        "rec_layers": recipient_axis,
        "n_runs": n_runs,
        "summary_rows": summary_rows,
        "best": best,
        "baked": baked,
        "bake_pairs": bake_pairs,
        "trace_basis": {
            "mu": rec_pca_mu,
            "components": rec_pca_comp,
            "n_layers": rec_data["n_layers"],
        },
    }


def _print_bake_report(
    index: int,
    baked: dict | None,
    *,
    n_facts: int | None = None,
    checkpoint: str | None = None,
    recall: int | None = None,
    misses: list | None = None,
    full_accuracy: dict | None = None,
) -> None:
    print(f"Bake {index}:", flush=True)
    if full_accuracy is not None and full_accuracy.get("n"):
        print(
            f"  full file before bake {full_accuracy['hits']}/{full_accuracy['n']} "
            f"({full_accuracy['accuracy']:.3f})",
            flush=True,
        )
    if checkpoint is not None:
        print(f"  loaded {checkpoint}  recall {recall}/{n_facts}", flush=True)
    if misses is not None:
        print(
            f"  written facts that missed the previous no-hook score: {len(misses)}",
            flush=True,
        )
        for row in misses:
            print(
                f"    {row['prompt']!r}  ({row['answer']})  gen={row['generation']!r}",
                flush=True,
            )
    if not baked:
        print("  no-hook score missing", flush=True)
        return
    score = f"no-hook {baked['hits']}/{baked['n']} ({baked['accuracy']:.3f})"
    if baked.get("wrote"):
        layer_bits = ", ".join(_baked_layer_bit(item) for item in baked.get("layers") or [])
        print(
            f"  {score}  {layer_bits} down_proj  saved {baked.get('save_path')}",
            flush=True,
        )
        for fact in baked.get("facts") or []:
            print(f"    {_copied_fact_line(fact)}", flush=True)
    else:
        print(f"  {score}  no facts written", flush=True)


def _subject_for_prompt(pairs, prompt: str) -> str:
    for query, _donor in pairs:
        if query["prompt"] == prompt:
            return query["subject"]
    raise RuntimeError(f"no subject for prompt {prompt!r}")


def score_full_fact_accuracy(
    model,
    tokenizer,
    facts: list,
    max_new_tokens: int,
    batch_size: int,
    events: EventSink,
    pass_index: int,
    *,
    final: bool = False,
    heading: str | None = None,
    step: bool = False,
    on_batch=None,
) -> dict:
    prompts = [fact["prompt"] for fact in facts]
    n = len(facts)
    quiet = bool(step)

    def report(done: int, total: int) -> None:
        if on_batch is not None:
            on_batch(done, total)

    if quiet:
        report(0, n)
    texts = generate_texts(
        model,
        tokenizer,
        prompts,
        max_new_tokens,
        batch_size,
        on_batch=report if quiet else None,
    )
    hits = 0
    rows = []
    pool = _answer_pool(facts)
    width = len(str(n)) if n else 1
    if heading is not None:
        print(f"\n=== {heading}: {n} facts ===", flush=True)
    elif final:
        print(f"\n=== Final full fact accuracy: {n} facts ===", flush=True)
    else:
        print(f"\n=== Full fact accuracy before pass {pass_index}: {n} facts ===", flush=True)
    for i, fact in enumerate(facts):
        text = texts[i]
        hit = _judge_hit(
            text,
            fact["answer"],
            prompt=fact["prompt"],
            subject=fact["subject"],
            relation=fact.get("relation", ""),
            pool=pool,
        )
        hits += int(hit)
        rows.append(
            {
                "index": i,
                "relation": fact["relation"],
                "prompt": fact["prompt"],
                "subject": fact["subject"],
                "answer": fact["answer"],
                "generation": text,
                "hit": bool(hit),
            }
        )
        flag = "YES " if hit else "no  "
        print(
            f"  [{i + 1:0{width}d}/{n}] {flag}  {fact['prompt']} -> {text!r}  "
            f"(expect {fact['answer']!r})",
            flush=True,
        )
        if quiet:
            continue
        events.emit(
            "full_accuracy",
            pass_index=pass_index,
            final=final,
            index=i,
            n=n,
            prompt=fact["prompt"],
            subject=fact["subject"],
            answer=fact["answer"],
            generation=text,
            hit=bool(hit),
            hits_so_far=hits,
        )
    accuracy = hits / n if n else float("nan")
    print(f"  full fact accuracy: {hits}/{n} ({accuracy:.3f})", flush=True)
    if not quiet:
        _remember_verdicts(model, rows)
    return {"hits": hits, "n": n, "accuracy": accuracy, "rows": rows}


# Per-prompt verdicts of the weights a model holds now, from its last full
# score of those weights. A bake try uses them to choose which prompts to
# score first. A hit also skips a fact the bake has not written yet: the
# file already answers it, so its cells are not tried. An unbaked try
# restores the previous weights, so these stay the verdicts of the weights
# now installed. A kept write replaces them.
_PRIOR_VERDICTS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_PRIOR_TEXT: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _remember_verdicts(model, rows) -> None:
    _PRIOR_VERDICTS[model] = {row["prompt"]: bool(row["hit"]) for row in rows}
    _PRIOR_TEXT[model] = {row["prompt"]: row.get("generation") or "" for row in rows}


def _known_verdicts(model) -> dict[str, bool] | None:
    return _PRIOR_VERDICTS.get(model)


def _known_generation(model, prompt: str) -> str:
    texts = _PRIOR_TEXT.get(model)
    if not texts:
        return ""
    return texts.get(prompt) or ""


def _fact_already_solved(model, prompt: str) -> bool:
    """True when the weights now installed already answer this prompt.

    Unknown verdicts are not a hit. A resumed bake scores the file once
    before it uses this.
    """
    verdicts = _known_verdicts(model)
    return bool(verdicts and verdicts.get(prompt, False))


def _try_score_order(
    facts: list,
    target_prompt: str,
    prior: dict[str, bool] | None,
    risk: dict[str, float] | None = None,
) -> list[int]:
    """Order a bake try scores the file in: the target, then every prompt
    that missed before, then the ones that hit before. Scoring the misses
    first fixes how much the try can gain, so the hits can stop at the first
    losses that cancel it.

    The hits go closest to the target first (same subject, then same
    relation). With risk (prompt -> collateral ratio of this write), hits
    that have a ratio go first, highest ratio first, and the rest follow in
    that same subject/relation order."""
    target = [i for i, fact in enumerate(facts) if fact["prompt"] == target_prompt]
    subject = relation = None
    if target:
        subject = facts[target[0]].get("subject")
        relation = facts[target[0]].get("relation")
    taken = set(target)
    misses: list[int] = []
    hits: list[tuple] = []
    for i, fact in enumerate(facts):
        if i in taken:
            continue
        if prior is None or not prior.get(fact["prompt"], False):
            misses.append(i)
            continue
        if subject and fact.get("subject") == subject:
            rank = 0
        elif relation and fact.get("relation") == relation:
            rank = 1
        else:
            rank = 2
        ratio = None if risk is None else risk.get(fact["prompt"])
        if ratio is not None and np.isfinite(ratio):
            hits.append((0, -float(ratio), rank, i))
        else:
            hits.append((1, 0.0, rank, i))
    hits.sort()
    return target + misses + [item[-1] for item in hits]


def score_bake_try(
    model,
    tokenizer,
    facts: list,
    before_hits: int,
    target_prompt: str,
    max_new_tokens: int,
    batch_size: int,
    *,
    heading: str,
    on_batch=None,
    loss_limit: float | None = None,
    target_gate: bool = False,
    risk: dict[str, float] | None = None,
) -> dict:
    """Score a written try on the fact file, stopping once it cannot be kept.

    A try is kept only when the full file ends above before_hits. After each
    batch the file can end at most at hits so far plus the prompts not yet
    scored; once that is no more than before_hits the try is decided and the
    rest of the file is skipped. Prompts are scored in _try_score_order, so a
    try that will be kept is still scored in full and keeps its exact count.

    With loss_limit, a decided try keeps scoring while its losses so far,
    scaled up to every prompt that hit before, still point to a loss above
    the limit, so the skip-loss rule can see a big loss proven (the bound
    falls more than loss_limit below before_hits).

    With target_gate, a try also needs its own target to hit (the keep rule,
    _bake_step_stays), so a target miss ends the scoring: at once when there
    is no loss_limit (the target is generated alone first), otherwise once a
    loss above the limit is proven or can no longer happen. The result then
    has target_missed True. Risk orders the hits (see _try_score_order); it
    is used only without loss_limit, so the skip-loss rule sees the same
    order as before.
    """
    n = len(facts)
    prior = _known_verdicts(model)
    order = _try_score_order(
        facts, target_prompt, prior, risk if loss_limit is None else None
    )
    pool = _answer_pool(facts)
    by_index: dict[int, dict] = {}
    hits = 0
    scored = 0
    stopped = False
    target_missed = False
    target_index = order[0] if order and facts[order[0]]["prompt"] == target_prompt else None
    prior_hits_total = 0 if prior is None else sum(
        1 for fact in facts if prior.get(fact["prompt"], False)
    )
    gains = losses = prior_hits_scored = 0

    def big_loss_open() -> bool:
        if loss_limit is None or prior is None or not prior_hits_total:
            return False
        if before_hits - (hits + (n - scored)) > loss_limit:
            return False  # proven
        if not prior_hits_scored:
            return True  # no losses seen yet to scale from
        projected = losses * prior_hits_total / prior_hits_scored - gains
        return projected > loss_limit

    def big_loss_settled() -> bool:
        """True when a loss above loss_limit is proven or can no longer happen."""
        if loss_limit is None:
            return True
        if prior is None:
            return False
        if before_hits - (hits + (n - scored)) > loss_limit:
            return True  # proven
        most_lost = losses + (prior_hits_total - prior_hits_scored) - gains
        return most_lost <= loss_limit  # cannot happen

    def judge(chunk, texts) -> None:
        nonlocal hits, gains, losses, prior_hits_scored
        for i, text in zip(chunk, texts):
            fact = facts[i]
            hit = _judge_hit(
                text,
                fact["answer"],
                prompt=fact["prompt"],
                subject=fact["subject"],
                relation=fact.get("relation", ""),
                pool=pool,
            )
            hits += int(hit)
            if prior is not None:
                if prior.get(fact["prompt"], False):
                    prior_hits_scored += 1
                    losses += int(not hit)
                else:
                    gains += int(hit)
            by_index[i] = {
                "index": i,
                "relation": fact["relation"],
                "prompt": fact["prompt"],
                "subject": fact["subject"],
                "answer": fact["answer"],
                "generation": text,
                "hit": bool(hit),
            }

    def target_is_miss() -> bool:
        return (
            target_gate
            and target_index is not None
            and target_index in by_index
            and not by_index[target_index]["hit"]
        )

    if on_batch is not None:
        on_batch(0, n)
    rest = order
    if target_gate and target_index is not None and loss_limit is None and n > 1:
        # The target alone first: a miss decides the try before the file.
        first = [target_index]
        target = facts[target_index]
        # Stops as soon as the gold answer is named; the text after it is
        # not generated, so a later retraction is not seen. The file's
        # other prompts below stop the same way.
        judge(
            first,
            generate_texts(
                model,
                tokenizer,
                [target["prompt"]],
                max_new_tokens,
                0,
                stop_at_answers=[(target["answer"], target.get("relation", ""))],
            ),
        )
        scored = 1
        rest = order[1:]
        if on_batch is not None:
            on_batch(scored, n)
        if target_is_miss():
            stopped = target_missed = True
    if not stopped:
        offset = scored
        for start, end in chunk_spans(len(rest), batch_size):
            chunk = rest[start:end]
            texts = generate_texts(
                model,
                tokenizer,
                [facts[i]["prompt"] for i in chunk],
                max_new_tokens,
                0,
                stop_at_answers=[
                    (facts[i]["answer"], facts[i].get("relation", "")) for i in chunk
                ],
            )
            judge(chunk, texts)
            scored = offset + end
            if on_batch is not None:
                on_batch(scored, n)
            if scored >= n:
                break
            if hits + (n - scored) <= before_hits and not big_loss_open():
                stopped = True
                break
            if target_is_miss() and big_loss_settled():
                stopped = target_missed = True
                break
    rows = [by_index[i] for i in sorted(by_index)]
    print(f"\n=== {heading}: {n} facts ===", flush=True)
    if stopped:
        most = hits + (n - scored)
        why = (
            "the target missed, so the try cannot stay"
            if target_missed
            else f"so the file ends at most {most}/{n}, not above {before_hits}/{n}"
        )
        print(
            f"  stopped after {scored}/{n}: {hits} hits so far, {why}",
            flush=True,
        )
        return {
            "stopped": True,
            "target_missed": target_missed,
            "hits": None,
            "hits_at_most": most,
            "scored": scored,
            "n": n,
            "rows": rows,
        }
    width = len(str(n)) if n else 1
    for row in rows:
        flag = "YES " if row["hit"] else "no  "
        print(
            f"  [{row['index'] + 1:0{width}d}/{n}] {flag}  {row['prompt']} -> "
            f"{row['generation']!r}  (expect {row['answer']!r})",
            flush=True,
        )
    accuracy = hits / n if n else float("nan")
    print(f"  full fact accuracy: {hits}/{n} ({accuracy:.3f})", flush=True)
    return {
        "stopped": False,
        "target_missed": False,
        "hits": hits,
        "hits_at_most": hits,
        "scored": n,
        "n": n,
        "accuracy": accuracy,
        "rows": rows,
    }


def limit_to_donor_known(facts: list, donor_data: dict) -> tuple[list, int]:
    records = donor_data["records"]
    n_loaded = len(facts)
    if len(records) != n_loaded:
        raise RuntimeError(
            f"Donor records ({len(records)}) do not match the fact list ({n_loaded})."
        )
    kept_facts: list = []
    kept_records: list = []
    for fact, record in zip(facts, records):
        if not record.get("known"):
            continue
        record["index"] = len(kept_records)
        kept_facts.append(fact)
        kept_records.append(record)
    donor_data["records"] = kept_records
    return kept_facts, n_loaded


def _run(args: argparse.Namespace, events: EventSink) -> dict:
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    facts = json.loads(Path(args.facts).read_text(encoding="utf-8"))
    check_fact_subjects(facts)
    all_facts = facts
    pool = _answer_pool(all_facts)
    args.echo_prompts = load_prompt_templates(args.prompts)
    print(f"Loaded {len(facts)} facts from {args.facts}", flush=True)
    print(f"Scorer: {answer_judge.VERSION}", flush=True)
    print(f"Loaded {len(args.echo_prompts)} echo prompts from {args.prompts}", flush=True)
    print(f"Device: {args.device}", flush=True)
    gpu_name = None
    if args.device == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        print(f"GPU: {gpu_name}  mem={torch.cuda.get_device_properties(0).total_memory/1024**3:.2f} GiB", flush=True)

    events.emit(
        "run_start",
        donor=args.donor,
        no_donor=bool(getattr(args, "no_donor", False)),
        recipient=args.recipient,
        device=args.device,
        gpu=gpu_name,
        n_facts=len(facts),
        protocol=args.protocol,
        prompts=str(args.prompts),
        n_prompts=len(args.echo_prompts),
        passes=args.passes,
        events_path=str(events.path),
        strict_scorer=answer_judge.VERSION,
        echo_pool=_echo_pool(args),
        echo_scale=_echo_scale(args),
        weight_update=_weight_update_mode(args),
    )

    if getattr(args, "no_donor", False):
        donor_data = None
        n_loaded = len(facts)
        print(
            "\nNo donor. Every fact the recipient misses is trained toward its "
            "gold answer.",
            flush=True,
        )
    else:
        events.emit("stage", stage="load_donor", status="start", label=args.donor)
        donor, donor_tok = load_model(args.donor, args.device, args.cache_dir)
        events.emit(
            "stage",
            stage="load_donor",
            status="done",
            n_layers=n_layers(donor),
            hidden_size=hidden_size(donor),
        )

        events.emit("stage", stage="extract_donor_keys", status="start", n=len(facts))
        print(f"\n=== Donor recall and keys: {args.donor} ===", flush=True)
        donor_data = extract_for_model(
            donor,
            donor_tok,
            facts,
            args.max_new_tokens,
            events,
            "donor",
            args.batch_size,
            pool=pool,
        )
        events.emit(
            "stage",
            stage="extract_donor_keys",
            status="done",
            known=sum(r["known"] for r in donor_data["records"]),
            n=len(facts),
            n_layers=donor_data["n_layers"],
        )
        n_loaded = len(facts)
        facts, n_loaded = limit_to_donor_known(facts, donor_data)
        n_dropped = n_loaded - len(facts)
        print(
            f"Donor recalled {len(facts)}/{n_loaded}. "
            f"Dropping the other {n_dropped}; the rest of the run uses the recalled facts only.",
            flush=True,
        )
        if len(facts) < 4:
            message = (
                f"The donor recalled {len(facts)} of {n_loaded} facts. "
                "Need at least 4 recalled facts to continue."
            )
            events.emit("error", message=message)
            raise SystemExit(message)
        unload_model(donor)
        del donor, donor_tok

    n_passes = args.passes
    first = None
    first_full = None
    later_bakes = []
    last_written = None
    previous_misses: list[dict] = []
    for bake_index in range(1, n_passes + 1):
        if bake_index == 1 or not last_written:
            checkpoint = args.recipient
        else:
            checkpoint = last_written
        if bake_index == 1:
            print(f"\n=== Bake 1 of {n_passes} ===", flush=True)
        else:
            print(
                f"\n=== Bake {bake_index} of {n_passes} ===\n"
                f"{len(previous_misses)} written facts missed the previous no-hook generation:",
                flush=True,
            )
            for row in previous_misses:
                print(
                    f"  miss  {row['prompt']!r}  gen={row['generation']!r}  "
                    f"expect={row['answer']!r}",
                    flush=True,
                )
            loaded = "saved checkpoint" if last_written else "original recipient"
            print(
                "The in-memory recipient is already unloaded. "
                f"Loading the {loaded}. Donor keys stay from the first bake.",
                flush=True,
            )
        events.emit(
            "pass",
            status="start",
            pass_index=bake_index,
            checkpoint=checkpoint,
            missed=[row["prompt"] for row in previous_misses],
        )
        events.emit(
            "stage",
            stage="load_recipient",
            status="start",
            label=checkpoint,
            pass_index=bake_index,
        )
        recipient, rec_tok = load_model(checkpoint, args.device, args.cache_dir)
        events.emit(
            "stage",
            stage="load_recipient",
            status="done",
            n_layers=n_layers(recipient),
            hidden_size=hidden_size(recipient),
            pass_index=bake_index,
        )
        events.emit(
            "stage",
            stage="full_accuracy",
            status="start",
            n=len(all_facts),
            pass_index=bake_index,
        )
        full_accuracy = score_full_fact_accuracy(
            recipient,
            rec_tok,
            all_facts,
            args.max_new_tokens,
            args.batch_size,
            events,
            bake_index,
        )
        events.emit(
            "stage",
            stage="full_accuracy",
            status="done",
            hits=full_accuracy["hits"],
            n=full_accuracy["n"],
            accuracy=full_accuracy["accuracy"],
            pass_index=bake_index,
        )
        transfer = _recipient_transfer(
            args,
            events,
            rng,
            facts,
            donor_data,
            recipient,
            rec_tok,
            checkpoint,
            all_facts,
            full_accuracy,
            bake_index,
            pool,
        )
        baked_now = transfer["baked"]
        events.emit(
            "pass",
            status="done",
            pass_index=bake_index,
            hits=baked_now["hits"],
            n=baked_now["n"],
            accuracy=baked_now["accuracy"],
            wrote=bool(baked_now.get("wrote")),
            save_path=baked_now.get("save_path"),
            full_hits=full_accuracy["hits"],
            full_n=full_accuracy["n"],
            full_accuracy=full_accuracy["accuracy"],
        )
        if bake_index == 1:
            first = transfer
            first_full = full_accuracy
        else:
            later_bakes.append(
                {
                    "loaded_checkpoint": checkpoint,
                    "full_accuracy": full_accuracy,
                    "recipient_recall": sum(
                        r["known"] for r in transfer["rec_data"]["records"]
                    ),
                    "missed_after_previous": [
                        {
                            "prompt": row["prompt"],
                            "answer": row["answer"],
                            "generation": row["generation"],
                        }
                        for row in previous_misses
                    ],
                    "baked": baked_now,
                }
            )
        if baked_now.get("wrote") and baked_now.get("save_path"):
            last_written = baked_now["save_path"]
        previous_misses = _written_no_hook_misses(baked_now)
        held_model, held_tok = recipient, rec_tok
        del recipient, rec_tok
        unload_model(held_model)
        del held_model, held_tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        transfer.pop("bake_pairs", None)
        transfer.pop("trace_basis", None)
        if bake_index != 1:
            del transfer

    final_checkpoint = last_written or args.recipient
    print(
        f"\n=== Final full file pass ===\nLoading {final_checkpoint}",
        flush=True,
    )
    events.emit(
        "stage",
        stage="load_recipient",
        status="start",
        label=final_checkpoint,
        final=True,
    )
    recipient, rec_tok = load_model(final_checkpoint, args.device, args.cache_dir)
    events.emit(
        "stage",
        stage="load_recipient",
        status="done",
        n_layers=n_layers(recipient),
        hidden_size=hidden_size(recipient),
        final=True,
    )
    events.emit(
        "stage",
        stage="full_accuracy",
        status="start",
        n=len(all_facts),
        final=True,
    )
    final_accuracy = score_full_fact_accuracy(
        recipient,
        rec_tok,
        all_facts,
        args.max_new_tokens,
        args.batch_size,
        events,
        n_passes,
        final=True,
    )
    events.emit(
        "stage",
        stage="full_accuracy",
        status="done",
        hits=final_accuracy["hits"],
        n=final_accuracy["n"],
        accuracy=final_accuracy["accuracy"],
        final=True,
    )
    held_model, held_tok = recipient, rec_tok
    del recipient, rec_tok
    unload_model(held_model)
    del held_model, held_tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    rec_data = first["rec_data"]
    both = first["both"]
    echo_answers = first["echo_answers"]
    echo_sets = first["echo_sets"]
    template_best = first["template_best"]
    train_recs = first["train_recs"]
    test_recs = first["test_recs"]
    test_pairs = first["test_pairs"]
    echo_layers = first["echo_layers"]
    donor_layers = first["donor_layers"]
    rec_layers = first["rec_layers"]
    n_runs = first["n_runs"]
    summary_rows = first["summary_rows"]
    best = first["best"]
    baked = first["baked"]


    result = {
        "donor": args.donor,
        "no_donor": donor_data is None,
        "recipient": args.recipient,
        "device": args.device,
        "protocol": args.protocol,
        "passes": n_passes,
        "n_facts": len(facts),
        "n_facts_loaded": n_loaded,
        "donor_recall": None if donor_data is None else len(facts),
        "recipient_recall": sum(r["known"] for r in rec_data["records"]),
        "mutual_recall": len(both),
        "n_echo": len(echo_answers),
        "n_echo_prompts": len(echo_sets),
        "echo_prompts": template_best,
        "n_train": len(train_recs),
        "n_test_facts": len(test_recs),
        "n_test_pairs": len(test_pairs),
        "echo_source_layers": echo_layers,
        "echo_layers_tried": echo_layers,
        "echo_pool": _echo_pool(args),
        "echo_scale": _echo_scale(args),
        "donor_layers_tried": donor_layers,
        "recipient_layers_tried": rec_layers,
        "n_runs": n_runs,
        "layer_results": [{k: v for k, v in r.items() if "rows" not in k} for r in summary_rows],
        "best": {
            k: v
            for k, v in (best or {}).items()
            if not k.endswith("_rows")
            and k not in {"delta", "deltas", "echo_by_answer", "mu_A", "mu_B", "R"}
        },
        "baked": baked,
        "full_accuracy": first_full,
        "later_bakes": later_bakes,
        "final_accuracy": final_accuracy,
    }
    out_path = args.run_dir / "summary.json"
    out_path.write_text(json.dumps(result, indent=2, default=_json_default), encoding="utf-8")
    print(f"\nWrote {out_path}", flush=True)
    print("\n========== RUN SUMMARY ==========", flush=True)
    print(f"Protocol:   {result['protocol']}", flush=True)
    print(f"Passes:     {result['passes']}", flush=True)
    if result["no_donor"]:
        print("Donor:      none", flush=True)
    else:
        print(
            f"Donor:      {args.donor}  recall {result['donor_recall']}/{result['n_facts_loaded']}",
            flush=True,
        )
    print(
        f"Recipient:  {args.recipient}  recall {result['recipient_recall']}/{result['n_facts']}",
        flush=True,
    )
    if result["no_donor"]:
        print(
            f"Train:      {result['n_train']} facts the recipient missed  "
            f"pairs={result['n_test_pairs']}",
            flush=True,
        )
    else:
        print(
            f"Train:      {result['n_train']} facts the donor answered and the recipient missed  "
            f"pairs={result['n_test_pairs']}",
            flush=True,
        )
    print("Echo prompts (each with its own Δ, best layer cell):", flush=True)
    for item in template_best:
        if item["echo_delta_n"]:
            score = (
                f"echo+Δ {item['echo_delta_hits']}/{item['echo_delta_n']} "
                f"({item['echo_delta_accuracy']:.3f}) at "
                f"{_donor_bit(item['echo_delta_donor_layer'], 'D L')}echo L{item['echo_delta_echo_layer']} -> "
                f"R L{item['echo_delta_recipient_layer']}"
            )
        else:
            score = "echo+Δ no scored questions"
        print(f"  [{item['variant'] + 1}] {score}  {item['template']}", flush=True)
    _print_bake_report(1, baked, full_accuracy=result.get("full_accuracy"))
    for bake_index, item in enumerate(result["later_bakes"], start=2):
        _print_bake_report(
            bake_index,
            item["baked"],
            n_facts=result["n_facts"],
            checkpoint=item["loaded_checkpoint"],
            recall=item["recipient_recall"],
            misses=item["missed_after_previous"],
            full_accuracy=item.get("full_accuracy"),
        )
    if best:
        delta_name = best.get("echo_delta_template") or ""
        delta_bit = ""
        if best.get("echo_delta_variant") is not None:
            delta_bit = f" prompt {best['echo_delta_variant'] + 1}"
            if delta_name:
                delta_bit += f" ({delta_name})"
        print(
            f"Best {_donor_bit(best['donor_layer'])}echo L{best['echo_layer']} -> L{best['recipient_layer']}: "
            f"echo+Δ {best['echo_delta_hits']}/{best['n_pairs']} ({best['echo_delta_accuracy']:.3f}){delta_bit}",
            flush=True,
        )
    for row in summary_rows:
        which = ""
        if row.get("echo_delta_variant") is not None:
            which = f" p{row['echo_delta_variant'] + 1}"
        delta_bits = "  ".join(
            f"p{stat['variant'] + 1}+Δ={stat['echo_delta_accuracy']:.3f}"
            for stat in row["echo_prompts"]
        )
        print(
            f"  {_donor_bit(row['donor_layer'], 'D L', ' ')}echo L{row['echo_layer']} -> R L{row['recipient_layer']}: "
            f"echo+Δ={row['echo_delta_accuracy']:.3f}{which}  {delta_bits}",
            flush=True,
        )
    final = result.get("final_accuracy") or {}
    if final.get("n"):
        print(
            f"Final full file: {final['hits']}/{final['n']} ({final['accuracy']:.3f})",
            flush=True,
        )
    events.emit(
        "run_complete",
        **result["best"] if result.get("best") else {},
        summary=_summary_for_event(result),
    )
    return result


def _summary_for_event(result: dict) -> dict:
    summary = dict(result)
    summary["full_accuracy"] = _accuracy_counts(result.get("full_accuracy"))
    summary["final_accuracy"] = _accuracy_counts(result.get("final_accuracy"))
    later = []
    for item in result.get("later_bakes") or []:
        if not isinstance(item, dict):
            later.append(item)
            continue
        copied = dict(item)
        copied["full_accuracy"] = _accuracy_counts(item.get("full_accuracy"))
        later.append(copied)
    summary["later_bakes"] = later
    return summary


def _accuracy_counts(score) -> dict | None:
    if not isinstance(score, dict):
        return None
    return {
        "hits": score.get("hits"),
        "n": score.get("n"),
        "accuracy": score.get("accuracy"),
    }


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError):
            pass


def main() -> None:
    _configure_stdio()
    args = parse_args()
    try:
        run(args)
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr, flush=True)
        raise


if __name__ == "__main__":
    main()
