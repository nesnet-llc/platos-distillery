"""Rebuild a run's edited model from its edit file, without the cube or the bake.

Every run saves the edits it keeps in library/results/runs/<id>/edits.safetensors
(edit_log.py). This script loads the base model, applies those edits in the
order the run kept them, and saves the same checkpoint the run saved.

  python apply_edits.py library/results/runs/<id> --out library/weights/replayed
  python apply_edits.py library/results/runs/<id> --list
  python apply_edits.py library/results/runs/<id> --out library/weights/replayed --check library/weights/edited
  python apply_edits.py library/results/runs/<id> --json edits.json
  python apply_edits.py edits.json --out library/weights/replayed

--json     write the edits as compact JSON (edit_log.py: one array per edit,
           [matrix, α, u, v, overrides] or [neuron, gate, up, down]) and stop

--base     the model the run started from (default: the run's --recipient)
--check    compare the result with a saved checkpoint, tensor by tensor
--list     only print what the file holds

It runs on the CPU and needs no GPU. Every weight step is checked against the
run's own matrix (sha256 before and after), so a wrong base model or a missing
edit stops it.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import edit_log  # noqa: E402


def load_for_replay(name: str, dtype: torch.dtype, cache_dir: Path):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"Loading {name} ({edit_log.dtype_name(dtype)}, CPU) ...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(name, cache_dir=str(cache_dir), trust_remote_code=False)
    kwargs = dict(cache_dir=str(cache_dir), trust_remote_code=False)
    try:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, **kwargs)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype, **kwargs)
    model.eval()
    return model, tokenizer


def _pass_dtype(group: dict) -> torch.dtype:
    for op in [*group["steps"], *([group["end"]] if group["end"] else [])]:
        if op.get("dtype"):
            return edit_log.dtype_from_name(op["dtype"])
    raise RuntimeError("an edit pass has no dtype")


def replay(edits: edit_log.EditFile, base: str, out_dir: Path, cache_dir: Path, verify: bool = True) -> Path:
    import distill as st

    groups = edit_log.passes(edits)
    if not groups:
        raise SystemExit("The edit file holds no edits; the run kept nothing, so the base model is the result.")
    out_dir = Path(out_dir)
    work = out_dir.with_name(out_dir.name + ".pass")
    checkpoint = base
    t0 = time.time()
    for n, group in enumerate(groups, start=1):
        last = n == len(groups)
        target = out_dir if last else work.with_name(f"{work.name}{group['pass_index']}")
        model, tokenizer = load_for_replay(str(checkpoint), _pass_dtype(group), cache_dir)
        weights = [op for op in group["steps"] if op["kind"] == "down_proj"]
        neurons = [op for op in group["steps"] if op["kind"] == "neuron"]
        print(
            f"Pass {group['pass_index']}: {len(weights)} weight step(s), {len(neurons)} neuron(s)",
            flush=True,
        )
        for op in weights:
            edit_log.apply_down_proj(model, edits, op, check=verify)
        end = group["end"]
        if verify and end:
            for layer, sha in (end.get("down_proj_sha") or {}).items():
                got = edit_log.tensor_sha(model.model.layers[int(layer)].mlp.down_proj.weight)
                if got != sha:
                    raise RuntimeError(f"pass {group['pass_index']}: L{layer} down_proj differs from the run's save")
        if neurons:
            edit_log.attach_neurons(model, edits, neurons)
        if not end:
            print(
                f"  NOTE: the run stopped before saving pass {group['pass_index']}; "
                "these are the edits it had kept so far",
                flush=True,
            )
        st._save_edited(model, tokenizer, target)
        if end and verify:
            config = json.loads((target / "config.json").read_text(encoding="utf-8"))
            if int(config["intermediate_size"]) != int(end["intermediate_size"]) + _extra_width(neurons):
                raise RuntimeError(f"pass {group['pass_index']}: MLP width differs from the run's save")
        st.unload_model(model)
        del model, tokenizer
        if checkpoint != base and Path(checkpoint).name.startswith(work.name):
            shutil.rmtree(checkpoint, ignore_errors=True)
        checkpoint = target
    print(f"Rebuilt {out_dir} in {time.time() - t0:.1f}s", flush=True)
    return out_dir


def _extra_width(neuron_ops: list[dict]) -> int:
    per_layer: dict[int, int] = {}
    for op in neuron_ops:
        per_layer[int(op["layer"])] = per_layer.get(int(op["layer"]), 0) + 1
    return max(per_layer.values(), default=0)


def compare_checkpoints(a: Path, b: Path) -> list[str]:
    """Differences between two saved checkpoints' tensors (empty: identical)."""
    from safetensors import safe_open

    def tensors(folder: Path) -> dict:
        found = {}
        for shard in sorted(Path(folder).glob("*.safetensors")):
            if shard.name.startswith("attention_memory"):
                continue
            with safe_open(str(shard), framework="pt", device="cpu") as handle:
                for key in handle.keys():
                    found[key] = (shard, key)
        return found

    left, right = tensors(a), tensors(b)
    problems = []
    for name in sorted(set(left) | set(right)):
        if name not in left or name not in right:
            problems.append(f"{name}: only in {'the rebuilt model' if name in left else 'the check model'}")
            continue
        with safe_open(str(left[name][0]), framework="pt", device="cpu") as h:
            x = h.get_tensor(name)
        with safe_open(str(right[name][0]), framework="pt", device="cpu") as h:
            y = h.get_tensor(name)
        if x.dtype != y.dtype or x.shape != y.shape:
            problems.append(f"{name}: {x.dtype} {tuple(x.shape)} vs {y.dtype} {tuple(y.shape)}")
        elif not torch.equal(x.reshape(-1).view(torch.uint8), y.reshape(-1).view(torch.uint8)):
            diff = (x.double() - y.double()).abs().max().item()
            problems.append(f"{name}: values differ (max abs {diff:.3g})")
    return problems


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("edits", type=Path, help="A run folder, its edits.safetensors, or a compact edits .json.")
    p.add_argument("--json", type=Path, help="Write the edits as compact JSON to this file and stop.")
    p.add_argument("--out", type=Path, help="Where to write the rebuilt checkpoint.")
    p.add_argument("--base", help="Base model (default: the run's --recipient).")
    p.add_argument("--check", type=Path, help="A saved checkpoint to compare the result with.")
    p.add_argument("--list", action="store_true", help="Only list the edits.")
    p.add_argument("--cache-dir", type=Path, default=ROOT / "hf-cache")
    p.add_argument("--no-verify", action="store_true", help="Skip the per-step sha256 checks.")
    p.add_argument("--force", action="store_true", help="Rebuild even from a file marked incomplete.")
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    path = args.edits / edit_log.EDIT_FILE if args.edits.is_dir() else args.edits
    if not path.is_file():
        raise SystemExit(f"No edit file at {path} (runs started before this feature have none).")
    compact = path.suffix.lower() == ".json"
    if compact:
        # No sha256s in the compact form: the replay cannot check each step.
        edits = edit_log.from_compact(json.loads(path.read_text(encoding="utf-8")))
    else:
        edits = edit_log.EditFile.read(path)
    if args.json:
        text = edit_log.compact_json(edits)
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text, encoding="utf-8")
        print(f"Wrote {args.json} ({len(text.encode('utf-8')) / 1e6:.2f} MB)")
        return
    for line in edit_log.summary_lines(edits):
        print(line)
    incomplete = edits.header.get("incomplete")
    if incomplete:
        print("This file is marked incomplete: " + "; ".join(incomplete))
    if args.list:
        return
    if not args.out:
        raise SystemExit("Give --out <folder> for the rebuilt checkpoint (or --list).")
    if incomplete and not args.force:
        raise SystemExit("Not rebuilding from an incomplete edit file (use --force to try anyway).")
    base = args.base or edits.header.get("recipient")
    if not base:
        raise SystemExit("The edit file does not name its base model; give --base.")
    replay(edits, base, args.out, args.cache_dir, verify=not (args.no_verify or compact))
    if args.check:
        problems = compare_checkpoints(args.out, args.check)
        if problems:
            print(f"{len(problems)} tensor(s) differ from {args.check}:")
            for line in problems[:20]:
                print(f"  {line}")
            raise SystemExit(1)
        print(f"Identical to {args.check} (every tensor, bit for bit).")


if __name__ == "__main__":
    main()
