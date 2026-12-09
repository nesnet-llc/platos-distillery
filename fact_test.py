#!/usr/bin/env python3
"""Score one fact on one or more local models.

The shared offset is the no-donor offset over the chosen facts file, the
same offset a run uses. Only this fact's prompts are generated. A bake, when
asked, is written under the output directory and is not the edited checkpoint.

Keys for a model, facts file, and prompt library are cached, so the next fact
on that model skips the file read.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import re
import time
import traceback
from pathlib import Path

import numpy as np

import distill

ROOT = Path(__file__).resolve().parent
LIBRARY = ROOT / "library"
KEY_CACHE = LIBRARY / "results" / "fact-tests" / "cache"


class _QuietSink:
    def emit(self, typ: str, **payload) -> None:
        return

    def close(self) -> None:
        return


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # The dashboard reads this file while a test is scoring. On Windows a
    # replace can lose the race with that read, so try again.
    for attempt in range(8):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            time.sleep(0.05 * (attempt + 1))
    temporary.replace(path)


def _cache_dir(kind: str, payload: dict) -> Path:
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=distill._json_default)
    digest = hashlib.sha256(blob.encode("utf-8")).hexdigest()[:24]
    return KEY_CACHE / kind / digest


def _record_meta(records: list[dict]) -> list[dict]:
    kept = []
    for rec in records:
        kept.append(
            {
                "index": int(rec["index"]),
                "relation": rec.get("relation") or "",
                "prompt": rec["prompt"],
                "subject": rec["subject"],
                "answer": rec["answer"],
                "generation": rec.get("generation") or "",
                "known": bool(rec.get("known")),
            }
        )
    return kept


def _stack_keys(records: list[dict], layers: list[int]) -> np.ndarray:
    return np.stack(
        [
            np.stack([np.asarray(rec["keys"][str(layer)], dtype=np.float32) for layer in layers])
            for rec in records
        ]
    ).astype(np.float32)


def _attach_keys(records: list[dict], array: np.ndarray, layers: list[int]) -> None:
    for row, rec in zip(array, records):
        rec["keys"] = {str(layer): np.asarray(row[i], dtype=np.float32) for i, layer in enumerate(layers)}


def _load_subject(folder: Path) -> tuple[list[dict], int] | None:
    meta_path = folder / "meta.json"
    keys_path = folder / "keys.npy"
    if not meta_path.is_file() or not keys_path.is_file():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        array = np.load(keys_path)
    except (OSError, json.JSONDecodeError, ValueError):
        return None
    records = meta.get("records")
    n_layers = meta.get("n_layers")
    if not isinstance(records, list) or type(n_layers) is not int or n_layers < 1:
        return None
    layers = list(range(n_layers))
    if getattr(array, "shape", None) != (len(records), n_layers, array.shape[-1] if array.ndim == 3 else 0):
        return None
    _attach_keys(records, array, layers)
    return records, n_layers


def _save_subject(folder: Path, records: list[dict], n_layers: int) -> None:
    layers = list(range(n_layers))
    array = _stack_keys(records, layers)
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "keys.npy", array)
    _write_json(folder / "meta.json", {"n_layers": n_layers, "records": _record_meta(records)})


def _echo_rows_meta(echo_sets: list[dict]) -> list[dict]:
    sets = []
    for pack in echo_sets:
        rows = []
        for key, row in pack["by_answer"].items():
            rows.append(
                {
                    "key": key,
                    "answer": row.get("answer") or "",
                    "question": row.get("question") or "",
                    "subject": row.get("subject") or "",
                    "prompt": row.get("prompt") or "",
                    "by_subject": bool(row.get("by_subject")),
                }
            )
        sets.append(
            {
                "variant": int(pack["variant"]),
                "template": pack["template"],
                "by_subject": bool(pack.get("by_subject")),
                "rows": rows,
            }
        )
    return sets


def _save_echo(folder: Path, echo_sets: list[dict], layers: list[int]) -> None:
    rows = []
    for pack in echo_sets:
        for row in pack["by_answer"].values():
            rows.append(row)
    if not rows:
        return
    array = _stack_keys(rows, layers)
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "keys.npy", array)
    _write_json(
        folder / "meta.json",
        {"layers": layers, "sets": _echo_rows_meta(echo_sets)},
    )


def _load_echo(folder: Path) -> list[dict] | None:
    meta_path = folder / "meta.json"
    keys_path = folder / "keys.npy"
    if not meta_path.is_file() or not keys_path.is_file():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        array = np.load(keys_path)
    except (OSError, json.JSONDecodeError, ValueError):
        return None
    sets = meta.get("sets")
    layers = meta.get("layers")
    if not isinstance(sets, list) or not isinstance(layers, list):
        return None
    layers = [int(layer) for layer in layers]
    flat = []
    for pack in sets:
        flat.extend(pack.get("rows") or [])
    if getattr(array, "shape", None) is None or array.shape[0] != len(flat) or array.shape[1] != len(layers):
        return None
    offset = 0
    echo_sets = []
    for pack in sets:
        by_answer = {}
        for row in pack.get("rows") or []:
            keys = {
                str(layer): np.asarray(array[offset, i], dtype=np.float32)
                for i, layer in enumerate(layers)
            }
            by_answer[row["key"]] = {
                "answer": row.get("answer") or "",
                "question": row.get("question") or "",
                "subject": row.get("subject") or "",
                "prompt": row.get("prompt") or "",
                "template": pack.get("template") or "",
                "keys": keys,
                "by_subject": bool(row.get("by_subject")),
            }
            offset += 1
        echo_sets.append(
            {
                "variant": int(pack.get("variant") or 0),
                "template": pack.get("template") or "",
                "by_answer": by_answer,
                "by_subject": bool(pack.get("by_subject")),
            }
        )
    return echo_sets


def _subject_keys(model, tokenizer, facts, args, events_log) -> tuple[list[dict], int]:
    signature = {
        "model": distill._model_signature(args.recipient),
        "facts": distill._file_digest_or_none(args.facts),
    }
    folder = _cache_dir("subject", signature)
    loaded = _load_subject(folder)
    if loaded is not None:
        print(f"  subject keys from cache {folder.name}", flush=True)
        return loaded
    print(f"  reading subject keys for {len(facts)} facts", flush=True)
    data = distill.extract_for_model(
        model,
        tokenizer,
        facts,
        args.max_new_tokens,
        _QuietSink(),
        "recipient",
        args.batch_size,
    )
    records = data["records"]
    _save_subject(folder, records, data["n_layers"])
    events_log.emit("fact_keys", kind="subject", n=len(records), cached=False)
    return records, data["n_layers"]


def _echo_keys(model, tokenizer, records, args) -> list[dict]:
    signature = {
        "model": distill._model_signature(args.recipient),
        "facts": distill._file_digest_or_none(args.facts),
        "prompts": distill._file_digest_or_none(args.prompts),
        "echo_pool": distill._echo_pool(args),
        "echo_layers": list(args.echo_layers),
    }
    folder = _cache_dir("echo", signature)
    loaded = _load_echo(folder)
    if loaded is not None:
        print(f"  echo keys from cache {folder.name}", flush=True)
        return loaded
    print(f"  reading echo keys, {len(args.echo_prompts)} prompts", flush=True)
    echo_sets = distill.extract_echo_keys(
        model,
        tokenizer,
        records,
        list(args.echo_prompts),
        args.batch_size,
        _QuietSink(),
        pool=distill._echo_pool(args),
    )
    _save_echo(folder, echo_sets, list(args.echo_layers))
    return echo_sets


def _prompt_rows(targets: list[dict]) -> list[dict]:
    return [
        {
            "prompt": rec["prompt"],
            "before": {"hit": bool(rec.get("known")), "generation": rec.get("generation") or ""},
            "cells": [],
            "bake": None,
        }
        for rec in targets
    ]


def _add_cell(prompt_rows: list[dict], prompt: str, cell: dict) -> None:
    for row in prompt_rows:
        if row["prompt"] != prompt:
            continue
        for existing in row["cells"]:
            if existing["echo_layer"] == cell["echo_layer"] and existing["recipient_layer"] == cell["recipient_layer"]:
                if cell["hit"] and not existing["hit"]:
                    existing["hit"] = True
                    existing["generation"] = cell["generation"]
                return
        row["cells"].append(cell)
        row["cells"].sort(key=lambda item: (item["echo_layer"], item["recipient_layer"]))
        return


def _score_cells(model, tokenizer, targets, delta_recs, echo_sets, args, pool, prompt_rows, publish) -> dict | None:
    """The best echo variant at the best cell, or None when every cell missed."""
    best = None
    for recipient_layer in args.recipient_layers:
        mapped = distill._own_recipient_keys((delta_recs,), recipient_layer)
        for echo_layer in args.echo_layers:
            for pack in echo_sets:
                delta = distill.mean_donor_echo_delta(
                    delta_recs, mapped, pack["by_answer"], echo_layer
                )
                getter = distill._shifted_vec_getter(pack["by_answer"], echo_layer, delta)
                texts = distill._generate_condition_texts(
                    model,
                    tokenizer,
                    [(rec, rec) for rec in targets],
                    [(pack["template"], f"echo_delta_{pack['variant']}", getter)],
                    args.max_new_tokens,
                    args.batch_size,
                    [recipient_layer],
                )
                hits = 0
                missed_hits = 0
                judged = []
                for rec, text in zip(targets, texts):
                    hit = distill._judge_hit(
                        text,
                        rec["answer"],
                        prompt=rec["prompt"],
                        subject=rec["subject"],
                        relation=rec.get("relation") or "",
                        pool=pool,
                    )
                    hits += int(hit)
                    if not rec.get("known"):
                        missed_hits += int(hit)
                    judged.append({"prompt": rec["prompt"], "hit": bool(hit), "generation": text})
                    _add_cell(
                        prompt_rows,
                        rec["prompt"],
                        {
                            "echo_layer": int(echo_layer),
                            "recipient_layer": int(recipient_layer),
                            "hit": bool(hit),
                            "generation": text,
                        },
                    )
                print(
                    f"  E{echo_layer} R{recipient_layer} prompt {pack['variant'] + 1}: "
                    f"{missed_hits} new, {hits}/{len(targets)}",
                    flush=True,
                )
                # A bake only writes prompts the model missed, so those hits
                # pick the cell. Hits the model already had break a tie.
                rank = (missed_hits, hits, int(recipient_layer), int(echo_layer), -int(pack["variant"]))
                if best is None or rank > best["rank"]:
                    best = {
                        "rank": rank,
                        "hits": missed_hits,
                        "echo_layer": int(echo_layer),
                        "recipient_layer": int(recipient_layer),
                        "delta": delta,
                        "pack": pack,
                        "judged": {row["prompt"]: row for row in judged},
                    }
                publish()
    return best


def _model_slug(name: str, index: int) -> str:
    leaf = Path(str(name).replace("\\", "/")).name or "model"
    leaf = re.sub(r"[^A-Za-z0-9._-]+", "-", leaf).strip("-") or "model"
    return f"{index}-{leaf}"


def _bake(model, tokenizer, targets, best, args, pool, prompt_rows, out_dir, index: int) -> str:
    echo_layer = best["echo_layer"]
    recipient_layer = best["recipient_layer"]
    write = [
        rec
        for rec in targets
        if not rec.get("known") and best["judged"].get(rec["prompt"], {}).get("hit")
    ]
    if not write:
        return "No missed prompt hit, so nothing was written."
    z_by_prompt = {
        rec["prompt"]: distill._echo_plus_delta(
            rec["answer"],
            best["pack"]["by_answer"],
            echo_layer,
            best["delta"],
            subject=rec.get("subject") or "",
        )
        for rec in write
    }
    before = sum(1 for rec in targets if rec.get("known"))
    snap = distill._down_proj_snapshot(model, recipient_layer)
    report = distill.bake_echo_delta(
        model,
        tokenizer,
        [(rec, rec) for rec in targets],
        donor_layer=None,
        echo_layer=echo_layer,
        recipient_layer=recipient_layer,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
        cache_dir=args.cache_dir,
        save_dir=out_dir / "weights" / _model_slug(args.recipient, index),
        events=_QuietSink(),
        write_prompts=set(z_by_prompt),
        z_by_prompt=z_by_prompt,
        save=False,
        score=False,
        pool=pool,
        key_prefixes=distill.key_prefix_texts(args),
        weight_update=distill._weight_update_mode(args),
        start_weight=distill._start_weight(args),
        alpha=1.0,
        keep_retry=False,
    )
    if report.get("rejected") or not report.get("wrote"):
        tried = {rec["prompt"] for rec in write}
        for row in prompt_rows:
            if row["prompt"] not in tried:
                continue
            trial = next(
                (
                    cell
                    for cell in row["cells"]
                    if cell["echo_layer"] == echo_layer and cell["recipient_layer"] == recipient_layer
                ),
                None,
            )
            row["bake"] = {
                "status": "unbaked",
                "hit": bool(trial and trial["hit"]),
                "generation": (trial or {}).get("generation") or "",
                "echo_layer": echo_layer,
                "recipient_layer": recipient_layer,
            }
        return "The write did not fit in the weights."
    texts = distill.generate_texts(
        model,
        tokenizer,
        [rec["prompt"] for rec in targets],
        args.max_new_tokens,
        args.batch_size,
    )
    after = 0
    judged = []
    for rec, text in zip(targets, texts):
        hit = distill._judge_hit(
            text,
            rec["answer"],
            prompt=rec["prompt"],
            subject=rec["subject"],
            relation=rec.get("relation") or "",
            pool=pool,
        )
        after += int(hit)
        judged.append((text, bool(hit)))
    if after <= before:
        distill._restore_down_proj(model, recipient_layer, snap)
        status = "unbaked"
        note = "The write did not add a hit, so the weights were restored."
    else:
        distill._save_edited(model, tokenizer, out_dir / "weights" / _model_slug(args.recipient, index))
        status = "kept"
        note = f"Wrote E{echo_layer} R{recipient_layer}."
    for row, (text, hit) in zip(prompt_rows, judged):
        row["bake"] = {
            "status": status,
            "hit": hit,
            "generation": text,
            "echo_layer": echo_layer,
            "recipient_layer": recipient_layer,
        }
    return note


def _settings_line(args) -> str:
    echo = ",".join(str(layer) for layer in args.echo_layers)
    recipient = ",".join(str(layer) for layer in args.recipient_layers)
    mode = "trial"
    if args.bake:
        mode = "trial and bake" if args.trial else "bake"
    return (
        f"{Path(args.facts).name} · {Path(args.prompts).name} · "
        f"E {echo} → R {recipient} · {distill._echo_pool(args)} · "
        f"{distill._echo_scale(args):g}× · {mode}"
    )


def _blank_result(args) -> dict:
    return {
        "id": args.out.name,
        "fact_id": args.fact_id,
        "status": "running",
        "error": "",
        "activity": "Starting",
        "settings_line": _settings_line(args),
        "models": [],
    }


def _run_model(model_name: str, index: int, facts, args, result, out_dir) -> None:
    args.recipient = model_name
    card = {
        "id": f"{result['id']}:{model_name}",
        "kind": "test",
        "title": result["id"],
        "model": model_name,
        "label": Path(str(model_name).replace("\\", "/")).name or model_name,
        "status": "running",
        "error": "",
        "activity": "Loading the model",
        "settings_line": result["settings_line"],
        "passes": {"1": {"prompts": []}},
        "pass_ids": ["1"],
    }
    result["models"].append(card)
    result["activity"] = f"{card['label']} · loading"
    _write_json(out_dir / "result.json", result)
    model = None
    try:
        model, tokenizer = distill.load_model(model_name, args.device, args.cache_dir)
        card["activity"] = "Reading the facts file"
        result["activity"] = f"{card['label']} · reading the facts file"
        _write_json(out_dir / "result.json", result)
        records, _n_layers = _subject_keys(model, tokenizer, facts, args, distill.EventSink(None))
        delta_recs = [rec for rec in records if not rec.get("known")]
        if not delta_recs:
            raise RuntimeError("This model already answers every fact in the file, so there is no shared offset.")
        targets = [
            rec
            for rec in records
            if rec.get("relation") == args.relation
            and rec.get("subject") == args.subject
            and rec.get("answer") == args.answer
        ]
        if not targets:
            raise RuntimeError("This facts file has no row for that fact.")
        prompt_rows = _prompt_rows(targets)
        card["passes"]["1"]["prompts"] = prompt_rows
        card["activity"] = "Reading echo prompts"
        result["activity"] = f"{card['label']} · reading echo prompts"
        _write_json(out_dir / "result.json", result)
        echo_sets = _echo_keys(model, tokenizer, records, args)
        scale = distill._echo_scale(args)
        if scale != 1.0:
            distill.scale_echo_answer_part(echo_sets, delta_recs, scale)
        pool = distill._answer_pool(facts)

        def publish() -> None:
            card["activity"] = "Scoring cells"
            result["activity"] = f"{card['label']} · scoring cells"
            _write_json(out_dir / "result.json", result)

        best = None
        if args.trial or args.bake:
            card["activity"] = "Scoring cells"
            result["activity"] = f"{card['label']} · scoring cells"
            _write_json(out_dir / "result.json", result)
            best = _score_cells(
                model, tokenizer, targets, delta_recs, echo_sets, args, pool, prompt_rows, publish
            )
        if args.bake:
            card["activity"] = "Writing the best cell"
            result["activity"] = f"{card['label']} · writing the best cell"
            _write_json(out_dir / "result.json", result)
            if best is None:
                card["activity"] = "No cell hit, so nothing was written."
            else:
                card["activity"] = _bake(
                    model, tokenizer, targets, best, args, pool, prompt_rows, out_dir, index
                )
        elif best is None and (args.trial or args.bake):
            card["activity"] = "No cell hit."
        else:
            card["activity"] = "Done"
        card["status"] = "done"
        result["activity"] = f"{card['label']} · {card['activity']}"
    except Exception as exc:
        card["status"] = "error"
        card["error"] = str(exc)
        card["activity"] = "Failed"
        result["activity"] = f"{card['label']} · {exc}"
        traceback.print_exc()
    finally:
        if model is not None:
            distill.unload_model(model)
            del model
            gc.collect()
        _write_json(out_dir / "result.json", result)


def run(args) -> int:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    facts = json.loads(Path(args.facts).read_text(encoding="utf-8"))
    distill.check_fact_subjects(facts)
    for index, fact in enumerate(facts):
        fact.setdefault("relation", "")
        fact["index"] = index
    args.echo_prompts = distill.load_prompt_templates(Path(args.prompts))
    distill.configure_hf_cache(args.cache_dir)
    if args.device == "cuda" and not distill.torch.cuda.is_available():
        print("CUDA is not available. Using cpu.", flush=True)
        args.device = "cpu"
    result = _blank_result(args)
    _write_json(out_dir / "result.json", result)
    for index, model_name in enumerate(args.recipients):
        _run_model(model_name, index, facts, args, result, out_dir)
    failed = [card for card in result["models"] if card.get("status") == "error"]
    if result["models"] and len(failed) == len(result["models"]):
        result["status"] = "error"
        result["error"] = failed[0].get("error") or "The fact test failed."
    else:
        result["status"] = "done"
        result["activity"] = "Done"
    _write_json(out_dir / "result.json", result)
    return 1 if result["status"] == "error" else 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Test one fact against local models")
    parser.add_argument("--fact-id", required=True)
    parser.add_argument("--relation", default="")
    parser.add_argument("--subject", required=True)
    parser.add_argument("--answer", required=True)
    parser.add_argument("--facts", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--recipients", nargs="+", required=True)
    parser.add_argument("--echo-layers", type=distill._parse_echo_layers, required=True)
    parser.add_argument("--recipient-layers", type=distill._parse_recipient_layers, required=True)
    parser.add_argument("--echo-pool", choices=distill.ECHO_POOLS, default="mean")
    parser.add_argument("--echo-scale", type=float, default=1.0)
    parser.add_argument("--key-prefixes", type=int, choices=distill.KEY_PREFIX_CHOICES, default=0)
    parser.add_argument("--weight-update", choices=distill.WEIGHT_UPDATE_MODES, default="preserved")
    parser.add_argument("--start-weight", type=float, default=0.0)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-new-tokens", type=int, default=12)
    parser.add_argument("--device", default="cuda" if distill.torch.cuda.is_available() else "cpu")
    parser.add_argument("--cache-dir", type=Path, default=distill.DEFAULT_CACHE)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trial", action="store_true")
    parser.add_argument("--bake", action="store_true")
    args = parser.parse_args(argv)
    args.echo_layers = list(args.echo_layers)
    args.recipient_layers = list(args.recipient_layers)
    if not args.trial and not args.bake:
        parser.error("Turn on --trial, --bake, or both.")
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    try:
        code = run(args)
    except Exception:
        traceback.print_exc()
        code = 1
        try:
            path = Path(args.out) / "result.json"
            if path.is_file():
                payload = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(payload, dict) and payload.get("status") == "running":
                    payload["status"] = "error"
                    payload["error"] = "The fact test failed."
                    _write_json(path, payload)
        except (OSError, json.JSONDecodeError):
            pass
    raise SystemExit(code)


if __name__ == "__main__":
    main()
