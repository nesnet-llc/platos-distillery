"""Group fact rows and pull one fact out of saved run logs.

A fact is one relation, subject, and gold answer. Its training prompts and
source wording are one row in the Facts menu. Saved runs are scanned once
per events file; later facts read the cache.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

FACT_ID_RE = re.compile(r"^[0-9a-f]{16}$")
QUICK_FILE = "facts_quick.json"
SMOKE_FILE = "facts_smoke.json"
_EVENT_MARKERS = (
    '"type": "pass"',
    '"type": "recall"',
    '"type": "swap"',
    '"type": "write_step"',
    '"type": "baked_score"',
    '"type": "full_accuracy"',
)


def fact_id(relation: str, subject: str, answer: str) -> str:
    raw = json.dumps([relation, subject, answer], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def choose_facts_file(files: list[str], sizes: dict[str, int]) -> str:
    """The file a new test should read. The quick set wins when this fact is in it."""
    if QUICK_FILE in files:
        return QUICK_FILE
    if SMOKE_FILE in files:
        return SMOKE_FILE
    return min(files, key=lambda name: (sizes.get(name, 10**9), name))


def group_fact_rows(files: list[tuple[str, list]], sizes: dict[str, int] | None = None) -> list[dict]:
    """One row per relation, subject, and answer.

    `files` is (filename, rows) in the order prompts should be kept. A prompt
    already recorded for that fact is not repeated. `sizes` is the full file
    length, used to pick the default facts file.
    """
    grouped: dict[tuple[str, str, str], dict] = {}
    order: list[tuple[str, str, str]] = []
    file_sizes = dict(sizes or {})
    for name, rows in files:
        if name not in file_sizes:
            file_sizes[name] = len(rows) if isinstance(rows, list) else 0
        if not isinstance(rows, list):
            continue
        for item in rows:
            if not isinstance(item, dict):
                continue
            subject = item.get("subject")
            answer = item.get("answer")
            prompt = item.get("prompt")
            if not isinstance(subject, str) or not isinstance(answer, str) or not isinstance(prompt, str):
                continue
            if not subject or not answer or not prompt:
                continue
            relation = item.get("relation") if isinstance(item.get("relation"), str) else ""
            key = (relation, subject, answer)
            row = grouped.get(key)
            if row is None:
                row = {
                    "id": fact_id(relation, subject, answer),
                    "relation": relation,
                    "subject": subject,
                    "answer": answer,
                    "prompts": [],
                    "source_prompt": "",
                    "files": [],
                }
                grouped[key] = row
                order.append(key)
            if name not in row["files"]:
                row["files"].append(name)
            if prompt not in row["prompts"]:
                row["prompts"].append(prompt)
            source = item.get("source_prompt")
            if isinstance(source, str) and source and not row["source_prompt"]:
                row["source_prompt"] = source
    rows_out = []
    for key in order:
        row = grouped[key]
        row["facts_file"] = choose_facts_file(row["files"], file_sizes)
        rows_out.append(row)
    rows_out.sort(key=lambda row: (row["relation"].casefold(), row["subject"].casefold(), row["answer"].casefold()))
    return rows_out


def _read_fact_file(path: Path) -> list | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, list) else None


_catalog_cache: dict = {"stamp": None, "rows": None}


def _facts_stamp(facts_dir: Path) -> tuple:
    if not facts_dir.is_dir():
        return (str(facts_dir),)
    rows = []
    for path in sorted(facts_dir.glob("facts_*.json")):
        if not path.is_file():
            continue
        try:
            info = path.stat()
        except OSError:
            continue
        rows.append((path.name, info.st_mtime_ns, info.st_size))
    return (str(facts_dir), tuple(rows))


def catalog(facts_dir: Path) -> list[dict]:
    stamp = _facts_stamp(facts_dir)
    if _catalog_cache["stamp"] == stamp and _catalog_cache["rows"] is not None:
        return _catalog_cache["rows"]
    files: list[tuple[str, list]] = []
    sizes: dict[str, int] = {}
    if facts_dir.is_dir():
        for path in sorted(facts_dir.glob("facts_*.json")):
            if not path.is_file():
                continue
            data = _read_fact_file(path)
            if data is None:
                continue
            files.append((path.name, data))
            sizes[path.name] = len(data)
    rows = group_fact_rows(files, sizes)
    _catalog_cache["stamp"] = stamp
    _catalog_cache["rows"] = rows
    return rows


def fact_by_id(facts_dir: Path, wanted: str) -> dict | None:
    if not FACT_ID_RE.match(wanted or ""):
        return None
    for row in catalog(facts_dir):
        if row["id"] == wanted:
            return row
    return None


def _pass_slot(tree: dict, prompt: str, pass_index: int) -> dict:
    passes = tree.setdefault(prompt, {})
    key = str(int(pass_index))
    slot = passes.get(key)
    if slot is None:
        slot = {"before": None, "cells": {}, "bake": None}
        passes[key] = slot
    return slot


def _keep_cell(cells: dict, echo, recipient, hit, generation) -> None:
    try:
        echo_layer = int(echo)
        recipient_layer = int(recipient)
    except (TypeError, ValueError):
        return
    key = f"{echo_layer}:{recipient_layer}"
    row = {
        "echo_layer": echo_layer,
        "recipient_layer": recipient_layer,
        "hit": bool(hit),
        "generation": generation or "",
    }
    current = cells.get(key)
    if current is None or (row["hit"] and not current["hit"]):
        cells[key] = row


def _note_bake(slot: dict, status: str, hit, generation, echo, recipient, mechanism=None) -> None:
    current = slot.get("bake")
    if current and current.get("status") == "kept" and status != "kept":
        return
    try:
        echo_layer = None if echo is None else int(echo)
    except (TypeError, ValueError):
        echo_layer = None
    try:
        recipient_layer = None if recipient is None else int(recipient)
    except (TypeError, ValueError):
        recipient_layer = None
    slot["bake"] = {
        "status": status,
        "hit": bool(hit),
        "generation": generation or "",
        "echo_layer": echo_layer,
        "recipient_layer": recipient_layer,
    }
    if mechanism:
        slot["bake"]["mechanism"] = str(mechanism)


def extract_events(events_path: Path) -> dict[str, dict]:
    """Prompt to per-pass before, trial cells, and bake.

    A hit at a cell replaces an earlier miss there. A kept write is not
    replaced by a later unbaked try. The last no-hook score updates a kept
    write's wording.
    """
    tree: dict[str, dict] = {}
    current = 1
    try:
        handle = events_path.open(encoding="utf-8")
    except OSError:
        return tree
    with handle:
        for line in handle:
            if not any(marker in line for marker in _EVENT_MARKERS):
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(ev, dict):
                continue
            typ = ev.get("type")
            if typ == "pass" and ev.get("status") == "start":
                try:
                    current = int(ev.get("pass_index") or current)
                except (TypeError, ValueError):
                    pass
                continue
            prompt = ev.get("prompt")
            if not isinstance(prompt, str) or not prompt:
                continue
            try:
                pass_index = int(ev["pass_index"]) if ev.get("pass_index") is not None else current
            except (TypeError, ValueError):
                pass_index = current
            if typ == "recall":
                if ev.get("role") == "donor":
                    continue
                slot = _pass_slot(tree, prompt, pass_index)
                slot["before"] = {
                    "hit": bool(ev.get("known")),
                    "generation": ev.get("generation") or "",
                }
                continue
            if typ == "full_accuracy":
                if ev.get("final") or ev.get("step") or ev.get("one_fact") is not None:
                    continue
                slot = _pass_slot(tree, prompt, pass_index)
                if slot["before"] is None:
                    slot["before"] = {
                        "hit": bool(ev.get("hit")),
                        "generation": ev.get("generation") or "",
                    }
                continue
            if typ == "swap":
                condition = str(ev.get("condition") or "")
                if not condition.startswith("echo_delta"):
                    continue
                slot = _pass_slot(tree, prompt, pass_index)
                _keep_cell(
                    slot["cells"],
                    ev.get("echo_layer"),
                    ev.get("recipient_layer"),
                    ev.get("hit"),
                    ev.get("generation") or "",
                )
                continue
            if typ == "write_step":
                status = ev.get("status")
                if status not in {"done", "unbaked", "solved"}:
                    continue
                slot = _pass_slot(tree, prompt, pass_index)
                mapped = {"done": "kept", "unbaked": "unbaked", "solved": "solved"}[status]
                _note_bake(
                    slot,
                    mapped,
                    True if status == "solved" else ev.get("hit"),
                    ev.get("generation") or "",
                    ev.get("echo_layer"),
                    ev.get("recipient_layer"),
                    ev.get("mechanism"),
                )
                continue
            if typ == "baked_score":
                slot = _pass_slot(tree, prompt, pass_index)
                bake = slot.get("bake")
                if bake and bake.get("status") == "kept":
                    bake["hit"] = bool(ev.get("hit"))
                    bake["generation"] = ev.get("generation") or ""
    return tree


def _prompt_view(slot: dict, prompt: str) -> dict:
    cells = sorted(
        slot.get("cells", {}).values(),
        key=lambda cell: (cell["echo_layer"], cell["recipient_layer"]),
    )
    return {
        "prompt": prompt,
        "before": slot.get("before"),
        "cells": cells,
        "bake": slot.get("bake"),
    }


def card_from_tree(tree: dict, fact: dict, *, run_id: str, recipient: str, status: str | None) -> dict | None:
    passes: dict[str, dict] = {}
    for prompt in fact.get("prompts") or []:
        slots = tree.get(prompt) or {}
        for pass_id, slot in slots.items():
            if not slot.get("before") and not slot.get("cells") and not slot.get("bake"):
                continue
            bucket = passes.setdefault(pass_id, {"prompts": []})
            bucket["prompts"].append(_prompt_view(slot, prompt))
    if not passes:
        return None
    label = Path(str(recipient or "")).name or run_id
    return {
        "id": run_id,
        "kind": "run",
        "title": run_id,
        "model": recipient or "",
        "label": label,
        "status": status or "",
        "error": "",
        "activity": "",
        "passes": passes,
        "pass_ids": sorted(passes, key=lambda item: int(item)),
    }


def load_run_tree(events_path: Path, cache_path: Path) -> dict:
    """The prompt tree for one run, rebuilt when the log's size or mtime changes."""
    try:
        stat = events_path.stat()
    except OSError:
        return {}
    stamp = {"mtime_ns": stat.st_mtime_ns, "size": stat.st_size}
    if cache_path.is_file():
        try:
            saved = json.loads(cache_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            saved = None
        if isinstance(saved, dict) and saved.get("mtime_ns") == stamp["mtime_ns"] and saved.get("size") == stamp["size"]:
            prompts = saved.get("prompts")
            return prompts if isinstance(prompts, dict) else {}
    prompts = extract_events(events_path)
    payload = {"mtime_ns": stamp["mtime_ns"], "size": stamp["size"], "prompts": prompts}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    temporary.replace(cache_path)
    return prompts


def runs_for_fact(fact: dict, runs_dir: Path, entries: list, cache_dir: Path) -> list[dict]:
    """Newest run first. Runs that never mention this fact are left out."""
    cards = []
    if not isinstance(entries, list):
        return cards
    for entry in reversed(entries):
        if not isinstance(entry, dict):
            continue
        run_id = entry.get("id")
        if not isinstance(run_id, str) or not run_id or "/" in run_id or "\\" in run_id:
            continue
        events_path = runs_dir / run_id / "events.jsonl"
        if not events_path.is_file():
            continue
        tree = load_run_tree(events_path, cache_dir / f"{run_id}.json")
        card = card_from_tree(
            tree,
            fact,
            run_id=run_id,
            recipient=str(entry.get("recipient") or ""),
            status=entry.get("status") if isinstance(entry.get("status"), str) else "",
        )
        if card is not None:
            cards.append(card)
    return cards
