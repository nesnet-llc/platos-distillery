"""Every edit a run keeps, in one small file, so the edited model can be rebuilt.

A run writes runs/<id>/edits.safetensors as it bakes. It holds, in order:

  down_proj  one kept weight step at a layer: W <- W + α·U·V, rounded to the
             weight dtype. U·V is the solve's own update in compact form
             (usually one column and one row). The few elements whose rounding
             came out different from the real run, if any, are stored as fixes,
             so replaying the step gives the exact kept matrix.
  neuron     one kept MLP neuron (gate row, up row, down column).
  pass_end   the run saved its checkpoint here: neurons kept since the last
             save are widened into the MLP matrices (like the real save).

apply_edits.py replays the file on the base model and writes the same
checkpoint the run saved, without the cube or the bake.

Kept cells are written here before the bake cursor, like the kept matrix; on
resume, steps of the plan that the cursor did not keep are dropped.
"""

from __future__ import annotations

import hashlib
import json
import re
import os
import time
from pathlib import Path

import torch

EDIT_FILE = "edits.safetensors"
FORMAT = "platos-edits/1"


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------


def tensor_sha(t: torch.Tensor) -> str:
    """sha256 of a tensor's raw bytes (dtype and shape go in the digest too)."""
    t = t.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(f"{t.dtype}|{tuple(t.shape)}|".encode())
    digest.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def dtype_name(dtype: torch.dtype) -> str:
    return str(dtype).replace("torch.", "")


def dtype_from_name(name: str) -> torch.dtype:
    value = getattr(torch, str(name), None)
    if not isinstance(value, torch.dtype):
        raise ValueError(f"unknown dtype {name!r}")
    return value


def compact_factors(residual_cols: torch.Tensor, solved: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The update residual_cols @ solved with zero columns dropped and equal
    columns merged (their rows of solved summed).

    The preserved solve has one residual column for the bare key, a copy of it
    for each key prefix and a zero column for each held key, so the update
    is rank one: U is (d_out, 1) and V is (1, d_in).
    """
    R = residual_cols.detach().to(dtype=torch.float64, device="cpu")
    S = solved.detach().to(dtype=torch.float64, device="cpu")
    if R.ndim != 2 or S.ndim != 2 or R.shape[1] != S.shape[0]:
        raise ValueError(f"factor shapes {tuple(R.shape)} and {tuple(S.shape)} do not chain")
    cols: list[torch.Tensor] = []
    rows: list[torch.Tensor] = []
    for j in range(R.shape[1]):
        col = R[:, j]
        if not bool(col.any()):
            continue
        for i, seen in enumerate(cols):
            if torch.equal(seen, col):
                rows[i] = rows[i] + S[j]
                break
        else:
            cols.append(col)
            rows.append(S[j].clone())
    if not cols:
        return torch.zeros(R.shape[0], 1, dtype=torch.float64), torch.zeros(1, S.shape[1], dtype=torch.float64)
    return torch.stack(cols, dim=1).contiguous(), torch.stack(rows, dim=0).contiguous()


def replay_down_proj(before: torch.Tensor, u: torch.Tensor, v: torch.Tensor, alpha: float) -> torch.Tensor:
    """W + α·U·V in float64, rounded to W's dtype (as install_down_proj does)."""
    W = before.detach().to(dtype=torch.float64, device="cpu")
    update = u.to(dtype=torch.float64) @ v.to(dtype=torch.float64)
    if float(alpha) != 1.0:
        update = float(alpha) * update
    return (W + update).to(dtype=before.dtype)


def _apply_fixes(weight: torch.Tensor, index: torch.Tensor | None, value: torch.Tensor | None) -> torch.Tensor:
    if index is None or value is None or index.numel() == 0:
        return weight
    flat = weight.reshape(-1).clone()
    flat[index.to(torch.long)] = value.to(dtype=weight.dtype)
    return flat.reshape(weight.shape)


def _differs(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Flat indices where a and b differ bit for bit."""
    width = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[a.element_size()]
    return torch.nonzero(a.reshape(-1).view(width) != b.reshape(-1).view(width)).reshape(-1)


# --------------------------------------------------------------------------
# The file
# --------------------------------------------------------------------------


class EditFile:
    """The ops list (in the safetensors metadata) and their tensors."""

    def __init__(self, header: dict | None = None, ops: list | None = None, tensors: dict | None = None):
        self.header = dict(header or {})
        self.ops: list[dict] = list(ops or [])
        self.tensors: dict[str, torch.Tensor] = dict(tensors or {})

    @classmethod
    def read(cls, path: Path) -> "EditFile":
        from safetensors import safe_open

        path = Path(path)
        if path.is_dir():
            path = path / EDIT_FILE
        tensors = {}
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            meta = handle.metadata() or {}
            for key in handle.keys():
                tensors[key] = handle.get_tensor(key)
        if meta.get("format") != FORMAT:
            raise ValueError(f"{path} is not an edit file ({meta.get('format')!r})")
        return cls(json.loads(meta.get("header") or "{}"), json.loads(meta.get("ops") or "[]"), tensors)

    @classmethod
    def open(cls, run_dir: Path) -> "EditFile":
        path = Path(run_dir) / EDIT_FILE
        if path.is_file():
            return cls.read(path)
        return cls()

    def write(self, run_dir: Path) -> Path:
        from safetensors.torch import save_file

        path = Path(run_dir) / EDIT_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        # Only tensors that an op still names.
        named = {name for op in self.ops for name in (op.get("tensors") or {}).values()}
        tensors = {name: t.detach().cpu().contiguous() for name, t in self.tensors.items() if name in named}
        self.tensors = tensors
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        try:
            save_file(
                tensors,
                str(tmp),
                metadata={
                    "format": FORMAT,
                    "header": json.dumps(self.header, ensure_ascii=False, default=str),
                    "ops": json.dumps(self.ops, ensure_ascii=False, default=str),
                },
            )
            os.replace(tmp, path)
        finally:
            if tmp.exists():
                tmp.unlink()
        return path

    def next_id(self) -> int:
        return 1 + max((int(op.get("id", 0)) for op in self.ops), default=0)

    def tensor(self, op: dict, role: str) -> torch.Tensor | None:
        name = (op.get("tensors") or {}).get(role)
        return None if name is None else self.tensors[name]

    def add_op(self, op: dict, tensors: dict[str, torch.Tensor]) -> dict:
        op_id = self.next_id()
        op = {"id": op_id, **op, "tensors": {}}
        for role, t in tensors.items():
            if t is None:
                continue
            name = f"op{op_id}.{role}"
            self.tensors[name] = t.detach().cpu().contiguous()
            op["tensors"][role] = name
        self.ops.append(op)
        return op


def _header_for(args, edits: EditFile) -> dict:
    header = dict(edits.header)
    header.setdefault("format", FORMAT)
    header.setdefault("created", time.strftime("%Y-%m-%dT%H:%M:%S"))
    if args is not None:
        header.setdefault("recipient", str(getattr(args, "recipient", "") or ""))
        run_dir = getattr(args, "run_dir", None)
        if run_dir:
            header.setdefault("run_id", Path(run_dir).name)
    return header


def _plain(value):
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    try:
        return float(value)
    except (TypeError, ValueError):
        return str(value)


# --------------------------------------------------------------------------
# Recording (called by distill.py)
# --------------------------------------------------------------------------


def record_down_proj(
    args,
    run_dir: Path,
    *,
    layer: int,
    before: torch.Tensor,
    after: torch.Tensor,
    factors: dict,
    pass_index: int,
    plan_id: str | None = None,
    fact_index: int | None = None,
    cell_index: int | None = None,
    label: dict | None = None,
) -> dict:
    """Add one kept weight step. factors is {"u", "v", "alpha"} from the solve."""
    before = before.detach().cpu()
    after = after.detach().cpu()
    if before.shape != after.shape or before.dtype != after.dtype:
        raise ValueError(
            f"L{layer} step changes the matrix from {before.dtype} {tuple(before.shape)} "
            f"to {after.dtype} {tuple(after.shape)}"
        )
    u = factors["u"].detach().to(dtype=torch.float64, device="cpu")
    v = factors["v"].detach().to(dtype=torch.float64, device="cpu")
    alpha = float(factors.get("alpha", 1.0))
    replayed = replay_down_proj(before, u, v, alpha)
    fix_index = _differs(replayed, after)
    fix_value = after.reshape(-1)[fix_index] if fix_index.numel() else None
    edits = EditFile.open(run_dir)
    edits.header = _header_for(args, edits)
    op = edits.add_op(
        {
            "kind": "down_proj",
            "layer": int(layer),
            "alpha": alpha,
            "rank": int(u.shape[1]),
            "dtype": dtype_name(after.dtype),
            "shape": list(after.shape),
            "pass_index": int(pass_index),
            "plan_id": plan_id,
            "fact_index": None if fact_index is None else int(fact_index),
            "cell_index": None if cell_index is None else int(cell_index),
            "n_fixed": int(fix_index.numel()),
            "before_sha": tensor_sha(before),
            "after_sha": tensor_sha(after),
            "label": _plain(label or {}),
        },
        {
            "u": u,
            "v": v,
            "fix_index": fix_index.to(torch.int64) if fix_index.numel() else None,
            "fix_value": fix_value,
        },
    )
    edits.write(run_dir)
    return op


def record_neuron(
    args,
    run_dir: Path,
    *,
    layer: int,
    neuron: dict,
    dtype: torch.dtype,
    pass_index: int,
    plan_id: str | None = None,
    fact_index: int | None = None,
    cell_index: int | None = None,
) -> dict:
    """Add one kept MLP neuron (the dict NeuronMemory keeps)."""
    edits = EditFile.open(run_dir)
    edits.header = _header_for(args, edits)
    op = edits.add_op(
        {
            "kind": "neuron",
            "layer": int(layer),
            "dtype": dtype_name(dtype),
            "pass_index": int(pass_index),
            "plan_id": plan_id,
            "fact_index": None if fact_index is None else int(fact_index),
            "cell_index": None if cell_index is None else int(cell_index),
            "label": _plain(neuron.get("label") or {}),
        },
        {
            "gate": neuron["gate"].float(),
            "up": neuron["up"].float(),
            "down": neuron["down"].float(),
        },
    )
    edits.write(run_dir)
    return op


def record_pass_end(args, run_dir: Path, model, pass_index: int, saved_to=None) -> dict | None:
    """The run saved its checkpoint for this pass. Replaces an earlier pass_end
    of the same pass (a resumed pass saves again)."""
    import distill as st

    edits = EditFile.open(run_dir)
    edits.header = _header_for(args, edits)
    edits.ops = [
        op for op in edits.ops
        if not (op.get("kind") == "pass_end" and int(op.get("pass_index", -1)) == int(pass_index))
    ]
    tensors: dict[str, torch.Tensor] = {}
    down_sha = {}
    for op in edits.ops:
        if op.get("kind") == "down_proj" and int(op.get("pass_index", -1)) == int(pass_index):
            layer = int(op["layer"])
            down_sha[str(layer)] = tensor_sha(model.model.layers[layer].mlp.down_proj.weight)
    op = edits.add_op(
        {
            "kind": "pass_end",
            "pass_index": int(pass_index),
            "dtype": dtype_name(st._module_dtype(model)),
            "intermediate_size": int(model.config.intermediate_size),
            "down_proj_sha": down_sha,
            "saved_to": None if saved_to is None else str(saved_to),
        },
        tensors,
    )
    path = edits.write(run_dir)
    n = sum(1 for item in edits.ops if item.get("kind") in ("down_proj", "neuron"))
    print(f"  edits: {n} kept edit(s) in {path} ({path.stat().st_size / 1024:.0f} KB)", flush=True)
    return op


def mark_incomplete(run_dir: Path, reason: str) -> None:
    """An edit could not be recorded: apply_edits.py refuses this file unless forced."""
    try:
        edits = EditFile.open(run_dir)
        edits.header = _header_for(None, edits)
        edits.header.setdefault("incomplete", [])
        edits.header["incomplete"].append(str(reason)[:500])
        edits.write(run_dir)
    except Exception as exc:  # noqa: BLE001
        print(f"  could not mark {EDIT_FILE} incomplete either ({exc})", flush=True)


def start_pass(run_dir: Path, pass_index: int) -> None:
    """A new bake plan for this pass: drop anything recorded for it or later
    (left by an earlier attempt in the same run folder)."""
    path = Path(run_dir) / EDIT_FILE
    if not path.is_file():
        return
    edits = EditFile.read(path)
    keep = [op for op in edits.ops if int(op.get("pass_index", 0)) < int(pass_index)]
    if len(keep) != len(edits.ops):
        edits.ops = keep
        edits.write(run_dir)


def prune_to_cursor(run_dir: Path, plan_id: str, kept: set[tuple[int, int]]) -> int:
    """On resume: drop this plan's steps the cursor did not keep (a crash can
    record a step before its cursor). Returns how many were dropped."""
    path = Path(run_dir) / EDIT_FILE
    if not path.is_file():
        return 0
    edits = EditFile.read(path)
    keep = []
    for op in edits.ops:
        if (
            op.get("kind") in ("down_proj", "neuron")
            and op.get("plan_id") == plan_id
            and (int(op.get("fact_index", -1)), int(op.get("cell_index", -1))) not in kept
        ):
            continue
        keep.append(op)
    dropped = len(edits.ops) - len(keep)
    if dropped:
        edits.ops = keep
        edits.write(run_dir)
    return dropped


# --------------------------------------------------------------------------
# Replaying (apply_edits.py)
# --------------------------------------------------------------------------


def passes(edits: EditFile) -> list[dict]:
    """Ops grouped by save: [{"pass_index", "steps": [...], "end": op or None}]."""
    groups: list[dict] = []
    current: dict | None = None
    for op in edits.ops:
        if current is None:
            current = {"pass_index": int(op.get("pass_index", 1)), "steps": [], "end": None}
        if op.get("kind") == "pass_end":
            current["end"] = op
            current["pass_index"] = int(op["pass_index"])
            groups.append(current)
            current = None
        else:
            current["steps"].append(op)
    if current is not None and current["steps"]:
        groups.append(current)
    return groups


def apply_down_proj(model, edits: EditFile, op: dict, check: bool = True) -> None:
    layer = int(op["layer"])
    linear = model.model.layers[layer].mlp.down_proj
    before = linear.weight.detach().cpu()
    if dtype_name(before.dtype) != op["dtype"] or list(before.shape) != list(op["shape"]):
        raise RuntimeError(
            f"edit {op['id']} expects L{layer} down_proj {op['dtype']} {op['shape']}, "
            f"the model has {dtype_name(before.dtype)} {list(before.shape)}"
        )
    if check and tensor_sha(before) != op["before_sha"]:
        raise RuntimeError(
            f"edit {op['id']}: L{layer} down_proj is not the matrix this edit was made on "
            "(a different base model, or an earlier edit is missing)"
        )
    after = replay_down_proj(before, edits.tensor(op, "u"), edits.tensor(op, "v"), float(op["alpha"]))
    after = _apply_fixes(after, edits.tensor(op, "fix_index"), edits.tensor(op, "fix_value"))
    if check and tensor_sha(after) != op["after_sha"]:
        raise RuntimeError(f"edit {op['id']}: replayed L{layer} down_proj does not match the run's")
    with torch.no_grad():
        linear.weight.copy_(after.to(device=linear.weight.device))


def attach_neurons(model, edits: EditFile, ops: list[dict]):
    """A NeuronMemory on the model holding these neurons, in kept order."""
    import distill as st

    memory = st.neuron_memory_for(model)
    for op in ops:
        memory.add(
            int(op["layer"]),
            edits.tensor(op, "gate").numpy(),
            edits.tensor(op, "up").numpy(),
            edits.tensor(op, "down").numpy(),
            op.get("label") or {},
        )
    return memory


def read_ops(path: Path) -> EditFile:
    """The header and ops of an edit file, without loading its tensors."""
    from safetensors import safe_open

    path = Path(path)
    if path.is_dir():
        path = path / EDIT_FILE
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        meta = handle.metadata() or {}
    if meta.get("format") != FORMAT:
        raise ValueError(f"{path} is not an edit file ({meta.get('format')!r})")
    return EditFile(json.loads(meta.get("header") or "{}"), json.loads(meta.get("ops") or "[]"))


def listing(edits: EditFile) -> dict:
    """The edits in order, one plain row each, grouped by pass (for the dashboard)."""
    header = edits.header
    out = {
        "recipient": header.get("recipient"),
        "run_id": header.get("run_id"),
        "incomplete": list(header.get("incomplete") or []),
        "passes": [],
    }
    order = 0
    for group in passes(edits):
        steps = []
        for op in group["steps"]:
            order += 1
            label = op.get("label") or {}
            row = {
                "order": order,
                "id": op.get("id"),
                "kind": "weight" if op.get("kind") == "down_proj" else str(op.get("kind")),
                "layer": op.get("layer"),
                "prompt": label.get("prompt") or "",
                "answer": label.get("answer") or "",
                "cell": label.get("cell") or "",
                "echo_layer": label.get("echo_layer"),
                "variant": label.get("variant"),
            }
            if op.get("kind") == "down_proj":
                row.update(alpha=op.get("alpha"), rank=op.get("rank"), n_fixed=op.get("n_fixed") or 0)
            steps.append(row)
        end = group["end"]
        out["passes"].append({
            "pass_index": group["pass_index"],
            "saved": bool(end),
            "n_weight": sum(1 for row in steps if row["kind"] == "weight"),
            "n_neuron": sum(1 for row in steps if row["kind"] == "neuron"),
            "steps": steps,
        })
    return out


# --------------------------------------------------------------------------
# Compact JSON: every edit as one array of exactly the numbers it needs
# --------------------------------------------------------------------------
#
# {"base": <model>, "dtype": "float16", "edits": [entry, ..., "pass", entry, ...]}
#
#   weight step: ["model.layers.L.mlp.down_proj.weight", alpha, u, v, overrides]
#                W <- round(W + alpha * u v^T), then W[row, col] = value for
#                each [row, col, value] in overrides (the rare entries float64
#                rounding lands one step off). Rank > 1: u and v are lists of
#                vectors and the update is alpha * sum_r u_r v_r^T.
#   neuron:      ["model.layers.L.mlp.neuron", gate, up, down]
#                one new MLP neuron: mlp(x) += SiLU(gate.x) * (up.x) * down
#   "pass":      the run saved and reloaded here; the neurons kept so far
#                become part of the model's MLP width.
#
# Numbers are written exactly (shortest form that reads back to the same
# float), so a replay from this file matches the run bit for bit.

COMPACT_FORMAT = "platos-edits-json/1"
_LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.mlp\.(down_proj\.weight|neuron)$")


def _floats(t: torch.Tensor) -> list[float]:
    return [float(x) for x in t.detach().to(torch.float64).reshape(-1).tolist()]


def compact_entry(edits: EditFile, op: dict) -> list:
    """One weight step or neuron as its compact array."""
    layer = int(op["layer"])
    if op["kind"] == "down_proj":
        u = edits.tensor(op, "u").to(torch.float64)
        v = edits.tensor(op, "v").to(torch.float64)
        cols = int(v.shape[1])
        overrides = []
        index = edits.tensor(op, "fix_index")
        value = edits.tensor(op, "fix_value")
        if index is not None and value is not None:
            for k in range(int(index.numel())):
                r, c = divmod(int(index[k]), cols)
                overrides.append([r, c, float(value[k])])
        if u.shape[1] == 1:
            uu, vv = _floats(u[:, 0]), _floats(v[0])
        else:
            uu = [_floats(u[:, r]) for r in range(u.shape[1])]
            vv = [_floats(v[r]) for r in range(v.shape[0])]
        return [f"model.layers.{layer}.mlp.down_proj.weight", float(op["alpha"]), uu, vv, overrides]
    if op["kind"] == "neuron":
        return [
            f"model.layers.{layer}.mlp.neuron",
            _floats(edits.tensor(op, "gate")),
            _floats(edits.tensor(op, "up")),
            _floats(edits.tensor(op, "down")),
        ]
    raise ValueError(f"op kind {op.get('kind')!r} has no compact form")


def to_compact(edits: EditFile) -> dict:
    """The whole edit file as compact JSON (see above)."""
    groups = passes(edits)
    dtypes = {op["dtype"] for group in groups for op in group["steps"] if op.get("dtype")}
    if len(dtypes) > 1:
        raise ValueError(f"edits in more than one dtype ({sorted(dtypes)}) have no single compact file")
    entries: list = []
    for n, group in enumerate(groups):
        if n:
            entries.append("pass")
        entries.extend(compact_entry(edits, op) for op in group["steps"])
    out = {"format": COMPACT_FORMAT, "base": edits.header.get("recipient"),
           "dtype": next(iter(dtypes), None), "edits": entries}
    if edits.header.get("incomplete"):
        out["incomplete"] = list(edits.header["incomplete"])
    return out


def compact_json(edits: EditFile) -> str:
    """to_compact as text with no spaces."""
    return json.dumps(to_compact(edits), separators=(",", ":"), ensure_ascii=False)


def from_compact(data: dict) -> EditFile:
    """An EditFile that apply_edits.replay can run (no sha checks: give verify=False)."""
    if data.get("format", COMPACT_FORMAT) != COMPACT_FORMAT:
        raise ValueError(f"not a compact edit file ({data.get('format')!r})")
    dtype = data.get("dtype") or "float16"
    edits = EditFile({"recipient": data.get("base"), "source": "compact json",
                      **({"incomplete": data["incomplete"]} if data.get("incomplete") else {})})
    pass_index = 1
    for entry in data.get("edits") or []:
        if entry == "pass":
            edits.add_op({"kind": "pass_end", "pass_index": pass_index}, {})
            pass_index += 1
            continue
        match = _LAYER_RE.match(str(entry[0]))
        if not match:
            raise ValueError(f"unknown edit target {entry[0]!r}")
        layer = int(match.group(1))
        if match.group(2) == "neuron":
            gate, up, down = (torch.tensor(x, dtype=torch.float32) for x in entry[1:4])
            edits.add_op({"kind": "neuron", "layer": layer, "dtype": dtype, "pass_index": pass_index},
                         {"gate": gate, "up": up, "down": down})
            continue
        _, alpha, uu, vv, overrides = entry
        if uu and isinstance(uu[0], list):
            u = torch.tensor(uu, dtype=torch.float64).T.contiguous()
            v = torch.tensor(vv, dtype=torch.float64)
        else:
            u = torch.tensor(uu, dtype=torch.float64).reshape(-1, 1)
            v = torch.tensor(vv, dtype=torch.float64).reshape(1, -1)
        cols = int(v.shape[1])
        fix_index = fix_value = None
        if overrides:
            fix_index = torch.tensor([int(r) * cols + int(c) for r, c, _ in overrides], dtype=torch.int64)
            fix_value = torch.tensor([float(x) for _, _, x in overrides], dtype=torch.float64)
        edits.add_op(
            {"kind": "down_proj", "layer": layer, "alpha": float(alpha), "rank": int(u.shape[1]),
             "dtype": dtype, "shape": [int(u.shape[0]), cols], "pass_index": pass_index,
             "n_fixed": len(overrides or [])},
            {"u": u, "v": v, "fix_index": fix_index, "fix_value": fix_value},
        )
    if edits.ops and edits.ops[-1].get("kind") != "pass_end":
        edits.add_op({"kind": "pass_end", "pass_index": pass_index}, {})
    return edits


def summary_lines(edits: EditFile) -> list[str]:
    lines = []
    header = edits.header
    lines.append(f"base model: {header.get('recipient') or '?'}   run: {header.get('run_id') or '?'}")
    for group in passes(edits):
        steps = group["steps"]
        weights = [op for op in steps if op["kind"] == "down_proj"]
        neurons = [op for op in steps if op["kind"] == "neuron"]
        end = group["end"]
        saved = "saved" if end else "NOT saved by the run (it stopped before the end of this pass)"
        lines.append(
            f"pass {group['pass_index']}: {len(weights)} weight step(s), {len(neurons)} neuron(s); {saved}"
        )
        for op in steps:
            label = op.get("label") or {}
            what = label.get("prompt") or ""
            answer = label.get("answer")
            if answer:
                what = f"{what!r} -> {answer!r}"
            if op["kind"] == "down_proj":
                fixed = f", {op['n_fixed']} fixed" if op.get("n_fixed") else ""
                lines.append(f"  L{op['layer']} weight  α={op['alpha']:g} rank {op['rank']}{fixed}  {what}")
            else:
                lines.append(f"  L{op['layer']} neuron  {what}")
    return lines
