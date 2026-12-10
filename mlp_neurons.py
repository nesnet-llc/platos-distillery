"""Extra MLP neurons as a bake fallback.

A neuron is one more row of gate_proj and up_proj and one more column of
down_proj at a layer's MLP, so a model with neurons is a plain Llama checkpoint
with a wider intermediate_size: llama.cpp, Ollama, vLLM and from_pretrained
load it with no extra code.

During the bake the neurons ride on the live model as a forward hook on each
MLP (adds silu(G x) * (U x) @ D to its output), which is the same arithmetic as
the widened matrices and keeps down_proj at its original shape for the weight
writes. _save_edited widens the saved files (widen_saved_checkpoint).

Each neuron fires on one subject token:
- a(x) = proj · x, with proj = k/|k|^2 - (k·mu/|k|^2) e, where k = x_s - mu is
  the subject's MLP input centred by the WikiText mean, and e is a direction
  with e·x close to 1 on every token (a bias unit, fitted on WikiText);
  a(x_s) ~ 1 on the subject.
- gate row = beta (proj - theta e) / b_s, up row = proj: the neuron is
  silu(beta (a - theta b) / b_s) * a, near zero unless a(x) > theta e·x.
- theta = --neuron-threshold x the subject's own ratio (default 0.8), raised up
  to 0.97 x own while more than --neuron-leak of its strength reaches any
  WikiText token.
- down column = (z* - z0) / act, so the layer output at the subject is z*
  exactly (the MLP comes after attention, so nothing else moves at that token).
- offset 1: the same fit on the first token after the subject instead (its
  MLP input for k, a, gate and up; its layer output for z0), so the layer
  output at that later token is z*. The bake tries it when the subject's
  neuron did not stay.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import distill as st

NEURON_FILE = "mlp_neurons.safetensors"
NEURON_META = "mlp_neurons.json"
DEFAULT_BETA = 50.0
DEFAULT_THRESHOLD = 0.8
DEFAULT_LEAK = 0.05
THRESHOLD_TOP = 0.97
BIAS_RIDGE = 1e-3


class NeuronMemory:
    """Neurons per layer, applied as a forward hook on each MLP."""

    def __init__(self, model):
        self.model = model
        self.neurons: dict[int, list[dict]] = {}
        self.stats: dict[int, dict] = {}
        self._packed: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._hooks: dict[int, object] = {}
        # layer -> (stamp, windows key, MLP inputs per window batch on the CPU)
        self.window_inputs: dict[int, tuple] = {}

    @property
    def device(self):
        return next(self.model.parameters()).device

    def n_neurons(self) -> int:
        return sum(len(items) for items in self.neurons.values())

    def _dtype(self):
        return st._module_dtype(self.model)

    def _round(self, vec) -> torch.Tensor:
        """Rounded to the weight dtype, so the live neuron matches the saved one."""
        t = torch.as_tensor(np.asarray(vec, dtype=np.float32))
        return t.to(self._dtype()).to(torch.float32)

    def add(self, layer: int, gate, up, down, label: dict) -> int:
        layer = int(layer)
        self.neurons.setdefault(layer, []).append(
            {"gate": self._round(gate), "up": self._round(up), "down": self._round(down), "label": dict(label)}
        )
        self._repack(layer)
        self._hook(layer)
        return len(self.neurons[layer]) - 1

    def set_down(self, layer: int, index: int, down) -> None:
        self.neurons[int(layer)][index]["down"] = self._round(down)
        self._repack(int(layer))

    def pop(self, layer: int) -> None:
        layer = int(layer)
        self.neurons[layer].pop()
        self._repack(layer)
        if not self.neurons[layer]:
            del self.neurons[layer]
            self._unhook(layer)

    def _repack(self, layer: int) -> None:
        items = self.neurons.get(layer) or []
        if not items:
            self._packed.pop(layer, None)
            return
        dev = self.device
        self._packed[layer] = (
            torch.stack([n["gate"] for n in items]).to(dev),
            torch.stack([n["up"] for n in items]).to(dev),
            torch.stack([n["down"] for n in items]).to(dev),
        )

    def _hook(self, layer: int) -> None:
        if layer in self._hooks:
            return
        mlp = self.model.model.layers[layer].mlp

        def hook(module, inputs, output, _layer=layer):
            packed = self._packed.get(_layer)
            if packed is None:
                return output
            g, u, d = packed
            x = inputs[0].to(torch.float32)
            act = torch.nn.functional.silu(x @ g.T) * (x @ u.T)
            return output + (act @ d).to(output.dtype)

        self._hooks[layer] = mlp.register_forward_hook(hook)

    def _unhook(self, layer: int) -> None:
        handle = self._hooks.pop(layer, None)
        if handle is not None:
            handle.remove()

    def output_at(self, layer: int, x: torch.Tensor) -> torch.Tensor:
        """The neurons' added MLP output for MLP inputs x (rows)."""
        packed = self._packed.get(int(layer))
        if packed is None:
            return torch.zeros(x.shape[0], st.hidden_size(self.model), dtype=torch.float32, device=x.device)
        g, u, d = (t.to(x.device) for t in packed)
        x = x.to(torch.float32)
        return (torch.nn.functional.silu(x @ g.T) * (x @ u.T)) @ d

    def save(self, folder: Path) -> None:
        from safetensors.torch import save_file

        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        tensors = {}
        meta = {"layers": {}}
        for layer, items in sorted(self.neurons.items()):
            tensors[f"gate_{layer}"] = torch.stack([n["gate"] for n in items]).contiguous()
            tensors[f"up_{layer}"] = torch.stack([n["up"] for n in items]).contiguous()
            tensors[f"down_{layer}"] = torch.stack([n["down"] for n in items]).contiguous()
            meta["layers"][str(layer)] = [n["label"] for n in items]
        tmp = folder / (NEURON_FILE + ".tmp")
        save_file(tensors, str(tmp))
        tmp.replace(folder / NEURON_FILE)
        (folder / NEURON_META).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    def load(self, folder: Path) -> int:
        from safetensors.torch import load_file

        folder = Path(folder)
        tensors = load_file(str(folder / NEURON_FILE))
        meta = json.loads((folder / NEURON_META).read_text(encoding="utf-8"))
        for layer in list(self.neurons):
            self._unhook(layer)
        self.neurons = {}
        self._packed = {}
        for key, labels in meta.get("layers", {}).items():
            layer = int(key)
            g, u, d = tensors[f"gate_{layer}"], tensors[f"up_{layer}"], tensors[f"down_{layer}"]
            self.neurons[layer] = [
                {"gate": g[i].float(), "up": u[i].float(), "down": d[i].float(), "label": labels[i]}
                for i in range(len(labels))
            ]
            self._repack(layer)
            self._hook(layer)
        return self.n_neurons()

    def keep_only(self, wanted) -> None:
        """Keep the neurons for which wanted(label) is true."""
        for layer in list(self.neurons):
            self.neurons[layer] = [n for n in self.neurons[layer] if wanted(n["label"])]
            if self.neurons[layer]:
                self._repack(layer)
            else:
                del self.neurons[layer]
                self._packed.pop(layer, None)
                self._unhook(layer)


# --------------------------------------------------------------------------
# Reading the model
# --------------------------------------------------------------------------


def _window_batches(model, windows, batch_size: int):
    device = next(model.parameters()).device
    for start, end in st.chunk_spans(len(windows), max(1, batch_size)):
        ids = torch.tensor(windows[start:end], dtype=torch.long, device=device)
        yield ids, torch.ones_like(ids)


def layer_stats(model, windows, layer: int, batch_size: int) -> dict:
    """WikiText mean of the MLP input and the bias direction e (e·x ~ 1)."""
    acc = {"sum": None, "outer": None, "n": 0}

    def pre(module, args):
        x = args[0].detach().reshape(-1, args[0].shape[-1]).to(torch.float64)
        if acc["sum"] is None:
            acc["sum"] = torch.zeros(x.shape[1], dtype=torch.float64, device=x.device)
            acc["outer"] = torch.zeros(x.shape[1], x.shape[1], dtype=torch.float64, device=x.device)
        acc["sum"] += x.sum(dim=0)
        acc["outer"] += x.T @ x
        acc["n"] += x.shape[0]

    def stop(module, args):
        raise st._StopAtLayer

    handles = [
        model.model.layers[layer].mlp.register_forward_pre_hook(pre),
        model.model.layers[layer].mlp.register_forward_pre_hook(stop),
    ]
    try:
        for ids, mask in _window_batches(model, windows, batch_size):
            try:
                with torch.no_grad():
                    model(input_ids=ids, attention_mask=mask, use_cache=False)
            except st._StopAtLayer:
                pass
    finally:
        for handle in handles:
            handle.remove()
    n = acc["n"]
    mu = acc["sum"] / n
    cov = acc["outer"] / n - torch.outer(mu, mu)
    ridge = BIAS_RIDGE * float(torch.trace(cov)) / cov.shape[0]
    sol = torch.linalg.solve(cov + ridge * torch.eye(cov.shape[0], dtype=cov.dtype, device=cov.device), mu)
    e = sol / float(mu @ sol)
    return {"mu": mu.to(torch.float32), "e": e.to(torch.float32)}


def has_token_after_subject(tokenizer, prompt: str, subject: str) -> bool:
    """False when the subject is the prompt's last token."""
    ids = tokenizer(prompt, add_special_tokens=True)["input_ids"]
    return st.last_subject_index(tokenizer, prompt, subject) + 1 < len(ids)


def _at_subject(model, tokenizer, prompt: str, subject: str, layer: int, offset: int = 0):
    """(MLP input, layer output) at the prompt's subject token, or `offset` tokens after it."""
    device = next(model.parameters()).device
    batch = st.collate_prompts(tokenizer, [prompt], device, [subject])
    pos = int(batch["positions"][0]) + int(offset)
    if not 0 <= pos < int(batch["input_ids"].shape[1]):
        raise ValueError(f"{prompt!r} has no token {offset} after its subject")
    seen = {}
    block = model.model.layers[layer]

    def pre(module, args):
        seen["x"] = args[0][0, pos].detach().to(torch.float32).clone()

    def post(module, inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        seen["z"] = hidden[0, pos].detach().to(torch.float32).clone()

    handles = [block.mlp.register_forward_pre_hook(pre), block.register_forward_hook(post)]
    try:
        with torch.no_grad():
            model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                position_ids=batch["position_ids"],
                use_cache=False,
            )
    finally:
        for h in handles:
            h.remove()
    return seen["x"], seen["z"]


def mlp_inputs_at_subjects(model, tokenizer, prompts, subjects, layer: int, batch_size: int) -> torch.Tensor:
    device = next(model.parameters()).device
    rows: list[torch.Tensor] = []
    for start, end in st.chunk_spans(len(prompts), max(1, batch_size)):
        batch = st.collate_prompts(tokenizer, prompts[start:end], device, subjects[start:end])
        seen = {}

        def pre(module, args, _batch=batch):
            act = args[0]
            idx = torch.arange(act.size(0), device=act.device)
            seen["x"] = act[idx, _batch["positions"]].detach().to(torch.float32)

        handle = model.model.layers[layer].mlp.register_forward_pre_hook(pre)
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
        rows.append(seen["x"])
    return torch.cat(rows, dim=0)


def _windows_key(windows, batch_size: int) -> tuple:
    digest = hashlib.sha256(np.asarray(windows, dtype=np.int64).tobytes()).hexdigest()
    return (len(windows), int(batch_size), digest)


def window_mlp_inputs(model, windows, layer: int, batch_size: int, memory: NeuronMemory | None = None) -> list:
    """The MLP input at `layer` for each window batch, as the model holds it, on the CPU.

    Each forward stops at the layer. With a memory the reads are kept per
    layer and reused while nothing below the layer changed
    (st._lower_layers_stamp), so a neuron try does not rerun WikiText.
    """
    layer = int(layer)
    stamp = st._lower_layers_stamp(model, layer, memory) if memory is not None else None
    wkey = _windows_key(windows, batch_size) if stamp is not None else None
    if stamp is not None:
        held = memory.window_inputs.get(layer)
        if held is not None and held[0] == stamp and held[1] == wkey:
            return held[2]
    chunks: list[torch.Tensor] = []

    def pre(module, args):
        chunks.append(args[0].detach().cpu())
        raise st._StopAtLayer

    handle = model.model.layers[layer].mlp.register_forward_pre_hook(pre)
    try:
        for ids, mask in _window_batches(model, windows, batch_size):
            try:
                with torch.no_grad():
                    model(input_ids=ids, attention_mask=mask, use_cache=False)
            except st._StopAtLayer:
                pass
    finally:
        handle.remove()
    if stamp is not None:
        memory.window_inputs[layer] = (stamp, wkey, chunks)
    return chunks


def _ab_on_windows(model, windows, layer: int, proj: torch.Tensor, e: torch.Tensor, batch_size: int, memory=None):
    device = next(model.parameters()).device
    a_out, b_out = [], []
    for chunk in window_mlp_inputs(model, windows, layer, batch_size, memory):
        x = chunk.to(device).to(torch.float32).reshape(-1, chunk.shape[-1])
        a_out.append((x @ proj.to(x.device)).cpu())
        b_out.append((x @ e.to(x.device)).cpu())
    if not a_out:
        return torch.zeros(0), torch.zeros(0)
    return torch.cat(a_out), torch.cat(b_out)


def neuron_act(a, b, theta: float, beta: float, b_s: float):
    return torch.nn.functional.silu(beta * (a - theta * b) / b_s) * a


def pick_threshold(a_w, b_w, a_s: float, b_s: float, beta: float, start: float, leak: float, steps: int = 12):
    """From start x own up to THRESHOLD_TOP x own: the first threshold at which no
    WikiText token gets more than `leak` of the neuron's strength on its subject.
    Returns (threshold, largest WikiText share there)."""
    own = a_s / b_s
    a_t = torch.as_tensor([a_s], dtype=torch.float32)
    b_t = torch.as_tensor([b_s], dtype=torch.float32)
    last = None
    top = max(start, THRESHOLD_TOP)
    for frac in np.linspace(start, top, steps + 1):
        theta = float(frac * own)
        own_act = float(neuron_act(a_t, b_t, theta, beta, b_s)[0])
        if own_act <= 0:
            break
        share = float((neuron_act(a_w, b_w, theta, beta, b_s).abs() / own_act).max()) if a_w.numel() else 0.0
        last = (theta, share)
        if share <= leak:
            return last
    return last if last is not None else (float(start * own), float("inf"))


def add_neuron(
    memory: NeuronMemory,
    tokenizer,
    windows,
    prompt: str,
    subject: str,
    layer: int,
    z_star,
    label: dict,
    *,
    beta: float = DEFAULT_BETA,
    threshold: float = DEFAULT_THRESHOLD,
    leak: float = DEFAULT_LEAK,
    batch_size: int = 4,
    offset: int = 0,
) -> dict:
    """Add one neuron that sends this prompt's subject token to z* at `layer`.

    offset 1 fits the first token after the subject instead, with the same
    formula, z* and leak budget. Returns its numbers; status "added",
    "no-room" or "over-leak" (nothing added). over-leak: no threshold up to
    THRESHOLD_TOP x own keeps every WikiText token at or under `leak` of the
    fitted token's strength."""
    model = memory.model
    layer = int(layer)
    if layer not in memory.stats:
        memory.stats[layer] = layer_stats(model, windows, layer, batch_size)
    mu, e = memory.stats[layer]["mu"], memory.stats[layer]["e"]
    x_s, z0 = _at_subject(model, tokenizer, prompt, subject, layer, offset)
    mu, e = mu.to(x_s.device), e.to(x_s.device)
    k = x_s - mu
    kk = float(k @ k)
    b_s = float(e @ x_s)
    if kk <= 0 or b_s <= 0:
        return {"status": "no-room", "e_dot_x": b_s}
    proj = k / kk - (float(k @ mu) / kk) * e
    a_s = float(proj @ x_s)
    own = a_s / b_s
    if own <= 0:
        return {"status": "no-room", "e_dot_x": b_s, "own_ratio": own}
    a_w, b_w = _ab_on_windows(model, windows, layer, proj, e, batch_size, memory)
    theta, share = pick_threshold(a_w, b_w, a_s, b_s, beta, threshold, leak)
    if not share <= leak:
        return {
            "status": "over-leak",
            "theta": theta,
            "own_ratio": own,
            "threshold_share": theta / own,
            "wikitext_leak": share if np.isfinite(share) else None,
            "leak_budget": leak,
            "e_dot_x": b_s,
        }
    gate = beta * (proj - theta * e) / b_s
    up = proj
    index = memory.add(layer, gate.cpu().numpy(), up.cpu().numpy(), np.zeros(z0.shape[0], dtype=np.float32), label)
    g, u = memory.neurons[layer][index]["gate"].to(x_s.device), memory.neurons[layer][index]["up"].to(x_s.device)
    act_s = float(torch.nn.functional.silu(g @ x_s) * (u @ x_s))
    if not np.isfinite(act_s) or abs(act_s) < 1e-6:
        memory.pop(layer)
        return {"status": "no-room", "e_dot_x": b_s, "own_ratio": own, "act_on_subject": act_s}
    target = torch.as_tensor(np.asarray(z_star, dtype=np.float32), device=z0.device)
    memory.set_down(layer, index, ((target - z0) / act_s).cpu().numpy())
    _x1, z1 = _at_subject(model, tokenizer, prompt, subject, layer, offset)
    gap = float((target - z0).norm())
    err = float((target - z1).norm()) / gap if gap else 0.0
    wiki_share = share if np.isfinite(share) else None
    return {
        "status": "added",
        "theta": theta,
        "own_ratio": own,
        "threshold_share": theta / own,
        "wikitext_leak": wiki_share,
        "e_dot_x": b_s,
        "act_on_subject": act_s,
        "rel_error": err,
    }


# --------------------------------------------------------------------------
# Saving as a plain checkpoint
# --------------------------------------------------------------------------


def widen_saved_checkpoint(folder: Path, memory: NeuronMemory) -> int:
    """Add the neurons to the saved MLP matrices in folder, one shard at a time.

    Every layer gets the same number of extra neurons (zeros where a layer has
    fewer), since Llama's config has one intermediate_size. Returns the extra
    width per layer."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    folder = Path(folder)
    extra = max((len(items) for items in memory.neurons.values()), default=0)
    if extra <= 0:
        return 0
    config_path = folder / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    old = int(config["intermediate_size"])
    added_bytes = 0
    for shard in sorted(folder.glob("*.safetensors")):
        if shard.name in (NEURON_FILE,):
            continue
        tensors = {}
        with safe_open(str(shard), framework="pt") as f:
            metadata = f.metadata()
            for name in f.keys():
                t = f.get_tensor(name)
                parts = name.split(".")
                if "mlp" in parts and "layers" in parts and parts[-1] == "weight" and parts[-2] in ("gate_proj", "up_proj", "down_proj"):
                    layer = int(parts[parts.index("layers") + 1])
                    items = memory.neurons.get(layer) or []
                    if parts[-2] == "down_proj":
                        add = torch.zeros(t.shape[0], extra, dtype=t.dtype)
                        for i, n in enumerate(items):
                            add[:, i] = n["down"].to(t.dtype)
                        t = torch.cat([t, add], dim=1)
                    else:
                        add = torch.zeros(extra, t.shape[1], dtype=t.dtype)
                        key = "gate" if parts[-2] == "gate_proj" else "up"
                        for i, n in enumerate(items):
                            add[i] = n[key].to(t.dtype)
                        t = torch.cat([t, add], dim=0)
                    added_bytes += add.numel() * add.element_size()
                tensors[name] = t.contiguous()
        tmp = shard.with_name(shard.name + ".tmp")
        save_file(tensors, str(tmp), metadata=metadata or {"format": "pt"})
        tmp.replace(shard)
    config["intermediate_size"] = old + extra
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    index = folder / "model.safetensors.index.json"
    if index.is_file():
        data = json.loads(index.read_text(encoding="utf-8"))
        meta = data.setdefault("metadata", {})
        if "total_size" in meta:
            meta["total_size"] = int(meta["total_size"]) + added_bytes
        index.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    labels = {str(layer): [n["label"] for n in items] for layer, items in sorted(memory.neurons.items())}
    (folder / "neurons_written.json").write_text(
        json.dumps({"intermediate_size_before": old, "extra_per_layer": extra, "layers": labels}, indent=2) + "\n",
        encoding="utf-8",
    )
    return extra
