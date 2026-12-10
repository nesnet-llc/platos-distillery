# How Plato's Distillery works

This document walks through one run end to end: what is measured, what is
computed, what gets written into the model, and how the result is checked. It
follows the code in `distill.py` (the run), `mlp_neurons.py` (the neuron
fallback), `answer_judge.py` (scoring) and `benchmark.py` (evaluation).

- [Vocabulary](#vocabulary)
- [1. Find the misses](#1-find-the-misses)
- [2. Build a target state: echo + Δ](#2-build-a-target-state-echo--δ)
- [3. Score the cube](#3-score-the-cube)
- [4. Bake: weight writes](#4-bake-weight-writes)
- [5. Bake: the neuron fallback](#5-bake-the-neuron-fallback)
- [6. Keep rule, try order and passes](#6-keep-rule-try-order-and-passes)
- [7. Saving, resuming and the run folder](#7-saving-resuming-and-the-run-folder)
- [8. Diagnostics: collateral and start spill](#8-diagnostics-collateral-and-start-spill)
- [9. Scoring answers](#9-scoring-answers)
- [10. Benchmark](#10-benchmark)
- [11. Related work](#11-related-work)
- [12. Known limits](#12-known-limits)

## Vocabulary

| Term | Meaning |
| --- | --- |
| **Recipient** | The model being edited. Default `SmolLM2-1.7B` (24 layers, Llama architecture). |
| **Fact** | One row of a facts file: a relation, a subject, a gold answer and a prompt. One underlying fact usually has three prompt wordings, so `facts_training_500.json` holds 500 facts as 1,500 rows. |
| **Key** (subject key) | The recipient's residual-stream hidden state at the output of a decoder block, read at the subject's last token. "The key at R5" is that vector after block 5. |
| **Echo** | The recipient's hidden state on the gold answer, read from a prompt that already contains it (for example `Repeat after me with a single word: Paris`). |
| **Δ (shared offset)** | One vector per (echo layer, recipient layer) pair that moves echoes into the recipient's key space. |
| **z\*** | The target state for one fact: `echo + Δ`. |
| **Cell** | One (echo layer, recipient layer, echo template) combination. In the dashboard a cell is written `E17 → R3`. |
| **Cube** | Every cell scored on every trained fact. |
| **Bake** | Writing a fact's z\* permanently into the recipient's weights. |
| **Pass** | One cube plus one bake. `--passes N` repeats on the baked checkpoint. |

Layer names in the dashboard are prefixed by role: E for echo (read from the
recipient), R for recipient (patched or written).

## 1. Find the misses

The recipient answers every prompt in the facts file with greedy decoding
(`--max-new-tokens`, default 12). Each continuation is scored by the strict
judge (section 9). A separate forward pass over each prompt stores the
hidden state at the subject's last token for every layer, which are the keys
used in step 2.

Every prompt the recipient misses is trained toward the gold answer from
the file.

## 2. Build a target state: echo + Δ

The goal is a hidden state that, placed at the subject token, makes the
recipient produce the gold answer. Instead of optimizing that state by
gradient descent, the run reads it from the recipient itself.

### The echo

For each fact and each template in the prompt library (`--prompts`), the gold
answer is substituted into the template and run through the recipient. The
hidden state over the answer tokens is the echo, at every layer.
`--echo-pool` says which answer tokens are used:

- `last`: the last token of the echo prompt, so a multi-token answer hands over
  its final piece only.
- `mean`: the mean over every answer token (the default).
- `first-last`: the mean of the first and last answer token.

A template can use `{answer}`, `{subject}` (one echo per subject and answer)
and `{question}` (the fact's own prompt). Every template is a separate
variant in the cube, so a library of 9 templates gives 9 variants per layer
pair.

### The shared offset Δ

An echo lives where the recipient represents an answer *being said*. A
subject key lives where it represents a subject *about to be answered*. The
two are in different regions of the same space. Δ bridges them with one
vector per (echo layer E, recipient layer R):

```
Δ(E, R) = mean over known facts of key_R(subject)  −  mean over known facts of echo_E(answer)
z*      = echo_E(answer) + Δ(E, R)
```

The known facts are the ones the recipient already answers. Their subject
keys are keys that do lead to their answers, so Δ points from "saying the
answer" to a key that works. A small facts file has few hits and gives a
noisy Δ; `--delta-facts FILE` averages Δ over the hits in another facts file
instead (the cube and the bake still use only `--facts`).

So z\* keeps the answer-specific part of the echo (`echo − mean echo`) and
recentres it on the mean subject key. `--echo-scale S` scales that
answer-specific part: `z* = mean key + S × (echo − mean echo)`.

## 3. Score the cube

For every recipient layer R (highest first), every echo layer E and every
echo template, the run computes z\* for each trained fact and patches it in:

1. A forward hook on decoder block R replaces the block's output at the
   subject's last token with z\* (`hook_swap_batch`). The hook only touches
   the prompt pass. Generated tokens see the patched position through the
   KV cache.
2. The recipient generates a continuation and the judge scores it.

A cell's accuracy is its share of trained facts answered. Every (fact, cell)
that answers is a **hit** and becomes a bake candidate.

The default cube is E7, E17, E19, E21 × R0–R6 (28 layer pairs).
`--echo-layers` and `--recipient-layers` accept any layer of the recipient.
Low recipient layers work best for writes: the subject has not been
"resolved" yet, so the later layers can still read the new state.

Cells are checkpointed in `cube_cells/` as they finish, so a run that stops
mid-cube restarts without rescoring them (section 7).

## 4. Bake: weight writes

A patch is temporary. The bake makes it permanent by changing the MLP at the
cell's recipient layer so that block R outputs z\* at the subject token
without a hook.

### The MLP as a key-value memory

In a Llama block,

```
h   = x + Attention(x)                        # residual after attention
out = h + W_down · (silu(W_gate · n(h)) ⊙ (W_up · n(h)))
                    └──────────── k ────────────┘
```

where n is the post-attention RMSNorm. `k` (the input to `down_proj`) is the
MLP key at the subject token, and `W_down · k` is what the MLP adds. To make
`out = z*` at the subject we need

```
W_down' · k = v,   v = z* − h
```

`capture_subject_mlp` reads `h` and `k` at the subject for the prompt being
baked. This is the same rank-one key-value view of the MLP that ROME and MEMIT
use (section 11).

### Keeping everything else in place

A change ΔW to `W_down` also changes the output for every other token.
The run estimates the key covariance

```
C = E[k kᵀ]  over 128-token WikiText-2 windows (32,768 tokens by default)
```

and looks for the change that writes the new key while moving typical keys as
little as possible, measured under C. `--weight-update classic` is the exact
MEMIT-style least-squares solve (`memit_least_squares`). The default,
`--weight-update preserved` (`preserved_weight_update`), is a ridge version
that holds earlier work in place:

```
ΔW = Rᵀ (diag(λᵢ kᵢᵀ C⁻¹ kᵢ) + Kᵀ C⁻¹ K)⁻¹ Kᵀ C⁻¹
```

with one column per constraint in K and R (the required change `v − W k` for
that key):

| Column | Residual | Ridge λ |
| --- | --- | --- |
| The bare prompt's subject key | `v − W k` | 0.05 |
| Every prompt already baked at this layer ("kept") | 0, so it stays where it is | 0.001 |

C's eigenvalues are floored at 5% of their mean before inverting. The key
is always the bare prompt's subject key, and C comes from WikiText only.
`--cov-cache on` (the default) saves each layer's decomposed C on disk, keyed
by a hash of the weights it was read from, so the next run on the same
weights loads it instead of recomputing it.

### The α ladder

With the preserved update, the full step (α = 1) is tried first. If it does
not stay (section 6), the run tries smaller steps of the same ΔW: 0.75, 0.5,
0.25, 0.125. The classic update tries α = 1 only. Each step is
installed, the full facts file is rescored, and the step is either kept or
removed.

## 5. Bake: the neuron fallback

Some facts will not take a weight write without breaking others, typically
when the subject key is close to many other keys (one-letter element symbols
are the common case). A cell whose weight steps all fail is tried once more
as **one new MLP neuron** at the same layer, under the same keep rule. This
fallback is always on.

A neuron is one more row of `gate_proj` and `up_proj` and one more column of
`down_proj`. With `x` the MLP input (after the RMSNorm) and `x_s` its value at
the subject:

- `μ` is the WikiText mean of `x`, and `e` is a fitted direction with
  `b(x) = e · x ≈ 1` on every token (a bias unit, since Llama MLPs have no
  bias). `b_s` is its value at the subject.
- `k = x_s − μ`, and `proj = k/|k|² − (k·μ/|k|²) e`, so `a(x) = proj · x` is
  about 1 on the subject.
- Gate row `β (proj − θ e) / b_s` (`β` is `--neuron-beta`, default 50), up
  row `proj`: the neuron outputs `silu(β (a − θ b) / b_s) · a`, which is
  near zero unless `a(x) > θ · b(x)`.
- `θ` starts at `--neuron-threshold` (0.8) times the subject's own ratio
  `a(x_s) / b_s` and is raised, up to 0.97 times it, while more than 5% of
  the neuron's strength on the subject reaches any WikiText token. If even
  0.97 leaks more than that, no neuron is added, and that fit is not tried
  again at that layer for the fact.
- The `down_proj` column is `(z* − z₀) / act`, where `z₀` is the block
  output at the subject without the neuron and `act` is the neuron's
  activation there, so the block output at the subject is exactly z\*.

During the bake the neurons are a forward hook on each MLP, so the weight
writes keep working on the original `down_proj` shape. When the checkpoint is
saved, the matrices are widened on disk: every layer gets the same number of
extra neurons (zeros where a layer has fewer), and `intermediate_size` in
`config.json` grows to match. The result is a plain Llama checkpoint that
`transformers`, llama.cpp, Ollama and vLLM load with no extra code.
`neurons_written.json` in the checkpoint lists the neurons.

If the subject-token neuron does not stay, one more neuron is fitted the same
way on the first token after the subject (when there is one), so the layer
output there is z\*. It has its own leak check (a subject fit that was over
the budget does not stop it) and the same keep rule.

This is close to T-Patcher and CaliNet, which also add neurons to the FFN for
each edit (section 11).

## 6. Keep rule, try order and passes

### Keep rule

After each try (a weight step or a neuron), the full facts file is rescored.
The try **stays** only if

1. the file's hit count went up, and
2. the fact being baked is now answered.

A try that raises the file without answering its own fact does not stay.
Otherwise the change is undone and the next try runs.

Because of rule 2, each try first checks its own prompt alone and skips the
file when that misses. Generation for a prompt stops as soon as it has named
its gold answer. Prompts the file already answered are rescored most at risk
first (by the collateral score), so a losing try stops early. None of this
changes which tries stay.

### Which facts and in what order

Every fact that any cube cell answered is a bake target, not only the best
cell's hits. Targets are ordered by the best cell's hits first, then each
other fact by its best cell's accuracy. For one fact, every cell that hit it
is tried, lowest recipient layer first (`--layer-order up`, the default) or
highest first (`--layer-order down`), then by cell accuracy. For each cell:
weight steps α = 1 … 0.125, then the neuron (subject token, then the token
after it). The fact is done at the first try that stays.

`--bake-subject S` (repeatable) bakes only facts about subject S. The other
facts still set Δ and are still rescored after every try.

`--skip-loss-pct P` (default 2): if a try loses more than P% of the file,
the fact's remaining cells at that recipient layer are skipped (its cells at
other layers are still tried). With the neuron fallback, a layer is skipped
only when both the weight steps and the neuron lost more than P%. A fact the
current model already answers is skipped.

### Passes

`--passes N` (default 1, at most 10) reloads the last checkpoint and repeats
steps 1 to 6. After the last pass, the checkpoint
is scored on the full facts file and that score is the run's result.

## 7. Saving, resuming and the run folder

Each run gets an id (`YYYYMMDD-HHMMSS`) and a folder
`library/results/runs/<id>/`. The edited checkpoint goes to
`library/weights/edited/` (`--save-dir` to choose another folder). A save
writes to `<dir>.partial` and swaps it in only when it finishes, so a stop
mid-save keeps the old weights.

Every edit the run keeps is also written to `edits.safetensors` in the run
folder, in order: each weight step as its compact update (W ← W + α·u·vᵀ,
about 80 KB on SmolLM2-1.7B), each neuron, and a marker at each save.
`apply_edits.py` rebuilds the run's checkpoint from that file on the CPU,
without the cube or the bake:

```bash
python apply_edits.py library/results/runs/<id> --list
python apply_edits.py library/results/runs/<id> --out library/weights/replayed --check library/weights/edited
python apply_edits.py library/results/runs/<id> --json edits.json
```

Every weight step is checked against the run's own matrix (sha256), so a
different base model or a missing edit stops it. `--json` writes the edits as
compact JSON, which `apply_edits.py edits.json --out <folder>` also accepts;
the dashboard's Bake result heading has a download link for it.

`--resume <run dir>` continues a stopped run:

- **Stopped during the cube:** it restarts in the same folder and reuses every
  cell in `cube_cells/` whose settings, checkpoint, prompts and vectors still
  match.
- **Stopped during the bake:** it loads the original recipient, installs the
  kept `down_proj` matrices (`bake_down_proj.safetensors`) and kept neurons,
  and continues from the cursor (`bake_cursor.json`) against the saved
  plan (`bake_plan.json`).

Facts, prompts, recipient, layers, seed, weight update and the `--delta-facts`
file must match the original run. Layer order and the fallback default to
the run's own when not given. A run started with bake key prefixes or
prompt starts (both since removed) cannot be resumed.

The dashboard can restart a run that crashes partway (it never starts or
resumes one on its own). See [data-formats.md](data-formats.md) for every
file in a run folder.

## 8. Diagnostics: collateral and start spill

`--collateral log` (default) computes, after the cube, for each candidate
write and recipient layer, how many prompts the file already answers would
see their MLP output moved by at least 0.5 of the write's own subject push.
It is printed, saved to `collateral.json` and attached to every bake try's
`write_step` event as `collateral_at_risk`. It never removes a candidate.

Each weight write also logs its **start spill**: how far it moves the
first-token keys of the file's prompts that start with a different token,
relative to how far it moves its own subject key.

## 9. Scoring answers

`answer_judge.py` is the strict judge used everywhere (cube, bake, benchmark).
A continuation is a hit when the gold answer, one of its aliases
("Kiev", "J.K. Rowling"), or a person's surname is the continuation's *first
answer*. A later sentence that mentions the gold string does not count.
Accents and odd letters are folded first.

`answer_match.py` is the older matcher, kept for the loose rows of the
benchmark (`legacy_strict`). `scoring_eval.py` measures both against 990
hand-labelled generations in `tests/data/scoring_labels.json`.
`llm_judge.py` asks a local model the same question as a second opinion and
writes disagreements to a sidecar file. It never changes a score.

## 10. Benchmark

`benchmark.py` compares the original recipient (`--base`) with the edited
checkpoint (`--edited`), loading one model at a time.

- `--suite transfer`: exact recall on the training prompts, paraphrase recall
  on each fact's `source_prompt` (strict; the primary endpoint), and
  WikiText-2 perplexity with a paired bootstrap interval.
- `--suite core`: transfer plus ARC-Challenge, HellaSwag and GSM8K through
  lighteval 0.11.0.
- `--suite card`: core plus the rest of the SmolLM2 model card tasks.

Recall endpoints use a fact-level two-sided sign test (gains vs losses, ties
dropped), broken down by template. `--held-out PATH` adds facts the bake did
not write, to measure side effects. Results go to
`library/results/benchmarks/<id>/report.json` and `report.md`.
`--rescore <report.json>` reapplies the current judge to saved generations,
and `--resume <dir>` rebuilds a report without a model.

## 11. Related work

- **[Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)** (Cheng, Liu, Yau and Ré, Hazy Research, Nov 2026). The
  starting point: transfer a fact from one model to another by mapping the
  first model's subject key into the second's key space with a Procrustes
  fit. This project began as a small reproduction and kept its layer cube.
  Its main departure is that the target state comes from the recipient's own
  echo, so no second model is needed.
- **ROME** (Meng et al., 2022, [Locating and Editing Factual Associations in
  GPT](https://arxiv.org/abs/2202.05262)) and **MEMIT** (Meng et al., 2023,
  [Mass-Editing Memory in a Transformer](https://arxiv.org/abs/2210.07229)). The MLP-as-key-value view and the closed-form,
  covariance-weighted rank-one update to the MLP output matrix. The weight
  write here is a MEMIT-style solve at one layer per write, with ridge terms
  that hold earlier writes in place. Unlike ROME and MEMIT, the value vector
  is not optimized by gradient descent.
- **T-Patcher** (Huang et al., 2023, [Transformer-Patcher: One Mistake Worth
  One Neuron](https://arxiv.org/abs/2301.09785)) and **CaliNet** (Dong et al.,
  2022, [Calibrating Factual Knowledge in Pretrained Language
  Models](https://arxiv.org/abs/2210.03329)). Add FFN neurons per edit. The
  neuron fallback is in this family, with a closed-form trigger and output
  instead of a trained one, and it is written into the checkpoint as a wider
  standard MLP.
- **REMEDI** (Hernandez, Li and Andreas, 2023, [Inspecting and Editing
  Knowledge Representations in Language Models](https://arxiv.org/abs/2304.00740))
  and **REACT** (EMNLP 2025, [Representation Extraction And Controllable
  Tuning to Overcome Overfitting in LLM Knowledge
  Editing](https://arxiv.org/abs/2505.18933)). The closest ideas to echo + Δ:
  build the edit from the model's own representation of the new attribute
  instead of optimizing it.

## 12. Known limits

- Two recipients have been tested: SmolLM2-1.7B (Llama architecture) and
  Qwen2.5-1.5B (Qwen2). The hooks assume `model.model.layers[i].mlp.down_proj`
  and `post_attention_layernorm`, which most Llama-style models share.
- The facts are short, single-hop completions (capitals, authors, elements,
  languages, currencies). Transfer to paraphrases is partial, and the
  benchmark reports it separately.
- Every try that answers its own prompt rescores the facts file, so bake
  time grows with (file size × number of tries).
- Results on one fact file can depend on the order facts are baked in.
