# Plato's Distillery

![The dashboard: the trial cube and bake results on the left, and one fact's echo, recipient, after-trial and after-bake layer stacks on the right](docs/images/dashboard.png)

Teach a small language model facts it gets wrong by writing them straight into
its weights, without gradient training, then check that the edit stuck and
that nothing else broke.

For each fact the model misses, Plato's Distillery reads the right answer from
the model's *own* hidden state on a prompt that already contains it (the
**echo**), shifts it into the place where the model looks up a subject (one
shared offset **Δ**), tests that target at every layer combination (the
**cube**), and writes the ones that work into an MLP layer with a closed-form
update (the **bake**). When a weight write would break other answers, it adds
one dedicated MLP neuron instead. The edited model is saved as a standard
Hugging Face checkpoint that `transformers`, llama.cpp, Ollama and vLLM load
as is.

It started as a small reproduction of the key transfer in Hazy Research's
[Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)
(Cheng, Liu, Yau and Ré, Nov 2026) and grew into its own pipeline. Everything
runs locally on one consumer GPU, with a live dashboard.

Change after one bake on `facts_quick.json` (49 facts, 196 prompts):

| Recipient | Exact recall, strict | Paraphrase recall, strict | WikiText-2 perplexity | Run time (RTX 4060 Laptop) |
| --- | ---: | ---: | ---: | ---: |
| SmolLM2-1.7B | +25.5 points (55.6% → 81.1%) | +18.4 points | +0.142 (10.624 → 10.767) | 40 min 14 s |
| Qwen2.5-1.5B | +10.7 points | +8.2 points | +0.006 | 15 min 0 s |

## Contents

- [Quick start](#quick-start)
- [How a run works](#how-a-run-works)
- [The dashboard](#the-dashboard)
- [Command line](#command-line)
- [Benchmark](#benchmark)
- [Repository layout](#repository-layout)
- [Tests](#tests)
- [Documentation](#documentation)
- [Related work](#related-work)
- [License](#license)

## Quick start

Requirements: Python 3.10 or newer, and an NVIDIA GPU with about 8 GB of
memory for the default 1.7B model. CPU works for tests and tiny models but is
far too slow for a real run.

**Linux / macOS**

```bash
git clone https://github.com/nesnet-llc/platos-distillery.git
cd platos-distillery
./setup.sh                                  # makes .venv, installs torch and requirements
.venv/bin/python download_models.py         # SmolLM2-1.7B and Qwen2.5-1.5B into library/weights/
./start_viz.sh                              # dashboard at http://127.0.0.1:8765/
```

**Windows (PowerShell)**

```powershell
git clone https://github.com/nesnet-llc/platos-distillery.git
cd platos-distillery
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\setup.ps1
.\.venv\Scripts\python.exe download_models.py
.\start_viz.ps1
```

`setup.sh` and `setup.ps1` try CUDA builds of torch (cu132, cu130, cu126) in
turn. Set `TORCH_INDEX` to choose one on Linux, for example
`TORCH_INDEX=https://download.pytorch.org/whl/cpu ./setup.sh`.
`download_models.py --smollm2` fetches only SmolLM2-1.7B, the default
recipient.

Then open the dashboard, click **New run**, pick `facts_quick.json`, and
start. A quick run takes a few minutes on a laptop GPU. Or from a terminal:

```bash
.venv/bin/python distill.py --facts library/facts/facts_quick.json
```

The edited model is written to `library/weights/edited/`. Compare it
with the original:

```bash
.venv/bin/python benchmark.py --suite transfer --facts library/facts/facts_quick.json \
    --held-out library/facts/facts_quick_heldout.json
```

## How a run works

The full walkthrough, with the math, is in
[docs/how-it-works.md](docs/how-it-works.md). In short:

1. **Find misses.** The recipient (SmolLM2-1.7B by default) answers every
   prompt in the facts file with greedy decoding. A strict judge decides
   whether the gold answer is the first thing it says. Every miss becomes a
   training fact.
2. **Build a target: echo + Δ.** For each fact, the recipient reads a prompt
   that contains the gold answer, such as `Repeat after me with a single word:
   Paris`. Its hidden state over the answer tokens at echo layer E is the
   echo. One offset per layer pair, Δ = mean subject key at layer R − mean
   echo at layer E over the facts the recipient already answers, moves
   echoes into subject-key space: z\* = echo + Δ.
3. **Score the cube.** For every echo layer E, recipient layer R and echo
   template, z\* replaces the recipient's hidden state at the subject's last
   token after block R, and the answer is checked. The default cube is
   E7/E17/E19/E21 × R0–R6. Every (fact, cell) that answers is a bake
   candidate.
4. **Bake.** For each fact, its cells are tried lowest layer first. A weight
   write changes that layer's MLP `down_proj` so the block outputs z\* at the
   subject, using a covariance-weighted least-squares update (as in ROME and
   MEMIT) that holds earlier writes in place, at step sizes 1 down to 1/8. If
   no step works, one new MLP neuron that fires only on that subject is
   tried (then one on the token after the subject). After every try the whole facts file is rescored, and the try stays
   only if the file score rises and the fact is answered.
5. **Save and score.** The checkpoint, with any neurons merged into wider MLP
   matrices, is saved and scored on the full file. `--passes N` repeats
   steps 1 to 4 on the result.

## The dashboard

`start_viz.sh` / `start_viz.ps1` serve http://127.0.0.1:8765/ on localhost
only. It never starts or resumes a run on its own, and resumes a crashed
run only if "Resume on crash" was ticked when it started.

- **New run**: recipient, facts file, prompt library, passes,
  layers, echo pooling and the other run settings. **Stop run** ends a run.
- **Trial result**: the cube, one grid per pass, with each cell's hit count.
  Click a cell for its facts and what the bake did with them.
- **Bake result**: every bake target with the cell that was kept, the number
  of tries and the change in the file score.
- **Key space**: the echo, the recipient before the trial, after the trial
  and after the bake, as 3D layer stacks.
- **Runs**: earlier runs, and resume for a stopped one.
- **Benchmarks**: start a base vs edited comparison and read its report.

On Windows, a run started from the dashboard opens a PowerShell window that
follows its output; **Output** reopens it. Closing it does not stop the run.
Set `PLATO_RUN_CONSOLE=0` before starting the server to turn it off.

Layers are labelled by role: E (echo), R (recipient). Screenshot
modes: `?shot=cube` and `?shot=keys`. If you change `viz_server.py`, restart
the server.

## Command line

```bash
python distill.py --facts library/facts/facts_quick.json
```

Defaults match the dashboard: mean echo pooling, one pass, cube
E7/E17/E19/E21 × R0–R6, preserved weight update with the neuron fallback.
Useful flags:

| Flag | Effect |
| --- | --- |
| `--passes N` | Repeat the run on its own checkpoint, up to 10 times. |
| `--echo-layers`, `--recipient-layers` | Cube layers as comma lists, for example `17,19,21` and `0,1,2,3`. |
| `--echo-pool last\|mean\|first-last` | Which answer tokens the echo is read from. |
| `--echo-scale S` | Scale the answer-specific part of the echo. |
| `--delta-facts FILE` | Average Δ over the hits in another facts file (for a small `--facts` file). |
| `--layer-order up\|down` | Try a fact's cells lowest recipient layer first (default) or highest first. |
| `--bake-subject S` | Bake only facts about subject S (repeatable). |
| `--skip-loss-pct P` | Skip a fact's other cells at a layer after a try loses more than P% of the file. |
| `--resume RUN_DIR` | Continue a stopped run. |

Every run saves the edits it keeps to `edits.safetensors` in its run folder.
`apply_edits.py` rebuilds the run's model from that file, or exports it as
compact JSON (`--json`); see
[docs/how-it-works.md](docs/how-it-works.md#7-saving-resuming-and-the-run-folder).

Every flag is listed in [docs/cli.md](docs/cli.md).

## Benchmark

`benchmark.py` compares `library/weights/SmolLM2-1.7B` (`--base`) with
`library/weights/edited` (`--edited`), one model at a time.

- `--suite transfer`: strict exact recall on the training prompts, strict
  paraphrase recall on each fact's `source_prompt`, and WikiText-2 perplexity.
- `--suite core`: transfer plus ARC-Challenge, HellaSwag and GSM8K through
  lighteval.
- `--suite card`: core plus the rest of the SmolLM2 model card tasks.

Recall is compared with a fact-level sign test, broken down by wording.
`--held-out PATH` adds facts the bake did not write. Reports go to
`library/results/benchmarks/<id>/report.md` and `report.json`.

## Repository layout

| Path | What it is |
| --- | --- |
| `distill.py` | A run: misses, echo + Δ, cube, bake, passes, resume. |
| `mlp_neurons.py` | The neuron fallback and widening the saved checkpoint. |
| `answer_judge.py` | The strict answer judge used everywhere. |
| `answer_match.py` | The older matcher, kept for the benchmark's loose rows. |
| `benchmark.py` | Base vs edited comparison. |
| `apply_edits.py`, `edit_log.py` | Rebuild a run's edited model from the edits it saved. |
| `fact_test.py`, `fact_index.py` | Score one fact on one or more models, and index facts across saved runs. |
| `viz_server.py`, `index.html`, `static/` | The dashboard (three.js vendored in `static/three/`). |
| `scoring_eval.py`, `llm_judge.py` | Checking the judge against hand labels and a local model. |
| `download_models.py`, `setup.*`, `start_viz.*` | Setup and launch. |
| `library/facts/`, `library/prompts/` | Facts files and echo-prompt libraries. |
| `library/weights/`, `library/results/` | Models and outputs (git-ignored). |
| `tests/` | Unit tests on tiny models, CPU only. |
| `docs/` | How it works, CLI reference, data formats. |

## Tests

```bash
.venv/bin/python -m unittest discover tests     # CPU only, no model download, a few seconds
.venv/bin/python scoring_eval.py                 # judge vs 990 hand-labelled generations
```

## Documentation

- [docs/how-it-works.md](docs/how-it-works.md): the method end to end, with
  the equations and the code it maps to.
- [docs/cli.md](docs/cli.md): every flag of every script.
- [docs/data-formats.md](docs/data-formats.md): facts and prompt files, run
  folders, the event log, benchmark output.

## Related work

- Cheng, Liu, Yau and Ré, [Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) (Hazy Research, 2026): the starting point.
- Meng et al., [ROME](https://arxiv.org/abs/2202.05262) (2022) and [MEMIT](https://arxiv.org/abs/2210.07229) (2023): the MLP as key-value memory and the closed-form covariance-weighted update.
- Huang et al., [Transformer-Patcher](https://arxiv.org/abs/2301.09785) (2023) and Dong et al., [CaliNet](https://arxiv.org/abs/2210.03329) (2022): adding FFN neurons per edit, the family of the neuron fallback.
- Hernandez, Li and Andreas, [REMEDI](https://arxiv.org/abs/2304.00740) (2023) and [REACT](https://arxiv.org/abs/2505.18933) (2025): edits built from the model's own representation of the new attribute, the nearest ideas to echo + Δ.

How this project differs is covered in
[docs/how-it-works.md](docs/how-it-works.md#11-related-work).

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). three.js in
`static/three/` is MIT licensed. The default models are released by their
authors under their own licenses (SmolLM2 and Qwen2.5-1.5B are Apache 2.0).
