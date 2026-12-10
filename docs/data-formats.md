# Data formats

Everything a run reads lives under `library/`. Everything it writes goes to
`library/results/` and `library/weights/`, which are git-ignored.

```
library/
  facts/      facts files (inputs)
  prompts/    echo-prompt libraries (inputs)
  weights/    model folders: the recipient and edited/ (output)
  results/
    runs/         one folder per run, plus index.json
    benchmarks/   one folder per benchmark, plus index.json
    fact-tests/   single-fact tests (fact_test.py)
    fact-index/   cache of facts across saved runs
```

## Facts files

`library/facts/facts_*.json` is a JSON list. Each row is one prompt:

```json
{
  "relation": "capital",
  "subject": "France",
  "prompt": "France's capital city is",
  "answer": "Paris",
  "source_prompt": "The capital of France is"
}
```

| Field | Use |
| --- | --- |
| `relation` | Groups facts for the answer judge's alias and same-relation checks. |
| `subject` | Must appear in `prompt`. Its last token is where keys are read and writes land. |
| `prompt` | The wording the run scores and trains. |
| `answer` | The gold answer. |
| `source_prompt` | Optional. The original wording, used by `benchmark.py` for paraphrase recall. Rows that share a `source_prompt` are one fact. |

Files in the repository:

| File | Rows | Contents |
| --- | ---: | --- |
| `facts_training_500.json` | 1,500 | 500 facts (capitals, authors, elements, languages, currencies and more), three wordings each. |
| `facts_quick.json` | 196 | 49 of those facts, the three wordings plus the `source_prompt` as a fourth training prompt. A run takes minutes instead of about 1.5 hours. Mixes facts that bake well, facts whose writes did heavy damage (one- and two-letter element symbols), hard misses, and stable base hits as a control. |
| `facts_quick_heldout.json` | 147 | The same 49 facts without the `source_prompt` row, so the benchmark's paraphrase score is a real held-out wording. |
| `facts_smoke.json` | 60 | A small smoke set. |

Any new `facts_*.json` shows up in the dashboard's New run dialog.

## Prompt libraries

`library/prompts/prompts_*.json` is a JSON list of echo templates. An entry is
a string or an object with a `template` field (other fields, like `why`, are
notes):

```json
[
  {"template": "Repeat after me with a single word: {answer}"},
  {"template": "{question} the {answer}"},
  {"template": "Who wrote {subject}?"}
]
```

| Placeholder | Filled with |
| --- | --- |
| `{answer}` | The fact's gold answer. The echo is read over these tokens. |
| `{question}` | The fact's own prompt. |
| `{subject}` | The fact's subject. A template with `{subject}` gives one echo per subject and answer. |

A template needs `{answer}` or `{subject}`. Without `{answer}`, the echo is
read at the last token.

| File | Templates | Notes |
| --- | ---: | --- |
| `prompts_all.json` | 150 | Broad sweep (the default). |
| `prompts_turbo.json` | 5 | A small set for quick runs. |

The cube scores every template, so run time grows with the library size.

## Run folder

`library/results/runs/<id>/`, where `<id>` is the start time
(`YYYYMMDD-HHMMSS`).

| File | Written | Contents |
| --- | --- | --- |
| `events.jsonl` | Throughout | The live event log (below). The dashboard reads only this. |
| `summary.json` | At the end | The run's summary: settings, recall, every cube cell's accuracy, the best cell, each pass's bake report, and the final score. |
| `cube_cells/<hash>.json` | During the cube | One file per scored cell, so a restart can skip it. |
| `collateral.json` | After the cube | Collateral counts per candidate write (`--collateral log`). |
| `bake_plan.json` | Bake start | The ordered bake targets and each one's cells. |
| `bake_cursor.json` | After each try | Where the bake is, and which cells were kept. |
| `bake_down_proj.safetensors` | After each kept weight write | The kept `down_proj` matrices, for resume. |
| `mlp_neurons.safetensors`, `mlp_neurons.json` | After each kept neuron | The kept neurons, for resume. |
| `edits.safetensors` | After each kept try and each save | Every kept edit in order (weight steps as compact updates, neurons, a marker per save), so `apply_edits.py` can rebuild the checkpoint. |
| `run_settings.json` | Dashboard runs | The New run dialog's settings. |
| `run_watch.json` | Dashboard runs | Crash-restart bookkeeping. |

`library/results/runs/index.json` lists every run (id, start time, models,
status, final hits), oldest first.

The edited checkpoint is saved to `library/weights/edited/`, a normal
Hugging Face model folder. If neurons were kept, its `intermediate_size` is
wider and `neurons_written.json` lists them.

### Events

Each line of `events.jsonl` is one JSON object with `ts` (Unix time) and
`type`. The main types, in the order a run emits them:

| Type | Meaning |
| --- | --- |
| `run_start` | Settings: models, facts, prompts, passes, echo pool and scale, weight update. |
| `stage` | A stage starts or ends (`load_recipient`, `extract_recipient_keys`, `extract_echo_keys`, `fit_procrustes`, `swap_and_score`, `bake_memit`, `full_accuracy`). |
| `recall` | One prompt's base answer and verdict (`known`). |
| `setup` | Which facts are trained, which are held, and the layers in the cube. |
| `echo_prompts` | The echo templates being read. |
| `keyspace`, `pca` | 2D projections for the Key space view. |
| `swap` | One trial: a fact patched at one cell, its generation and `hit`. |
| `layer_pair` | One (E, R) pair's accuracy, per template, and ‖Δ‖. |
| `best` | The best cell. |
| `collateral` | One candidate write's collateral count. |
| `bake_layer` | A bake at one recipient layer starts or ends. |
| `write_step` | One bake try: `status` (`writing`, `scoring`, `solved`, `done`, `unbaked`), the cell, `alpha`, `mechanism` (`neuron` for the fallback), file hits before and after. |
| `bake_step` | Every scored step, α steps included: `alpha`, `hit`, `impact` or `target_missed`, `scored`, `kept`. |
| `full_accuracy` | One prompt rescored on the full file (`final: true` on the last pass). |
| `baked_score` | A written fact's no-hook answer after the bake, with its `impact`. |
| `recipient_trace` | Subject hidden states for the Key space view (`phase`: `trial` or `bake`). |
| `pass` | A pass starts or ends. |
| `run_complete` | The run's summary. |
| `error` | A fatal error. |

## Benchmark folder

`library/results/benchmarks/<id>/`:

| File | Contents |
| --- | --- |
| `run.json` | Settings. |
| `base.json`, `edited.json` | Each model's generations and scores. |
| `report.json` | The comparison: per-task deltas, sign tests, per-template breakdown, perplexity interval. |
| `report.md` | The same as a readable table. |
