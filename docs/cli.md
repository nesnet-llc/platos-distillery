# Command-line reference

Every script runs from the repository root with the project's Python
(`.venv/bin/python` on Linux and macOS, `.venv\Scripts\python.exe` on
Windows). The text below is each script's own `--help` output.

- [distill.py](#distillpy): one run (misses, echo + Δ, cube, bake)
- [benchmark.py](#benchmarkpy): base vs edited comparison
- [fact_test.py](#fact_testpy): score one fact on one or more models
- [viz_server.py](#viz_serverpy): the dashboard
- [apply_edits.py](#apply_editspy): rebuild a run's edited model from its saved edits
- [download_models.py](#download_modelspy): fetch the default models
- [scoring_eval.py](#scoring_evalpy): check the answer judge against hand labels
- [llm_judge.py](#llm_judgepy): a local model's second opinion on verdicts

## Common recipes

```bash
# A quick run on the 49-fact file (a few minutes on a laptop GPU)
python distill.py --facts library/facts/facts_quick.json

# The full 500-fact file, three passes
python distill.py --facts library/facts/facts_training_500.json --passes 3

# Pick the cube's layers
python distill.py --facts library/facts/facts_quick.json \
    --echo-layers 17,19,21 --recipient-layers 0,1,2,3

# Continue a run that stopped
python distill.py --resume library/results/runs/20261209-101500

# Compare the edited checkpoint with the original
python benchmark.py --suite transfer --facts library/facts/facts_quick.json \
    --held-out library/facts/facts_quick_heldout.json
```

## distill.py

```text
usage: distill.py [-h] [--donor DONOR] [--no-donor] [--recipient RECIPIENT] [--facts FACTS]
                  [--delta-facts DELTA_FACTS] [--prompts PROMPTS] [--cache-dir CACHE_DIR]
                  [--results-dir RESULTS_DIR] [--events EVENTS] [--device DEVICE]
                  [--max-new-tokens MAX_NEW_TOKENS] [--seed SEED] [--batch-size BATCH_SIZE]
                  [--passes {1,2,3,4,5,6,7,8,9,10}] [--echo-layers ECHO_LAYERS]
                  [--recipient-layers RECIPIENT_LAYERS] [--layer-order {up,down}]
                  [--skip-loss-pct SKIP_LOSS_PCT] [--echo-pool {last,mean,first-last}]
                  [--echo-scale ECHO_SCALE] [--weight-update {classic,preserved}]
                  [--cov-cache {on,off}] [--collateral {off,log}] [--fallback {neuron}]
                  [--neuron-threshold NEURON_THRESHOLD] [--neuron-beta NEURON_BETA]
                  [--bake-subject SUBJECT] [--save-dir SAVE_DIR] [--resume RESUME]

One Plato's Distillery run: find the recipient's misses, build echo + Δ targets, score the cube,
bake the hits into the weights and rescore. See docs/how-it-works.md.

options:
  -h, --help            show this help message and exit
  --donor DONOR         Optional donor model folder, for example library/weights/Qwen2.5-1.5B.
                        With a donor, only the facts the donor answers and the recipient misses
                        are trained. Without one (the default), every fact the recipient misses is
                        trained toward its gold answer. Δ is the same either way (see docs/how-it-
                        works.md).
  --no-donor            Run without a donor (the default; overrides --donor).
  --recipient RECIPIENT
                        Model folder to edit (default library/weights/SmolLM2-1.7B).
  --facts FACTS         Facts file (default library/facts/facts_training_500.json).
  --delta-facts DELTA_FACTS
                        Average the echo offset Δ over the recipient's hits in this facts file
                        instead of the --facts file's hits. For a small --facts file, whose few
                        hits give a poor average. The cube and bake still use only the --facts
                        file. No-donor runs only.
  --prompts PROMPTS     JSON prompt library. Each entry is a template containing {answer} or
                        {subject}. {question} is optional and is filled with that fact's prompt.
                        {subject} is that fact's subject. A template that uses {subject} gets one
                        echo per subject and answer.
  --cache-dir CACHE_DIR
                        Hugging Face download cache for WikiText (default hf-cache/).
  --results-dir RESULTS_DIR
                        Where runs/<id>/ is written (default library/results).
  --events EVENTS       JSONL event log (default: library/results/runs/<id>/events.jsonl)
  --device DEVICE       cuda when available, else cpu.
  --max-new-tokens MAX_NEW_TOKENS
                        Greedy tokens generated per prompt (default 12).
  --seed SEED           Random seed (default 0).
  --batch-size BATCH_SIZE
                        Max sequences per forward (default 256, as in the dashboard; lower it if
                        the GPU runs out of memory). 0 sends one cell's echo prompts in one batch.
  --passes {1,2,3,4,5,6,7,8,9,10}
                        How many bakes to run. Bake 1 uses --recipient. Each later bake reloads
                        the last checkpoint that wrote, or the original recipient if none has. The
                        run does not stop early. After the last bake, that checkpoint is scored
                        once more on the full fact file, and that score is the result.
  --echo-layers ECHO_LAYERS
                        Comma-separated echo layers the cube scores, any layer the recipient has
                        (0 to n-1). Default 7,17,19,21.
  --recipient-layers RECIPIENT_LAYERS
                        Comma-separated recipient layers the cube scores, any layer the recipient
                        has (0 to n-1), scored highest first. Default 0-6.
  --layer-order {up,down}
                        Order a fact's bake cells are tried in. up (default): lowest recipient
                        layer first (R0 -> R6). down: highest first (R6 -> R0). Within a layer, by
                        cube accuracy.
  --skip-loss-pct SKIP_LOSS_PCT
                        During a one-key-at-a-time bake, if a try loses more than this percent of
                        the full fact file (for example more than 30 hits of 1500 at the default
                        2), that try is unbaked and the fact's remaining cells at that recipient
                        layer are skipped; its cells at other recipient layers are still tried. 0
                        turns this off and tries every cell.
  --echo-pool {last,mean,first-last}
                        Which tokens of the answer the echo is read from. last is the last token
                        of the echo prompt, so a multi-token answer hands over the state of its
                        final piece only. mean (default) averages the states of every answer
                        token. first-last averages the first and the last answer token. A template
                        without {answer} always reads its last token.
  --echo-scale ECHO_SCALE
                        Strength of the answer-specific part of the echo. Each echo is moved to
                        mean + scale x (echo - mean), where mean is the average echo over the
                        trained facts, so z* = mean key + scale x (echo - mean echo). 1 (default)
                        leaves the echo as read.
  --weight-update {classic,preserved}
                        How a bake changes down_proj. preserved (default) shrinks the covariance,
                        aims the write at the bare prompt, holds keys already kept, and tries
                        smaller steps when a full step does not raise the file or raises it
                        without answering the fact. classic is the exact least-squares bake.
  --cov-cache {on,off}  on (default) saves each layer's eigen-decomposed WikiText key covariance
                        under <cache-dir>/key_cov, keyed by a hash of the weights it was read
                        from, so a later run on the same weights loads it instead of recomputing
                        it. About 0.5 GB per layer; the newest 24 files are kept. off always
                        recomputes.
  --collateral {off,log}
                        Collateral score. log (default) measures, after the cube, how many prompts
                        the file already answers each candidate write would move by at least 0.5
                        of its own subject push, prints it, saves collateral.json and adds it to
                        each bake try's write_step event. It never removes a bake candidate. off
                        skips it.
  --fallback {neuron}   neuron (default, the standard bake): in the stacked bake, a cell whose
                        weight steps are all unbaked is tried once more as one extra MLP neuron at
                        the same recipient layer (see mlp_neurons.py), under the same keep rule.
                        The save in library/weights/edited is then a plain Llama checkpoint with a
                        wider intermediate_size, so any runtime loads it. It cannot be turned off.
  --neuron-threshold NEURON_THRESHOLD
                        A fallback neuron fires where its trigger reaches this share of its value
                        on its own subject token (default 0.8; raised up to 0.97 while it leaks
                        onto WikiText).
  --neuron-beta NEURON_BETA
                        Sharpness of a fallback neuron's gate (default 50).
  --bake-subject SUBJECT
                        Only bake facts whose subject is SUBJECT (repeatable). The other facts
                        still set Δ, but the cube generates trial answers only for this subject's
                        prompts, and the whole file is still rescored after each bake try; they
                        are just never bake targets. Default: bake every fact any cell answered.
  --save-dir SAVE_DIR   Where the edited checkpoint is saved. Default library/weights/edited.
  --resume RESUME       Continue a run from its run directory. If the run stopped before its first
                        bake (while scoring the cube, say), it starts again in the same folder and
                        reuses every cube cell already saved in cube_cells/ whose settings,
                        checkpoint, prompts and vectors still match. If a one-key-at-a-time bake
                        had started, it loads the original recipient, installs the last kept
                        down_proj, and tries the next cell that was not kept or unbaked. A fact
                        the current file already answers is skipped. The cube is not scored again.
                        Facts, prompts, recipient, echo and recipient layers, seed, and weight
                        update must match the run.
```

## benchmark.py

```text
usage: benchmark.py [-h] [--base BASE] [--edited EDITED] [--suite {transfer,core,card}]
                    [--device DEVICE] [--batch-size BATCH_SIZE] [--cache-dir CACHE_DIR]
                    [--results-dir RESULTS_DIR] [--facts FACTS] [--held-out HELD_OUT]
                    [--rescore RESCORE] [--resume RESUME]

Compare a base checkpoint with an edited one.

options:
  -h, --help            show this help message and exit
  --base BASE
  --edited EDITED
  --suite {transfer,core,card}
  --device DEVICE
  --batch-size BATCH_SIZE
                        lighteval batch size. Starts at 4 so a 1.7B float16 model fits an 8GB
                        card. Loglikelihood tasks divide this by the choice count, so multiple
                        choice usually runs at 1. GSM8K and TriviaQA use 4 directly. Lower the
                        flag if generation runs out of memory.
  --cache-dir CACHE_DIR
  --results-dir RESULTS_DIR
  --facts FACTS         Training facts, grouped by source_prompt. Exact recall scores the training
                        prompts. Paraphrase recall scores the source wording.
  --held-out HELD_OUT   Another training file the bake did not write. Same shape as --facts.
  --rescore RESCORE     Existing report.json. Recompute the strict scores and fact-level tests
                        from saved generations.
  --resume RESUME       Run directory that already has base.json and edited.json. Rebuild
                        report.json, report.md, and the index entry without loading a model.
```

## fact_test.py

```text
usage: fact_test.py [-h] --fact-id FACT_ID [--relation RELATION] --subject SUBJECT --answer ANSWER
                    --facts FACTS --prompts PROMPTS --recipients RECIPIENTS [RECIPIENTS ...]
                    --echo-layers ECHO_LAYERS --recipient-layers RECIPIENT_LAYERS
                    [--echo-pool {last,mean,first-last}] [--echo-scale ECHO_SCALE]
                    [--weight-update {classic,preserved}] [--batch-size BATCH_SIZE]
                    [--max-new-tokens MAX_NEW_TOKENS] [--device DEVICE] [--cache-dir CACHE_DIR]
                    --out OUT [--trial] [--bake]

Test one fact against local models

options:
  -h, --help            show this help message and exit
  --fact-id FACT_ID
  --relation RELATION
  --subject SUBJECT
  --answer ANSWER
  --facts FACTS
  --prompts PROMPTS
  --recipients RECIPIENTS [RECIPIENTS ...]
  --echo-layers ECHO_LAYERS
  --recipient-layers RECIPIENT_LAYERS
  --echo-pool {last,mean,first-last}
  --echo-scale ECHO_SCALE
  --weight-update {classic,preserved}
  --batch-size BATCH_SIZE
  --max-new-tokens MAX_NEW_TOKENS
  --device DEVICE
  --cache-dir CACHE_DIR
  --out OUT
  --trial
  --bake
```

## viz_server.py

```text
usage: viz_server.py [-h] [--host HOST] [--port PORT]

Serve the Plato's Distillery dashboard on localhost

options:
  -h, --help   show this help message and exit
  --host HOST
  --port PORT
```

## apply_edits.py

```text
usage: apply_edits.py [-h] [--json JSON] [--out OUT] [--base BASE] [--check CHECK] [--list]
                      [--cache-dir CACHE_DIR] [--no-verify] [--force]
                      edits

Rebuild a run's edited model from its edit file, without the cube or the bake.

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

positional arguments:
  edits                 A run folder, its edits.safetensors, or a compact edits .json.

options:
  -h, --help            show this help message and exit
  --json JSON           Write the edits as compact JSON to this file and stop.
  --out OUT             Where to write the rebuilt checkpoint.
  --base BASE           Base model (default: the run's --recipient).
  --check CHECK         A saved checkpoint to compare the result with.
  --list                Only list the edits.
  --cache-dir CACHE_DIR
  --no-verify           Skip the per-step sha256 checks.
  --force               Rebuild even from a file marked incomplete.
```

## download_models.py

```text
usage: download_models.py [-h] [--smollm2] [--qwen]

Download the tested models into library/weights/.

    python download_models.py            # SmolLM2-1.7B and Qwen2.5-1.5B
    python download_models.py --smollm2  # SmolLM2-1.7B only (the default recipient)
    python download_models.py --qwen     # Qwen2.5-1.5B only

The folders are plain Hugging Face snapshots. Any other causal LM folder in
library/weights/ also shows up in the dashboard's model menus.

options:
  -h, --help  show this help message and exit
  --smollm2   Only SmolLM2-1.7B.
  --qwen      Only Qwen2.5-1.5B.
```

## scoring_eval.py

```text
usage: scoring_eval.py [-h] [--labels LABELS] [--truncated-correct] [--llm-verdicts LLM_VERDICTS]

Measure the benchmark's answer scorers against hand-labelled generations.

options:
  -h, --help            show this help message and exit
  --labels LABELS
  --truncated-correct
  --llm-verdicts LLM_VERDICTS
                        Output of llm_judge.py --labels, to add the LLM judge as a column.
```

## llm_judge.py

```text
usage: llm_judge.py [-h] (--labels [LABELS] | --report REPORT) [--model MODEL] [--device DEVICE]
                    [--batch-size BATCH_SIZE] [--facts FACTS] [--out OUT]

Optional second opinion on benchmark answers from a local language model.

options:
  -h, --help            show this help message and exit
  --labels [LABELS]
  --report REPORT
  --model MODEL
  --device DEVICE
  --batch-size BATCH_SIZE
  --facts FACTS
  --out OUT
```
