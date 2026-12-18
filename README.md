# BioLLM

Code for BioLLM: protocol-based task augmentation, distillation and evaluation of language models that understand users from their activity. This public-data reference implementation builds cases from public datasets, writes candidate-blind references with a panel of models, judges and scores answers, and distills a curriculum of task protocols into Llama 3.2 3B Instruct. It does not reproduce the paper's reported numbers, actual-user results, online trial, actual-user holdout, human-review studies, or exact checkpoints, cohorts or score tables. The public companion curriculum (16 task families, 103 configurations and 206 interfaces, `T001`–`T206`, all on public-data evidence), its task protocols, prompts and taxonomy grouping were written for this release: they implement the protocol-based method but are not the prompts or catalog behind the paper's reported numbers, so scores from this release are not comparable with the paper's.

## Install

```sh
python -m venv .venv && source .venv/bin/activate
pip install -e '.[api,qa]'       # data, evaluation, API and vLLM models, question-answering datasets
pip install -e '.[train]'        # fine-tuning
```

Python 3.10 or later is required. Serve local checkpoints with [vLLM](https://docs.vllm.ai): `vllm serve <checkpoint> --served-model-name <name> --port <port>`.

## Quick start

A tiny run on two GISTBench users: download, build cases, answer, write references, judge and score. Save a model configuration as `quickstart.json`; here a local vLLM server is the candidate and the Claude Code and Codex command-line tools play the reference and judging roles as `command` models (any program that reads a prompt on stdin and prints its answer works, and any configured model can take any role):

```json
{
  "models": {
    "qwen": {"provider": "vllm", "model": "Qwen/Qwen2.5-7B-Instruct", "base_url": "http://localhost:8000/v1"},
    "claude": {"provider": "command", "command": ["claude", "-p"]},
    "codex": {"provider": "command", "command": ["codex", "exec", "-"]}
  },
  "roles": {
    "writers": ["claude", "codex"], "checker": "claude", "auditor": "codex",
    "judges": ["claude", "codex"], "chair": "claude", "extractor": "codex"
  }
}
```

```sh
vllm serve Qwen/Qwen2.5-7B-Instruct --port 8000     # in another shell
biollm download gistbench
biollm cases --task main --source gistbench --users 2 --out runs/quick/cases.jsonl
biollm answer --cases runs/quick/cases.jsonl --model qwen --config quickstart.json \
  --out runs/quick/answers/qwen.jsonl
biollm references --cases runs/quick/cases.jsonl --config quickstart.json --out runs/quick/references.jsonl
biollm judge --cases runs/quick/cases.jsonl --answers runs/quick/answers/qwen.jsonl \
  --references runs/quick/references.jsonl --config quickstart.json --out runs/quick/judged.jsonl
biollm score interest --input runs/quick/judged.jsonl --out runs/quick/interest.json
```

Without a GPU, answer with `--model claude` instead. `score` prints the table (strict, narrower and broader precision, recall and F1 with 95% intervals) and writes it to `--out`. Every command has `--help`.

## Tasks

Every task is a curriculum family; `interests_from_activity` (Interest Prediction) is the main task. `biollm/resources/tasks.json` holds each task's instruction, evidence, output schema and scored fields; the role prompts are in `biollm/references.py` and `biollm/judges.py`, and the code holds no block names or output keys of its own.

| Family | Group | What it asks for |
| --- | --- | --- |
| `interests_from_activity` | Target (main task) | Specific interests from activity, each optionally filed under a GISTBench category |
| `next_item_caption` | Prediction | A one- or two-sentence caption of the next item; the newest positive interaction is the cutoff and only earlier activity is shown |
| `avoided_topics` | Prediction | Avoided interests at domain, category and specific level, with reasoning, confidence and the feedback seen |
| `domains_to_categories` | Hierarchical | Flat records of domain, category and support |
| `domains_to_specifics` | Hierarchical | Flat records of domain, specific interest and support; the configuration sets a per-domain cap (4 or 6) or no cap |
| `categories_from_list` | Hierarchical | Categories from the taxonomy |
| `specifics_by_support` | Hierarchical | Recurring specific topics ranked by support (the number of activity records showing each) |
| `specifics_from_creators` | Hierarchical | One specific interest per group of creators |
| `creator_roster` | Interpretation | Topics that recur across a creator's activity records, with counts |
| `creator_portrait` | Interpretation | Claims about the user from the creators engaged with |
| `demographic_context` | Interpretation | What the profile fields do and do not say about interests |
| `activity_pattern` | Interpretation | Claims about observable activity patterns |
| `requested_topics_meaning` | Interpretation | What the requested topics imply |
| `cross_signal` | Interpretation | For recurring activity topics, whether each other block has a record on the subject |
| `platform_comparison` | Interpretation | A matrix of interests by platform with record counts |
| `interest_profile` | Profiling | A structured summary of interests and observable activity patterns only |

The taxonomy is the 325 GISTBench category labels, exactly as published, grouped into 15 domains made for this release by a documented rule (`scripts/group_domains.py categories.csv` reproduces the grouping from GISTBench's `categories.csv`). Prompts contain only five public evidence blocks (`activity`, `creators`, `requested_topics`, `negative_signals`, `profile_context`), one record per line with a citable ID: `E4 | days_ago=2 | did=liked | item=video | topics=fishing, camping, hiking`. See [docs/data.md](docs/data.md) for the blocks and rendering rules and [docs/evaluation.md](docs/evaluation.md) for the sections of `tasks.json`.

## Models and roles

`configs/models.json` defines every model and the role it plays:

- **Candidates** answer the tasks: the three 3B checkpoints served with vLLM and the API models.
- **writers** propose reference claims; the **checker** retains, merges or rejects them; the **auditor** is the omission check, reporting wrong decisions and missing claims for the checker to decide again.
- **judges** map claims without seeing the evidence; agreed edges are kept and the **chair** decides disputed edges without seeing which judge proposed them.
- **extractor** splits free-form answers into claims; **support_judge** checks claims against the evidence; **ranker** ranks next-item predictions; **teacher** writes training templates and targets.

What the paper specifies, and this release implements: references are written independently by several writers and checked, an omission check looks for supported claims the reference is missing, and independent judges match answer claims to reference claims without seeing the evidence. Following the paper's public-benchmark setup, GPT-5.6 and Opus 5.5 are the reference writers and matching judges, Sonnet 5.5 is the omission check (auditor), and GPT-5.6 extracts claims and judges source support. Reference-implementation defaults chosen for this release: Opus 5.5 as both checker and chair, GPT-5.6 as ranker, the limit of three audit rounds, the temperatures and token limits in `configs/models.json`, and the batch size, gradient accumulation, checkpoint and logging intervals and seed in `configs/train.json` (which takes the learning rate, warmup, context length, epochs, weight decay and gradient clipping from the paper). `targets` always runs the teacher at temperature zero. All model choices are public-benchmark defaults; they do not identify the models used for the paper's actual-user evaluations or its training data.

The default teacher is the open-weights Qwen3-235B-A22B-Instruct-2507 (Apache 2.0), served locally with vLLM (`vllm serve Qwen/Qwen3-235B-A22B-Instruct-2507 --tensor-parallel-size 8 --port 8003`). Training data is never distilled from OpenAI, Anthropic or Google models: `templates` and `targets` refuse a teacher that uses the `openai`, `anthropic` or `gemini` provider, or a `command` teacher that runs the `claude`, `codex` or `gemini` command-line tools. Another open-weights teacher can be configured; you are responsible for complying with its license. With the defaults, the trained checkpoints are fine-tuned from Llama 3.2 3B Instruct on targets written by Qwen3-235B-A22B-Instruct-2507, from prompts that include GISTBench `object_text` (Llama 3.2 output). If you distribute such a model, follow the Llama 3.2 Community License, including starting the model name with "Llama" and displaying "Built with Llama"; the datasets' licenses (CC BY-NC 4.0 for GISTBench and PersonaMem-v3) also apply. See `NOTICE.md`.

Providers are `openai`, `anthropic`, `gemini`, `vllm` (any OpenAI-compatible server) and `command` (any program that reads a prompt on stdin and prints the answer). API keys are read from `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` and `GEMINI_API_KEY` (or `GOOGLE_API_KEY`). A `command` model reports only its output and exit code, so make the program exit non-zero when its output is incomplete so that the call is retried. Retry rules are in [docs/evaluation.md](docs/evaluation.md#providers-and-retries).

## Pipeline

`scripts/reproduce.sh data|train|evaluate|score` runs the whole public-data path stage by stage; serve the trained checkpoints with vLLM between `train` and `evaluate`. Environment variables select what it runs: `CONFIG` (model config), `TRAIN_CONFIG` (training config), `OUT` (output folder), `CANDIDATES` and `QA_MODELS` (model names to evaluate) and `REFERENCE` (the model paired differences are measured against). Every model-calling step appends to its output file and skips finished items, so rerunning a command resumes it and retries failures; items whose inputs or model definition changed are redone. A step exits non-zero while any item is still failing, and only one run may write an output file at a time.

### Evaluation

| Paper comparison | Public-data path | Default models |
| --- | --- | --- |
| Interest Prediction (Table 2) | GISTBench and KuaiRec; `cases --task main` → `answer` → `references` → `judge` → `score interest` | Three 3B models, Gemini Flash and 2.5 Pro, Claude 4.6, GPT-5 |
| Curriculum semantic F1 (Figure 3) | Up to 10 cases for each of the 15 other public task families; GISTBench and PersonaMem-v3 users | Same seven; Figure 3 reports the three 3B models, GPT-5, and Gemini Flash |
| Source support (Table 5) | Same public curriculum cases; `support` → `score support` | Same seven |
| Next-item plausibility (Table 6) | GISTBench; `cases --task next_item` → `answer` → `references --pool` → `rank` → `score rank` | Same seven |
| General QA (Table 4) | ARC-Easy, BoolQ, MMLU, TruthfulQA MC1, and BioLLM-QA built by this release's own recipe; `qa-cases` → `answer` → `grade-qa` → `score qa` | Three 3B models and Gemini Flash; no externally reported scores are imported |

Judges match answer units one-to-one to reference claims under three credit rules: **strict** (equivalence), **narrower** (also more specific predictions) and **broader** (also more general predictions). Tables report means with 95% bootstrap intervals over cases; curriculum F1 weights task families equally. Weak or erratic role models do not stop a run: unusable replies are asked for again, and what still fails scores zero with a warning. BioLLM-QA's shares (200 each of generated arithmetic, MMLU, ARC-Easy and BoolQ questions) were chosen for this release; scores on it are not comparable with the paper's. [docs/evaluation.md](docs/evaluation.md) has the unit rules, scoring and failure handling.

### Training data

`templates` asks the teacher for one instruction template per interface (configuration × rendering) and checks it; `examples` fills each template with sampled users, excluding every user in the evaluation cases (per dataset) and users whose histories are drawn from theirs; `targets` collects teacher answers and writes the prompt and target pairs. `scripts/reproduce.sh train` builds the BioLLM mixture first and then gives Single-task exactly as many pairs as BioLLM kept.

### Training

`train` fine-tunes with next-token loss on target tokens using `configs/train.json` (fp32 weights with bf16 compute, on a bf16-capable GPU or, without a GPU, on CPU; it needs a Hugging Face token with access to the Llama 3.2 weights) and saves `checkpoint-N` folders. Select each arm's checkpoint by Interest Prediction strict F1 on the validation cases (`runs/cases/validation_interest.jsonl`); [docs/evaluation.md](docs/evaluation.md#training) has the procedure.

## Data handling

Every model call sends a prompt built from the cases (the task instruction and the user evidence) to the endpoint configured for that model, and the reply is stored under the output folder. Hosted providers (`openai`, `anthropic`, `gemini`) are contacted only when a configured model uses them; `vllm` and `command` models can run locally, but a `command` model that wraps a hosted service's tool (such as `claude -p` or `codex exec`) sends its prompts to that service. The pipeline is intended for the public datasets it downloads. Do not run it on private or personal data unless you are permitted to send that data to the configured providers, and review each provider's terms before use.

Prompts use observable evidence, never answer annotations, under fixed privacy rules ([docs/data.md](docs/data.md) has them in full):

- Direct messages, the user's own posts, items by friends or other private accounts, items that were only shown, and events PersonaMem-v3 marks as planted sensitive events are excluded; PersonaMem-v3's inferred-preference annotations are never used.
- Requests are never quoted but reduced to a short topic phrase, and requests on sensitive subjects (relationships, health, sexuality, religion, politics and the others listed in docs/data.md) are skipped.
- Gender is coarse (female, male or another gender); tags and creator handles naming a platform are dropped; platform letters are neutral labels, not anonymization.
- The datasets are never joined by user ID. Evaluation users never train, nor do users whose history is drawn from an evaluation user's history in another dataset (at least half of their item IDs appear in that user's items); `cases --exclude` leaves them out of validation cases too.

## Tests

```sh
pip install -e '.[api,qa,train]' ruff==0.17.7
python -m unittest discover -s tests -v
ruff check . && ruff format --check .
```

Tests are grouped by module (`tests/test_<module>.py`, shared fixtures in `tests/helpers.py` and `tests/fixtures.py`); `tests/test_cli.py` runs every command end to end on small synthetic datasets with scripted models, including `scripts/reproduce.sh`. Tests that need the `api` or `train` extra skip without it; none needs network access or API keys, and the suite takes a few minutes on CPU. CI lints, runs the suite on Python 3.10 and 3.12 with and without the training extra, and checks the installed wheel.

## License

Copyright (c) Meta Platforms, Inc. and affiliates.

The majority of this project is licensed under CC BY-NC 4.0 (see `LICENSE`), with portions under separate terms: `CODE_OF_CONDUCT.md` is under CC BY 4.0; see `NOTICE.md`. Third party content pulled from other locations is subject to its own licenses and you may have other legal obligations or restrictions that govern your use of that content.
