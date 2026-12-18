# BioLLM

Code for BioLLM: protocol-based task augmentation, distillation and evaluation of language models that understand users from their activity.

A public-data reference implementation of the BioLLM method. It does not reproduce the paper’s reported numbers, actual-user results, or online trial.

| Paper comparison | Public-data path | Default models |
| --- | --- | --- |
| Interest Prediction (Table 2) | GISTBench and KuaiRec; `cases --task main` → `answer` → `references` → `judge` → `score interest` | Three 3B models, Gemini Flash and 2.5 Pro, Claude 4.6, GPT-5 |
| Curriculum semantic F1 (Figure 3) | Up to 10 cases for each of the 15 other public task families; GISTBench and PersonaMem-v3 users | Same seven; Figure 3 reports the three 3B models, GPT-5, and Gemini Flash |
| Source support (Table 5) | Same public curriculum cases; `support` → `score support` | Same seven |
| Next-item plausibility (Table 6) | GISTBench; `cases --task next_item` → `answer` → `references --pool` → `rank` → `score rank` | Same seven |
| General QA (Table 4) | ARC-Easy, BoolQ, MMLU, TruthfulQA MC1, and BioLLM-QA built by this release's own recipe (below); `qa-cases` → `answer` → `grade-qa` → `score qa` | Three 3B models and Gemini Flash; no externally reported scores are imported |
| Training (§2.2) | GISTBench and PersonaMem-v3; the public companion curriculum, subject to eligible users | BioLLM and Single-task initialized from Llama 3.2 3B Instruct |

The public companion curriculum has 16 task families, 103 configurations and 206 interfaces (`T001`–`T206`), all built on public-data evidence. Its task protocols, prompts and taxonomy grouping were written for this release; they implement the protocol-based method but are not the prompts or catalog behind the paper's reported numbers.

The public path does not reproduce the actual-user holdout, human-review studies, or the paper’s exact checkpoints, cohorts, or score tables.

`scripts/reproduce.sh data|train|evaluate|score` runs them stage by stage; serve the trained checkpoints with vLLM between `train` and `evaluate`. Environment variables select what it runs: `CONFIG` (model config), `TRAIN_CONFIG` (training config), `OUT` (output folder), `CANDIDATES` and `QA_MODELS` (model names to evaluate) and `REFERENCE` (the model paired differences are measured against).

## Install

```sh
python -m venv .venv && source .venv/bin/activate
pip install -e '.[api,qa]'       # data, evaluation, API models and question-answering datasets
pip install -e '.[train]'        # fine-tuning
```

Python 3.10 or later is required.

Serve local checkpoints with [vLLM](https://docs.vllm.ai): `vllm serve <checkpoint> --served-model-name <name> --port <port>`.

## Tasks

Every task is a curriculum family; `interests_from_activity` is Interest Prediction, the main task. The families fall into the paper's task types. `biollm/resources/tasks.json` holds each task's instruction, evidence, output schema and scored fields.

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

### Taxonomy

The category level is the 325 GISTBench category labels, exactly as published. The domain level groups those labels into 15 domains made for this release by a documented rule: each label goes to the first domain whose wording cue matches it, with one listed exception. `scripts/group_domains.py categories.csv` reproduces the bundled grouping from GISTBench's `categories.csv`, and a test checks that it does. Both levels are in `biollm/resources/tasks.json` (`taxonomy`); tasks that use the taxonomy show it as one line per domain, with categories separated by ` | `. See `NOTICE.md` for attribution.

### Evidence

Prompts contain only five public evidence blocks, in this order: `activity`, `creators`, `requested_topics`, `negative_signals` and `profile_context`. Each block opens with a one-line description, then lists one record per line in the form `E4 | days_ago=2 | did=liked | item=video | topics=fishing, camping, hiking`. Record IDs (`E` activity, `C` creators, `R` requests, `N` turned-down items, `U` profile) are what citations refer to. A block with no records for the user is not shown or mentioned.

| Block | GISTBench | KuaiRec | PersonaMem-v3 |
| --- | --- | --- | --- |
| `activity` | Implicit positives ("watched"), explicit positives ("liked") | Plays with a watch ratio of at least 1.0 ("watched"); topics are the dataset's Chinese topic tags | Positive engagements with public creators' items and sponsored items, by their own action values, on platforms A–C |
| `creators` | — | — | Public creators of the items the user engaged with, with engagement counts and the topics of a recent item |
| `requested_topics` | — | — | Requests for more, each reduced to a short topic phrase |
| `negative_signals` | Explicit negatives ("disliked") and implicit negatives ("skipped") | — | Explicit feedback (not interested, see fewer, hid, snoozed or muted the creator, angry reaction, asked to stop) then passive skips and scroll-pasts |
| `profile_context` | — | — | Gender (female, male or another gender), and the city recorded for the user's activity with its region and country |

PersonaMem-v3 has no follow data, so the creators block lists creators of the activity records shown, with engagement counts over those records. The rendering rules are in `tasks.json` (`rendering`): topics are hashtags in source order without '#', de-duplicated, capped at five. A tag is dropped when it contains a full platform name (`instagram`, `facebook`, or KuaiRec's `kuaishou` or `快手`) or when the whole tag is `threads` or a short form (`insta`, `ig`, `fb`, `meta`); compound tags that do not contain a full platform name, such as `fblifestyle` or `sewingthreads`, are kept, so a topic can still mention a platform; platform letters are neutral labels, not anonymization. Creators whose handle contains a platform name are not listed. Prompts show at most 120 activity records (40 per platform for `platform_comparison`), 25 creators, 12 requests, and 15 explicit then 25 passive negative records. Platform letters are assigned per user in an order seeded by the user ID and appear only when the shown records span two or more platforms. Requests are never quoted: the topic phrase is extracted from the request text, and requests about relationships, health, sexuality or sexual content, gender identity, religion, politics, finances, legal trouble, paternity and family secrets, body weight, race and ethnicity, reproductive health, mental health and self-harm, disability, or immigration are skipped. Matching ignores case, hyphens, punctuation and plural endings and also checks the topics of the item the request was left on; stop requests are recognized by their source action and filtered the same way. PersonaMem-v3's inferred-preference annotations are never used. GISTBench's public code and dataset card do not define how KuaiRec watch ratios map to interaction types, so the KuaiRec threshold is this release's own.

## Models

`configs/models.json` defines every model and the role it plays.

What the paper specifies, and this release implements: references are written independently by several writers and checked, an omission check looks for supported claims the reference is missing, and independent judges match answer claims to reference claims without seeing the evidence. Candidates, an extractor, a support judge, a ranker and a teacher play the other roles:

- **Candidates** answer the tasks: the three 3B checkpoints served with vLLM and the API models.
- **writers** propose reference claims; the **checker** retains, merges or rejects them; the **auditor** is the omission check, reporting wrong decisions and missing claims for the checker to decide again.
- **judges** map claims without seeing the evidence; agreed edges are kept and the **chair** decides disputed edges without seeing which judge proposed them.
- **extractor** splits free-form answers into claims; **support_judge** checks claims against the evidence; **ranker** ranks next-item predictions; **teacher** writes training templates and targets.

Following the paper's public-benchmark setup, GPT-5.6 and Opus 5.5 are the reference writers and matching judges, Sonnet 5.5 is the omission check (auditor), and GPT-5.6 extracts claims and judges source support. Reference-implementation defaults chosen for this release: Opus 5.5 as both checker and chair, GPT-5.6 as ranker, the limit of three audit rounds, the temperatures and token limits in `configs/models.json`, and the batch size, gradient accumulation, checkpoint and logging intervals and seed in `configs/train.json` (which takes the learning rate, warmup, context length, epochs, weight decay and gradient clipping from the paper). `targets` always runs the teacher at temperature zero. The default teacher is the open-weights Qwen3-235B-A22B-Instruct-2507 (Apache 2.0), served locally with vLLM (`vllm serve Qwen/Qwen3-235B-A22B-Instruct-2507 --tensor-parallel-size 8 --port 8003`). Training data is never distilled from OpenAI, Anthropic or Google models: `templates` and `targets` refuse a teacher that uses the `openai`, `anthropic` or `gemini` provider, or a `command` teacher that runs the `claude`, `codex` or `gemini` command-line tools. Another open-weights teacher can be configured; you are responsible for complying with its license. With the defaults, the trained checkpoints are fine-tuned from Llama 3.2 3B Instruct on targets written by Qwen3-235B-A22B-Instruct-2507, from prompts that include GISTBench `object_text` (Llama 3.2 output). If you distribute such a model, follow the Llama 3.2 Community License, including starting the model name with "Llama" and displaying "Built with Llama"; the datasets' licenses (CC BY-NC 4.0 for GISTBench and PersonaMem-v3) also apply. See `NOTICE.md`. All model choices are public-benchmark defaults; they do not identify the models used for the paper's actual-user evaluations or its training data.

Providers: `openai`, `anthropic`, `gemini`, `vllm` (any OpenAI-compatible server) and `command` (any program that reads a prompt on stdin and prints the answer). API keys are read from `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` and `GEMINI_API_KEY` (or `GOOGLE_API_KEY`). Empty replies are retried, and so are replies cut off at the token limit, except candidate answers, which are kept as they are. Retries and backoff happen in `biollm` only (the provider SDKs are created with retries off), so a failing endpoint receives four requests; request errors (4xx other than 408, 409 and 429) are not retried. Temperature is sent to Anthropic models only when the installed SDK accepts it. A `command` model reports only its output and exit code, so a reply it truncates cannot be detected; make the program exit non-zero when its output is incomplete so that the call is retried.

## Data handling

Every model call sends a prompt built from the cases (the task instruction and the user evidence) to the endpoint configured for that model, and the reply is stored under the output folder. Hosted providers (`openai`, `anthropic`, `gemini`) are contacted only when a configured model uses them; `vllm` and `command` models can run locally. The pipeline is intended for the public datasets it downloads. Do not run it on private or personal data unless you are permitted to send that data to the configured providers, and review each provider's terms before use.

## Task resources

Task prompts come from `biollm/resources/tasks.json`; the role prompts for reference writing, checking, auditing, claim extraction, judging, support and ranking are in `biollm/references.py` and `biollm/judges.py`. The code holds no block names or output keys of its own. The file has these sections:

- `tags`: the evidence blocks (description line, natural-rendering heading, record prefix, reference wording).
- `evidence_guide` and `rendering`: how blocks open, the prompt layout, record formats and field order, time, platforms, topic rules, request handling, item kinds, action values and budgets.
- `conventions`: instruction placeholders (`{{ref:TAG}}`, `{{#if TAG}}…{{/if}}`, `{{taxonomy}}`, `{{platform_list}}`, clause slots), citation syntax by answer format, the clause library and the scored-unit rules.
- `taxonomy`: the 325 categories, the 15 domains and the grouping procedure.
- `tasks`: each family's instruction, evidence (required and optional blocks), output schema, list pattern, prose rule, scored fields and scoring rule.
- `curriculum`: families (answer formats, count options) and the 104 configurations; each configuration is rendered twice (tagged and natural).
- `teacher_prompt`: the system prompt, the template the teacher fills per interface, and the acceptance checks.
- `runtime`: machine-readable values for rules the other sections state in prose: block roles, the main and next-item tasks, the evaluation configuration (JSON answers without citations, the family's first count option; prose captions for next-item), training datasets, budgets, eligibility thresholds and the tasks scored row by row.

## Steps

```sh
biollm download gistbench                     # also: kuairec, personamem
biollm cases --task main --source gistbench --out runs/cases/gistbench_interest.jsonl
biollm answer --cases runs/cases/gistbench_interest.jsonl --model gpt_5 --config configs/models.json \
  --out runs/gistbench_interest/answers/gpt_5.jsonl
biollm references --cases runs/cases/gistbench_interest.jsonl --config configs/models.json \
  --out runs/gistbench_interest/references.jsonl
biollm judge --cases runs/cases/gistbench_interest.jsonl --answers runs/gistbench_interest/answers/*.jsonl \
  --references runs/gistbench_interest/references.jsonl --config configs/models.json \
  --out runs/gistbench_interest/judged.jsonl
biollm score interest --input runs/gistbench_interest/judged.jsonl --out runs/tables/interest.json
```

Weak or erratic role models do not stop a run. A reply that is not usable JSON is requested again, up to three times. After that, a reference writer contributes no proposals, proposals the checker has not decided are rejected (only checked claims enter a reference), an audit reports nothing, a caption writer contributes no captions, the extractor's answer scores zero, a judge proposes no matches, the chair accepts no disputed match, the support judge's answer counts as having no supported claims, and the ranker places the prediction last. Caption writers are also asked again while a pool has fewer than 15 distinct captions; a pool that stays short is kept, ranked among the captions it has and normalized by its actual size, and `references --pool` and `rank` report how many pools are short (the normal path is 15 reference captions plus the prediction). `judge`, `support` and `rank` process every answered case: a case without a reference or pool, an answer that failed, and a step that failed score zero, and each step and `score` print a warning with the counts. Only transport and configuration errors are recorded as failed items for the next run to retry.

Every model-calling step appends to its output file and skips finished items, so rerunning a command resumes it and retries failures; items whose inputs or model definition changed are redone. A step exits non-zero while any item is still failing, and only one run may write an output file at a time.

### Cases

A case holds the filled instruction, the prompt and the evidence records shown to every model. Each task takes the lowest user IDs of its dataset that meet its eligibility rule (for example at least 20 activity records for Interest Prediction); `--source` picks the dataset (default: the task's first listed source) and `--skip N` starts after the first N eligible users, for example to build validation cases. `--task main` and `--task next_item` name the main and next-item tasks; `--task curriculum` builds every other family from its default dataset. For next-item cases the newest positive interaction is the cutoff (`held_out`, which models never see), and only activity before it is shown; records with the same time as the cutoff count as earlier when their item ID is lower. Eligibility is counted on the records a task actually shows, after budgets, de-duplication, topic filtering and the cutoff.

The datasets are never joined by user ID, and case IDs carry the dataset (`gb…`, `kr…`, `pm…`). Users whose history is drawn from an evaluation user's history in another dataset (at least half of their item IDs appear in that user's items) are excluded from training, and `cases --exclude` leaves them out of validation cases too. Prompts use observable evidence, not answer annotations. Direct messages, the user's own posts, items by friends or other private accounts, items that were only shown, and events PersonaMem-v3 marks as planted sensitive events are excluded.

### Scoring

JSON and list answers are read at the task's scored fields (repairing code fences, trailing commas and truncation), keeping the record IDs each unit cites; prose answers, and answers that do not follow their format, are split into claims by the extractor. A unit counts toward precision but cannot be matched when it breaks a rule of its task:

- a domain or category name not in the taxonomy, a category paired with a domain that does not contain it, or a unit beyond the configuration's cap (per answer, per domain, per level, or, for `creator_roster`, per creator handle; no cap applies when the configuration sets none);
- a cited record ID that was not shown; for `cross_signal`, a citation outside the compared block, or any citation when nothing was found;
- for `avoided_topics`, a feedback value that is not a `did` value shown in the turned-down items;
- for `creator_roster`, `cross_signal` and `platform_comparison`, where each row (each matrix cell) is one unit holding its keys and values: a count that is not an integer at or above the schema minimum, a value outside the schema's enumeration, a `found` that is not yes/no, a repeated key, or a matrix row without one cell per platform shown. List rows such as `dogs | A=0 | B=3` give one unit per cell.

Judged rows store the units in `claims`, their half-open character offsets in `claim_spans` (an unlocated span is `null`; `claims` is `null` when no usable units are found) and the units that could not be matched in `unmatched`. Reference writers, the checker and the auditor see the same taxonomy list as the candidates for tasks that use it. Writers cite the records behind each claim; citations of records that were not shown are dropped, and the checker decides every claim against the evidence. A writer reply still cut off at the token limit after the retries is accepted once and its complete claims are kept. In configurations that require citations, an answer unit without a valid citation is not matched. Judges see the task, its matching rule and both unit lists, and match units one-to-one to reference claims:

- **strict** credit requires equivalence;
- **narrower** credit also accepts more specific predictions;
- **broader** credit also accepts more general predictions.

Structured rows are credited only when their checked value agrees with the reference row: `found` for `cross_signal`, the count for `creator_roster`, and zero versus non-zero counts for `platform_comparison`, whose exact-count agreement is reported separately (`count_agreement`). `avoided_topics` is scored per level (domain, category, topic) and the level scores are averaged. `specifics_by_support` also reports rank agreement (`rank_agreement`): Kendall's tau-b between the answer's ranks and the order of the reference claims over strictly matched topics, for cases with at least two matches. Each rule takes its own maximum one-to-one assignment. Every prediction counts toward precision, repeated labels and predictions equivalent to the same reference claim share one match, and a case with no reference claims or a failed extraction scores zero. Tables report means with 95% percentile bootstrap intervals over cases (10,000 resamples); curriculum F1 weights task families equally and resamples within families, and `--reference-model M` adds the paired difference M − model on shared cases. Source support reports the mean share of substantive claims judged supported (an answer with no substantive claims counts as 0) and the mean number of supported claims per answer. Next-item ranking asks the ranker to pick the most plausible remaining option until it picks the prediction; the score is `(options − rank) / (options − 1)`.

### Training

`templates` sends the teacher the specification's teacher prompt once per interface (configuration × rendering). A template that fails an acceptance check (allowed placeholders only, optional blocks mentioned only inside their conditionals, keys or list pattern stated, count stated, 80 to 220 words) is requested once more with the failed checks quoted back; an interface whose template still fails is reported and retried on the next run, and `examples` skips it. `examples` fills each template with users sampled by history length and the evidence blocks present, excluding every user in the evaluation cases (per dataset), and `targets` collects teacher answers and writes the pairs with nonempty targets (a teacher reply still cut off at the token limit after the retries is left out). `scripts/reproduce.sh train` builds the BioLLM mixture first and then gives Single-task exactly as many pairs as BioLLM kept (`targets --size`). `--single-task N` builds Interest Prediction prompts by using every eligible GISTBench user once before any user is reused, so no user appears more than ⌈N / eligible users⌉ times; on the public data a large mixture means repeated users (and so identical prompt and target pairs) in Single-task, and `examples` reports the repetition. PersonaMem-v3 has about 100 personas, so persona-based interfaces get few training users; `examples` reports interfaces with fewer users than `--per-interface` (0 gives none). `train` fine-tunes with next-token loss on target tokens using `configs/train.json` (fp32 weights with bf16 compute, on a bf16-capable GPU or, without a GPU, on CPU; it needs a Hugging Face token with access to the Llama 3.2 weights) and saves `checkpoint-N` folders. Training allows contexts of up to 128,000 tokens; `scripts/reproduce.sh` serves the 3B checkpoints for evaluation with a 32,768-token context, which holds the public prompts at the default budgets. To select a checkpoint, serve each in turn under the arm's model name and run `answer`, `judge` and `score interest` on the validation cases (`runs/cases/validation_interest.jsonl`, built with `--skip 150`), writing each checkpoint's answers and judgments to its own files (resume cannot tell checkpoints served under the same name apart) and reusing one set of `references`; keep the checkpoint with the highest strict F1.

### General question answering

`qa-cases` writes ARC-Easy (test), BoolQ (validation), MMLU (test) and TruthfulQA MC1 (validation) with lettered options, and BioLLM-QA: 200 generated arithmetic questions, 200 MMLU and 200 ARC-Easy questions with shuffled options, and 200 BoolQ yes/no questions (800 in total, `--seed` fixes the sample). These shares were chosen for this release; scores on this BioLLM-QA are not comparable with the paper's.

## Tests

```sh
pip install -e '.[api,qa]'          # everything except training
python -m unittest discover -s tests -v
pip install -e '.[api,qa,train]'    # adds the training test
python -m unittest discover -s tests -v
```

The suite covers the task specification (taxonomy checksum and grouping script, configuration grid and counts, placeholder filling for every configuration, prompt layout, teacher prompt and acceptance checks), evidence records (record syntax, topics and the platform-name rule, budgets, platform letters, request topics and the sensitive-request filter, coarse gender, location, eligibility, next-item hold-out, no joins across datasets), parsing of every answer format at the scored fields, unit checks, scoring (strict, narrower and broader one-to-one matching, repeated labels, zero scores, exact bootstrap intervals and order invariance), next-item ranking, source support, question-answering grading, provider retries, and edge-case checks. End-to-end tests run every command on small synthetic datasets with scripted models (`cases` → `answer` → `references` → `judge`/`support`/`rank` → `score`, and `templates` → `examples` → `targets`), run `scripts/reproduce.sh evaluate` and `score` with one model served through an OpenAI-compatible endpoint as vLLM serves it, check that a resumed rerun makes no model calls, run the whole evaluation with role models that return malformed JSON, leave proposals undecided or write too few captions, and, with the `train` extra, run `scripts/reproduce.sh train`. Tests need no network access or API keys and take a few minutes on CPU. CI runs the suite on every push and pull request on Python 3.10 and 3.12, with all non-training extras and again with the training extra, and installs the built wheel to check the command line and bundled resources.

## License

Copyright (c) Meta Platforms, Inc. and affiliates.

The majority of this project is licensed under CC BY-NC 4.0 (see `LICENSE`), with portions under separate terms: `CODE_OF_CONDUCT.md` is under CC BY 4.0; see `NOTICE.md`. Third party content pulled from other locations is subject to its own licenses and you may have other legal obligations or restrictions that govern your use of that content.
