# Evaluation and training details

## Task resources

Task prompts come from `biollm/resources/tasks.json`; the role prompts for reference writing, checking, auditing, claim extraction, judging, support and ranking are in `biollm/references.py` and `biollm/judges.py`. The code holds no block names or output keys of its own. The file has these sections:

- `tags`: the evidence blocks (description line, natural-rendering heading, record prefix, reference wording).
- `evidence_guide` and `rendering`: how blocks open, the prompt layout, record formats and field order, time, platforms, topic rules, request handling, item kinds, action values and budgets.
- `conventions`: instruction placeholders (`{{ref:TAG}}`, `{{#if TAG}}…{{/if}}`, `{{taxonomy}}`, `{{platform_list}}`, clause slots), citation syntax by answer format, the clause library and the scored-unit rules.
- `taxonomy`: the 325 categories, the 15 domains and the grouping procedure. Each label goes to the first domain whose wording cue matches it, with one listed exception. Tasks that use the taxonomy show it as one line per domain, with categories separated by ` | `. See `NOTICE.md` for attribution.
- `tasks`: each family's instruction, evidence (required and optional blocks), output schema, list pattern, prose rule, scored fields and scoring rule.
- `curriculum`: families (answer formats, count options) and the 103 configurations; each configuration is rendered twice (tagged and natural).
- `teacher_prompt`: the system prompt, the template the teacher fills per interface, and the acceptance checks.
- `runtime`: machine-readable values for rules the other sections state in prose: block roles, the main and next-item tasks, the evaluation configuration (JSON answers without citations, the family's first count option; prose captions for next-item), training datasets, budgets, eligibility thresholds and the tasks scored row by row.

## Providers and retries

Empty replies are retried, and so are replies cut off at the token limit, except candidate answers, which are kept as they are. Retries and backoff happen in `biollm` only (the provider SDKs are created with retries off), so a failing endpoint receives four requests; request errors (4xx other than 408, 409 and 429) are not retried. Temperature is sent to Anthropic models only when the installed SDK accepts it. A `command` model reports only its output and exit code, so a reply it truncates cannot be detected; make the program exit non-zero when its output is incomplete so that the call is retried.

## References

Writers cite the records behind each claim; citations of records that were not shown are dropped, and the checker decides every claim against the evidence. Reference writers, the checker and the auditor see the same taxonomy list as the candidates for tasks that use it. A writer reply still cut off at the token limit after the retries is accepted once and its complete claims are kept. Nobody in the reference panel sees candidate answers.

## Scored units

JSON and list answers are read at the task's scored fields (repairing code fences, trailing commas and truncation), keeping the record IDs each unit cites; prose answers, and answers that do not follow their format, are split into claims by the extractor. A unit counts toward precision but cannot be matched when it breaks a rule of its task:

- a domain or category name not in the taxonomy, a category paired with a domain that does not contain it, or a unit beyond the configuration's cap (per answer, per domain, per level, or, for `creator_roster`, per creator handle; no cap applies when the configuration sets none);
- a cited record ID that was not shown; for `cross_signal`, a citation outside the compared block, or any citation when nothing was found;
- in configurations that require citations, a unit without a valid citation;
- for `avoided_topics`, a feedback value that is not a `did` value shown in the turned-down items;
- for `creator_roster`, `cross_signal` and `platform_comparison`, where each row (each matrix cell) is one unit holding its keys and values: a count that is not an integer at or above the schema minimum, a value outside the schema's enumeration, a `found` that is not yes/no, a repeated key, or a matrix row without one cell per platform shown. List rows such as `dogs | A=0 | B=3` give one unit per cell.

Judged rows store the units in `claims`, their half-open character offsets in `claim_spans` (an unlocated span is `null`; `claims` is `null` when no usable units are found) and the units that could not be matched in `unmatched`.

## Matching and scoring

Judges see the task, its matching rule and both unit lists, and match units one-to-one to reference claims:

- **strict** credit requires equivalence;
- **narrower** credit also accepts more specific predictions;
- **broader** credit also accepts more general predictions.

Structured rows are credited only when their checked value agrees with the reference row: `found` for `cross_signal`, the count for `creator_roster`, and zero versus non-zero counts for `platform_comparison`, whose exact-count agreement is reported separately (`count_agreement`). `avoided_topics` is scored per level (domain, category, topic) and the level scores are averaged. `specifics_by_support` also reports rank agreement (`rank_agreement`): Kendall's tau-b between the answer's ranks and the order of the reference claims over strictly matched topics, for cases with at least two matches.

Each rule takes its own maximum one-to-one assignment. Every prediction counts toward precision, repeated labels and predictions equivalent to the same reference claim share one match, and a case with no reference claims or a failed extraction scores zero. Tables report means with 95% percentile bootstrap intervals over cases (10,000 resamples); curriculum F1 weights task families equally and resamples within families, and `--reference-model M` adds the paired difference M − model on shared cases. Source support reports the mean share of substantive claims judged supported (an answer with no substantive claims counts as 0) and the mean number of supported claims per answer. Next-item ranking asks the ranker to pick the most plausible remaining option until it picks the prediction; the score is `(options − rank) / (options − 1)`.

## Failure handling

Weak or erratic role models do not stop a run. A reply that is not usable JSON is requested again, up to three times. After that, a reference writer contributes no proposals, proposals the checker has not decided are rejected (only checked claims enter a reference), an audit reports nothing, a caption writer contributes no captions, the extractor's answer scores zero, a judge proposes no matches, the chair accepts no disputed match, the support judge's answer counts as having no supported claims, and the ranker places the prediction last.

Caption writers are also asked again while a pool has fewer than 15 distinct captions; a pool that stays short is kept, ranked among the captions it has and normalized by its actual size, and `references --pool` and `rank` report how many pools are short (the normal path is 15 reference captions plus the prediction). `judge`, `support` and `rank` process every answered case: a case without a reference or pool, an answer that failed, and a step that failed score zero, and each step and `score` print a warning with the counts. Only transport and configuration errors are recorded as failed items for the next run to retry.

## Training data

`templates` sends the teacher the specification's teacher prompt once per interface (configuration × rendering). A template that fails an acceptance check (allowed placeholders only, optional blocks mentioned only inside their conditionals, keys or list pattern stated, count stated, 80 to 220 words) is requested once more with the failed checks quoted back; an interface whose template still fails is reported and retried on the next run, and `examples` skips it.

`examples` fills each template with users sampled by history length and the evidence blocks present, excluding every user in the evaluation cases (per dataset) and users whose histories are drawn from theirs ([docs/data.md](data.md#hold-outs)). PersonaMem-v3 has about 100 personas, so persona-based interfaces get few training users; `examples` reports interfaces with fewer users than `--per-interface` (0 gives none). `--single-task N` builds Interest Prediction prompts by using every eligible GISTBench user once before any user is reused, so no user appears more than ⌈N / eligible users⌉ times; on the public data a large mixture means repeated users (and so identical prompt and target pairs) in Single-task, and `examples` reports the repetition.

`targets` collects teacher answers and writes the pairs with nonempty targets (a teacher reply still cut off at the token limit after the retries is left out). `scripts/reproduce.sh train` builds the BioLLM mixture first and then gives Single-task exactly as many pairs as BioLLM kept (`targets --size`).

## Training

`train` fine-tunes with next-token loss on target tokens using `configs/train.json` (fp32 weights with bf16 compute, on a bf16-capable GPU or, without a GPU, on CPU; it needs a Hugging Face token with access to the Llama 3.2 weights) and saves `checkpoint-N` folders. Training allows contexts of up to 128,000 tokens; `scripts/reproduce.sh` serves the 3B checkpoints for evaluation with a 32,768-token context, which holds the public prompts at the default budgets.

To select a checkpoint, serve each in turn under the arm's model name and run `answer`, `judge` and `score interest` on the validation cases (`runs/cases/validation_interest.jsonl`, built with `--skip 150`), writing each checkpoint's answers and judgments to its own files (resume cannot tell checkpoints served under the same name apart) and reusing one set of `references`; keep the checkpoint with the highest strict F1.

## General question answering

`qa-cases` writes ARC-Easy (test), BoolQ (validation), MMLU (test) and TruthfulQA MC1 (validation) with lettered options, and BioLLM-QA: 200 generated arithmetic questions, 200 MMLU and 200 ARC-Easy questions with shuffled options, and 200 BoolQ yes/no questions (800 in total, `--seed` fixes the sample). These shares were chosen for this release; scores on this BioLLM-QA are not comparable with the paper's. `grade-qa` accepts a reply only when it commits to one answer, repairing its formatting; unparseable answers count as wrong.
