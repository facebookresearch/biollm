# Evidence, cases and privacy rules

This page describes how `biollm cases` and `biollm examples` turn the public datasets into prompts. The rules themselves live in `biollm/resources/tasks.json` (`rendering` for record formats and filters, `runtime` for budgets and eligibility thresholds).

## Evidence blocks

Prompts contain only five public evidence blocks, in this order: `activity`, `creators`, `requested_topics`, `negative_signals` and `profile_context`. Each block opens with a one-line description, then lists one record per line in the form `E4 | days_ago=2 | did=liked | item=video | topics=fishing, camping, hiking`. Record IDs (`E` activity, `C` creators, `R` requests, `N` turned-down items, `U` profile) are what citations refer to. A block with no records for the user is not shown or mentioned.

| Block | GISTBench | KuaiRec | PersonaMem-v3 |
| --- | --- | --- | --- |
| `activity` | Implicit positives ("watched"), explicit positives ("liked") | Plays with a watch ratio of at least 1.0 ("watched"); topics are the dataset's Chinese topic tags | Positive engagements with public creators' items and sponsored items, by their own action values, on platforms A–C |
| `creators` | — | — | Public creators of the items the user engaged with, with engagement counts and the topics of a recent item |
| `requested_topics` | — | — | Requests for more, each reduced to a short topic phrase |
| `negative_signals` | Explicit negatives ("disliked") and implicit negatives ("skipped") | — | Explicit feedback (not interested, see fewer, hid, snoozed or muted the creator, angry reaction, asked to stop) then passive skips and scroll-pasts |
| `profile_context` | — | — | Gender (female, male or another gender), and the city recorded for the user's activity with its region and country |

PersonaMem-v3 has no follow data, so the creators block lists creators of the activity records shown, with engagement counts over those records. GISTBench's public code and dataset card do not define how KuaiRec watch ratios map to interaction types, so the KuaiRec threshold is this release's own.

## Rendering rules

- **Topics** are hashtags in source order without '#', de-duplicated, capped at five per record.
- **Platform names.** A tag is dropped when it contains a full platform name (`instagram`, `facebook`, or KuaiRec's `kuaishou` or `快手`) or when the whole tag is `threads` or a short form (`insta`, `ig`, `fb`, `meta`); compound tags that do not contain a full platform name, such as `fblifestyle` or `sewingthreads`, are kept, so a topic can still mention a platform. Creators whose handle contains a platform name are not listed.
- **Platform letters** are assigned per user in an order seeded by the user ID and appear only when the shown records span two or more platforms. They are neutral labels, not anonymization.
- **Budgets.** Prompts show at most 120 activity records (40 per platform for `platform_comparison`), 25 creators, 12 requests, and 15 explicit then 25 passive negative records.
- **Requests** are never quoted: the topic phrase is extracted from the request text. Requests about relationships, health, sexuality or sexual content, gender identity, religion, politics, finances, legal trouble, paternity and family secrets, body weight, race and ethnicity, reproductive health, mental health and self-harm, disability, or immigration are skipped. Matching ignores case, hyphens, punctuation and plural endings and also checks the topics of the item the request was left on; stop requests are recognized by their source action and filtered the same way.
- **Annotations.** Prompts use observable evidence, not answer annotations; PersonaMem-v3's inferred-preference annotations are never used.
- **Exclusions.** Direct messages, the user's own posts, items by friends or other private accounts, items that were only shown, and events PersonaMem-v3 marks as planted sensitive events are excluded.

## Cases

A case holds the filled instruction, the prompt and the evidence records shown to every model. Each task takes the lowest user IDs of its dataset that meet its eligibility rule (for example at least 20 activity records for Interest Prediction); `--source` picks the dataset (default: the task's first listed source) and `--skip N` starts after the first N eligible users, for example to build validation cases. `--task main` and `--task next_item` name the main and next-item tasks; `--task curriculum` builds every other family from its default dataset. Eligibility is counted on the records a task actually shows, after budgets, de-duplication, topic filtering and the cutoff.

For next-item cases the newest positive interaction is the cutoff (`held_out`, which models never see), and only activity before it is shown; records with the same time as the cutoff count as earlier when their item ID is lower.

## Hold-outs

The datasets are never joined by user ID, and case IDs carry the dataset (`gb…`, `kr…`, `pm…`). `examples` excludes every user in the evaluation cases (per dataset). Users whose history is drawn from an evaluation user's history in another dataset (at least half of their item IDs appear in that user's items) are excluded from training, and `cases --exclude` leaves them out of validation cases too. Within one dataset only the held-out users themselves are excluded, since users of the same dataset legitimately share popular items.
