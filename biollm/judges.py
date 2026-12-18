# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Model judgments: claim extraction, claim mapping, evidence support and next-item ranking."""

from __future__ import annotations

import random
import re

from .data import ACTIVITY, NEGATIVE, record_fields, signal_text, task_instruction
from .llm import Model, ask_json, complete
from .parsing import field_schemas, scored_units, structured_field, unit_checks
from .references import evidence_text
from .spec import CATEGORIES, DOMAINS, RUNTIME, TASKS

EXTRACT = """Split a model's answer to a user-understanding task into atomic claims.

Task:
<task>
{task}
</task>

Answer:
<answer>
{answer}
</answer>

Each claim is one statement the answer makes, at the unit the task requests (for taxonomy tasks, one label per claim). Keep the answer's wording, do not add or correct anything, and drop formatting and restated instructions. Keep repeated claims or labels as separate occurrences. For each claim also copy the smallest exact span of the answer that expresses it (without adding ellipses or reformatting).

Return JSON only: {{"claims": [{{"text": "<claim>", "span": "<exact quote>"}}, ...]}}"""

MAP = """You compare a model's answer with the reference answer for the same task.

Task:
<task>
{task}
</task>

How answers to this task are matched: {rule}

Candidate claims:
{candidates}

Reference claims:
{references}

For every candidate claim that corresponds to a reference claim, give an edge with one relation:
- "right": the same meaning at the same level of detail
- "too_specific": the candidate is a narrower case of the reference claim
- "too_broad": the candidate is a more general case of the reference claim
Leave out unrelated candidates. A candidate may have edges to several reference claims.

Return JSON only: {{"edges": [{{"candidate": "C1", "reference": "R1", "relation": "right"}}]}}"""

CHAIR = """Two judges disagreed on some matches between a model's answer and the reference answer for the same task.

Task:
<task>
{task}
</task>

Disputed matches (candidate claim, reference claim, proposed relation):
{disputed}

Relations: "right" means the same meaning at the same level of detail; "too_specific" means the candidate is a narrower case of the reference claim; "too_broad" means the candidate is a more general case. Decide each disputed match on its own merits; which judge proposed it is not evidence.

Return JSON only, listing the IDs of the matches that hold: {{"accept": ["D1", ...]}}"""

SUPPORT = """Check each claim in a model's answer against the evidence the model was shown.

Task:
<task>
{task}
</task>

Evidence:
<evidence>
{evidence}
</evidence>

Claims:
{claims}

For each claim give a verdict: "supported" (the evidence shows it or it is a reasonable inference the task allows), "contradicted" (the evidence conflicts with it) or "not_established". Mark it "substantive": true when it states something about the user, and false when it restates the task, describes formatting or gives generic advice.

Return JSON only, with one judgment for every claim: {{"judgments": [{{"claim": "C1", "verdict": "supported", "substantive": true}}, ...]}}"""

RANK = """Here is a user's recent engagement history on a short-video platform.

<history>
{history}
</history>

Which of these videos is the user most likely to engage with next?
{options}

Return JSON only: {{"choice": "<option ID>"}}"""

RELATIONS = ("right", "too_specific", "too_broad")
VERDICTS = ("supported", "contradicted", "not_established")


def _ask(model: Model, prompt: str, key: str, accept=None):
    """``ask_json`` through this module's ``complete``: None when no reply parses; call errors propagate."""
    return ask_json(model, prompt, key, accept, call=complete)


def _numbered(prefix: str, texts: list[str]) -> str:
    """Texts as numbered lines: "C1: ...", "C2: ..."."""
    return "\n".join(f"{prefix}{i}: {t}" for i, t in enumerate(texts, 1))


def is_label_task(task: dict) -> bool:
    """Tasks scored on labels (domains, categories, specific interests) rather than claims or captions."""
    unit = task["scoring"]["unit"]
    return "claim" not in unit and unit != "caption" and task["id"] not in RUNTIME["structured_tasks"]


def _per_level(task: dict) -> bool:
    """Whether a task is scored per level: a label task with several scored fields."""
    return is_label_task(task) and len(task["scored_fields"]) > 1


def case_evidence(case: dict) -> dict:
    """What unit checks need from a case: record IDs by block, ``did`` values and platforms shown."""
    ids: dict[str, set] = {}
    did, platforms = set(), set()
    for item in case["evidence"].values():
        for line in item["text"].splitlines():
            head = line.partition(" | ")[0]
            if not re.fullmatch(r"[A-Z]\d+", head):
                continue
            ids.setdefault(item["signal"], set()).add(head)
            fields = record_fields(line)
            if item["signal"] == NEGATIVE and fields.get("did"):
                did.add(fields["did"])
            if item["signal"] == ACTIVITY and fields.get("platform"):
                platforms.add(fields["platform"])
    return {
        "ids": ids,
        "did": did,
        "platforms": sorted(platforms),
        "citations_required": case.get("citation_mode") == "required",
    }


def is_structured(case: dict) -> bool:
    """Whether the case's task is scored on structured rows."""
    return case["task"] in RUNTIME["structured_tasks"]


def answer_units(case: dict, answer: str) -> list[dict] | None:
    """Scored units of an answer in the case's answer format, or None when it does not follow it."""
    task = TASKS[case["task"]]
    return scored_units(task, case.get("answer_format", "json"), answer, is_structured(case))


def unit_text(case: dict, unit: dict) -> str:
    """A unit as judges see it; units of label tasks with several levels carry their level."""
    if _per_level(TASKS[case["task"]]):
        return f"{unit['field'].rsplit('.', 1)[-1]}: {unit['text']}"
    return unit["text"]


def candidate_claims(
    case: dict, answer: str, extractor: Model
) -> tuple[list[str] | None, list[tuple[int, int] | None], list[bool]]:
    """Scored units or extracted claims, their half-open character spans in the original answer,
    and whether each can be credited.

    JSON and list answers are read at the task's scored fields; units that break the taxonomy or
    count rules are kept (they count toward precision) but cannot be matched. Prose answers and
    answers that do not follow their format are split into claims by the extractor; a malformed
    extraction is asked for again up to ``ATTEMPTS`` times, and if it still fails the answer scores
    zero. Provider/transport errors propagate to the retry path.
    """
    units = answer_units(case, answer)
    if units:
        checks = unit_checks(TASKS[case["task"]], case.get("count"), units, case_evidence(case), is_structured(case))
        return [unit_text(case, u) for u in units], [u["span"] for u in units], checks
    if units is not None:
        return None, [], []
    found = _ask(
        extractor,
        EXTRACT.format(task=task_instruction(case), answer=answer),
        "claims",
        lambda v: isinstance(v["claims"], list) and bool(v["claims"]),
    )
    if found is None:
        return None, [], []
    value = found["claims"]
    claims, spans = [], []
    next_pos: dict[tuple[str, str], int] = {}
    for claim in value:
        text = claim.get("text") if isinstance(claim, dict) else claim
        if not isinstance(text, str) or not text.strip():
            continue
        text = text.strip()
        quote = claim.get("span") if isinstance(claim, dict) else None
        span = None
        if isinstance(quote, str) and quote.strip():
            start = answer.find(quote, next_pos.get((text, quote), 0))
            if start >= 0:
                end = start + len(quote)
                next_pos[(text, quote)] = end
                span = (start, end)
        claims.append(text)
        spans.append(span)
    return (claims, spans, [True] * len(claims)) if claims else (None, [], [])


def unit_level(case: dict, unit: dict) -> str | None:
    """The level of a unit in a task scored per level (several label fields), else None."""
    return unit["field"].rsplit(".", 1)[-1] if _per_level(TASKS[case["task"]]) else None


def reference_level(case: dict, text: str) -> str | None:
    """The level of a reference claim: its '<level>:' prefix, else the taxonomy level its name
    belongs to (domain, category), else the most specific level."""
    task = TASKS[case["task"]]
    if not _per_level(task):
        return None
    levels = [f.rsplit(".", 1)[-1] for f in task["scored_fields"]]
    head, sep, _ = text.partition(":")
    if sep and head.strip().lower() in levels:
        return head.strip().lower()
    for level, names in (("domain", DOMAINS), ("category", CATEGORIES)):
        if level in levels and text.strip() in names:
            return level
    return levels[-1]


def structured_fields(text: str) -> dict[str, str]:
    """The ``name=value`` fields of a structured unit or reference row."""
    return {k.strip(): v.strip().lower() for k, v in (part.split("=", 1) for part in text.split("|") if "=" in part)}


def agreeing_edges(case: dict, candidates: list[str], references: dict[str, str], edges: list) -> list:
    """Structured rows are credited only when their checked values agree with the reference row:
    a check's ``found``, a creator-topic ``count``, and a matrix cell's zero versus non-zero
    ``count``. Edges whose values cannot be compared are kept."""
    if not is_structured(case):
        return edges
    task = TASKS[case["task"]]
    schemas = field_schemas(task, structured_field(task))
    checked = [n for n, p in schemas.items() if p.get("type") in ("integer", "boolean") and n != "activity_count"]
    zero_only = "platform" in schemas
    kept = []
    for c, r, relation in edges:
        mine, theirs = structured_fields(candidates[c - 1]), structured_fields(references.get(r, ""))
        agree = True
        for name in checked:
            if name in mine and name in theirs:
                if zero_only and name == "count":
                    agree = agree and ((mine[name] == "0") == (theirs[name] == "0"))
                else:
                    agree = agree and mine[name] == theirs[name]
        if agree:
            kept.append((c, r, relation))
    return kept


def has_reasoning(case: dict) -> bool:
    """Whether the case's task asks for reasoning alongside its scored units."""
    task = TASKS[case["task"]]
    return any("reasoning" in field_schemas(task, f) for f in task["scored_fields"])


def support_claims(case: dict, answer: str, extractor: Model) -> list[str] | None:
    """Claims for the support judge: the scored units, each with the reasoning given for it when
    the task asks for reasoning (it is checked for evidence support only)."""
    units = answer_units(case, answer)
    if units:
        return [
            f"{unit_text(case, u)}: {u['context']['reasoning']}"
            if u["context"].get("reasoning")
            else unit_text(case, u)
            for u in units
        ]
    return candidate_claims(case, answer, extractor)[0]


def prediction(case: dict, answer: str) -> str:
    """The caption of a next-item answer: its scored field when the answer follows its format,
    else the whole answer."""
    units = answer_units(case, answer)
    return units[0]["text"] if units else answer.strip()


def _claim_id(value, prefix: str) -> str | None:
    """Normalize ``1``, ``"1"``, ``"c1"`` or ``"C1"`` to ``"C1"`` for prefix ``"C"``.

    Any other value, including an ID with a different prefix such as ``"X1"``, gives None.
    """
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        return None
    found = re.fullmatch(rf"(?:{re.escape(prefix)})?(\d+)", str(value).strip(), re.I)
    return f"{prefix}{int(found.group(1))}" if found else None


def _edges(value: dict | None, n_candidates: int, references: set[str]) -> list[tuple[int, str, str]] | None:
    """Valid edges in a judge's reply; None when the reply is unusable."""
    if value is None or not isinstance(value["edges"], list):
        return None
    edges = set()
    for edge in value["edges"]:
        if not isinstance(edge, dict):
            continue
        candidate = _claim_id(edge.get("candidate"), "C")
        reference = _claim_id(edge.get("reference"), "R")
        relation = str(edge.get("relation", "")).strip().lower()
        if candidate and 1 <= int(candidate[1:]) <= n_candidates and reference in references and relation in RELATIONS:
            edges.add((int(candidate[1:]), reference, relation))
    if value["edges"] and not edges:
        return None
    return sorted(edges)


def map_claims(case: dict, candidates: list[str], references: list[dict], judges: list[Model], chair: Model) -> dict:
    """Edges between candidate claims and reference claims.

    Judges see the task and both claim lists but not the evidence. Edges every judge proposed
    are kept; the chair decides each disputed edge without knowing which judge proposed it.
    A judge whose reply stays unusable after ``ATTEMPTS`` tries proposes no edges, and a chair
    whose reply stays unusable accepts no disputed edge.
    """
    task = task_instruction(case)
    texts = {r["id"]: r["text"] for r in references}
    prompt = MAP.format(
        task=task,
        rule=TASKS[case["task"]]["scoring"]["matching"],
        candidates=_numbered("C", candidates),
        references="\n".join(f"{i}: {t}" for i, t in texts.items()),
    )
    maps, failed = [], []

    def usable(value) -> bool:
        return _edges(value, len(candidates), set(texts)) is not None

    for judge in judges:
        # At most ATTEMPTS calls per judge, whether the reply is malformed or names no valid claims.
        edges = _edges(_ask(judge, prompt, "edges", usable), len(candidates), set(texts))
        if edges is None:
            failed.append(judge.name)
        maps.append(edges or [])
    agreed = set.intersection(*map(set, maps))
    disputed = sorted(set.union(*map(set, maps)) - agreed)
    if not disputed:
        return {"edges": sorted(agreed), "judges": maps, "disputed": [], "failed_judges": failed}
    random.Random(case["id"]).shuffle(disputed)
    listing = "\n".join(
        f'D{i}: "{candidates[c - 1]}" / "{texts[r]}" / {rel}' for i, (c, r, rel) in enumerate(disputed, 1)
    )
    value = _ask(
        chair,
        CHAIR.format(task=task, disputed=listing),
        "accept",
        lambda v: isinstance(v["accept"], list) and all(isinstance(d, (str, int)) for d in v["accept"]),
    )
    accepted = {_claim_id(d, "D") for d in value["accept"]} - {None} if value else set()
    kept = [e for i, e in enumerate(disputed, 1) if f"D{i}" in accepted]
    return {
        "edges": sorted(agreed | set(kept)),
        "judges": maps,
        "disputed": disputed,
        "accepted": sorted(accepted),
        "failed_judges": failed + ([chair.name + " (chair)"] if value is None else []),
    }


def _verdicts(value: dict, claims: list[str]) -> list[dict] | None:
    """One verdict per claim, or None when any claim lacks a valid verdict."""
    if not isinstance(value["judgments"], list):
        return None
    verdicts = {_claim_id(j.get("claim"), "C"): j for j in value["judgments"] if isinstance(j, dict)}
    rows = []
    for i, claim in enumerate(claims, 1):
        verdict = verdicts.get(f"C{i}", {})
        label = str(verdict.get("verdict", "")).strip().lower().replace(" ", "_")
        substantive = verdict.get("substantive")
        if isinstance(substantive, str):
            substantive = {"true": True, "yes": True, "false": False, "no": False}.get(substantive.strip().lower())
        if label not in VERDICTS or not isinstance(substantive, (bool, int)):
            return None
        rows.append({"claim": claim, "verdict": label, "substantive": bool(substantive)})
    return rows


def judge_support(case: dict, claims: list[str], judge: Model) -> list[dict] | None:
    """Support verdict and substantiveness for each claim.

    A reply without a valid verdict for every claim is asked for again up to ``ATTEMPTS`` times;
    None means it never came, and the answer then counts as having no supported claims.
    """
    if not claims:
        return []
    prompt = SUPPORT.format(task=task_instruction(case), evidence=evidence_text(case), claims=_numbered("C", claims))
    value = _ask(judge, prompt, "judgments", lambda v: _verdicts(v, claims) is not None)
    return _verdicts(value, claims) if value else None


def rank_prediction(case: dict, prediction: str, pool: list[str], judge: Model) -> dict:
    """Rank of the prediction among the pool when the judge repeatedly picks the most plausible option.

    A pick that is malformed or names no remaining option is asked for again up to ``ATTEMPTS``
    times; if none is usable the prediction is ranked last.
    """
    rng = random.Random(case["id"])
    options = [*pool, prediction]
    labels = rng.sample(range(100, 1000), len(options))
    remaining = {f"V{label}": text for label, text in zip(labels, options, strict=True)}
    target = f"V{labels[-1]}"
    history = signal_text(case, ACTIVITY)

    def pick(value) -> str | None:
        found = re.fullmatch(r"\W*[Vv]?(\d{3})\W*", str(value["choice"]).split(":")[0])
        choice = f"V{found.group(1)}" if found else str(value["choice"])
        return choice if choice in remaining else None

    for rank in range(1, len(options)):
        listing = "\n".join(f"{key}: {text}" for key, text in sorted(remaining.items()))
        value = _ask(judge, RANK.format(history=history, options=listing), "choice", lambda v: pick(v) is not None)
        if value is None:
            return {"rank": len(options), "options": len(options), "failed": True}
        choice = pick(value)
        if choice == target:
            return {"rank": rank, "options": len(options)}
        del remaining[choice]
    return {"rank": len(options), "options": len(options)}
