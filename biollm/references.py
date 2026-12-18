# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Candidate-blind reference construction.

Writers independently propose reference claims from the task and the evidence. The
proposals form an anonymous pool, and a checker decides every proposal: retain it, merge it
into an equivalent proposal, or reject it. An audit then looks for wrong decisions and for
supported claims missing from the pool; flagged and newly found proposals are decided again,
for a fixed number of rounds or until the audit finds nothing. Nobody sees candidate answers.
"""

from __future__ import annotations

import random
import re

from .data import ACTIVITY, signal_text, task_instruction
from .llm import ATTEMPTS, CallError, Model, ask_json, complete
from .parsing import field_path, row_fields, structured_field
from .spec import RUNTIME, TASKS, taxonomy_list

CONTEXT = """Task given to the models:
<task>
{task}
</task>
{taxonomy}
Evidence shown to the models (each record starts with its ID, such as E4 or C2):
<evidence>
{evidence}
</evidence>"""

WRITE = """You are writing the reference answer used to grade other models on a user-understanding task.

{context}

List every claim that a complete and correct answer to this task can contain: all claims the evidence supports, at the unit and level of detail the task requests. Each claim is one atomic statement; for taxonomy tasks each claim is one label.{form} Be exhaustive; do not stop at a fixed count unless the task requires one. Cite the IDs of the records that support each claim.

Return JSON only: {{"claims": [{{"text": "<claim>", "evidence": ["<record ID>", ...]}}]}}"""

DECIDE = """You are deciding which proposed claims enter the reference answer used to grade other models on a user-understanding task.

{context}

Proposed claims:
{proposals}

Decide every proposal listed under "Proposed claims":
- "retain": the evidence supports it and it fits the task's unit and level of detail;
- "merge": it names the same thing as another proposal (an alias or rewording); give that proposal's ID in "into". A narrower or broader claim is not the same thing: decide it on its own;
- "reject": it is unsupported, contradicted, at the wrong unit or level of detail, or combines several claims (for taxonomy tasks, several labels) in one.

Return JSON only, with one decision for every proposal: {{"decisions": [{{"proposal": "P1", "action": "retain", "into": null, "reason": "<short reason>"}}, ...]}}"""

AUDIT = """You are auditing the reference answer used to grade other models on a user-understanding task.

{context}

Retained reference claims:
{retained}

Proposals merged into a retained claim as the same thing:
{merged}

Rejected proposals:
{rejected}

Report decisions that are wrong (a retained claim that is unsupported or at the wrong level of detail, a merge of claims that are not the same thing, or a rejected proposal that should be retained), with the reason, and supported claims that are missing from all lists. Report nothing when the reference is correct and complete.

Return JSON only, with empty lists when there is nothing to report: {{"wrong": [{{"proposal": "<proposal ID>", "reason": "<why>"}}], "missing": [{{"text": "<claim>", "evidence": ["<record ID>", ...]}}]}}"""

POOL = """Here is a user's recent engagement history on a short-video platform.

<history>
{history}
</history>

Write {count} different one- or two-sentence captions for videos this user might engage with next. Spread them from highly plausible to loosely related to the history.

Return JSON only: {{"captions": ["<caption>", ...]}}"""

UNDECIDED = "no decision from the checker"
POOL_SIZE = 15


def _ask(model: Model, prompt: str, key: str, accept=None):
    """``ask_json`` through this module's ``complete``: None when no reply parses; call errors propagate."""
    return ask_json(model, prompt, key, accept, call=complete)


def evidence_text(case: dict) -> str:
    """Non-empty evidence blocks with their records."""
    return "\n".join(
        f"<{item['signal']}>\n{item['text']}\n</{item['signal']}>" for item in case["evidence"].values() if item["text"]
    )


def shown_record_ids(case: dict) -> set[str]:
    """IDs of the records shown in a case."""
    return {
        line.split(" | ", 1)[0]
        for item in case["evidence"].values()
        for line in item["text"].splitlines()
        if re.match(r"^[A-Z]\d+ \|", line)
    }


def claim_form(case: dict) -> str:
    """How reference claims are written for tasks whose units are rows or carry a level."""
    task = TASKS[case["task"]]
    if case["task"] in RUNTIME["structured_tasks"]:
        names = " | ".join(f"{name}=<{name}>" for name in row_fields(task, structured_field(task)))
        return f" Write each claim as one row of the form `{names}`."
    if len(task["scored_fields"]) > 1 and "claim" not in task["scoring"]["unit"]:
        levels = ", ".join(field_path(f)[-1] for f in task["scored_fields"])
        return f" Write each claim as `<level>: <name>`, where the level is one of {levels}."
    return ""


def _shown_citations(claims: list[dict], ids: set[str], dropped: list[dict]) -> list[dict]:
    """Claims with their citations limited to records shown. Citations of records that were not
    shown are dropped (and noted); the claim itself stays for the checker, which decides it
    against the evidence."""
    kept = []
    for claim in claims:
        evidence = [e for e in claim["evidence"] if e in ids]
        if len(evidence) < len(claim["evidence"]):
            dropped.append({"text": claim["text"], "invalid": [e for e in claim["evidence"] if e not in ids]})
        kept.append({**claim, "evidence": evidence})
    return kept


def taxonomy_context(case: dict) -> str:
    """The taxonomy list candidates see, for tasks that use it."""
    return (
        f"\nReference list shown to the models:\n{taxonomy_list('tagged')}\n"
        if TASKS[case["task"]]["uses_taxonomy"]
        else ""
    )


def _write(model: Model, prompt: str):
    """A writer's claims. A reply that is still cut off at the token limit after the retries is
    accepted once, and its complete claims are kept (the cut-off JSON is repaired)."""
    try:
        return _ask(model, prompt, "claims", lambda v: isinstance(v["claims"], list))
    except CallError as error:
        if "cut off at the token limit" not in str(error):
            raise
    return ask_json(
        model,
        prompt,
        "claims",
        lambda v: isinstance(v["claims"], list),
        attempts=1,
        call=lambda m, p: complete(m, p, cut_off_ok=True),
    )


def _list(value) -> list:
    """A value as a list: itself, [] for None, or a one-item list."""
    return value if isinstance(value, list) else [] if value is None else [value]


def _text(value) -> str:
    """Stripped text of a string value; any other value (null, number, list, object) gives ""."""
    return value.strip() if isinstance(value, str) else ""


def _claims(items) -> list[dict]:
    """Claims from writer or auditor output; plain strings count as claim text, and entries whose
    text is missing, empty or not a string are dropped."""
    claims = []
    for c in _list(items):
        text = _text(c.get("text")) if isinstance(c, dict) else _text(c)
        if text:
            evidence = _list(c.get("evidence")) if isinstance(c, dict) else []
            claims.append({"text": text, "evidence": [_text(e) for e in evidence if _text(e)]})
    return claims


def _proposal_id(value) -> str | None:
    """Normalize ``3``, ``"p3"`` or ``"P3"`` to ``"P3"``; anything else gives None."""
    text = str(value).strip() if isinstance(value, (str, int)) else ""
    return f"P{text}" if text.isdigit() else text.upper() or None


def _listing(pool: dict[str, dict], ids, notes: dict[str, str] | None = None) -> str:
    """Proposals as "P1: text" lines, with any auditor note; "(none)" when empty."""
    notes = notes or {}
    lines = [f"{i}: {pool[i]['text']}" + (f"  (auditor: {notes[i]})" if notes.get(i) else "") for i in ids]
    return "\n".join(lines) or "(none)"


def _decide(
    checker: Model,
    context: str,
    pool: dict[str, dict],
    ids: list[str],
    decisions: dict[str, dict],
    notes: dict[str, str] | None = None,
) -> None:
    """Record the checker's decision for every proposal in ``ids``.

    Proposals already in the reference are shown as merge targets. A malformed reply is asked
    again up to ``ATTEMPTS`` times, and proposals left undecided are asked about once more.
    Proposals the checker still has not decided are rejected: only checked claims enter the
    reference.
    """
    for _ in range(2):
        pending = [i for i in ids if i not in decisions]
        if not pending:
            return
        listing = _listing(pool, pending, notes)
        others = [i for i in _retained(pool, decisions) if i not in pending]
        if others:
            listing += "\n\nAlready in the reference (merge targets only; do not decide these):\n" + _listing(
                pool, others
            )
        value = _ask(checker, DECIDE.format(context=context, proposals=listing), "decisions")
        if value is None:
            continue
        for d in _list(value["decisions"]):
            if not isinstance(d, dict) or _proposal_id(d.get("proposal")) not in pending:
                continue
            d = {**d, "proposal": _proposal_id(d["proposal"])}
            action, into = str(d.get("action", "")).lower(), _proposal_id(d.get("into"))
            if action not in ("retain", "merge", "reject"):
                continue
            if action == "merge" and (into not in pool or into == d["proposal"]):
                # A merge into a missing proposal or into itself decides nothing.
                continue
            decisions[d["proposal"]] = {
                "action": action,
                "into": into if action == "merge" else None,
                "reason": str(d.get("reason", "")),
            }
    for i in ids:
        decisions.setdefault(i, {"action": "reject", "into": None, "reason": UNDECIDED})


def _root(i: str, decisions: dict[str, dict]) -> str:
    """The proposal a merge chain ends at; a merge cycle folds into its lowest-numbered member."""
    chain = []
    while decisions.get(i, {}).get("action") == "merge" and i not in chain:
        chain.append(i)
        i = decisions[i]["into"]
    return min(chain[chain.index(i) :], key=lambda x: int(x[1:])) if i in chain else i


def _retained(pool: dict[str, dict], decisions: dict[str, dict]) -> list[str]:
    """IDs of the reference claims: retained proposals, with merged proposals folded into their target."""
    kept = []
    for i in pool:
        if i in decisions and decisions[i]["action"] != "reject":
            root = _root(i, decisions)
            if decisions.get(root, {}).get("action") != "reject":
                kept.append(root)
    return list(dict.fromkeys(kept))


def _normal(text: str) -> str:
    """Claim text compared for duplicates: whitespace and case ignored, punctuation kept (C, C++ and
    C# are different labels)."""
    return " ".join(text.split()).casefold()


def build_reference(case: dict, writers: list[Model], checker: Model, auditor: Model, rounds: int = 3) -> dict:
    """Reference claims for one case, with the proposal pool, decisions and audit history.

    Replies that stay malformed after ``ATTEMPTS`` tries do not fail the case: such a writer
    contributes no proposals, proposals the checker never decides are rejected, and such an
    audit reports nothing. An empty reference is kept so that the case scores zero.
    """
    context = CONTEXT.format(task=task_instruction(case), taxonomy=taxonomy_context(case), evidence=evidence_text(case))
    ids, dropped = shown_record_ids(case), []
    written, failed = [], []
    for writer in writers:
        value = _write(writer, WRITE.format(context=context, form=claim_form(case)))
        if value is None:
            failed.append(writer.name)
        written.append(_shown_citations(_claims(value["claims"]), ids, dropped) if value else [])
    proposals = [c for claims in written for c in claims]
    random.Random(case["id"]).shuffle(proposals)
    pool: dict[str, dict] = {}
    seen: set[str] = set()

    def add(claim: dict) -> str | None:
        key = _normal(claim["text"])
        if key in seen:
            return None
        seen.add(key)
        pool[f"P{len(pool) + 1}"] = claim
        return f"P{len(pool)}"

    for claim in proposals:
        add(claim)
    decisions: dict[str, dict] = {}
    _decide(checker, context, pool, list(pool), decisions)
    audits, previous = [], None
    for _ in range(rounds):
        kept = _retained(pool, decisions)
        merged = [
            f"{i} into {_root(i, decisions)}: {pool[i]['text']}"
            for i in pool
            if decisions[i]["action"] == "merge" and _root(i, decisions) in kept
        ]
        rejected = [
            i
            for i in pool
            if decisions[i]["action"] == "reject"
            or (decisions[i]["action"] == "merge" and _root(i, decisions) not in kept)
        ]
        prompt = AUDIT.format(
            context=context,
            retained=_listing(pool, kept),
            merged="\n".join(merged) or "(none)",
            rejected=_listing(pool, rejected),
        )
        value = _ask(auditor, prompt, "wrong")
        if value is None:
            # An audit that never parses reports nothing; the checked reference stands.
            audits.append({"wrong": {}, "added": [], "malformed": True})
            break
        notes = {}
        for item in _list(value["wrong"]):
            proposal = _proposal_id(item.get("proposal") if isinstance(item, dict) else item)
            if proposal in pool:
                notes[proposal] = str(item.get("reason", "")) if isinstance(item, dict) else ""
        added = [p for p in (add(c) for c in _shown_citations(_claims(value.get("missing")), ids, dropped)) if p]
        audits.append({"wrong": notes, "added": added})
        if not added and (not notes or set(notes) == previous):
            break
        previous = set(notes)
        for i in notes:
            decisions.pop(i, None)
        _decide(checker, context, pool, [*notes, *added], decisions, notes)
    kept = _retained(pool, decisions)
    return {
        "claims": [{"id": f"R{n}", **pool[i]} for n, i in enumerate(kept, 1)],
        "proposals": [{"writer": w.name, "claims": c} for w, c in zip(writers, written, strict=True)],
        "pool": pool,
        "decisions": decisions,
        "audits": audits,
        "failed_writers": failed,
        "invalid_citations": dropped,
    }


def build_pool(case: dict, writers: list[Model], size: int = POOL_SIZE) -> dict:
    """Anonymous reference captions for next-item ranking, written without the held-out item.

    Writers are asked again, up to ``ATTEMPTS`` rounds, while the pool has fewer than ``size``
    distinct captions; a malformed reply contributes nothing. A pool that is still short is kept
    and marked ``short``: ranking then uses the captions available and its score is normalized by
    the actual number of options, and an empty pool scores zero.
    """
    history = signal_text(case, ACTIVITY)
    per_writer = -(-size // len(writers)) + 3
    captions: dict[str, str] = {}
    failed = set()
    for _ in range(ATTEMPTS):
        lists = []
        for writer in writers:
            value = _ask(writer, POOL.format(history=history, count=per_writer), "captions")
            if value is None:
                failed.add(writer.name)
            lists.append([_text(c) for c in _list(value["captions"]) if _text(c)] if value else [])
        # Interleave writers so each contributes captions across the plausibility range.
        for rank in range(max(map(len, lists), default=0)):
            for captions_by_writer in lists:
                if rank < len(captions_by_writer):
                    caption = captions_by_writer[rank]
                    captions.setdefault(re.sub(r"\W+", " ", caption).strip().casefold(), caption)
        if len(captions) >= size:
            break
    pool = list(captions.values())[:size]
    return {"captions": pool, "short": len(pool) < size, "failed_writers": sorted(failed)}
