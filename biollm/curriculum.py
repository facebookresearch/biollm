# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Protocol-based training data.

A teacher writes one reusable instruction template per interface (a curriculum configuration in
one rendering) from the teacher prompt in the task specification. Each template is filled with
the evidence of sampled eligible users, and the teacher answers each filled prompt to produce
the training target.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

from . import data, spec
from .files import read_jsonl, write_jsonl
from .llm import CallError, Model, complete, run_jsonl
from .parsing import extract_json
from .spec import MAIN_TASK, NEXT_TASK, RUNTIME, SPEC, TAGS, TASKS, interfaces

TEACHER = SPEC["teacher_prompt"]
PLACEHOLDER = re.compile(r"\{\{[^{}]*\}\}")


def _blocks(tags: list[str]) -> str:
    """Block names joined with commas, or "none"."""
    return ", ".join(tags) if tags else "none"


def format_spec(task: dict, answer_format: str, citation_mode: str) -> str:
    """The answer format given to the teacher: a JSON example, the list pattern or the prose rule."""
    if answer_format == "json":
        return spec.json_shape(task, citation_mode)
    if answer_format == "list":
        return spec.list_pattern(task, citation_mode)
    return task.get("prose_rule", "")


def citation_definition(answer_format: str, citation_mode: str) -> str:
    """The citation mode, then its syntax as a separate sentence (teacher_prompt.variables.citation_definition)."""
    citation = SPEC["conventions"]["citation"]
    text = citation["modes"][citation_mode]
    return text if citation_mode == "disabled" else f"{text} Citation syntax: {citation['syntax'][answer_format]}."


def teacher_variables(interface: dict) -> dict[str, str]:
    """Values of the teacher prompt's variables for one interface (teacher_prompt.variables)."""
    task = interface["task"]
    visible = [t for t in spec.TAG_ORDER if t in task["evidence"]["required"] + task["evidence"]["optional"]]
    return {
        "configuration_id": interface["configuration_id"],
        "family_id": task["id"],
        "group": task["group"],
        "purpose": task["purpose"],
        "eligibility": task["eligibility"],
        "required_blocks": _blocks(task["evidence"]["required"]),
        "optional_blocks": _blocks(task["evidence"]["optional"]),
        "block_table": "\n".join(f"{t} ({TAGS[t]['record_prefix']}): {TAGS[t]['description']}" for t in visible),
        "record_formats": "\n".join(data.FORMATS[t] for t in visible),
        "rendering": interface["rendering"],
        "taxonomy_note": "used: the model sees {{taxonomy}}" if task["uses_taxonomy"] else "not used",
        "domain_names": "; ".join(spec.DOMAINS),
        "answer_unit": task["answer_unit"],
        "granularity": task["granularity"],
        "count_text": spec.count_text(task, interface["count"]),
        "citation_mode": interface["citation_mode"],
        "citation_definition": citation_definition(interface["answer_format"], interface["citation_mode"]),
        "answer_format": interface["answer_format"],
        "format_spec": format_spec(task, interface["answer_format"], interface["citation_mode"]),
        "scored_fields": ", ".join(task["scored_fields"]),
        "seed_instruction": task["instruction"],
    }


def teacher_request(interface: dict) -> str:
    """The teacher's user message: the template with only its own variables filled, so the
    placeholders it describes ({{ref:TAG}}, {{taxonomy}}, ...) stay literal."""
    values = teacher_variables(interface)
    return re.sub(r"\{\{(\w+)\}\}", lambda m: values.get(m.group(1), m.group(0)), TEACHER["user_template"])


def allowed_placeholders(task: dict) -> set[str]:
    """Placeholders a template for the task may use."""
    tags = task["evidence"]["required"] + task["evidence"]["optional"]
    allowed = {f"{{{{ref:{t}}}}}" for t in tags}
    allowed |= {f"{{{{#if {t}}}}}" for t in task["evidence"]["optional"]} | {"{{#if multi_platform}}", "{{/if}}"}
    allowed |= {"{{platform_list}}", "{{k}}"}
    allowed |= {"{{count_clause}}", "{{citation_clause}}", "{{format_clause}}"}
    if task["uses_taxonomy"]:
        allowed.add("{{taxonomy}}")
    return allowed


def _states(k: int, instruction: str) -> bool:
    """Whether an instruction states the count ``k`` (as a number, or as "one"/"single" for 1)."""
    return bool(re.search(rf"\b{k}\b", instruction)) or (
        k == 1 and bool(re.search(r"\b(one|single)\b", instruction, re.I))
    )


def template_problems(instruction: str, interface: dict) -> list[str]:
    """Acceptance checks a template must pass (teacher_prompt.acceptance_checks), as messages."""
    task = interface["task"]
    problems = []
    unknown = sorted(set(PLACEHOLDER.findall(instruction)) - allowed_placeholders(task))
    if unknown:
        problems.append(f"uses placeholders that are not allowed for this configuration: {', '.join(unknown)}")
    for tag in task["evidence"]["optional"]:
        outside = instruction
        while True:
            guarded = r"\{\{#if " + re.escape(tag) + r"\}\}((?:(?!\{\{#if ).)*?)\{\{/if\}\}"
            reduced = re.sub(guarded, "", outside, flags=re.S)
            if reduced == outside:
                break
            outside = reduced
        if f"{{{{ref:{tag}}}}}" in outside:
            problems.append(f"mentions the optional block {tag} outside {{{{#if {tag}}}}}...{{{{/if}}}}")
    answer_format, mode = interface["answer_format"], interface["citation_mode"]
    clauses = "{{format_clause}}" in instruction
    if answer_format == "json" and not clauses:
        shape = spec.example_value(task["output_schema"], "", mode != "disabled")
        keys = sorted(set(re.findall(r'"(\w+)":', json.dumps(shape))))
        missing = [k for k in keys if k not in instruction]
        if missing:
            problems.append(f"does not name the JSON keys {', '.join(missing)}")
    if answer_format == "list" and not clauses and spec.list_pattern(task, mode) not in instruction:
        problems.append(f"does not give the list pattern {spec.list_pattern(task, mode)} verbatim")
    _, k = spec.parse_count(interface["count"])
    if (
        k is not None
        and "{{count_clause}}" not in instruction
        and "{{k}}" not in instruction
        and not _states(k, instruction)
    ):
        problems.append(f"does not state the requested count ({k})")
    words = len(instruction.split())
    if not 80 <= words <= 220:
        problems.append(f"has {words} words; it must have 80 to 220")
    return problems


def _instruction(reply: str) -> str | None:
    """The non-empty "instruction" string of a teacher reply, or None."""
    try:
        value = extract_json(reply, "instruction")
    except ValueError:
        return None
    text = value.get("instruction")
    return text.strip() if isinstance(text, str) and text.strip() else None


def write_templates(teacher: Model, out: Path, workers: int = 8, salt: object = None) -> list[dict]:
    """One teacher-written template per interface.

    A template that fails an acceptance check is requested once more with the failed checks quoted
    back; if it fails again the interface is recorded as failed and retried on the next run.
    """

    def work(item):
        interface = next(i for i in interfaces() if i["interface_id"] == item["id"])
        request = item["request"]
        problems: list[str] = []
        for _ in range(2):
            message = request
            if problems:
                message += "\n\nYour previous instruction failed these checks:\n- " + "\n- ".join(problems)
            instruction = _instruction(complete(teacher, message, system=TEACHER["system"]))
            problems = (
                ['is not a JSON object with an "instruction" string']
                if instruction is None
                else (template_problems(instruction, interface))
            )
            if not problems:
                return {
                    "interface": item["id"],
                    "configuration": interface["configuration_id"],
                    "rendering": interface["rendering"],
                    "template": instruction,
                }
        raise ValueError("template failed its checks: " + "; ".join(problems))

    items = [
        {"id": i["interface_id"], "request": teacher_request(i), "system": TEACHER["system"]} for i in interfaces()
    ]
    return run_jsonl(items, work, out, workers, salt=salt)


def training_sources(task: str) -> list[str]:
    """Datasets whose users can fill a family's training prompts: the task's sources that are
    training datasets (runtime.training_sources)."""
    return [s for s in RUNTIME["eligibility"][task]["sources"] if s in RUNTIME["training_sources"]]


def build_examples(
    root: Path,
    templates: Path | None,
    exclude: set[tuple[str, int]],
    per_interface: int,
    main_extra: int,
    single_task: int,
    seed: int,
) -> list[dict]:
    """Filled prompts for every interface, sampled from eligible users outside ``exclude``.

    Candidates are (dataset, user) pairs. Held-out evaluation users, and users in another dataset
    whose history is drawn from theirs, are excluded; datasets are never joined by user ID. Users
    are sampled with weights that grow with history length and the number of evidence blocks
    present; ``per_interface`` users per interface (0 gives none). ``main_extra`` adds that many
    Interest Prediction prompts (the task's evaluation instruction) for GISTBench users already
    sampled. ``single_task`` > 0 instead returns exactly that many Interest Prediction prompts,
    using every eligible user once before any user is reused.
    """
    loaded = {"gistbench": data.load("gistbench", root)}
    if not single_task:
        loaded["personamem"] = data.load("personamem", root) if (root / "personamem").exists() else {}
    cache: dict[tuple[str, int, bool], dict] = {}

    def evidence(source: str, user: int, task: str) -> dict:
        held = task == NEXT_TASK
        if (source, user, held) not in cache:
            records, gender = loaded[source][user]
            full = data.user_evidence(source, user, records, gender)
            cache[(source, user, held)] = data.hold_out_newest(source, user, records, gender)[0] if held else full
        return cache[(source, user, held)]

    def ok(source: str, user: int, task: str) -> bool:
        return data.eligible(task, evidence(source, user, MAIN_TASK if task == NEXT_TASK else task))

    def weight(candidate: tuple[str, int]) -> int:
        records = loaded[candidate[0]][candidate[1]][0]
        blocks = {r["block"] for r in records}
        return (
            1
            + sum(r["block"] == "activity" for r in records)
            + 50 * len(blocks & {"activity", "negative", "requested"})
        )

    main_configuration = spec.evaluation_configuration(MAIN_TASK)
    rendering = RUNTIME["evaluation"]["rendering"]

    def main_prompt(user: int, suffix: str = "") -> dict:
        _, prompt, _ = data.fill_prompt(
            TASKS[MAIN_TASK]["instruction"],
            MAIN_TASK,
            evidence("gistbench", user, MAIN_TASK),
            main_configuration,
            rendering,
        )
        return {"id": f"{MAIN_TASK}-gb{user}{suffix}", "family": MAIN_TASK, "prompt": prompt}

    # Held-out users, and users in another dataset whose history is drawn from theirs, never train.
    excluded = data.users_sharing_items(loaded, set(exclude), root)
    if len(excluded) > len(set(exclude)):
        drawn = len(excluded) - len(set(exclude) & excluded)
        print(f"{drawn} users whose histories are drawn from held-out users' histories are excluded")
    if single_task:
        users = [u for u in loaded["gistbench"] if ("gistbench", u) not in excluded and ok("gistbench", u, MAIN_TASK)]
        weights = {u: data.history_length(evidence("gistbench", u, MAIN_TASK)) for u in users}
        users = data.sample_users(weights, set(), len(users), seed)
        if not users:
            raise SystemExit("no eligible users")
        if single_task > len(users):
            print(
                f"{single_task} prompts from {len(users)} eligible users: each user appears at most "
                f"{-(-single_task // len(users))} times"
            )
        return [
            main_prompt(users[i % len(users)], f"-{i // len(users)}" if i >= len(users) else "")
            for i in range(single_task)
        ]

    by_id = {i["interface_id"]: i for i in interfaces()}
    rng = random.Random(seed)
    rows, sampled, short, missing = [], set(), [], []
    templates_by_id = {r["id"]: r for r in read_jsonl(templates) if r.get("template")} if templates else {}
    for interface_id, interface in by_id.items():
        row = templates_by_id.get(interface_id)
        if row is None or row.get("configuration") != interface["configuration_id"]:
            missing.append(interface_id)
            continue
        family = interface["family"]
        candidates = [(s, u) for s in training_sources(family) for u in sorted(loaded.get(s, {}))]
        weights = {i: weight(c) for i, c in enumerate(candidates)}
        skip = {i for i, c in enumerate(candidates) if c in excluded}
        order = data.sample_users(weights, skip, len(weights), rng.randrange(1 << 30))
        chosen = []
        for source, user in (candidates[i] for i in order):
            if len(chosen) >= per_interface:
                break
            if ok(source, user, family):
                chosen.append((source, user))
        if len(chosen) < per_interface:
            short.append(f"{interface_id} ({family}): {len(chosen)}")
        for source, user in chosen:
            _, prompt, _ = data.fill_prompt(
                row["template"], family, evidence(source, user, family), interface, interface["rendering"]
            )
            rows.append({"id": f"{interface_id}-{data.PREFIX[source]}{user}", "family": family, "prompt": prompt})
            sampled.add((source, user))
    if missing:
        print(
            f"{len(missing)} interfaces have no accepted template and are skipped: "
            + ", ".join(missing[:5])
            + (", ..." if len(missing) > 5 else "")
        )
    if short:
        print(
            f"{len(short)} interfaces have fewer than {per_interface} eligible users: "
            + "; ".join(short[:5])
            + ("; ..." if len(short) > 5 else "")
        )
    extra = sorted(u for s, u in sampled if s == "gistbench" and ok(s, u, MAIN_TASK))
    if main_extra > len(extra):
        print(f"--main-extra {main_extra} exceeds the {len(extra)} sampled users; adding {len(extra)}")
    rows.extend(main_prompt(u) for u in rng.sample(extra, min(main_extra, len(extra))))
    return rows


def generate(teacher: Model, examples: list[dict], out: Path, workers: int = 8, salt: object = None) -> list[dict]:
    """Teacher targets for each filled prompt; identical prompts share one teacher call."""
    first: dict[str, dict] = {}
    for example in examples:
        first.setdefault(example["prompt"], example)

    def target(example: dict) -> dict:
        # A teacher reply still cut off at the token limit after the retries is not a usable
        # target: it is recorded as empty (and so left out of the training pairs), not as a failure.
        try:
            return {"target": complete(teacher, example["prompt"]).strip()}
        except CallError as error:
            if "cut off at the token limit" not in str(error):
                raise
            return {"target": "", "dropped": "cut off at the token limit"}

    rows = run_jsonl(list(first.values()), target, out, workers, salt=salt)
    dropped = sum(1 for row in rows if row.get("dropped"))
    if dropped:
        print(f"warning: {dropped} teacher replies were cut off at the token limit and are left out")
    by_id = {row["id"]: row.get("target", "") for row in rows}
    return [{**e, "target": by_id[first[e["prompt"]]["id"]]} for e in examples]


def export(rows: list[dict], out: Path, size: int | None = None) -> int:
    """Write prompt and target pairs with nonempty targets for training; with ``size``, exactly the
    first ``size`` of them (an error when there are fewer). Returns the number written."""
    pairs = [{"prompt": r["prompt"], "target": r["target"], "family": r["family"]} for r in rows if r["target"]]
    if size is not None:
        if len(pairs) < size:
            raise SystemExit(f"only {len(pairs)} nonempty targets for --size {size}; build more examples")
        pairs = pairs[:size]
    write_jsonl(out, pairs)
    return len(pairs)
