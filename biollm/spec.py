# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""The task specification and the prompt renderer.

``biollm/resources/tasks.json`` holds the specification: evidence blocks (``tags``), how each block
opens (``evidence_guide``), evidence records (``rendering``), placeholders, citation syntax and
clause library (``conventions``), the taxonomy, the tasks (instruction, evidence, output schema,
list pattern, prose rule, scored fields), the curriculum (families and configurations) and the
teacher prompt. ``runtime`` holds machine-readable values for rules the other sections state in
prose (budgets, eligibility thresholds, the evaluation configuration). This module only reads
them; it holds no prompt text of its own.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

SPEC = json.loads((Path(__file__).parent / "resources" / "tasks.json").read_text(encoding="utf-8"))
RUNTIME = SPEC["runtime"]
TAGS: dict[str, dict] = dict(sorted(SPEC["tags"].items(), key=lambda kv: kv[1]["order"]))
TAG_ORDER = list(TAGS)
TASKS: dict[str, dict] = SPEC["tasks"]
CATEGORIES: list[str] = SPEC["taxonomy"]["categories"]
DOMAINS: dict[str, list[str]] = {d["name"]: d["categories"] for d in SPEC["taxonomy"]["domains"]}
MAIN_TASK: str = RUNTIME["main_task"]
NEXT_TASK: str = RUNTIME["next_item_task"]
RENDERINGS = ("tagged", "natural")
_IF = re.compile(r"\{\{#if (\w+)\}\}((?:(?!\{\{#if ).)*?)\{\{/if\}\}", re.S)


def join_and(items: list[str]) -> str:
    """'a', 'a and b', 'a, b and c'."""
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + " and " + items[-1]


def plural(unit: str) -> str:
    """Plural of a unit name for the clause library's '{unit}s' (category -> categories)."""
    last = unit.split()[-1]
    if last.endswith("y") and last[-2:-1] not in "aeiou":
        return unit[:-1] + "ies"
    return unit + "s"


# --- configurations -----------------------------------------------------------------------------


def parse_count(count: str | None) -> tuple[str | None, int | None]:
    """'cap:10' -> ('cap', 10); 'open' -> ('open', None); None -> (None, None)."""
    if not count:
        return None, None
    kind, _, value = count.partition(":")
    return kind, int(value) if value else None


def configurations() -> list[dict]:
    """Curriculum configurations, each joined with its family's task."""
    return [{**c, "task": TASKS[c["family"]]} for c in SPEC["curriculum"]["configurations"]]


def configuration(family: str, answer_format: str, citation_mode: str, count: str | None) -> dict:
    """The curriculum configuration with these settings."""
    for c in configurations():
        if (c["family"], c["answer_format"], c["citation_mode"], c["count"]) == (
            family,
            answer_format,
            citation_mode,
            count,
        ):
            return c
    raise KeyError(f"no configuration {family}/{answer_format}/{citation_mode}/{count}")


def evaluation_configuration(family: str) -> dict:
    """The configuration evaluation cases use (runtime.evaluation): JSON answers without
    citations and the family's first count option, unless overridden for the family."""
    rule = RUNTIME["evaluation"]
    chosen = {"answer_format": rule["answer_format"], "citation_mode": rule["citation_mode"]}
    chosen.update(rule.get("overrides", {}).get(family, {}))
    first = next(f for f in SPEC["curriculum"]["families"] if f["id"] == family)["count_options"][0]
    return configuration(family, chosen["answer_format"], chosen["citation_mode"], first)


def interfaces() -> list[dict]:
    """Every configuration in each of its renderings, with contiguous IDs T001, T002, ..."""
    rows = []
    for c in configurations():
        for rendering in c["renderings"]:
            rows.append(
                {"interface_id": f"T{len(rows) + 1:03d}", "configuration_id": c["id"], "rendering": rendering, **c}
            )
    return rows


# --- clauses ---------------------------------------------------------------------------------------


def example_value(schema: dict, key: str, citations: bool):
    """A compact example of a JSON value from its schema (citation fields omitted when disabled)."""
    kind = schema.get("type")
    if kind == "object":
        return {
            k: example_value(v, k, citations)
            for k, v in schema.get("properties", {}).items()
            if citations or not v.get("x-citation")
        }
    if kind == "array":
        if schema.get("x-citation"):
            return ["E1", "E2"]
        item = key[:-1] if key.endswith("s") and not key.endswith("ss") else key
        return [example_value(schema["items"], item, citations)]
    if "enum" in schema:
        return "|".join(str(v) for v in schema["enum"])
    if schema.get("x-enum") == "taxonomy.categories":
        return "<exact category name>"
    if schema.get("x-enum") == "taxonomy.domains[].name":
        return "<exact domain name>"
    if kind in ("integer", "number"):
        low, high = schema.get("minimum"), schema.get("maximum")
        return f"<number between {low} and {high}>" if low is not None and high is not None else (low or 0)
    if kind == "boolean":
        return True
    if schema.get("pattern") == "^@":
        return "<@handle>"
    return f"<{key}>"


def json_shape(task: dict, citation_mode: str) -> str:
    """The task's JSON example as one line."""
    return json.dumps(example_value(task["output_schema"], "", citation_mode != "disabled"), ensure_ascii=False)


def list_pattern(task: dict, citation_mode: str) -> str:
    """The task's list pattern, without the citation part when citations are disabled."""
    pattern = task["list_pattern"]
    return re.sub(r"\s*\[<[^>]*>\]$", "", pattern) if citation_mode == "disabled" else pattern


def count_clause(task: dict, count: str | None) -> str:
    """The clause library's sentence for a count option ("" without one)."""
    kind, k = parse_count(count)
    if kind is None:
        return ""
    text = SPEC["conventions"]["clause_library"]["count"][kind]
    unit = task["answer_unit"]
    return text.replace("{unit}s", plural(unit)).replace("{unit}", unit).replace("{k}", str(k))


def citation_clause(task: dict, citation_mode: str, answer_format: str) -> str:
    """The clause library's sentence for a citation mode and answer format."""
    texts = SPEC["conventions"]["clause_library"]["citation"][citation_mode]
    text = texts.get(answer_format, texts.get("any", ""))
    return text.replace("{unit}", task["answer_unit"])


def format_clause(task: dict, answer_format: str, citation_mode: str) -> str:
    """The clause library's sentence for an answer format, with the task's shape, pattern or rule."""
    text = SPEC["conventions"]["clause_library"]["format"][answer_format]
    if answer_format == "json":
        return text.replace("{json_shape}", json_shape(task, citation_mode))
    if answer_format == "list":
        return text.replace("{list_pattern}", list_pattern(task, citation_mode))
    return text.replace("{prose_rule}", task.get("prose_rule", "")).strip()


def count_text(task: dict, count: str | None) -> str:
    """The count clause, or "none stated"."""
    return count_clause(task, count) or "none stated"


# --- filling instructions ------------------------------------------------------------------------


def reference(tag: str, rendering: str) -> str:
    """How an instruction refers to a block in a rendering."""
    return TAGS[tag]["reference_tagged" if rendering == "tagged" else "reference_natural"]


def fill(text: str, configuration: dict, rendering: str, present: list[str], platforms: list[str]) -> str:
    """Resolve the placeholders of an instruction for one configuration, rendering and evidence view."""
    task = configuration["task"]
    multi = len(platforms) >= 2
    while True:
        new = _IF.sub(
            lambda m: m.group(2) if (m.group(1) == "multi_platform" and multi) or m.group(1) in present else "", text
        )
        if new == text:
            break
        text = new
    _, k = parse_count(configuration["count"])
    taxonomy = SPEC["taxonomy"]["prompt_rendering"]
    values = {
        "{{taxonomy}}": f"the <{taxonomy['tag']}> list"
        if rendering == "tagged"
        else f'the "{taxonomy["natural_heading"]}" list',
        "{{platform_list}}": join_and([f"Platform {p}" for p in platforms]),
        "{{k}}": str(k) if k is not None else "",
        "{{count_clause}}": count_clause(task, configuration["count"]),
        "{{citation_clause}}": citation_clause(task, configuration["citation_mode"], configuration["answer_format"]),
        "{{format_clause}}": format_clause(task, configuration["answer_format"], configuration["citation_mode"]),
    }
    text = re.sub(r"\{\{ref:(\w+)\}\}", lambda m: reference(m.group(1), rendering), text)
    for marker, value in values.items():
        text = text.replace(marker, value)
    return re.sub(r"[ \t]+", " ", re.sub(r" +([.,;:])", r"\1", text)).strip()


# --- prompt assembly -------------------------------------------------------------------------------


def taxonomy_list(rendering: str) -> str:
    """The taxonomy as shown in prompts: one line per domain, categories separated."""
    layout = SPEC["taxonomy"]["prompt_rendering"]
    separator = layout["separator"]
    lines = "\n".join(f"{domain}: {separator.join(categories)}" for domain, categories in DOMAINS.items())
    if rendering == "tagged":
        return f"<{layout['tag']}>\n{lines}\n</{layout['tag']}>"
    return f"{layout['natural_heading']}\n{lines}"


def _quoted(text: str) -> str:
    """The text a spec rule quotes in single quotes."""
    return text.split("'", 1)[1].rsplit("'", 1)[0]


def evidence_blocks(blocks: dict[str, list[str]], rendering: str, platforms: list[str]) -> str:
    """Evidence blocks in tag order, each opening with its description line (plus the platform note
    on the activity block when activity spans several platforms), then its records."""
    parts = []
    for tag in TAG_ORDER:
        if not blocks.get(tag):
            continue
        description = TAGS[tag]["description"]
        if tag == TAG_ORDER[0] and len(platforms) >= 2:
            description += _quoted(SPEC["evidence_guide"]["multi_platform_suffix"])
        body = "\n".join([description, *blocks[tag]])
        parts.append(
            f"<{tag}>\n{body}\n</{tag}>" if rendering == "tagged" else f"{TAGS[tag]['natural_heading']}\n{body}"
        )
    return "\n\n".join(parts)


def closing_line() -> str:
    """The closing line of every prompt (rendering.prompt_layout)."""
    return _quoted(next(p for p in SPEC["rendering"]["prompt_layout"] if p.startswith("closing line")))


def assemble(instruction: str, task: dict, blocks: dict[str, list[str]], rendering: str, platforms: list[str]) -> str:
    """Prompt layout (rendering.prompt_layout): instruction, taxonomy (when used), evidence blocks,
    closing line."""
    parts = [instruction]
    if task["uses_taxonomy"]:
        parts.append(taxonomy_list(rendering))
    parts += [evidence_blocks(blocks, rendering, platforms), closing_line()]
    return "\n\n".join(parts)
