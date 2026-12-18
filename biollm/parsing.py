# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Parse model replies: JSON repair, scored units of JSON and list answers, and unit checks."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterator
from typing import Any

from .spec import CATEGORIES, DOMAINS, TAGS, parse_count

_FENCE = re.compile(r"```[a-zA-Z]*\s*(.*?)```", re.S)
_CLOSER = re.compile(r"\s*[\]}]")
_DECODER = json.JSONDecoder()


def _quoted(text: str) -> Iterator[tuple[int, str, bool]]:
    """Yield ``(index, char, inside_a_string)``; quotes and escaped characters count as inside."""
    in_string = escaped = False
    for i, ch in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            yield i, ch, True
        elif ch == '"':
            in_string = True
            yield i, ch, True
        else:
            yield i, ch, False


def _drop_trailing_commas(text: str) -> str:
    """Blank trailing commas without shifting string offsets."""
    return "".join(
        " " if not quoted and ch == "," and _CLOSER.match(text, i + 1) else ch for i, ch, quoted in _quoted(text)
    )


def _close(text: str) -> str:
    """Close any open brackets of a value cut off before its end.

    A complete final element (for example a closed string) is kept when only closing brackets
    are missing; a truncated final element (an unclosed string, a key without a value) is dropped.
    """
    stack, last_complete = [], 0
    for i, ch, quoted in _quoted(text):
        if quoted:
            continue
        if ch in "[{":
            stack.append("]" if ch == "[" else "}")
        elif ch in "]}" and stack:
            stack.pop()
            last_complete = i + 1
        elif ch == ",":
            last_complete = i
    if not stack:
        return text
    closed = text.rstrip().rstrip(",") + "".join(reversed(stack))
    try:
        json.loads(closed)
        return closed
    except json.JSONDecodeError:
        pass
    head = text[:last_complete].rstrip().rstrip(",")
    depth = []
    for _, ch, quoted in _quoted(head):
        if not quoted and ch in "[{":
            depth.append("]" if ch == "[" else "}")
        elif not quoted and ch in "]}" and depth:
            depth.pop()
    return head + "".join(reversed(depth))


_JSONISH = re.compile(r'[\[{]\s*([\[{"\d-]|[\]}])')


def _span_end(text: str, start: int) -> int:
    """Index just past the bracket closing the one at ``start``, or the text length if it never closes."""
    depth = 0
    for i, ch, quoted in _quoted(text[start:]):
        if quoted:
            continue
        depth += ch in "[{"
        depth -= ch in "]}"
        if depth == 0:
            return start + i + 1
    return len(text)


def extract_json(text: str, key: str | None = None, accept: Callable[[Any], bool] | None = None) -> Any:
    """The first acceptable JSON array or object in ``text``.

    With ``key``, only an object holding that key is acceptable; with ``accept``, only values
    for which it returns True. Code fences are searched first, and values nested inside
    another JSON value are not considered separately. Trailing commas are removed, and a
    value cut off before its closing bracket is repaired by dropping the unfinished last
    element. With ``key``, a malformed object that starts with that key is an error.
    """
    return _extract_json(text, key, accept)[0]


def _extract_json(text: str, key: str | None, accept: Callable[[Any], bool] | None) -> tuple[Any, str, int]:
    """The selected value, its repaired JSON and its starting offset in the reply."""

    def ok(value):
        if key is not None and not (isinstance(value, dict) and key in value):
            return False
        return accept is None or accept(value)

    wrapper = re.compile(r'\{\s*"' + re.escape(key) + r'"\s*:') if key else None
    text = re.sub(r"<think>.*?</think>", lambda m: " " * len(m[0]), text or "", flags=re.S)
    for offset, candidate in [(m.start(1), m[1]) for m in _FENCE.finditer(text)] + [(0, text)]:
        first = min([i for i in (candidate.find("["), candidate.find("{")) if i >= 0], default=0)
        cleaned = candidate[:first] + _drop_trailing_commas(candidate[first:])
        malformed, skip_until = False, -1
        for start in (i for i, ch in enumerate(cleaned) if ch in "[{"):
            if start < skip_until:
                continue
            try:
                value, end = _DECODER.raw_decode(cleaned, start)
            except json.JSONDecodeError:
                if not _JSONISH.match(cleaned, start):
                    continue
                end = _span_end(cleaned, start)
                if end == len(cleaned):
                    try:
                        repaired = _drop_trailing_commas(_close(cleaned[start:]))
                        value, stop = _DECODER.raw_decode(repaired)
                        if ok(value):
                            return value, repaired[:stop], offset + start
                    except json.JSONDecodeError:
                        pass
                malformed |= bool(wrapper and wrapper.match(cleaned, start))
                skip_until = end
                continue
            if ok(value):
                return value, cleaned[start:end], offset + start
            skip_until = end
        if malformed:
            raise ValueError(f"malformed JSON object with '{key}'")
    raise ValueError(f"no JSON {'object with ' + repr(key) if key else 'value'} found")


# --- scored units ---------------------------------------------------------------------------------
# A task declares its scored fields as paths into its output schema ("interests[].interest",
# "items[].category", "caption"). JSON answers are read along those paths; list answers by the
# position of the field in the task's list pattern. Each unit keeps the fields of the objects it
# sits in (``context``) and the record IDs it cites (``records``).


def field_path(field: str) -> list[str]:
    """The parts of a scored-field path: "items[].category" -> ["items", "[]", "category"]."""
    return [part for part in re.split(r"\.|(\[\])", field) if part]


def _plain(value: Any) -> bool:
    """Whether a value is a scalar or a list of scalars (kept as unit context)."""
    return isinstance(value, (str, int, float, bool)) or (
        isinstance(value, list) and all(isinstance(v, (str, int, float, bool)) for v in value)
    )


def _walk(value: Any, parts: list[str], context: dict) -> Iterator[tuple[Any, dict]]:
    """Values at a scored-field path, each with the scalar and list fields of the objects it sits in."""
    if not parts:
        yield value, context
        return
    head, rest = parts[0], parts[1:]
    if head == "[]":
        if isinstance(value, list):
            for item in value:
                yield from _walk(item, rest, context)
        return
    if isinstance(value, dict) and head in value:
        fields = {k: v for k, v in value.items() if k != head and _plain(v)}
        yield from _walk(value[head], rest, {**context, **fields})


def _schema_at(schema: dict, parts: list[str]) -> list[dict]:
    """Schemas along a path, outermost first."""
    chain = [schema]
    for part in parts:
        node = chain[-1]
        node = node.get("items", {}) if part == "[]" else node.get("properties", {}).get(part, {})
        chain.append(node)
    return chain


def _deepest(task: dict) -> list[str]:
    """The task's scored fields at the greatest list depth."""
    depth = max(field_path(f).count("[]") for f in task["scored_fields"])
    return [f for f in task["scored_fields"] if field_path(f).count("[]") == depth]


def structured_field(task: dict) -> str:
    """The scored field whose rows are the units of a structured task (the first of the deepest)."""
    return _deepest(task)[0]


def field_schemas(task: dict, field: str) -> dict[str, dict]:
    """Schemas of the fields a unit at ``field`` carries: the properties of every object on its
    path (outermost first), the scored field last."""
    found = {}
    for node in _schema_at(task["output_schema"], field_path(field))[:-1]:
        for name, prop in node.get("properties", {}).items():
            if prop.get("type") != "array" or prop.get("x-citation") or prop.get("items", {}).get("type") != "object":
                found[name] = prop
    return found


def citation_keys(task: dict) -> set[str]:
    """Names of the schema properties that hold record citations (``x-citation``)."""
    keys = set()

    def visit(node):
        if isinstance(node, dict):
            for name, prop in node.get("properties", {}).items():
                if isinstance(prop, dict) and prop.get("x-citation"):
                    keys.add(name)
                visit(prop)
            visit(node.get("items"))

    visit(task["output_schema"])
    return keys


def row_fields(task: dict, field: str) -> list[str]:
    """Key and value fields of a structured row, in schema order (no lists, no citations)."""
    return [name for name, prop in field_schemas(task, field).items() if prop.get("type") != "array"]


def _row_text(names: list[str], fields: dict) -> str:
    """A structured row as text: "handle=@a | topic=dogs | count=3"."""

    def show(v):
        return json.dumps(v) if isinstance(v, bool) else str(v)

    return " | ".join(f"{k}={show(fields[k])}" for k in names if k in fields)


def json_units(task: dict, text: str, structured: bool = False) -> list[dict] | None:
    """Scored units of a JSON answer, with their offsets; None when no JSON object holding a scored
    field is found. With ``structured``, each row at the deepest scored field is one unit whose text
    lists the row's fields ("handle=@a | topic=dogs | count=3")."""
    roots = {field_path(f)[0] for f in task["scored_fields"]}
    cites = citation_keys(task)

    def accept(value):
        return isinstance(value, dict) and bool(roots & set(value))

    try:
        value, payload, offset = _extract_json(text, None, accept)
    except ValueError:
        return None
    spans = []

    def mark(match):
        # Replace nonempty string values (not keys) with their indices so the same traversal
        # selects offsets for the scored fields only.
        if re.match(r"\s*:", payload[match.end() :]) or not json.loads(match[0]).strip():
            return match[0]
        spans.append((offset + match.start() + 1, offset + match.end() - 1))
        return json.dumps(str(len(spans) - 1))

    tagged = json.loads(re.sub(r'"(?:[^"\\]|\\.)*"', mark, payload))
    units = []
    for field in _deepest(task) if structured else task["scored_fields"]:
        parts = field_path(field)
        found = list(_walk(value, parts, {}))
        marked = list(_walk(tagged, parts, {}))
        for (item, context), (index, _) in zip(found, marked, strict=True):
            span = spans[int(index)] if isinstance(index, str) and index.isdigit() else None
            records = next((context[k] for k in cites if isinstance(context.get(k), list)), [])
            if structured and isinstance(item, (str, int, float, bool)):
                fields = {**context, parts[-1]: item}
                text = _row_text(row_fields(task, field), fields)
                units.append({"text": text, "field": field, "context": fields, "span": span, "records": records})
            elif isinstance(item, str) and item.strip():
                units.append(
                    {"text": item.strip(), "field": field, "context": context, "span": span, "records": records}
                )
    return units


def _pattern(task: dict) -> tuple[list[str], list[str]]:
    """Placeholders and separators of a list pattern, without the bullet and the citation part."""
    body = re.sub(r"\s*\[<[^>]*>\]$", "", task["list_pattern"]).removeprefix("- ")
    placeholders = re.findall(r"<[^>]*>", body)
    separators = re.split(r"<[^>]*>", body)[1:-1]
    return placeholders, separators


def _position(task: dict, field: str) -> int:
    """Position of a scored field in the list pattern: its depth below the outermost item for
    nested fields, else its order among the item's non-citation properties."""
    parts = field_path(field)
    depth = parts.count("[]")
    if depth > 1:
        return depth - 1
    item = _schema_at(task["output_schema"], parts)[-2]
    names = [k for k, v in item.get("properties", {}).items() if not v.get("x-citation")]
    return names.index(parts[-1]) if parts[-1] in names else 0


def _typed(value: str, prop: dict):
    """A list-answer field converted to its schema type; the text itself when it does not convert."""
    value = value.strip()
    if prop.get("type") == "integer" and re.fullmatch(r"-?\d+", value):
        return int(value)
    if prop.get("type") == "boolean" and value.lower() in ("yes", "no", "true", "false"):
        return value.lower() in ("yes", "true")
    return value


def _structured_line(task: dict, fields: list[str]) -> list[dict]:
    """Rows of one list line of a structured task: ``key | key | value`` lines map to the row's
    fields in order; ``topic | A=0 | B=3`` lines give one row per ``letter=count`` cell."""
    field = structured_field(task)
    schemas = field_schemas(task, field)
    names = row_fields(task, field)
    cells = [re.fullmatch(r"([A-Za-z])\s*=\s*(.*)", f) for f in fields[1:]]
    if cells and all(cells):
        key, value = names[0], names[-1]
        middle = names[1:-1]
        return (
            [
                {
                    names[0]: fields[0],
                    **({middle[0]: m.group(1).upper()} if middle else {}),
                    value: _typed(m.group(2), schemas.get(value, {})),
                }
                for m in cells
            ]
            if key
            else []
        )
    if len(fields) != len(names):
        return []
    return [{name: _typed(text, schemas.get(name, {})) for name, text in zip(names, fields, strict=True)}]


def list_units(task: dict, text: str, structured: bool = False) -> list[dict] | None:
    """Scored units of a list answer; None when no line follows the pattern. With ``structured``,
    each row (each cell of a matrix line) is one unit holding its fields."""
    if not task.get("list_pattern"):
        return None
    placeholders, separators = _pattern(task)
    levels = placeholders[0].strip("<>").split("|") if "|" in placeholders[0] else None
    units, matched = [], False
    position = 0
    for line in text.splitlines():
        start = position
        position += len(line) + 1
        found = re.match(r"\s*[-*•]\s+(.*?)\s*(\[[\w,\s]*\])?\s*$", line)
        if not found:
            continue
        records = re.findall(r"[A-Z]\d+", found.group(2) or "")
        span = (start + found.start(1), start + found.end(1))
        if structured:
            rows = _structured_line(task, [f.strip() for f in found.group(1).split("|")])
            if rows:
                matched = True
            field = structured_field(task)
            names = row_fields(task, field)
            units += [
                {"text": _row_text(names, row), "field": field, "context": row, "span": span, "records": records}
                for row in rows
            ]
            continue
        fields, rest = [], found.group(1)
        for separator in separators:
            head, sep, rest = rest.partition(separator)
            fields.append(head)
            if not sep:
                rest = None
                break
        if rest is not None:
            fields.append(rest)
        if len(fields) != len(placeholders):
            continue
        matched = True
        if levels:
            level = fields[0].strip().lower()
            field = next((f for f in task["scored_fields"] if field_path(f)[-1] == level), None)
            if field is None:
                continue
            value = fields[1]
            context = {field_path(field)[-1]: value.strip()}
            props = field_schemas(task, field)
            for placeholder, text_value in zip(placeholders[2:], fields[2:], strict=False):
                inner = placeholder.strip("<>")
                name = next((n for n, prop in props.items() if "|".join(map(str, prop.get("enum", []))) == inner), None)
                name = name or next((n for n in props if n in inner), None)
                if name:
                    context[name] = text_value.strip()
        else:
            field = task["scored_fields"][0]
            value = fields[_position(task, field)]
            parts = field_path(field)
            if parts.count("[]") > 1:
                context = {parts[0].rstrip("s"): fields[0]}
            else:
                item = _schema_at(task["output_schema"], parts)[-2]
                names = [k for k, v in item.get("properties", {}).items() if not v.get("x-citation")]
                context = dict(zip(names, (f.strip() for f in fields), strict=False))
        for name, prop in field_schemas(task, field).items():
            if name in context and prop.get("type") == "array":
                context[name] = [v.strip() for v in re.split(r";|,", context[name]) if v.strip()]
            elif name in context:
                context[name] = _typed(str(context[name]), prop)
        value = value.strip()
        if value and value != "-":
            offset = start + found.start(1) + found.group(1).find(value)
            units.append(
                {
                    "text": value,
                    "field": field,
                    "context": context,
                    "span": (offset, offset + len(value)),
                    "records": records,
                }
            )
    return units if matched else None


def scored_units(task: dict, answer_format: str, text: str, structured: bool = False) -> list[dict] | None:
    """Units at the task's scored fields: values of a JSON answer, or the scored position of each
    line of a list answer (rows for ``structured`` tasks). None for prose answers and answers
    that do not follow the format; those are split into claims by the extractor."""
    if answer_format == "json":
        return json_units(task, text, structured)
    if answer_format == "list":
        return list_units(task, text, structured)
    return None


def unit_checks(
    task: dict, count: str | None, units: list[dict], evidence: dict | None = None, structured: bool = False
) -> list[bool]:
    """Whether each unit can be credited (conventions.scored_units and the task's validated fields).

    - Domain and category values must be taxonomy names; a category must be paired with a domain
      that contains it, and a unit under a domain that is not a taxonomy name is unmatched.
    - Units beyond a stated cap are unmatched (``cap``, ``per_domain``, ``per_level``, and
      ``creators``, which counts distinct handles).
    - Structured rows need integer counts at or above the schema minimum, enum values from the
      schema, boolean flags, no repeated key, and (for matrices) one cell per platform shown.
    - With ``evidence`` (record IDs by block, ``did`` values shown, platforms shown, whether
      citations are required), cited record IDs must exist and, when citations are required, every
      unit cites at least one; a check cites only its compared block and cites nothing when nothing
      was found; feedback values must be ``did`` values shown.
    """
    enums = {"taxonomy.categories": set(CATEGORIES), "taxonomy.domains[].name": set(DOMAINS)}
    ids = set().union(*(evidence or {}).get("ids", {}).values()) if evidence else set()
    ok = []
    seen_keys = set()
    rows: dict[str, set] = {}
    for unit in units:
        schemas = field_schemas(task, unit["field"])
        leaf = _schema_at(task["output_schema"], field_path(unit["field"]))[-1]
        context = unit["context"]
        valid = True
        if not structured and leaf.get("x-enum") in enums and unit["text"] not in enums[leaf["x-enum"]]:
            valid = False
        domain = None
        for name, prop in schemas.items():
            if (
                prop.get("x-enum") == "taxonomy.domains[].name"
                and name in context
                and name != field_path(unit["field"])[-1]
            ):
                domain = context[name]
                valid = valid and domain in DOMAINS
        if valid and domain is not None and leaf.get("x-enum") == "taxonomy.categories":
            valid = unit["text"] in DOMAINS[domain]
        if structured:
            for name, prop in schemas.items():
                if name not in context or prop.get("type") == "array":
                    continue
                value = context[name]
                if prop.get("type") == "integer":
                    valid = (
                        valid
                        and isinstance(value, int)
                        and not isinstance(value, bool)
                        and value >= prop.get("minimum", 0)
                    )
                elif prop.get("type") == "boolean":
                    valid = valid and isinstance(value, bool)
                if "enum" in prop:
                    valid = valid and value in prop["enum"]
            key = tuple((n, str(context.get(n)).casefold()) for n, p in schemas.items() if p.get("type") == "string")
            if key in seen_keys:
                valid = False
            seen_keys.add(key)
            if "platform" in schemas and evidence is not None:
                topic = str(context.get(row_fields(task, unit["field"])[0], "")).casefold()
                rows.setdefault(topic, set()).add(context.get("platform"))
        if evidence is not None:
            records = unit.get("records") or []
            if any(r not in ids for r in records):
                valid = False
            if (
                evidence.get("citations_required")
                and not records
                and not ("found" in context and context["found"] is False)
            ):
                valid = False
            if "found" in context and "block" in context:
                prefix = TAGS.get(str(context["block"]), {}).get("record_prefix")
                if context["found"] is False and records:
                    valid = False
                if records and prefix and any(not r.startswith(prefix) for r in records):
                    valid = False
            feedback = context.get("feedback")
            if isinstance(feedback, list) and any(f not in evidence.get("did", set()) for f in feedback):
                valid = False
        ok.append(valid)
    if structured and evidence is not None and rows:
        shown = set(evidence.get("platforms", []))
        incomplete = {topic for topic, cells in rows.items() if cells != shown}
        first = row_fields(task, units[0]["field"])[0] if units else None
        ok = [
            v and str(u["context"].get(first, "")).casefold() not in incomplete for v, u in zip(ok, units, strict=True)
        ]
    kind, k = parse_count(count)
    if kind in ("cap", "exactly_one") and k is not None:
        ok = [v and i < k for i, v in enumerate(ok)]
    elif kind in ("per_domain", "per_level", "creators") and k is not None:
        seen: dict = {}
        groups: dict = {}
        for i, unit in enumerate(units):
            if kind == "per_level":
                key = unit["field"]
            elif kind == "per_domain":
                key = unit["context"].get("domain")
            else:
                key = unit["context"].get("handle")
            if kind == "creators":
                groups.setdefault(key, len(groups))
                ok[i] = ok[i] and groups[key] < k
            else:
                seen[key] = seen.get(key, 0) + 1
                ok[i] = ok[i] and seen[key] <= k
    return ok
