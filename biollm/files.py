# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""JSON and JSONL helpers."""

from __future__ import annotations

import json
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any


def read_json(path: Path | str) -> Any:
    """A JSON file's value; stops with a message when the file is missing or invalid."""
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"missing input file: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise SystemExit(f"{path}: invalid JSON at line {error.lineno}") from None


def write_json(path: Path | str, value: Any) -> None:
    """Write a value as indented JSON, creating parent folders."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def read_jsonl(path: Path | str) -> list[dict]:
    """Rows of a JSONL file.

    A last line without a newline that does not parse is the trace of an interrupted write: it
    is skipped with a warning. Any other line that does not parse, including a complete
    (newline-terminated) last line, stops with an error.
    """
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"missing input file: {path}")
    text = path.read_text(encoding="utf-8")
    lines = text.split("\n")
    rows = []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if i == len(lines) - 1:
                print(f"warning: {path}: skipped an incomplete last line from an interrupted write", file=sys.stderr)
                continue
            raise SystemExit(f"{path}: invalid JSON on line {i + 1}") from None
    return rows


def write_jsonl(path: Path | str, rows: Iterable[dict]) -> None:
    """Write rows as JSON lines, creating parent folders."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
