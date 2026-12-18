# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Small evidence records, cases, PersonaMem-v3 items and scripted role replies for unit tests."""

import datetime as dt
import json
import re
from pathlib import Path
from unittest import mock

from biollm import data, judges
from biollm.cli import main
from biollm.files import read_jsonl, write_json, write_jsonl
from biollm.llm import Model
from biollm.spec import MAIN_TASK

START = dt.datetime(2026, 4, 1, 12, tzinfo=dt.timezone.utc)
TOPICS = [["nfl", "football"], ["pasta", "cooking"], ["garden", "plants"], ["cats", "pets"], ["travel", "italy"]]
# A model definition for tests that replace ``complete``; it is never run.
MODEL = Model(name="m", provider="command", command=["true"])
# Marks PersonaMem-v3 fields that must never reach a prompt.
MARKER = "ANSWER_ANNOTATION"


def activity(n: int = 25, start: dt.datetime = START, **fields) -> list[dict]:
    """``n`` positive records, one per day, newest last."""
    return [
        {
            "block": "activity",
            "time": start + dt.timedelta(days=i),
            "id": i,
            "verb": "liked",
            "item": "video",
            "topics": TOPICS[i % len(TOPICS)],
            **fields,
        }
        for i in range(n)
    ]


def negative(n: int, signal: str, start: dt.datetime = START, verb: str | None = None, **fields) -> list[dict]:
    """``n`` negative records with one ``signal`` (explicit or passive), one per day."""
    verb = verb or ("not interested" if signal == "explicit" else "skipped")
    return [
        {
            "block": "negative",
            "signal": signal,
            "time": start + dt.timedelta(days=i, hours=1),
            "id": 500 + i,
            "verb": verb,
            "item": "post",
            "topics": [f"{signal}{i}"],
            **fields,
        }
        for i in range(n)
    ]


def evidence(
    records: list[dict] | None = None, source: str = "gistbench", user: int = 1, gender: str = "", snapshot=None
):
    """One user's evidence (25 activity records by default)."""
    return data.user_evidence(source, user, activity() if records is None else records, gender, snapshot)


def case(task: str = MAIN_TASK, records: list[dict] | None = None, source: str = "gistbench", **extra) -> dict:
    """An evaluation case for one user."""
    return data.make_case(f"{data.PREFIX[source]}1_{task}", task, evidence(records, source), **extra)


def case_with(task: str, records: list[dict], source: str = "personamem", **extra) -> dict:
    """A case with the given records, overriding case fields (answer format, count, ...) with ``extra``."""
    made = data.make_case(f"{data.PREFIX[source]}1_{task}", task, evidence(records, source))
    return {**made, **extra}


def persona_item(action, kind="explicit_positive", *, app="Instagram", tags=("#Cats",), hours=0, handle="", **extra):
    """One PersonaMem-v3 item; fields that must stay out of prompts hold ``MARKER``."""
    return {
        "source_object_id": 1000 + hours,
        "source_interaction_type": kind,
        "source_timestamp": 1775184701 - 3600 * hours,
        "source_hashtags": list(tags),
        "interaction_format": {"app": app, "action": action, "user_message": extra.pop("message", MARKER)},
        "relationship": extra.pop("relationship", "public"),
        "content_type": "short_video",
        "content": {
            "title": "Cat nap",
            "overall_description": "A cat sleeps.",
            "metadata": {"creator_handle": handle, "annotations": MARKER},
        },
        "event_location": {"city": "Austin", "region": "TX", "country": "USA", "coordinates": MARKER},
        "preferences": MARKER,
        "_feed_react_meta": MARKER,
        **extra,
    }


def write_persona(folder: Path, apps: dict[str, list[dict]], profile: dict | None = None) -> None:
    """A downloaded PersonaMem-v3 persona folder."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "profile.json").write_text(json.dumps(profile or {"gender": "cisgender female, heterosexual"}))
    for app in ("instagram", "facebook", "threads"):
        (folder / f"{app}.json").write_text(json.dumps(apps.get(app, [])))


def judge_by_text():
    """A judge that matches candidate and reference rows with the same text, ignoring case and the
    checked ``count`` and ``found`` values; the chair accepts every disputed match."""

    def key(text: str) -> str:
        return re.sub(r"\b(count|found)=\S+", "", text).casefold().strip(" |")

    def reply(model, prompt):
        if '{"accept"' in prompt:
            return json.dumps({"accept": re.findall(r"^(D\d+):", prompt, re.M)})
        candidates = dict(re.findall(r"^(C\d+): (.*)$", prompt.split("Reference claims:")[0], re.M))
        refs = dict(re.findall(r"^(R\d+): (.*)$", prompt.split("Reference claims:")[1], re.M))
        edges = [
            {"candidate": c, "reference": r, "relation": "right"}
            for c, text in candidates.items()
            for r, ref in refs.items()
            if key(text) == key(ref)
        ]
        return json.dumps({"edges": edges})

    return reply


def run_judge(root: Path, cases: list[dict], answers: dict[str, str], refs: dict[str, list[str]]) -> list[dict]:
    """Run ``biollm judge`` on the given answers and reference claims with ``judge_by_text``."""
    write_jsonl(root / "cases.jsonl", cases)
    write_jsonl(
        root / "answers.jsonl",
        [{"id": f"m:{c['id']}", "case": c["id"], "model": "m", "response": answers[c["id"]]} for c in cases],
    )
    write_jsonl(
        root / "refs.jsonl",
        [
            {"id": c["id"], "claims": [{"id": f"R{i}", "text": t} for i, t in enumerate(refs[c["id"]], 1)]}
            for c in cases
        ],
    )
    write_json(
        root / "config.json",
        {
            "models": {"m": {"provider": "command", "command": ["true"]}},
            "roles": {"judges": ["m"], "chair": "m", "extractor": "m"},
        },
    )
    with mock.patch.object(judges, "complete", side_effect=judge_by_text()):
        main(
            [
                "judge",
                "--cases",
                str(root / "cases.jsonl"),
                "--answers",
                str(root / "answers.jsonl"),
                "--references",
                str(root / "refs.jsonl"),
                "--config",
                str(root / "config.json"),
                "--out",
                str(root / "judged.jsonl"),
            ]
        )
    return read_jsonl(root / "judged.jsonl")
