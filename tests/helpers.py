# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Small evidence records and cases for unit tests."""

import datetime as dt

from biollm import data
from biollm.spec import MAIN_TASK

START = dt.datetime(2026, 4, 1, 12, tzinfo=dt.timezone.utc)
TOPICS = [["nfl", "football"], ["pasta", "cooking"], ["garden", "plants"], ["cats", "pets"], ["travel", "italy"]]


def activity(n: int = 25, start: dt.datetime = START, **fields) -> list[dict]:
    """``n`` positive records, one per day, newest last."""
    return [
        {"block": "activity", "time": start + dt.timedelta(days=i), "id": i, "verb": "liked", "item": "video",
         "topics": TOPICS[i % len(TOPICS)], **fields}
        for i in range(n)
    ]


def negative(n: int, signal: str, start: dt.datetime = START, verb: str | None = None, **fields) -> list[dict]:
    verb = verb or ("not interested" if signal == "explicit" else "skipped")
    return [
        {"block": "negative", "signal": signal, "time": start + dt.timedelta(days=i, hours=1), "id": 500 + i,
         "verb": verb, "item": "post", "topics": [f"{signal}{i}"], **fields}
        for i in range(n)
    ]


def evidence(records: list[dict] | None = None, source: str = "gistbench", user: int = 1, gender: str = "", snapshot=None):
    return data.user_evidence(source, user, activity() if records is None else records, gender, snapshot)


def case(task: str = MAIN_TASK, records: list[dict] | None = None, source: str = "gistbench", **extra) -> dict:
    return data.make_case(f"{data.PREFIX[source]}1_{task}", task, evidence(records, source), **extra)
