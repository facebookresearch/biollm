# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Metrics and bootstrap intervals.

Claim sets are scored under three credit rules: strict credits ``right`` edges, narrower
credit also admits ``too_specific`` predictions and broader credit also admits
``too_broad`` ones. Each rule takes its own maximum one-to-one assignment. Every prediction
counts in the precision denominator; repeated labels, and predictions equivalent to the same
reference claim, share one match.
"""

from __future__ import annotations

import collections
import math
import random
import re
import statistics
import unicodedata
from collections.abc import Iterable, Sequence
from typing import Any

RULES = ("strict", "narrower", "broader")
CREDITED = {"strict": {"right"}, "narrower": {"right", "too_specific"}, "broader": {"right", "too_broad"}}


def bootstrap(
    values: Sequence[float], resamples: int = 10_000, seed: int = 0, strata: Sequence[Any] | None = None
) -> dict:
    """Mean with a 95% percentile bootstrap interval; ``strata`` resamples within groups.

    With strata, each draw is the equal-weight mean of the per-stratum means.
    """
    if not values:
        return {"mean": 0.0, "lower": 0.0, "upper": 0.0, "n": 0}
    rng = random.Random(seed)
    groups = collections.defaultdict(list)
    for value, stratum in zip(values, strata or [None] * len(values), strict=True):
        groups[stratum].append(value)
    groups = list(groups.values())

    def mean(sample_groups):
        return statistics.fmean(statistics.fmean(g) for g in sample_groups)

    draws = sorted(mean([rng.choices(g, k=len(g)) for g in groups]) for _ in range(resamples))

    def pct(q):
        i = q * (len(draws) - 1)
        lo, hi = math.floor(i), math.ceil(i)
        return draws[lo] + (draws[hi] - draws[lo]) * (i - lo)

    return {"mean": mean(groups), "lower": pct(0.025), "upper": pct(0.975), "n": len(values)}


def _normalize(label: str) -> str:
    """A label compared for repeats: Unicode-normalized, whitespace collapsed, case folded."""
    return " ".join(unicodedata.normalize("NFKC", str(label)).split()).casefold()


def maximum_matching(edges: Iterable[tuple[Any, Any]]) -> int:
    """Size of a maximum one-to-one assignment between predictions and references."""
    adjacency: dict[Any, list[Any]] = collections.defaultdict(list)
    for prediction, reference in edges:
        if reference not in adjacency[prediction]:
            adjacency[prediction].append(reference)
    owner: dict[Any, Any] = {}

    def augment(prediction, seen):
        for reference in adjacency[prediction]:
            if reference not in seen:
                seen.add(reference)
                if reference not in owner or augment(owner[reference], seen):
                    owner[reference] = prediction
                    return True
        return False

    return sum(augment(p, set()) for p in sorted(adjacency, key=str))


def _groups(edges: list[tuple[int, Any, str]]) -> dict[int, int]:
    """Union predictions that are ``right`` for the same reference into one group."""
    parent: dict[int, int] = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    first: dict[Any, int] = {}
    for prediction, reference, relation in edges:
        find(prediction)
        if relation == "right":
            if reference in first:
                a, b = find(first[reference]), find(prediction)
                parent[max(a, b)] = min(a, b)
            else:
                first[reference] = prediction
    return {x: find(x) for x in parent}


def _prf(matches: int, predictions: int, references: int) -> dict:
    """Matches with precision, recall and F1."""
    p = matches / predictions if predictions else 0.0
    r = matches / references if references else 0.0
    return {"matches": matches, "precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}


def score_claims(claims: Sequence[str] | None, reference_count: int, edges: Sequence[Sequence[Any]]) -> dict:
    """Precision, recall and F1 under each rule; ``claims`` is None when extraction failed.

    Edges are ``(candidate position from 1, reference ID, relation)``.
    """
    if not claims or not reference_count:
        return {rule: _prf(0, len(claims or []), reference_count) for rule in RULES}
    first: dict[str, int] = {}
    canonical = {i: first.setdefault(_normalize(c), i) for i, c in enumerate(claims, 1)}
    edges = [(canonical[int(c)], r, rel) for c, r, rel in edges]
    group = _groups(edges)
    return {
        rule: _prf(
            maximum_matching((group[c], r) for c, r, rel in edges if rel in CREDITED[rule]),
            len(claims),
            reference_count,
        )
        for rule in RULES
    }


def judged_scores(row: dict) -> dict:
    """Scores of one judged row: ``score_claims``, or, for tasks scored per level (the row has
    ``claim_levels`` and ``reference_levels``), the average over levels of each level's scores.
    A level counts when it has candidate units or reference claims."""
    levels = row.get("claim_levels")
    if row.get("claims") is None or levels is None:
        return score_claims(row["claims"], row["reference_count"], row["edges"])
    references = row.get("reference_levels", {})
    per_level = []
    for level in sorted(set(levels) | set(references.values())):
        positions = [i for i, item in enumerate(levels, 1) if item == level]
        remap = {old: new for new, old in enumerate(positions, 1)}
        ids = {r for r, item in references.items() if item == level}
        edges = [(remap[int(c)], r, rel) for c, r, rel in row["edges"] if int(c) in remap and r in ids]
        per_level.append(score_claims([row["claims"][i - 1] for i in positions], len(ids), edges))
    if not per_level:
        return score_claims(row["claims"], row["reference_count"], row["edges"])
    return {
        rule: {key: statistics.fmean(level[rule][key] for level in per_level) for key in per_level[0][rule]}
        for rule in RULES
    }


def kendall_tau_b(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """Kendall's tau-b between two rankings of the same items; None when undefined (fewer than two
    items, or one ranking is all ties)."""
    concordant = discordant = ties_x = ties_y = 0
    n = len(xs)
    for i in range(n):
        for j in range(i + 1, n):
            dx, dy = xs[i] - xs[j], ys[i] - ys[j]
            if dx == 0 and dy == 0:
                continue
            if dx == 0:
                ties_x += 1
            elif dy == 0:
                ties_y += 1
            elif (dx > 0) == (dy > 0):
                concordant += 1
            else:
                discordant += 1
    denominator = math.sqrt((concordant + discordant + ties_x) * (concordant + discordant + ties_y))
    return (concordant - discordant) / denominator if denominator else None


def _strict_pairs(row: dict) -> list[tuple[int, str]]:
    """One-to-one strict matches (candidate position, reference ID), in edge order."""
    used_c, used_r, pairs = set(), set(), []
    for c, r, rel in sorted(row.get("edges") or [], key=lambda e: (int(e[0]), int(str(e[1])[1:]))):
        if rel == "right" and c not in used_c and r not in used_r:
            used_c.add(c)
            used_r.add(r)
            pairs.append((int(c), r))
    return pairs


def rank_agreement(row: dict) -> float | None:
    """Kendall tau-b between the answer's ranks and the reference order (reference claim IDs) over
    strictly matched units; None when fewer than two units match."""
    ranks = row.get("claim_ranks")
    if not ranks:
        return None
    pairs = [(ranks[c - 1], int(r[1:])) for c, r in _strict_pairs(row) if isinstance(ranks[c - 1], (int, float))]
    if len(pairs) < 2:
        return None
    return kendall_tau_b([p[0] for p in pairs], [p[1] for p in pairs])


def count_agreement(row: dict) -> tuple[int, int] | None:
    """(strictly matched cells whose count equals the reference count, matched cells with both
    counts known), for structured rows that carry counts."""
    texts = row.get("reference_texts")
    if not texts or not row.get("claims"):
        return None
    equal = known = 0
    for c, r in _strict_pairs(row):
        mine = re.search(r"\bcount=(\d+)", row["claims"][c - 1])
        theirs = re.search(r"\bcount\s*=\s*(\d+)", texts.get(r, ""))
        if mine and theirs:
            known += 1
            equal += mine.group(1) == theirs.group(1)
    return equal, known


def _ordered(rows: list[dict]) -> list[dict]:
    """Rows in a fixed order (by model, then case), so that bootstrap draws do not depend on the
    order in which rows were written."""
    return sorted(rows, key=lambda r: (str(r.get("model")), str(r.get("case", r.get("id")))))


def _cell(rows: list[dict], keys: tuple[str, ...], **fields) -> dict:
    """Mean and 95% interval (``<key>_lower``, ``<key>_upper``) of each metric in ``keys``."""
    cell = {**fields, "n": len(rows)}
    for key in keys:
        interval = bootstrap([r[key] for r in rows])
        cell[key] = interval["mean"]
        cell[f"{key}_lower"], cell[f"{key}_upper"] = interval["lower"], interval["upper"]
    return cell


def unique_rows(rows: list[dict]) -> list[dict]:
    """Reject input that scores the same model on the same case twice."""
    seen = set()
    for row in rows:
        key = (row["model"], row.get("case", row.get("id")))
        if key in seen:
            raise ValueError(f"{key[0]} is scored twice on {key[1]}")
        seen.add(key)
    return rows


def interest_table(rows: list[dict]) -> list[dict]:
    """Mean precision, recall and F1 per source, task, model and rule, with 95% intervals."""
    groups = collections.defaultdict(list)
    for row in _ordered(rows):
        for rule, values in judged_scores(row).items():
            groups[(row["source"], row["task"], row["model"], rule)].append(values)
    return [
        _cell(values, ("f1", "precision", "recall"), source=source, task=task, model=model, rule=rule)
        for (source, task, model, rule), values in sorted(groups.items())
    ]


def curriculum_table(rows: list[dict], reference_model: str | None = None) -> list[dict]:
    """Family-averaged strict F1 per model, with intervals that resample cases within families.

    With ``reference_model``, also report the paired difference ``reference_model - model`` on
    the cases both answered.
    """
    by_model = collections.defaultdict(dict)
    for row in _ordered(rows):
        by_model[row["model"]][row["case"]] = (
            row["task"],
            judged_scores(row)["strict"]["f1"],
        )
    table = []
    for model, cases in sorted(by_model.items()):
        families = collections.defaultdict(list)
        for task, f1 in cases.values():
            families[task].append(f1)
        values, strata = zip(*[(f1, task) for task, f1 in cases.values()], strict=True)
        interval = bootstrap(values, strata=strata)
        cell = {
            "model": model,
            "n": len(values),
            "f1": interval["mean"],
            "f1_lower": interval["lower"],
            "f1_upper": interval["upper"],
            "families": {k: statistics.fmean(v) for k, v in sorted(families.items())},
        }
        model_rows = [r for r in rows if r["model"] == model]
        taus = collections.defaultdict(list)
        counts = collections.defaultdict(lambda: [0, 0])
        for row in model_rows:
            tau = rank_agreement(row)
            if tau is not None:
                taus[row["task"]].append(tau)
            exact = count_agreement(row)
            if exact:
                counts[row["task"]][0] += exact[0]
                counts[row["task"]][1] += exact[1]
        if taus:
            cell["rank_agreement"] = {k: {"tau_b": statistics.fmean(v), "n": len(v)} for k, v in sorted(taus.items())}
        if any(known for _, known in counts.values()):
            cell["count_agreement"] = {
                k: {"share": equal / known, "cells": known} for k, (equal, known) in sorted(counts.items()) if known
            }
        if reference_model and model != reference_model and reference_model in by_model:
            shared = sorted(set(cases) & set(by_model[reference_model]))
            if not shared:
                table.append(cell)
                continue
            diffs = [by_model[reference_model][c][1] - cases[c][1] for c in shared]
            paired = bootstrap(diffs, strata=[cases[c][0] for c in shared])
            cell["paired_difference"] = {"reference_model": reference_model, **paired}
        table.append(cell)
    return table


def support_table(rows: list[dict]) -> list[dict]:
    """Per model: mean share of substantive claims judged supported, and mean supported claims per answer.

    An answer with no substantive claims has precision 0.
    """
    groups = collections.defaultdict(list)
    for row in _ordered(rows):
        substantive = [j for j in row["judgments"] if j["substantive"]]
        supported = sum(j["verdict"] == "supported" for j in substantive)
        groups[row["model"]].append(
            {"precision": supported / len(substantive) if substantive else 0.0, "supported": supported}
        )
    return [_cell(v, ("precision", "supported"), model=m) for m, v in sorted(groups.items())]


def rank_table(rows: list[dict]) -> list[dict]:
    """Per model: mean rank and mean normalized rank score ``(options - rank) / (options - 1)``."""
    groups = collections.defaultdict(list)
    for row in _ordered(rows):
        score = (row["options"] - row["rank"]) / (row["options"] - 1) if row["options"] > 1 else 0.0
        groups[row["model"]].append({"rank": row["rank"], "score": score})
    return [_cell(v, ("score", "rank"), model=m) for m, v in sorted(groups.items())]


def qa_table(rows: list[dict]) -> list[dict]:
    """Accuracy per model and benchmark; unparseable answers count as wrong."""
    groups = collections.defaultdict(list)
    for row in _ordered(rows):
        groups[(row["model"], row["suite"])].append({"accuracy": float(row["correct"]), "parsed": row["parsed"]})
    return [
        {**_cell(v, ("accuracy",), model=m, suite=s), "parsed": sum(x["parsed"] for x in v)}
        for (m, s), v in sorted(groups.items())
    ]
