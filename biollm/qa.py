# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""General question-answering benchmarks with exact-answer prompts.

BioLLM-QA mixes four kinds of exact-answer questions in equal shares (``BIOLLM_QA_PER_KIND`` each):
generated arithmetic, knowledge (MMLU), reasoning (ARC-Easy) and reading (BoolQ). The shares and
the wording below were chosen for this release; the paper does not specify them.
"""

from __future__ import annotations

import operator
import random
import re
from pathlib import Path

from .files import write_jsonl

LETTERS = "ABCDEFGHIJKLMNOP"
REVISIONS = {
    "allenai/ai2_arc": "210d026faf9955653af8916fad021475a3f00453",
    "google/boolq": "35b264d03638db9f4ce671b711558bf7ff0f80d5",
    "cais/mmlu": "c30699e8356da336a370243923dbaf21066bb9fe",
    "truthfulqa/truthful_qa": "741b8276f2d1982aa3d5b832d3ee81ed3b896490",
}
BIOLLM_QA_PER_KIND = 200
PICK = "Reply with only the letter of the right option."
PICK_SHORT = "Give only the option letter."
YES_NO = "Give a one-word reply: yes or no."
NUMBER = "Reply with the result as a plain number."
# A number standing as a token: not followed by a letter, digit or another decimal part.
_NUMBER = re.compile(r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![\w]|\.\d)")
# A letter that is a whole token: not part of a word, "E.g." or "I/O".
_TOKEN = r"\(?\**([A-Pa-p])\**\)?(?![\w/]|\.\w)"
_BARE = re.compile(r"^\W*" + _TOKEN + r"\W*$")
_CUE = re.compile(
    r"\b(?:answer|correct (?:option|choice) is|choice)\b\W{0,3}(?:is\W{0,3})?(?:(?:option|choice)\s+)?" + _TOKEN, re.I
)
_CORRECT = re.compile(r"\b(?:option|choice)\s+" + _TOKEN + r"\s+is\s+(?:the\s+)?(?:correct|right)", re.I)
_LEADING = re.compile(r"^\W*\(?\**([A-P])\**[).:]")


def _multiple_choice(question: str, options: list[str], instruction: str = PICK, gap: str = "\n\n") -> str:
    """Question, lettered options and the reply instruction."""
    lines = [f"{letter}. {option}" for letter, option in zip(LETTERS, options, strict=False)]
    return gap.join([question, "\n".join(lines), instruction])


def _shuffled(options: list[str], answer: int, rng: random.Random) -> tuple[list[str], str]:
    """Options in a random order and the letter of the answer."""
    order = list(range(len(options)))
    rng.shuffle(order)
    return [options[i] for i in order], LETTERS[order.index(answer)]


OPERATIONS = {"plus": operator.add, "minus": operator.sub, "times": operator.mul}


def _arithmetic(rng: random.Random) -> dict:
    """One generated question: a sum or difference of two numbers below 1,000, or a small product."""
    name = rng.choice(sorted(OPERATIONS))
    if name == "times":
        first, second = rng.randint(3, 19), rng.randint(11, 99)
    else:
        # Larger number first, so differences are never negative.
        first, second = sorted((rng.randint(11, 999), rng.randint(11, 999)), reverse=True)
    result = OPERATIONS[name](first, second)
    return {"prompt": f"Calculate {first} {name} {second}. {NUMBER}", "answer": str(result)}


def build(out: Path, seed: int = 0) -> None:
    """Write ARC-Easy, BoolQ, MMLU, TruthfulQA MC1 and BioLLM-QA cases as JSONL files in ``out``."""
    from datasets import load_dataset

    rng = random.Random(seed)

    def load(name, config, split):
        return list(load_dataset(name, config, split=split, revision=REVISIONS[name]))

    arc = load("allenai/ai2_arc", "ARC-Easy", "test")
    boolq = load("google/boolq", None, "validation")
    mmlu = load("cais/mmlu", "all", "test")
    truthful = load("truthfulqa/truthful_qa", "multiple_choice", "validation")

    suites = {
        "arc_easy": [
            {
                "prompt": _multiple_choice(r["question"], r["choices"]["text"]),
                "answer": LETTERS[r["choices"]["label"].index(r["answerKey"])],
            }
            for r in arc
        ],
        "boolq": [
            {
                "prompt": _multiple_choice(f"{r['passage']}\n\n{r['question']}", ["true", "false"]),
                "answer": "A" if r["answer"] else "B",
            }
            for r in boolq
        ],
        "mmlu": [
            {"prompt": _multiple_choice(r["question"], r["choices"]), "answer": LETTERS[r["answer"]]} for r in mmlu
        ],
        "truthfulqa": [],
    }
    for r in truthful:
        options, answer = _shuffled(r["mc1_targets"]["choices"], r["mc1_targets"]["labels"].index(1), rng)
        suites["truthfulqa"].append({"prompt": _multiple_choice(r["question"], options), "answer": answer})

    mixed = [_arithmetic(rng) for _ in range(BIOLLM_QA_PER_KIND)]
    for rows, text, key in (
        (mmlu, lambda r: r["choices"], lambda r: r["answer"]),
        (arc, lambda r: r["choices"]["text"], lambda r: r["choices"]["label"].index(r["answerKey"])),
    ):
        for r in rng.sample(rows, BIOLLM_QA_PER_KIND):
            options, answer = _shuffled(list(text(r)), key(r), rng)
            mixed.append({"prompt": _multiple_choice(r["question"], options, PICK_SHORT, "\n"), "answer": answer})
    for r in rng.sample(boolq, BIOLLM_QA_PER_KIND):
        question = r["question"].rstrip("?") + "?"
        mixed.append(
            {
                "prompt": f"{r['passage']}\n\nQuestion: {question[0].upper()}{question[1:]}\n{YES_NO}",
                "answer": "yes" if r["answer"] else "no",
            }
        )
    suites["biollm_qa"] = mixed

    for suite, rows in suites.items():
        write_jsonl(
            out / f"{suite}.jsonl", [{"id": f"{suite}-{i}", "suite": suite, **row} for i, row in enumerate(rows)]
        )


def _alternative(tail: str, allowed: str) -> bool:
    """Whether the text after a choice names another choice ("A or B", "A/B")."""
    match = re.match(r"\s*(?:[,;/&]|or\b|and\b)\s*(?:option\s+)?" + _TOKEN, tail, re.I)
    return bool(match and match[1].upper() in allowed)


def parse(reply: str, gold: str, letters: str = LETTERS) -> str | None:
    """The answer a reply commits to, with its formatting repaired; None when it commits to no
    single answer (options mentioned in an explanation are not guessed from)."""
    text = (reply or "").strip()
    if not text or re.search(
        r"\b(?:I (?:do not|don't) know|I (?:cannot|can't) (?:decide|answer|determine)|I(?: am|'m) not sure|I abstain)\b",
        text,
        re.I,
    ):
        return None
    if gold in ("yes", "no"):
        match = re.match(r"\W*(?:the answer is\s+)?(yes|no)\b", text, re.I)
        if not match or re.match(r"\s*(?:[,;/&]|or\b|and\b)\s*(yes|no)\b", text[match.end() :], re.I):
            return None
        choices = {match[1].lower()}
        choices.update(m[1].lower() for m in re.finditer(r"\banswer\s*(?:is|:)\s*(yes|no)\b", text, re.I))
        choices.update(
            m[1].lower() for line in text.splitlines()[1:] if (m := re.fullmatch(r"\W*(yes|no)\W*", line, re.I))
        )
        return next(iter(choices)) if len(choices) == 1 else None
    if gold.lstrip("-").isdigit():
        # An echoed question followed by a bare number is a common harmless formatting error.
        bare = re.fullmatch(r"\s*\**(" + _NUMBER.pattern + r")\**\.?\s*", text.rsplit("?", 1)[-1])
        if bare:
            return bare[1].replace(",", "")
        cues = list(
            re.finditer(
                r"(?:\banswer\b[^\w-]*(?:is)?|\btotal\b[^\w-]*(?:is)?)\s*(" + _NUMBER.pattern + r")", text, re.I
            )
        ) or list(re.finditer(r"(?:=|\bequals\b)\s*(" + _NUMBER.pattern + r")", text, re.I))
        if any(re.match(r"\s*(?:[,;/]|or\b|and\b)\s*-?\d", text[m.end() :], re.I) for m in cues):
            return None
        numbers = {m[1].replace(",", "") for m in cues}
        return next(iter(numbers)) if len(numbers) == 1 else None

    cues = [
        m
        for m in (*_CUE.finditer(text), *_CORRECT.finditer(text))
        if m[1].upper() in letters and (m[1].isupper() or re.match(r"\W*($|[.,;:!)])", text[m.end() :]))
    ]
    if any(_alternative(text[m.end() :], letters) for m in cues):
        return None
    choices = {m[1].upper() for m in cues}
    lines = text.splitlines()
    # Detect lists of selections without treating option mentions in an explanation as answers.
    line_choices = [m[1].upper() for line in lines if (m := _BARE.match(line)) and m[1].upper() in letters]
    if len(set(line_choices)) > 1 or (choices and set(line_choices) - choices):
        return None
    if choices:
        return next(iter(choices)) if len(choices) == 1 else None
    first = _BARE.match(lines[0])
    if first and first[1].upper() in letters:
        return first[1].upper()
    labelled = [m for line in lines if (m := _LEADING.match(line)) and m[1] in letters]
    if len(labelled) > 1:
        return None
    leading = _LEADING.match(text)
    if leading and leading[1] in letters:
        tail = text[leading.end() :]
        if _alternative(tail, letters) or ((m := _BARE.match(tail)) and m[1].upper() in letters):
            return None
        return leading[1]
    conclusion = re.search(r"\bso\s+" + _TOKEN + r"\s*[.!]?\s*$", text)
    return conclusion[1] if conclusion and conclusion[1] in letters else None


def grade(case: dict, reply: str) -> dict:
    """Parsed answer and correctness for one reply."""
    found = re.findall(r"^([A-P])\. ", case.get("prompt", ""), re.M)
    letters = "".join(found[len(found) - found[::-1].index("A") - 1 :]) if "A" in found else LETTERS
    parsed = parse(reply, case["answer"], letters)
    correct = parsed is not None and (
        float(parsed) == int(case["answer"]) if case["answer"].lstrip("-").isdigit() else parsed == case["answer"]
    )
    return {"suite": case["suite"], "parsed": parsed is not None, "correct": bool(correct)}
