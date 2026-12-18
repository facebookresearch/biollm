# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""A scripted model for tests: reads a prompt on stdin and prints a valid reply for its kind.

Optional arguments name candidate variants with different answers ("alt", "b") and failure
modes for robustness tests: "broken" answers every role prompt with malformed JSON, "flaky"
does so only on the first call for each prompt (``FAKE_MODEL_STATE`` names the file that
remembers calls), "few" writes only seven captions and "lazy" decides only proposal P1.
When ``FAKE_MODEL_LOG`` is set, every call appends one line to that file.
"""

import hashlib
import json
import os
import re
import sys
from pathlib import Path

prompt = sys.stdin.read()
flags = set(sys.argv[1:])
variant = "b" if "b" in flags else "alt" if "alt" in flags else ""
if os.environ.get("FAKE_MODEL_LOG"):
    with open(os.environ["FAKE_MODEL_LOG"], "a") as log:
        log.write(variant + "\n")


def section(start: str, end: str) -> str:
    return prompt.rsplit(start, 1)[1].split(end, 1)[0] if start in prompt else ""


# Role prompts end with the requested JSON shape; candidate prompts are answered by kind.
tail = prompt[prompt.rfind("Return JSON only") :] if "Return JSON only" in prompt else ""


def first_call() -> bool:
    state = os.environ.get("FAKE_MODEL_STATE")
    if not state:
        return True
    digest = hashlib.sha256(prompt.encode()).hexdigest()
    seen = set(Path(state).read_text().split()) if os.path.exists(state) else set()
    with open(state, "a") as handle:
        handle.write(digest + "\n")
    return digest not in seen


if tail and ("broken" in flags or ("flaky" in flags and first_call())):
    key = re.search(r'\{"(\w+)"', tail).group(1)
    print(f'{{"{key}": [{{"text": "a "quoted" word"}}]}}')
    sys.exit(0)
arithmetic = re.search(r"Calculate (\d+) (plus|minus|times) (\d+)\.", prompt)
if '{"captions"' in tail:
    count = 7 if "few" in flags else int(re.search(r"Write (\d+) different", prompt).group(1))
    reply = {"captions": [f"A short video about topic {i}{variant}." for i in range(count)]}
elif '{"decisions"' in tail:
    pending = section("Proposed claims:", "Already in the reference") or section("Proposed claims:", "Decide every")
    proposals = re.findall(r"^(P\d+):", pending, re.M)
    if "lazy" in flags:  # decides only the first proposal of the pool
        proposals = [p for p in proposals if p == "P1"]
    reply = {"decisions": [{"proposal": p, "action": "retain"} for p in proposals]}
elif '{"wrong"' in tail:
    reply = {"wrong": [], "missing": []}
elif '"span"' in tail:
    answer = section("<answer>\n", "\n</answer>")
    claims = re.findall(r"\b(?:NFL|Gardening|Cooking)\b", answer)
    reply = {"claims": [{"text": c, "span": c} for c in claims]}
elif '{"claims": [{"text"' in tail:
    ids = re.findall(r"^([A-Z]\d+) \|", prompt, re.M)[:1]
    reply = {"claims": [{"text": "NFL", "evidence": ids}, {"text": "Home Cooking", "evidence": ids}]}
elif '{"edges"' in tail:
    edges = [{"candidate": "C1", "reference": "R1", "relation": "right"}]
    if variant == "b":  # a second judge that proposes one more match, which the chair then decides
        edges.append({"candidate": "C2", "reference": "R1", "relation": "too_broad"})
    reply = {"edges": edges}
elif '{"accept"' in tail:
    reply = {"accept": re.findall(r"^(D\d+):", prompt, re.M)}
elif '{"judgments"' in tail:
    claims = re.findall(r"^(C\d+):", section("Claims:", "For each claim"), re.M)
    reply = {"judgments": [{"claim": c, "verdict": "supported", "substantive": True} for c in claims]}
elif '{"choice"' in tail:
    reply = {"choice": re.findall(r"^(V\d{3}):", prompt, re.M)[0]}
elif "\nTASK CONFIGURATION\n" in prompt or prompt.startswith("TASK CONFIGURATION"):
    # Teacher: keep the seed instruction (its placeholders resolve at fill time), padded to length.
    seed = section("keep its meaning, not its wording):\n", "\n\nRULES")
    pad = " Read every line before answering and keep the answer focused on what the evidence shows."
    while len(seed.split()) < 80:
        seed += pad
    reply = {"instruction": seed, "placeholders_used": [], "checks": {}}
elif arithmetic:
    a, op, b = int(arithmetic.group(1)), arithmetic.group(2), int(arithmetic.group(3))
    reply = str(a + b if op == "plus" else a - b if op == "minus" else a * b)
elif "one-word reply: yes or no" in prompt:
    reply = "yes"
elif re.search(r"^A\. ", prompt, re.M):
    reply = "A"
else:
    # Candidate: fill the JSON shape the instruction asks for, or answer in prose.
    interest = "Gardening" if variant == "alt" else "NFL"
    spec = json.loads((Path(__file__).resolve().parents[1] / "biollm" / "resources" / "tasks.json").read_text())
    category = spec["taxonomy"]["domains"][6]["categories"][0]
    domain = spec["taxonomy"]["domains"][6]["name"]
    shape = re.search(r"with no text before or after it: (\{.*\})", prompt)

    def fill(value, word):
        if isinstance(value, dict):
            return {k: fill(v, word) for k, v in value.items()}
        if isinstance(value, list):
            if value and isinstance(value[0], str) and re.fullmatch(r"[A-Z]\d+", value[0]):
                return value[:1]
            return [fill(value[0], interest), fill(value[0], "Cooking")] if value else []
        if isinstance(value, (bool, int, float)):
            return value
        if isinstance(value, str) and "|" in value and not value.startswith("<"):
            return value.split("|")[0]
        if value == "<exact category name>":
            return category
        if value == "<exact domain name>":
            return domain
        if value == "<@handle>":
            return "@catnaps"
        return word

    if shape:
        reply = fill(json.loads(shape.group(1)), interest)
    else:
        reply = f"A short video about {interest} highlights from last weekend."
print(reply if isinstance(reply, str) else json.dumps(reply))
