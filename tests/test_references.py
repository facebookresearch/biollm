# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Claims from answers, reference construction and judging when replies are malformed."""

import json
import re
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from biollm import judges, qa, references, scoring
from biollm.cli import main
from biollm.files import read_json, read_jsonl, write_json, write_jsonl
from biollm.llm import CallError, Model

sys.path.insert(0, str(Path(__file__).resolve().parent))
from helpers import case as make_case  # noqa: E402


class ClaimTest(unittest.TestCase):
    def setUp(self):
        self.case = {**make_case(), "id": "case"}
        self.model = Model(name="model", provider="command", command=["true"])

    def test_unrecognized_schema_recovers_all_occurrences_and_spans(self):
        answer = '{"unexpected": ["Football", "Football"]}'
        claims = {"claims": [{"text": "Football", "span": "Football"}] * 2}
        with patch.object(judges, "complete", return_value=json.dumps(claims)) as complete:
            labels, spans, checks = judges.candidate_claims(self.case, answer, self.model)
        complete.assert_called_once()
        self.assertEqual(checks, [True, True])
        self.assertEqual(labels, ["Football", "Football"])
        self.assertEqual([answer[a:b] for a, b in spans], labels)
        self.assertNotEqual(*spans)
        f1 = scoring.score_claims(labels, 1, [(1, "R1", "right"), (2, "R1", "right")])["strict"]
        self.assertEqual(f1["precision"], 0.5)
        self.assertEqual(f1["recall"], 1.0)

    def test_scored_field_spans_preserve_escaped_labels(self):
        answer = (
            'Explanation mentions "C++". {"interests": [{"interest": "C++", "category": "Software & Apps"}, '
            '{"interest": "C\\u0023"}, {"interest": "C++",}]}'
        )
        with patch.object(judges, "complete", side_effect=AssertionError("should use the parser")):
            labels, spans, checks = judges.candidate_claims(self.case, answer, self.model)
        self.assertEqual(labels, ["C++", "C#", "C++"])
        self.assertEqual([answer[a:b] for a, b in spans], ["C++", r"C\u0023", "C++"])
        self.assertTrue(all(start > answer.index('"interests"') for start, _ in spans))
        self.assertEqual(checks, [True, True, True])

    def test_unlocated_spans_keep_claims_but_transport_errors_propagate(self):
        reply = '{"claims": [{"text": "a", "span": "not present"}, "b", null]}'
        with patch.object(judges, "complete", return_value=reply):
            self.assertEqual(judges.candidate_claims(self.case, "an answer", self.model),
                             (["a", "b"], [None, None], [True, True]))
        with patch.object(judges, "complete", side_effect=CallError("transport")):
            with self.assertRaises(CallError):
                judges.candidate_claims(self.case, "an answer", self.model)

    def test_empty_writer_and_punctuation_distinctions(self):
        def replies(prompt):
            if "Report decisions that are wrong" in prompt:
                return '{"wrong": [], "missing": []}'
            if "Decide every proposal" in prompt:
                return json.dumps({"decisions": [
                    {"proposal": i, "action": "retain"} for i in re.findall(r"^(P\d+):", prompt, re.M)
                ]})
            return json.dumps({"claims": [{"text": t, "evidence": ["E1"]} for t in written]})

        for written, expected in (([], set()), (["C", "C++", "C#"], {"C", "C++", "C#"})):
            with patch.object(references, "complete", side_effect=lambda model, prompt: replies(prompt)):
                result = references.build_reference(self.case, [self.model, self.model], self.model, self.model)
            self.assertEqual({c["text"] for c in result["claims"]}, expected)

    def test_malformed_audit_and_checker_replies_do_not_fail_the_case(self):
        malformed = '{"wrong": [{"proposal": "P1", "reason": "x "y" z"}], "missing": []}'
        calls = Counter()

        def replies(model, prompt):
            if "Report decisions that are wrong" in prompt:
                calls["audit"] += 1
                return malformed
            if "Decide every proposal" in prompt:
                calls["decide"] += 1
                if calls["decide"] == 1:
                    return '{"decisions": [{"proposal": "P1", "action": "retain", "reason": "a "b" c"}]}'
                return json.dumps({"decisions": [
                    {"proposal": i, "action": "retain"} for i in re.findall(r"^(P\d+):", prompt, re.M)
                ]})
            return json.dumps({"claims": [{"text": "NFL", "evidence": ["E1"]}]})

        with patch.object(references, "complete", side_effect=replies):
            result = references.build_reference(self.case, [self.model], self.model, self.model)
        self.assertEqual([c["text"] for c in result["claims"]], ["NFL"])
        self.assertEqual(calls["audit"], references.ATTEMPTS)
        self.assertEqual(calls["decide"], 2)
        self.assertEqual(result["audits"], [{"wrong": {}, "added": [], "malformed": True}])

    def test_unparsed_writer_and_checker_give_an_empty_reference_not_a_failure(self):
        calls = Counter()

        def replies(model, prompt):
            kind = "write"
            if "Decide every proposal" in prompt:
                kind = "decide"
            elif "Report decisions" in prompt:
                kind = "audit"
            calls[kind] += 1
            if kind == "write" and calls[kind] <= references.ATTEMPTS:
                return '{"claims": [{"text": "a "b" c"}]}'
            if kind == "decide":
                return "not JSON"
            return json.dumps({"claims": [{"text": "NFL", "evidence": ["E1"]}]}) if kind == "write" else '{"wrong": [], "missing": []}'

        with patch.object(references, "complete", side_effect=replies):
            result = references.build_reference(self.case, [self.model, self.model], self.model, self.model)
        self.assertEqual(result["claims"], [])
        self.assertEqual(result["failed_writers"], ["model"])
        self.assertEqual(result["decisions"]["P1"]["reason"], references.UNDECIDED)
        self.assertEqual(calls["decide"], 2 * references.ATTEMPTS)

    def test_cli_scores_empty_reference_and_failed_extraction(self):
        other = {**self.case, "id": "second"}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_jsonl(root / "cases.jsonl", [self.case, other])
            write_jsonl(root / "answers.jsonl", [
                {"id": f"m:{i}", "model": "m", "case": i, "response": "unrecognized format"}
                for i in ("case", "second")
            ])
            write_jsonl(root / "refs.jsonl", [
                {"id": "case", "claims": []}, {"id": "second", "claims": [{"id": "R1", "text": "example"}]},
            ])
            write_json(root / "config.json", {
                "models": {"m": {"provider": "command", "command": ["true"]}},
                "roles": {"judges": ["m"], "chair": "m", "extractor": "m"},
            })
            with patch.object(judges, "complete", return_value="not JSON") as complete:
                main(["judge", "--cases", str(root / "cases.jsonl"), "--answers", str(root / "answers.jsonl"),
                      "--references", str(root / "refs.jsonl"), "--config", str(root / "config.json"),
                      "--out", str(root / "judged.jsonl")])
            self.assertEqual(complete.call_count, references.ATTEMPTS)
            rows = read_jsonl(root / "judged.jsonl")
            self.assertEqual({r["case"]: r["reference_count"] for r in rows}, {"case": 0, "second": 1})
            self.assertTrue(all(r["claims"] is None and r["claim_spans"] == [] for r in rows))
            main(["score", "interest", "--input", str(root / "judged.jsonl"), "--out", str(root / "scored.json")])
            self.assertTrue(all(row["n"] == 2 and row["f1"] == 0 for row in read_json(root / "scored.json")))


class QAFallbackTest(unittest.TestCase):
    def test_boolq_abstention_and_multiple_choices_are_wrong(self):
        case = {"suite": "boolq", "answer": "A", "prompt": "Question?\n\nA. true\nB. false"}
        for answer in ("I do not know whether A or B is correct.", "A or B", "Answer: A and B", "A\nB",
                       "Answer: A. Answer: B.", "A/B", "A. B."):
            with self.subTest(answer=answer):
                self.assertFalse(qa.grade(case, answer)["correct"])
        self.assertTrue(qa.grade(case, "Answer: A. B is incorrect.")["correct"])
        self.assertIsNone(qa.parse("yes or no", "yes"))
        self.assertIsNone(qa.parse("Yes. The answer is no.", "yes"))
        self.assertIsNone(qa.parse("The answer is 27 or 28.", "27"))
        self.assertIsNone(qa.parse("The answer is 27, 28.", "27"))


if __name__ == "__main__":
    unittest.main()
