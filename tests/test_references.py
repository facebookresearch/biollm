# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Candidate-blind references: writers, checker decisions, audits, citations and caption pools."""

import json
import re
import sys
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

from biollm import references
from biollm.llm import CallError, Model
from biollm.spec import NEXT_TASK

sys.path.insert(0, str(Path(__file__).resolve().parent))
from helpers import MODEL, activity, case, case_with


def retain_all(prompt: str) -> str:
    """A checker reply that retains every proposal listed in the prompt."""
    return json.dumps(
        {"decisions": [{"proposal": p, "action": "retain"} for p in re.findall(r"^(P\d+):", prompt, re.M)]}
    )


class DecisionTest(unittest.TestCase):
    """Checker decisions and how they fold into the reference."""

    def test_a_merge_into_a_missing_proposal_or_itself_is_undecided_and_rejected(self):
        pool = {"P1": {"text": "a"}, "P2": {"text": "b"}}
        replies = iter(
            [
                '{"decisions": [{"proposal": "P1", "action": "merge", "into": "P999"}, {"proposal": "P2", "action": "retain"}]}',
                '{"decisions": [{"proposal": "P1", "action": "merge", "into": "P1"}]}',
            ]
        )
        with mock.patch.object(references, "complete", side_effect=lambda model, prompt: next(replies)):
            decisions = {}
            references._decide(MODEL, "", pool, ["P1", "P2"], decisions)
        self.assertEqual(decisions["P1"], {"action": "reject", "into": None, "reason": references.UNDECIDED})
        self.assertEqual(references._retained(pool, decisions), ["P2"])

    def test_proposals_the_checker_never_decides_are_rejected(self):
        pool = {"P1": {"text": "a"}, "P2": {"text": "b"}}
        replies = iter(['{"decisions": [{"proposal": "P1", "action": "retain"}]}', '{"decisions": []}'])
        with mock.patch.object(references, "complete", side_effect=lambda model, prompt: next(replies)):
            decisions = {}
            references._decide(None, "", pool, ["P1", "P2"], decisions, [])
        self.assertEqual(decisions["P1"]["action"], "retain")
        self.assertEqual(decisions["P2"], {"action": "reject", "into": None, "reason": references.UNDECIDED})
        self.assertEqual(references._retained(pool, decisions), ["P1"])

    def test_a_merge_cycle_keeps_one_claim(self):
        decisions = {
            "P1": {"action": "merge", "into": "P2"},
            "P2": {"action": "merge", "into": "P1"},
            "P3": {"action": "reject", "into": None},
        }
        self.assertEqual(references._retained({"P1": {}, "P2": {}, "P3": {}}, decisions), ["P1"])


class BuildReferenceTest(unittest.TestCase):
    def setUp(self):
        self.case = {**case(), "id": "case"}
        self.model = Model(name="model", provider="command", command=["true"])

    def test_writers_without_claims_give_an_empty_reference_and_punctuation_keeps_labels_apart(self):
        def writer(written):
            def reply(model, prompt):
                if "Report decisions that are wrong" in prompt:
                    return '{"wrong": [], "missing": []}'
                if "Decide every proposal" in prompt:
                    return retain_all(prompt)
                return json.dumps({"claims": [{"text": t, "evidence": ["E1"]} for t in written]})

            return reply

        for written, expected in (([], set()), (["C", "C++", "C#"], {"C", "C++", "C#"})):
            with mock.patch.object(references, "complete", side_effect=writer(written)):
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
                return retain_all(prompt)
            return json.dumps({"claims": [{"text": "NFL", "evidence": ["E1"]}]})

        with mock.patch.object(references, "complete", side_effect=replies):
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
            if kind == "write":
                return json.dumps({"claims": [{"text": "NFL", "evidence": ["E1"]}]})
            return '{"wrong": [], "missing": []}'

        with mock.patch.object(references, "complete", side_effect=replies):
            result = references.build_reference(self.case, [self.model, self.model], self.model, self.model)
        self.assertEqual(result["claims"], [])
        self.assertEqual(result["failed_writers"], ["model"])
        self.assertEqual(result["decisions"]["P1"]["reason"], references.UNDECIDED)
        self.assertEqual(calls["decide"], 2 * references.ATTEMPTS)


class CitationTest(unittest.TestCase):
    def test_writer_citations_must_name_records_shown(self):
        made = case_with("interests_from_activity", activity(20), source="gistbench")
        write = json.dumps(
            {"claims": [{"text": "NFL", "evidence": ["E1", "E999"]}, {"text": "Ghost", "evidence": ["E999"]}, "Plain"]}
        )

        def reply(model, prompt):
            if "Decide every proposal" in prompt:
                return retain_all(prompt)
            if "Report decisions" in prompt:
                return '{"wrong": [], "missing": [{"text": "Missing", "evidence": ["X1"]}]}'
            return write

        with mock.patch.object(references, "complete", side_effect=reply):
            result = references.build_reference(made, [MODEL], MODEL, MODEL)
        # Invalid citations are dropped; the checker decides uncited claims against the evidence.
        self.assertEqual(
            sorted((c["text"], tuple(c["evidence"])) for c in result["claims"]),
            [("Ghost", ()), ("Missing", ()), ("NFL", ("E1",)), ("Plain", ())],
        )
        self.assertEqual({c["text"] for c in result["claims"]}, {"NFL", "Ghost", "Plain", "Missing"})
        self.assertEqual({c["text"] for c in result["invalid_citations"]}, {"NFL", "Ghost", "Missing"})
        self.assertEqual(list(made["evidence"]), ["block 1"])

    def test_role_prompts_show_the_taxonomy_for_taxonomy_tasks(self):
        prompts = []

        def reply(model, prompt):
            prompts.append(prompt)
            if "Decide every proposal" in prompt:
                return '{"decisions": []}'
            if "Report decisions" in prompt:
                return '{"wrong": [], "missing": []}'
            return '{"claims": [{"text": "NFL", "evidence": ["E1"]}]}'

        for task, shown in (("categories_from_list", True), ("activity_pattern", False)):
            prompts.clear()
            made = case_with(task, activity(20), source="gistbench")
            with mock.patch.object(references, "complete", side_effect=reply):
                references.build_reference(made, [MODEL], MODEL, MODEL)
            self.assertGreaterEqual(len(prompts), 3)
            self.assertTrue(all(("<taxonomy>" in p) == shown for p in prompts), task)

    def test_a_writer_reply_cut_off_after_retries_keeps_its_complete_claims(self):
        made = case_with("interests_from_activity", activity(20), source="gistbench")
        cut = '{"claims": [{"text": "NFL", "evidence": ["E1"]}, {"text": "Pas'

        def fake_complete(model, prompt, retries=4, cut_off_ok=False, system=None):
            if "Decide every proposal" in prompt:
                return retain_all(prompt)
            if "Report decisions" in prompt:
                return '{"wrong": [], "missing": []}'
            if not cut_off_ok:
                raise CallError("writer: reply cut off at the token limit")
            return cut

        with mock.patch.object(references, "complete", side_effect=fake_complete):
            result = references.build_reference(made, [MODEL], MODEL, MODEL)
        self.assertEqual([c["text"] for c in result["claims"]], ["NFL"])
        self.assertEqual(result["failed_writers"], [])


class CaptionPoolTest(unittest.TestCase):
    def test_null_claims_and_non_string_captions_are_dropped(self):
        self.assertEqual(
            references._claims(
                [{"text": None}, {"text": 7}, None, ["x"], {"text": " ok ", "evidence": [None, "E001"]}]
            ),
            [{"text": "ok", "evidence": ["E001"]}],
        )
        captions = ["A video about dogs.", None, 42, {"x": 1}, ["y"], "  ", "A video about cats."]
        with mock.patch.object(references, "complete", return_value=json.dumps({"captions": captions})):
            pool = references.build_pool({**case(NEXT_TASK), "id": "c1"}, [MODEL], size=2)
        self.assertEqual(pool["captions"], ["A video about dogs.", "A video about cats."])
        self.assertFalse(pool["short"])


if __name__ == "__main__":
    unittest.main()
