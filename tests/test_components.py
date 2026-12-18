# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Unit tests for scoring and question answering."""

import json
import random
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from biollm import qa
from biollm.scoring import bootstrap, curriculum_table, interest_table, rank_table, score_claims, support_table


class ScoringTest(unittest.TestCase):
    def test_one_to_one_assignment_per_rule(self):
        edges = [(1, "R1", "too_specific"), (2, "R1", "right"), (2, "R2", "too_broad"), (3, "R2", "too_specific")]
        scores = score_claims(["a", "b", "c"], 2, edges)
        self.assertEqual(scores["strict"]["matches"], 1)
        self.assertEqual(scores["narrower"]["matches"], 2)
        self.assertEqual(scores["broader"]["matches"], 1)
        self.assertAlmostEqual(scores["narrower"]["f1"], 2 * (2 / 3) * 1.0 / (2 / 3 + 1.0))

    def test_zero_scores(self):
        for claims, references, edges in ((None, 2, []), ([], 2, []), (["a"], 0, []), (["a"], 2, [])):
            with self.subTest(claims=claims, references=references):
                self.assertTrue(all(v["f1"] == 0 for v in score_claims(claims, references, edges).values()))

    def test_interest_table_averages_per_case(self):
        rows = [
            {
                "source": "s",
                "task": "t",
                "model": "m",
                "case": "a",
                "claims": ["x"],
                "reference_count": 1,
                "edges": [(1, "R1", "right")],
            },
            {
                "source": "s",
                "task": "t",
                "model": "m",
                "case": "b",
                "claims": ["x", "y", "z", "w"],
                "reference_count": 1,
                "edges": [(1, "R1", "right")],
            },
        ]
        strict = next(c for c in interest_table(rows) if c["rule"] == "strict")
        self.assertAlmostEqual(strict["precision"], (1.0 + 0.25) / 2)
        self.assertAlmostEqual(strict["f1"], (1.0 + 0.4) / 2)
        self.assertEqual(strict["n"], 2)

    def test_curriculum_families_have_equal_weight(self):
        def row(case, task, hit):
            return {
                "model": "m",
                "case": case,
                "task": task,
                "claims": ["x"],
                "reference_count": 1,
                "edges": [(1, "R1", "right")] if hit else [],
            }

        rows = [row("a1", "a", True), row("a2", "a", True), row("a3", "a", True), row("b1", "b", False)]
        cell = curriculum_table(rows)[0]
        self.assertAlmostEqual(cell["f1"], 0.5)
        self.assertEqual(cell["families"], {"a": 1.0, "b": 0.0})

    def test_bootstrap_is_deterministic_for_a_seed(self):
        rng = random.Random(1)
        values = [rng.random() for _ in range(50)]
        self.assertEqual(bootstrap(values, resamples=300, seed=7), bootstrap(values, resamples=300, seed=7))
        self.assertNotEqual(bootstrap(values, resamples=300, seed=7), bootstrap(values, resamples=300, seed=8))
        self.assertEqual(bootstrap([])["n"], 0)

    def test_next_item_rank_score(self):
        cell = rank_table([{"model": "m", "rank": 4, "options": 16}, {"model": "m", "rank": 16, "options": 16}])[0]
        self.assertAlmostEqual(cell["score"], ((16 - 4) / 15 + 0) / 2)
        self.assertAlmostEqual(cell["rank"], 10)

    def test_support_precision_counts_answers_without_substantive_claims_as_zero(self):
        rows = [
            {
                "model": "m",
                "judgments": [
                    {"verdict": "supported", "substantive": True},
                    {"verdict": "contradicted", "substantive": True},
                ],
            },
            {"model": "m", "judgments": [{"verdict": "supported", "substantive": False}]},
        ]
        cell = support_table(rows)[0]
        self.assertAlmostEqual(cell["precision"], 0.25)
        self.assertAlmostEqual(cell["supported"], 0.5)


class QuestionAnsweringTest(unittest.TestCase):
    def build(self, tmp: Path) -> dict[str, list[dict]]:
        sys.path.insert(0, str(Path(__file__).parent))
        from test_end_to_end import fake_datasets

        with mock.patch.dict(sys.modules, {"datasets": fake_datasets()}):
            qa.build(tmp, seed=0)
        return {p.stem: [json.loads(line) for line in p.read_text().splitlines()] for p in tmp.glob("*.jsonl")}

    def test_biollm_qa_recipe(self):
        with tempfile.TemporaryDirectory() as tmp:
            suites = self.build(Path(tmp))
        self.assertEqual(set(suites), {"arc_easy", "boolq", "mmlu", "truthfulqa", "biollm_qa"})
        mixed = suites["biollm_qa"]
        self.assertEqual(len(mixed), 4 * qa.BIOLLM_QA_PER_KIND)
        arithmetic = [r for r in mixed if r["prompt"].startswith("Calculate ")]
        yes_no = [r for r in mixed if r["prompt"].endswith(qa.YES_NO)]
        letters = [r for r in mixed if r["prompt"].endswith(qa.PICK_SHORT)]
        self.assertEqual((len(arithmetic), len(yes_no), len(letters)), (200, 200, 400))
        for r in arithmetic:
            a, op, b = re.match(r"Calculate (\d+) (plus|minus|times) (\d+)\.", r["prompt"]).groups()
            self.assertEqual(
                int(r["answer"]), {"plus": int(a) + int(b), "minus": int(a) - int(b), "times": int(a) * int(b)}[op]
            )
            self.assertGreaterEqual(int(r["answer"]), 0)
        self.assertTrue(all(qa.grade({"suite": "biollm_qa", **r}, r["answer"])["correct"] for r in mixed))
        self.assertTrue(all(r["prompt"].endswith(qa.PICK) for r in suites["mmlu"]))

    def test_grading_edge_cases(self):
        case = {"suite": "s", "answer": "C", "prompt": "Q\n\nA. a\nB. b\nC. c\nD. d\n\n" + qa.PICK}
        for reply, correct in (
            ("C", True),
            ("(C)", True),
            ("**C**", True),
            ("The answer is C.", True),
            ("C or D", False),
            ("c", True),
            ("E", False),
            ("", False),
            ("Option C is correct", True),
        ):
            with self.subTest(reply=reply):
                self.assertEqual(qa.grade(case, reply)["correct"], correct)
        number = {"suite": "s", "answer": "1081"}
        for reply, correct in (("1081", True), ("1,081", True), ("47 times 23 = 1081", True), ("1080 or 1081", False)):
            with self.subTest(reply=reply):
                self.assertEqual(qa.grade(number, reply)["correct"], correct)
        yes = {"suite": "s", "answer": "yes"}
        self.assertTrue(qa.grade(yes, "Yes.")["correct"])
        self.assertFalse(qa.grade(yes, "yes or no")["parsed"])
        self.assertFalse(qa.grade(yes, "I'm not sure")["parsed"])


if __name__ == "__main__":
    unittest.main()
