# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""General question-answering cases, reply parsing and grading."""

import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from biollm import qa
from biollm.cli import main
from biollm.files import read_json, read_jsonl, write_jsonl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixtures import fake_datasets


class CasesTest(unittest.TestCase):
    def build(self, tmp: Path) -> dict[str, list[dict]]:
        with mock.patch.dict(sys.modules, {"datasets": fake_datasets()}):
            qa.build(tmp, seed=0)
        return {p.stem: [json.loads(line) for line in p.read_text().splitlines()] for p in tmp.glob("*.jsonl")}

    def test_biollm_qa_mixes_four_kinds_in_equal_shares(self):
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

    def test_qa_pipeline_counts_correct_wrong_and_unparsed_answers_per_suite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with mock.patch.dict(sys.modules, {"datasets": fake_datasets()}):
                main(["qa-cases", "--out", str(root / "qa")])
            answers = []
            for path in sorted((root / "qa").glob("*.jsonl")):
                for i, c in enumerate(read_jsonl(path)[:3]):
                    gold = c["answer"]
                    wrong = {"yes": "no", "no": "yes"}.get(gold) or ("B" if gold == "A" else "A")
                    if gold.lstrip("-").isdigit():
                        wrong = str(int(gold) + 1)
                    reply = [gold, wrong, "I am not sure"][i]
                    answers.append({"id": f"m:{c['id']}", "case": c["id"], "model": "m", "response": reply})
                write_jsonl(path, read_jsonl(path)[:3])
            write_jsonl(root / "answers.jsonl", answers)
            main(
                [
                    "grade-qa",
                    "--cases",
                    str(root / "qa"),
                    "--answers",
                    str(root / "answers.jsonl"),
                    "--out",
                    str(root / "graded.json"),
                ]
            )
            main(["score", "qa", "--input", str(root / "graded.json"), "--out", str(root / "qa.json")])
            cells = read_json(root / "qa.json")
        self.assertEqual({c["suite"] for c in cells}, {"arc_easy", "boolq", "mmlu", "truthfulqa", "biollm_qa"})
        for cell in cells:
            with self.subTest(suite=cell["suite"]):
                self.assertAlmostEqual(cell["accuracy"], 1 / 3)
                self.assertEqual((cell["n"], cell["parsed"]), (3, 2))


class GradingTest(unittest.TestCase):
    """Formatting is repaired when a reply commits to one answer; nothing is guessed from mentions."""

    def test_letters_negative_numbers_and_yes_no_grade(self):
        self.assertTrue(qa.grade({"suite": "s", "answer": "B"}, "The answer is (B).")["correct"])
        self.assertTrue(qa.grade({"suite": "s", "answer": "-14"}, "-14")["correct"])
        self.assertTrue(qa.grade({"suite": "s", "answer": "no"}, "No, it does not.")["correct"])
        self.assertFalse(qa.grade({"suite": "s", "answer": "A"}, "")["parsed"])

    def test_grading_repairs_formatting_but_not_ambiguity(self):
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

    def test_letter_and_number_replies_with_explanations_parse(self):
        for reply in (
            "B\n\nExplanation: A and C are wrong.",
            "The answer is B. Option A is wrong.",
            "A. Paris is incorrect; the correct answer is B.",
            "answer: b",
            "The answer is a mammal, so B.",
        ):
            self.assertEqual(qa.parse(reply, "B", "ABCD"), "B", reply)
        for reply in ("This is 47 times 23, which equals 1081", "What is 47 times 23? 1081", "1,081"):
            self.assertEqual(float(qa.parse(reply, "1081")), 1081, reply)

    def test_numbers_need_a_token_boundary(self):
        self.assertIsNone(qa.parse("The answer is 1081abc", "1081"))
        self.assertFalse(qa.grade({"suite": "s", "answer": "1081"}, "The answer is 1081abc")["correct"])
        self.assertTrue(qa.grade({"suite": "s", "answer": "1081"}, "The answer is 1081.")["correct"])
        self.assertIsNone(qa.parse("12.5.3", "12"))

    def test_boolq_abstention_and_multiple_choices_are_wrong(self):
        case = {"suite": "boolq", "answer": "A", "prompt": "Question?\n\nA. true\nB. false"}
        for answer in (
            "I do not know whether A or B is correct.",
            "A or B",
            "Answer: A and B",
            "A\nB",
            "Answer: A. Answer: B.",
            "A/B",
            "A. B.",
        ):
            with self.subTest(answer=answer):
                self.assertFalse(qa.grade(case, answer)["correct"])
        self.assertTrue(qa.grade(case, "Answer: A. B is incorrect.")["correct"])
        self.assertIsNone(qa.parse("yes or no", "yes"))
        self.assertIsNone(qa.parse("Yes. The answer is no.", "yes"))
        self.assertIsNone(qa.parse("The answer is 27 or 28.", "27"))
        self.assertIsNone(qa.parse("The answer is 27, 28.", "27"))


if __name__ == "__main__":
    unittest.main()
