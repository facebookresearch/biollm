# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import json
import sys
import tempfile
import unittest
from pathlib import Path

from biollm import data, judges, references
from biollm.cli import main
from biollm.data import ACTIVITY
from biollm.files import read_json, read_jsonl, write_jsonl
from biollm.llm import _nonempty
from biollm.parsing import extract_json, json_units
from biollm.qa import grade
from biollm.spec import MAIN_TASK, NEXT_TASK, TASKS

sys.path.insert(0, str(Path(__file__).resolve().parent))
from helpers import activity  # noqa: E402
from helpers import case as make_case

FAKE_MODEL = Path(__file__).with_name("fake_model.py")
MAIN = TASKS[MAIN_TASK]


class ParsingTest(unittest.TestCase):
    def test_scored_units_repair_fences_trailing_commas_and_truncation(self):
        text = '```json\n{"interests": [{"interest": "NFL"}, {"interest": "Golf",},\n{"interest": "Ten'
        self.assertEqual([u["text"] for u in json_units(MAIN, text)], ["NFL", "Golf"])
        self.assertIsNone(json_units(MAIN, "no json here"))
        self.assertEqual(extract_json('Answer: {"a": [1, 2,]}'), {"a": [1, 2]})

    def test_qa_grading(self):
        self.assertTrue(grade({"suite": "s", "answer": "B"}, "The answer is (B).")["correct"])
        self.assertTrue(grade({"suite": "s", "answer": "-14"}, "-14")["correct"])
        self.assertTrue(grade({"suite": "s", "answer": "no"}, "No, it does not.")["correct"])
        self.assertFalse(grade({"suite": "s", "answer": "A"}, "")["parsed"])


class HistoryTest(unittest.TestCase):
    def test_records_newest_first_with_days_ago(self):
        records = activity(3)
        blocks, platforms = data.view(data.user_evidence("gistbench", 1, records), [ACTIVITY])
        self.assertEqual(
            blocks[ACTIVITY],
            [
                "E1 | days_ago=0 | did=liked | item=video | topics=garden, plants",
                "E2 | days_ago=1 | did=liked | item=video | topics=pasta, cooking",
                "E3 | days_ago=2 | did=liked | item=video | topics=nfl, football",
            ],
        )
        self.assertEqual(platforms, [])

    def test_case_prompt_contains_only_relevant_populated_blocks(self):
        case = make_case()
        self.assertIn(f"<{ACTIVITY}>\n{data.SPEC['tags'][ACTIVITY]['description']}\nE1 | ", case["prompt"])
        self.assertNotIn("<profile_context>", case["prompt"])
        self.assertNotIn("<negative_signals>", case["prompt"])
        self.assertTrue(next(iter(case["evidence"].values()))["text"].startswith("E1 | days_ago=0"))
        self.assertTrue(case["prompt"].startswith(case["instruction"]))


class EndToEndTest(unittest.TestCase):
    """Answers, references, judging and scoring with a scripted command-line model."""

    def test_interest_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            config = {
                "models": {"fake": {"provider": "command", "command": [sys.executable, str(FAKE_MODEL)], "timeout": 120}},
                "roles": {
                    r: ["fake", "fake"] if r in ("writers", "judges") else "fake"
                    for r in (
                        "writers",
                        "checker",
                        "auditor",
                        "judges",
                        "chair",
                        "extractor",
                        "support_judge",
                        "ranker",
                        "teacher",
                    )
                },
            }
            (tmp / "models.json").write_text(json.dumps(config))
            case = make_case()
            write_jsonl(tmp / "cases.jsonl", [case])
            args = ["--config", str(tmp / "models.json"), "--workers", "1"]
            main(
                ["answer", "--cases", str(tmp / "cases.jsonl"), "--model", "fake", "--out", str(tmp / "a.jsonl"), *args]
            )
            main(["references", "--cases", str(tmp / "cases.jsonl"), "--out", str(tmp / "r.jsonl"), *args])
            main(
                [
                    "judge",
                    "--cases",
                    str(tmp / "cases.jsonl"),
                    "--answers",
                    str(tmp / "a.jsonl"),
                    "--references",
                    str(tmp / "r.jsonl"),
                    "--out",
                    str(tmp / "j.jsonl"),
                    *args,
                ]
            )
            main(["score", "interest", "--input", str(tmp / "j.jsonl"), "--out", str(tmp / "t.json")])
            judged = read_jsonl(tmp / "j.jsonl")[0]
            self.assertEqual(judged["claims"], ["NFL", "Cooking"])
            cells = {c["rule"]: c for c in read_json(tmp / "t.json")}
            self.assertAlmostEqual(cells["strict"]["precision"], 0.5)
            self.assertAlmostEqual(cells["strict"]["recall"], 0.5)

    def test_support_and_ranking(self):
        case = make_case(NEXT_TASK)

        class Scripted:
            """Stands in for a judge in direct calls."""

        replies = iter(['{"judgments": [{"claim": "C1", "verdict": "supported", "substantive": true}]}'])
        original = judges.complete
        try:
            judges.complete = lambda model, prompt: next(replies)
            self.assertEqual(judges.judge_support(case, ["likes x"], Scripted())[0]["verdict"], "supported")
            judges.complete = lambda model, prompt: (
                '{"choice": "%s"}'
                % sorted(line.split(":")[0] for line in prompt.splitlines() if line.startswith("V"))[0]
            )
            result = judges.rank_prediction(case, "prediction", ["a", "b", "c"], Scripted())
            self.assertEqual(result["options"], 4)
            self.assertTrue(1 <= result["rank"] <= 4)
        finally:
            judges.complete = original
        self.assertIn(f"<{ACTIVITY}>", references.evidence_text(case))


class StrictnessTest(unittest.TestCase):
    def test_cut_off_replies_fail_except_candidate_answers(self):
        with self.assertRaises(RuntimeError):
            _nonempty("partial", "length")
        self.assertEqual(_nonempty("partial", "length", cut_off_ok=True), "partial")
        with self.assertRaises(RuntimeError):
            _nonempty("", "length", cut_off_ok=True)

    def test_malformed_wrapper_is_an_error_not_an_inner_object(self):
        bad = '{"decisions": [{"proposal": "P1", "action": "retain", "reason": "x "y" z"}]}'
        with self.assertRaises(ValueError):
            extract_json(bad, "decisions")
        self.assertEqual([u["text"] for u in json_units(MAIN, 'Signal [3]: {"interests": [{"interest": "x"}]}')], ["x"])

    def test_proposals_the_checker_never_decides_are_rejected(self):
        pool = {"P1": {"text": "a"}, "P2": {"text": "b"}}
        replies = iter(['{"decisions": [{"proposal": "P1", "action": "retain"}]}', '{"decisions": []}'])
        original = references.complete
        try:
            references.complete = lambda model, prompt: next(replies)
            decisions = {}
            references._decide(None, "", pool, ["P1", "P2"], decisions, [])
        finally:
            references.complete = original
        self.assertEqual(decisions["P1"]["action"], "retain")
        self.assertEqual(decisions["P2"], {"action": "reject", "into": None, "reason": references.UNDECIDED})
        self.assertEqual(references._retained(pool, decisions), ["P1"])

    def test_merge_cycle_keeps_one_claim(self):
        decisions = {
            "P1": {"action": "merge", "into": "P2"},
            "P2": {"action": "merge", "into": "P1"},
            "P3": {"action": "reject", "into": None},
        }
        self.assertEqual(references._retained({"P1": {}, "P2": {}, "P3": {}}, decisions), ["P1"])

    def test_missing_inputs_stop_the_step_but_missing_references_score_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            with self.assertRaises(SystemExit):
                read_jsonl(tmp / "typo.jsonl")
            case = make_case()
            write_jsonl(tmp / "cases.jsonl", [case])
            write_jsonl(
                tmp / "a.jsonl",
                [{"id": f"m:gb1_{MAIN_TASK}", "case": case["id"], "model": "m", "response": "[]"}],
            )
            write_jsonl(tmp / "r.jsonl", [])
            config = {
                "models": {"m": {"provider": "command", "command": ["true"]}},
                "roles": {"judges": ["m"], "chair": "m", "extractor": "m"},
            }
            (tmp / "c.json").write_text(json.dumps(config))
            main(
                [
                    "judge",
                    "--cases",
                    str(tmp / "cases.jsonl"),
                    "--answers",
                    str(tmp / "a.jsonl"),
                    "--references",
                    str(tmp / "r.jsonl"),
                    "--config",
                    str(tmp / "c.json"),
                    "--out",
                    str(tmp / "j.jsonl"),
                ]
            )
            row = read_jsonl(tmp / "j.jsonl")[0]
            self.assertEqual((row["reference_missing"], row["reference_count"], row["claims"]), (True, 0, None))
            main(["score", "interest", "--input", str(tmp / "j.jsonl"), "--out", str(tmp / "t.json")])
            self.assertTrue(all(c["f1"] == 0 and c["n"] == 1 for c in read_json(tmp / "t.json")))


class ReplyParsingTest(unittest.TestCase):
    def test_letters_numbers_and_json_with_prose(self):
        from biollm.qa import parse

        for reply in (
            "B\n\nExplanation: A and C are wrong.",
            "The answer is B. Option A is wrong.",
            "A. Paris is incorrect; the correct answer is B.",
            "answer: b",
            "The answer is a mammal, so B.",
        ):
            self.assertEqual(parse(reply, "B", "ABCD"), "B", reply)
        for reply in ("This is 47 times 23, which equals 1081", "What is 47 times 23? 1081", "1,081"):
            self.assertEqual(float(parse(reply, "1081")), 1081, reply)
        self.assertEqual(extract_json('Based on [E014] and [3]: {"claims": ["x"]}', "claims"), {"claims": ["x"]})
        self.assertEqual(extract_json(r'{"claims": ["say \"x,]\" ok"]}', "claims"), {"claims": ['say "x,]" ok']})
        self.assertEqual(extract_json('[{"a": 1}, {"b":'), [{"a": 1}])
        self.assertEqual(json_units(MAIN, '{"interests": [], "note": ["liked NFL"]}'), [])
        self.assertEqual([u["text"] for u in json_units(MAIN, '{"interests": [{"interest": "NFL", "records": ["E1"]}]}')], ["NFL"])


class ConfirmationRoundTest(unittest.TestCase):
    def test_teacher_change_redoes_templates(self):
        from biollm import curriculum
        from biollm.llm import Model, model_spec

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "templates.jsonl"
            calls = []
            original = curriculum.complete
            try:
                curriculum.complete = lambda model, prompt, system=None: calls.append(model.name) or "template"
                for name in ("a", "a", "b"):
                    teacher = Model(name=name, provider="command", command=["true"])
                    with self.assertRaises(SystemExit):
                        curriculum.write_templates(teacher, out, workers=4, salt=model_spec(teacher))
            finally:
                curriculum.complete = original
            # A reply that is not a template is asked for once more, then the interface fails and is
            # retried on the next run; a changed teacher redoes every interface.
            n = len(curriculum.interfaces())
            self.assertEqual((calls.count("a"), calls.count("b")), (4 * n, 2 * n))

    def test_extractor_must_return_a_list_and_prose_quirks_parse(self):
        case = {**make_case("interest_profile"), "answer_format": "prose"}
        original = judges.complete
        try:
            judges.complete = lambda model, prompt: '{"claims": "Likes cooking"}'
            self.assertEqual(judges.candidate_claims(case, "an answer", None), (None, [], []))
            judges.complete = lambda model, prompt: '{"claims": [{"text": "Hikes", "span": "Hikes"}]}'
            self.assertEqual(judges.candidate_claims(case, "Hikes often.", None), (["Hikes"], [(0, 5)], [True]))
        finally:
            judges.complete = original
        units = json_units(MAIN, 'a 12" record. {"interests": [{"interest": "a"}, {"interest": "b"},]}')
        self.assertEqual([u["text"] for u in units], ["a", "b"])
        thinking = '<think>{"interests": [{"interest": "wrong"}]}</think>{"interests": [{"interest": "right"}]}'
        self.assertEqual([u["text"] for u in json_units(MAIN, thinking)], ["right"])


if __name__ == "__main__":
    unittest.main()
