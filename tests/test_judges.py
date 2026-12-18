# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Claim extraction, unit checks, claim matching, source support and next-item ranking."""

import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from biollm import judges, llm, references, scoring
from biollm.cli import main
from biollm.data import ACTIVITY
from biollm.files import read_json, read_jsonl, write_json, write_jsonl
from biollm.llm import CallError, Model
from biollm.spec import MAIN_TASK, NEXT_TASK, TASKS

sys.path.insert(0, str(Path(__file__).resolve().parent))
from helpers import MODEL, activity, case, case_with, negative, run_judge


class ExtractionTest(unittest.TestCase):
    """Answer units and claims, with their spans in the answer."""

    def setUp(self):
        self.case = {**case(), "id": "case"}
        self.model = Model(name="model", provider="command", command=["true"])

    def test_answers_off_schema_are_extracted_with_every_occurrence_and_span(self):
        answer = '{"unexpected": ["Football", "Football"]}'
        claims = {"claims": [{"text": "Football", "span": "Football"}] * 2}
        with mock.patch.object(judges, "complete", return_value=json.dumps(claims)) as complete:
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
        with mock.patch.object(judges, "complete", side_effect=AssertionError("should use the parser")):
            labels, spans, checks = judges.candidate_claims(self.case, answer, self.model)
        self.assertEqual(labels, ["C++", "C#", "C++"])
        self.assertEqual([answer[a:b] for a, b in spans], ["C++", r"C\u0023", "C++"])
        self.assertTrue(all(start > answer.index('"interests"') for start, _ in spans))
        self.assertEqual(checks, [True, True, True])

    def test_unlocated_spans_keep_claims_but_transport_errors_propagate(self):
        reply = '{"claims": [{"text": "a", "span": "not present"}, "b", null]}'
        with mock.patch.object(judges, "complete", return_value=reply):
            self.assertEqual(
                judges.candidate_claims(self.case, "an answer", self.model), (["a", "b"], [None, None], [True, True])
            )
        with mock.patch.object(judges, "complete", side_effect=CallError("transport")), self.assertRaises(CallError):
            judges.candidate_claims(self.case, "an answer", self.model)

    def test_extractor_reply_must_hold_a_list_of_claims(self):
        prose = {**case("interest_profile"), "answer_format": "prose"}
        with mock.patch.object(judges, "complete", side_effect=lambda model, prompt: '{"claims": "Likes cooking"}'):
            self.assertEqual(judges.candidate_claims(prose, "an answer", None), (None, [], []))
        reply = '{"claims": [{"text": "Hikes", "span": "Hikes"}]}'
        with mock.patch.object(judges, "complete", side_effect=lambda model, prompt: reply):
            self.assertEqual(judges.candidate_claims(prose, "Hikes often.", None), (["Hikes"], [(0, 5)], [True]))

    def test_empty_references_and_failed_extractions_score_zero(self):
        other = {**self.case, "id": "second"}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_jsonl(root / "cases.jsonl", [self.case, other])
            write_jsonl(
                root / "answers.jsonl",
                [
                    {"id": f"m:{i}", "model": "m", "case": i, "response": "unrecognized format"}
                    for i in ("case", "second")
                ],
            )
            write_jsonl(
                root / "refs.jsonl",
                [{"id": "case", "claims": []}, {"id": "second", "claims": [{"id": "R1", "text": "example"}]}],
            )
            write_json(
                root / "config.json",
                {
                    "models": {"m": {"provider": "command", "command": ["true"]}},
                    "roles": {"judges": ["m"], "chair": "m", "extractor": "m"},
                },
            )
            with mock.patch.object(judges, "complete", return_value="not JSON") as complete:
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
            self.assertEqual(complete.call_count, references.ATTEMPTS)
            rows = read_jsonl(root / "judged.jsonl")
            self.assertEqual({r["case"]: r["reference_count"] for r in rows}, {"case": 0, "second": 1})
            self.assertTrue(all(r["claims"] is None and r["claim_spans"] == [] for r in rows))
            main(["score", "interest", "--input", str(root / "judged.jsonl"), "--out", str(root / "scored.json")])
            self.assertTrue(all(row["n"] == 2 and row["f1"] == 0 for row in read_json(root / "scored.json")))


class UnitCheckTest(unittest.TestCase):
    """Units that break their task's rules count toward precision but cannot be matched."""

    def test_feedback_must_be_shown_and_reasoning_reaches_the_support_judge(self):
        made = case_with("avoided_topics", negative(2, "explicit", verb="hid"), answer_format="json", count="open")
        answer = json.dumps(
            {
                "domains": [
                    {
                        "domain": "Kitchen & Table",
                        "reasoning": "Food posts were hidden.",
                        "confidence": "high",
                        "feedback": ["hid"],
                    }
                ],
                "categories": [
                    {"category": "Mukbang", "reasoning": "r", "confidence": "low", "feedback": ["muted creator"]}
                ],
                "topics": [],
            }
        )
        claims, _, checks = judges.candidate_claims(made, answer, MODEL)
        self.assertEqual(claims, ["domain: Kitchen & Table", "category: Mukbang"])
        self.assertEqual(checks, [True, False])
        self.assertEqual(
            judges.support_claims(made, answer, MODEL)[0], "domain: Kitchen & Table: Food posts were hidden."
        )

    def test_matrix_rows_become_cells_and_follow_the_row_rules(self):
        records = [{**r, "platform": "instagram" if i % 2 else "facebook"} for i, r in enumerate(activity(20))]
        made = case_with("platform_comparison", records, answer_format="list", count=None)
        answer = "\n".join(
            [
                "- dogs | A=0 | B=3",  # two valid cells, one of them zero
                "- cats | A=2",  # a row without a cell for every platform shown
                "- dogs | A=1 | B=1",  # repeats the dogs row
                "- birds | A=x | B=1",  # a count that is not an integer
            ]
        )
        claims, _, checks = judges.candidate_claims(made, answer, MODEL)
        self.assertEqual(claims[:2], ["topic=dogs | platform=A | count=0", "topic=dogs | platform=B | count=3"])
        self.assertEqual(checks, [True, True, False, False, False, False, True])

    def test_creator_cap_counts_handles_and_citations_must_exist(self):
        records = activity(6)
        for r, handle in zip(records, ["@a", "@a", "@b", "@b", "@c", "@c"], strict=True):
            r["handle"] = handle
        made = case_with("creator_roster", records, answer_format="list", count="creators:2")
        answer = "- @a | nfl | 2 [E1, E2]\n- @a | football | 2\n- @b | pasta | 2 [E99]\n- @c | garden | 2"
        _, _, checks = judges.candidate_claims(made, answer, MODEL)
        self.assertEqual(checks, [True, True, False, False])

    def test_cross_signal_citations_come_from_the_compared_block(self):
        records = activity(12) + negative(3, "explicit")
        made = case_with("cross_signal", records, answer_format="list", count=None)
        answer = "\n".join(
            [
                "- nfl | 4 | negative_signals | yes [N1]",
                "- pasta | 4 | negative_signals | yes [E1]",
                "- garden | 4 | negative_signals | no [N2]",
                "- cats | 4 | nowhere | no",
                "- travel | 4 | negative_signals | maybe",
            ]
        )
        _, _, checks = judges.candidate_claims(made, answer, MODEL)
        self.assertEqual(checks, [True, False, False, False, False])
        schema = TASKS["cross_signal"]["output_schema"]["properties"]["checks"]["items"]["properties"]["records"]
        self.assertIn("empty when found is false", schema["description"])

    def test_domain_caps_apply_only_when_set(self):
        answer = json.dumps(
            {"items": [{"domain": "Athletics & Competition", "interest": f"team {i}", "support": 1} for i in range(6)]}
        )
        for count, expected in (("per_domain:4", [True] * 4 + [False] * 2), ("open", [True] * 6)):
            made = case_with(
                "domains_to_specifics", activity(20), source="gistbench", answer_format="json", count=count
            )
            self.assertEqual(judges.candidate_claims(made, answer, MODEL)[2], expected)

    def test_citation_required_units_need_a_valid_citation(self):
        made = case_with(
            "interests_from_activity",
            activity(20),
            source="gistbench",
            answer_format="json",
            citation_mode="required",
            count="open",
        )
        answer = '{"interests": [{"interest": "NFL", "records": ["E1"]}, {"interest": "Pasta", "records": []}]}'
        self.assertEqual(judges.candidate_claims(made, answer, MODEL)[2], [True, False])
        made["citation_mode"] = "disabled"
        self.assertEqual(judges.candidate_claims(made, '{"interests": [{"interest": "NFL"}]}', MODEL)[2], [True])


class MatchingTest(unittest.TestCase):
    """Judges map candidate claims to reference claims; the chair decides disputed matches."""

    def test_claim_ids_must_carry_the_right_prefix(self):
        self.assertEqual(judges._claim_id("c3", "C"), "C3")
        self.assertEqual(judges._claim_id(3, "C"), "C3")
        self.assertEqual(judges._claim_id("3", "C"), "C3")
        for wrong in ("X1", "R1", "C1x", "", None, True, 1.0, ["C1"]):
            self.assertIsNone(judges._claim_id(wrong, "C"), wrong)
        edges = judges._edges(
            {
                "edges": [
                    {"candidate": "X1", "reference": "R1", "relation": "right"},
                    {"candidate": "C2", "reference": "Q1", "relation": "right"},
                    {"candidate": "C2", "reference": "r1", "relation": "too_broad"},
                ]
            },
            2,
            {"R1"},
        )
        self.assertEqual(edges, [(2, "R1", "too_broad")])

    def test_an_always_malformed_judge_is_called_at_most_three_times(self):
        calls = []

        def reply(model, prompt):
            calls.append(model.name)
            return "not JSON"

        with mock.patch.object(judges, "complete", side_effect=reply):
            mapping = judges.map_claims({**case(), "id": "c1"}, ["a"], [{"id": "R1", "text": "a"}], [MODEL], MODEL)
        self.assertEqual(len(calls), llm.ATTEMPTS)
        self.assertEqual((mapping["edges"], mapping["failed_judges"]), ([], ["m"]))

    def test_creator_roster_rows_match_only_with_equal_counts(self):
        records = activity(6)
        for r, handle in zip(records, ["@a", "@a", "@b", "@b", "@c", "@c"], strict=True):
            r["handle"] = handle
        made = case_with("creator_roster", records, answer_format="json", count="creators:6")
        answer = json.dumps(
            {
                "creators": [
                    {
                        "handle": "@a",
                        "recurring_topics": [{"topic": "nfl", "count": 2}, {"topic": "football", "count": 3}],
                    },
                ]
            }
        )
        refs = ["handle=@a | topic=nfl | count=2", "handle=@a | topic=football | count=2"]
        with tempfile.TemporaryDirectory() as tmp:
            row = run_judge(Path(tmp), [made], {made["id"]: answer}, {made["id"]: refs})[0]
        self.assertEqual([r for _, r, _ in row["edges"]], ["R1"])

    def test_missing_input_files_stop_and_missing_references_score_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            with self.assertRaises(SystemExit):
                read_jsonl(tmp / "typo.jsonl")
            made = case()
            write_jsonl(tmp / "cases.jsonl", [made])
            write_jsonl(
                tmp / "a.jsonl",
                [{"id": f"m:gb1_{MAIN_TASK}", "case": made["id"], "model": "m", "response": "[]"}],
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


class SupportTest(unittest.TestCase):
    def test_judged_claims_are_not_reused_when_the_instruction_changed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = {**case(), "id": "c1"}
            write_jsonl(root / "cases.jsonl", [first])
            answer = {"id": "m:c1", "case": "c1", "model": "m", "response": "an answer"}
            write_jsonl(root / "answers.jsonl", [answer])
            stale = {
                "id": "m:c1",
                "case": "c1",
                "model": "m",
                "claims": ["stale claim"],
                "answer": llm.fingerprint("an answer"),
                "instruction": llm.fingerprint("an older instruction"),
            }
            write_jsonl(root / "judged.jsonl", [stale])
            write_json(
                root / "config.json",
                {
                    "models": {"m": {"provider": "command", "command": ["true"]}},
                    "roles": {"support_judge": "m", "extractor": "m"},
                },
            )
            seen = []

            def reply(model, prompt):
                if "atomic claims" in prompt:
                    return '{"claims": [{"text": "fresh claim", "span": "an answer"}]}'
                seen.append(prompt)
                return '{"judgments": [{"claim": "C1", "verdict": "supported", "substantive": true}]}'

            with mock.patch.object(judges, "complete", side_effect=reply):
                main(
                    [
                        "support",
                        "--cases",
                        str(root / "cases.jsonl"),
                        "--answers",
                        str(root / "answers.jsonl"),
                        "--claims",
                        str(root / "judged.jsonl"),
                        "--config",
                        str(root / "config.json"),
                        "--out",
                        str(root / "support.jsonl"),
                    ]
                )
            self.assertIn("fresh claim", seen[0])
            self.assertNotIn("stale claim", seen[0])

    def test_support_verdicts_and_ranking_among_pool_captions(self):
        made = case(NEXT_TASK)
        replies = iter(['{"judgments": [{"claim": "C1", "verdict": "supported", "substantive": true}]}'])
        with mock.patch.object(judges, "complete", side_effect=lambda model, prompt: next(replies)):
            self.assertEqual(judges.judge_support(made, ["likes x"], MODEL)[0]["verdict"], "supported")

        def first_option(model, prompt):
            option = sorted(line.split(":")[0] for line in prompt.splitlines() if line.startswith("V"))[0]
            return f'{{"choice": "{option}"}}'

        with mock.patch.object(judges, "complete", side_effect=first_option):
            result = judges.rank_prediction(made, "prediction", ["a", "b", "c"], MODEL)
            self.assertEqual(result["options"], 4)
            self.assertTrue(1 <= result["rank"] <= 4)
        self.assertIn(f"<{ACTIVITY}>", references.evidence_text(made))


class RankingTest(unittest.TestCase):
    def test_a_changed_case_is_ranked_again(self):
        made = case_with("next_item_caption", activity(22), source="gistbench", answer_format="prose")
        calls = []

        def reply(model, prompt):
            calls.append(prompt)
            return json.dumps({"choice": re.findall(r"^(V\d{3}):", prompt, re.M)[0]})

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_jsonl(
                root / "answers.jsonl", [{"id": "m:c", "case": made["id"], "model": "m", "response": "A clip."}]
            )
            write_jsonl(root / "pools.jsonl", [{"id": made["id"], "captions": ["a", "b"], "short": True}])
            write_json(
                root / "config.json",
                {"models": {"m": {"provider": "command", "command": ["true"]}}, "roles": {"ranker": "m"}},
            )
            args = [
                "rank",
                "--cases",
                str(root / "cases.jsonl"),
                "--answers",
                str(root / "answers.jsonl"),
                "--pools",
                str(root / "pools.jsonl"),
                "--config",
                str(root / "config.json"),
                "--out",
                str(root / "ranked.jsonl"),
            ]
            with mock.patch.object(judges, "complete", side_effect=reply):
                write_jsonl(root / "cases.jsonl", [made])
                main(args)
                first = len(calls)
                main(args)
                self.assertEqual(len(calls), first)
                changed = case_with("next_item_caption", activity(23), source="gistbench", answer_format="prose")
                write_jsonl(root / "cases.jsonl", [{**changed, "id": made["id"]}])
                main(args)
            self.assertGreater(len(calls), first)


if __name__ == "__main__":
    unittest.main()
