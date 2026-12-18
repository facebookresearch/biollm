# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Edge-case checks for parsing, scoring, resumption and rendered evidence."""

import datetime as dt
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from biollm import curriculum, data, judges, llm, qa, references, scoring
from biollm.cli import main
from biollm.files import read_json, read_jsonl, write_json, write_jsonl
from biollm.llm import CallError, Model, run_jsonl
from biollm.spec import MAIN_TASK, NEXT_TASK

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS))
from helpers import case as _case  # noqa: E402

MODEL = Model(name="m", provider="command", command=["true"])


def case(task=None):
    return {**_case(task or MAIN_TASK), "id": "c1"}


class ReferenceTest(unittest.TestCase):
    def test_merge_into_a_missing_proposal_is_undecided_and_rejected(self):
        pool = {"P1": {"text": "a"}, "P2": {"text": "b"}}
        replies = iter([
            '{"decisions": [{"proposal": "P1", "action": "merge", "into": "P999"}, {"proposal": "P2", "action": "retain"}]}',
            '{"decisions": [{"proposal": "P1", "action": "merge", "into": "P1"}]}',
        ])
        with mock.patch.object(references, "complete", side_effect=lambda model, prompt: next(replies)):
            decisions = {}
            references._decide(MODEL, "", pool, ["P1", "P2"], decisions)
        self.assertEqual(decisions["P1"], {"action": "reject", "into": None, "reason": references.UNDECIDED})
        self.assertEqual(references._retained(pool, decisions), ["P2"])

    def test_null_claims_and_non_string_captions_are_dropped(self):
        self.assertEqual(
            references._claims([{"text": None}, {"text": 7}, None, ["x"], {"text": " ok ", "evidence": [None, "E001"]}]),
            [{"text": "ok", "evidence": ["E001"]}],
        )
        captions = ["A video about dogs.", None, 42, {"x": 1}, ["y"], "  ", "A video about cats."]
        with mock.patch.object(references, "complete", return_value=json.dumps({"captions": captions})):
            pool = references.build_pool(case(NEXT_TASK), [MODEL], size=2)
        self.assertEqual(pool["captions"], ["A video about dogs.", "A video about cats."])
        self.assertFalse(pool["short"])


class JudgeTest(unittest.TestCase):
    def test_claim_ids_must_carry_the_right_prefix(self):
        self.assertEqual(judges._claim_id("c3", "C"), "C3")
        self.assertEqual(judges._claim_id(3, "C"), "C3")
        self.assertEqual(judges._claim_id("3", "C"), "C3")
        for wrong in ("X1", "R1", "C1x", "", None, True, 1.0, ["C1"]):
            self.assertIsNone(judges._claim_id(wrong, "C"), wrong)
        edges = judges._edges(
            {"edges": [{"candidate": "X1", "reference": "R1", "relation": "right"},
                       {"candidate": "C2", "reference": "Q1", "relation": "right"},
                       {"candidate": "C2", "reference": "r1", "relation": "too_broad"}]},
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
            mapping = judges.map_claims(case(), ["a"], [{"id": "R1", "text": "a"}], [MODEL], MODEL)
        self.assertEqual(len(calls), llm.ATTEMPTS)
        self.assertEqual((mapping["edges"], mapping["failed_judges"]), ([], ["m"]))


class SupportReuseTest(unittest.TestCase):
    def test_claims_are_not_reused_when_the_instruction_changed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = case()
            write_jsonl(root / "cases.jsonl", [first])
            answer = {"id": "m:c1", "case": "c1", "model": "m", "response": "an answer"}
            write_jsonl(root / "answers.jsonl", [answer])
            stale = {"id": "m:c1", "case": "c1", "model": "m", "claims": ["stale claim"],
                     "answer": llm.fingerprint("an answer"), "instruction": llm.fingerprint("an older instruction")}
            write_jsonl(root / "judged.jsonl", [stale])
            write_json(root / "config.json", {"models": {"m": {"provider": "command", "command": ["true"]}},
                                              "roles": {"support_judge": "m", "extractor": "m"}})
            seen = []

            def reply(model, prompt):
                if "atomic claims" in prompt:
                    return '{"claims": [{"text": "fresh claim", "span": "an answer"}]}'
                seen.append(prompt)
                return '{"judgments": [{"claim": "C1", "verdict": "supported", "substantive": true}]}'

            with mock.patch.object(judges, "complete", side_effect=reply):
                main(["support", "--cases", str(root / "cases.jsonl"), "--answers", str(root / "answers.jsonl"),
                      "--claims", str(root / "judged.jsonl"), "--config", str(root / "config.json"),
                      "--out", str(root / "support.jsonl")])
            self.assertIn("fresh claim", seen[0])
            self.assertNotIn("stale claim", seen[0])


class NextItemCasesTest(unittest.TestCase):
    def test_eligibility_is_applied_before_the_lowest_user_ids_are_taken(self):
        import pandas as pd

        start = dt.datetime(2026, 4, 1, 12)
        rows = [{"user_id": u, "object_id": 100 * u + i, "interaction_type": "explicit_positive",
                 "interaction_time": (start + dt.timedelta(days=i)).isoformat(), "object_text": "#one"}
                for u in range(1, 80) for i in range(20)]
        rows += [{"user_id": 100, "object_id": 100000 + i, "interaction_type": "explicit_positive",
                  "interaction_time": (start + dt.timedelta(days=i)).isoformat(), "object_text": "#two"} for i in range(21)]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "gistbench").mkdir()
            pd.DataFrame(rows).to_parquet(root / "gistbench" / "uu_dataset.parquet")
            cases = data.build_cases(NEXT_TASK, "gistbench", root, 1, root / "cases.jsonl")
        self.assertEqual([c["user"] for c in cases], [100])


class QAGradingTest(unittest.TestCase):
    def test_numbers_need_a_token_boundary(self):
        self.assertIsNone(qa.parse("The answer is 1081abc", "1081"))
        self.assertFalse(qa.grade({"suite": "s", "answer": "1081"}, "The answer is 1081abc")["correct"])
        self.assertTrue(qa.grade({"suite": "s", "answer": "1081"}, "The answer is 1081.")["correct"])
        self.assertIsNone(qa.parse("12.5.3", "12"))

    def test_qa_pipeline_counts_correct_wrong_and_unparsed_answers_per_suite(self):
        sys.path.insert(0, str(TESTS))
        from test_end_to_end import fake_datasets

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
            main(["grade-qa", "--cases", str(root / "qa"), "--answers", str(root / "answers.jsonl"),
                  "--out", str(root / "graded.json")])
            main(["score", "qa", "--input", str(root / "graded.json"), "--out", str(root / "qa.json")])
            cells = read_json(root / "qa.json")
        self.assertEqual({c["suite"] for c in cells}, {"arc_easy", "boolq", "mmlu", "truthfulqa", "biollm_qa"})
        for cell in cells:
            with self.subTest(suite=cell["suite"]):
                self.assertAlmostEqual(cell["accuracy"], 1 / 3)
                self.assertEqual((cell["n"], cell["parsed"]), (3, 2))


class OrderTest(unittest.TestCase):
    def test_outputs_and_tables_do_not_depend_on_completion_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out.jsonl"
            items = [{"id": f"i{n}"} for n in range(20)]

            def work(item):
                import time

                time.sleep(random.Random(item["id"]).random() / 100)
                return {"value": item["id"]}

            rows = run_jsonl(items, work, out, workers=8)
            self.assertEqual([r["id"] for r in rows], [i["id"] for i in items])
            self.assertEqual([r["id"] for r in read_jsonl(out)], [i["id"] for i in items])
        rows = [{"model": "m", "case": f"c{n}", "task": f"t{n % 3}", "source": "s", "claims": ["a"],
                 "reference_count": 1 + n % 4, "edges": [(1, "R1", "right")] if n % 2 else []} for n in range(30)]
        shuffled = rows[:]
        random.Random(1).shuffle(shuffled)
        self.assertEqual(scoring.interest_table(rows), scoring.interest_table(shuffled))
        self.assertEqual(scoring.curriculum_table(rows), scoring.curriculum_table(shuffled))


class FilesTest(unittest.TestCase):
    def test_a_complete_malformed_last_line_is_an_error_but_a_cut_off_one_is_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.jsonl"
            path.write_text('{"id": "a"}\n{"id": "b"\n')
            with self.assertRaises(SystemExit):
                read_jsonl(path)
            path.write_text('{"id": "a"}\n{"id": "b"')
            self.assertEqual(read_jsonl(path), [{"id": "a"}])


class ExportTest(unittest.TestCase):
    def test_exported_training_pairs_match_a_requested_size_after_empty_targets(self):
        rows = [{"prompt": f"p{n}", "target": "" if n % 3 == 0 else f"t{n}", "family": "f"} for n in range(12)]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "pairs.jsonl"
            self.assertEqual(curriculum.export(rows, out, size=5), 5)
            self.assertEqual([r["target"] for r in read_jsonl(out)], ["t1", "t2", "t4", "t5", "t7"])
            with self.assertRaises(SystemExit):
                curriculum.export(rows, out, size=9)


class TransportTest(unittest.TestCase):
    """Request errors are permanent; rate limits, server errors and timeouts are retried."""

    class Failure(Exception):
        def __init__(self, status=None):
            super().__init__(f"status {status}")
            self.status_code = status

    def clients(self, error):
        def raise_(*args, **kwargs):
            raise error

        openai = mock.Mock()
        openai.chat.completions.create.side_effect = raise_
        anthropic = mock.Mock()
        anthropic.messages.stream.side_effect = raise_
        gemini = mock.Mock()
        gemini.models.generate_content.side_effect = raise_
        return {"openai": openai, "vllm": openai, "anthropic": anthropic, "gemini": gemini}

    def test_each_provider_retries_only_transient_errors(self):
        cases = [(self.Failure(400), 1, self.Failure), (self.Failure(404), 1, self.Failure),
                 (self.Failure(429), 4, CallError), (self.Failure(503), 4, CallError), (TimeoutError(), 4, CallError)]
        for provider in ("openai", "vllm", "anthropic", "gemini"):
            for error, attempts, raised in cases:
                with self.subTest(provider=provider, error=repr(error)):
                    clients = self.clients(error)
                    model = Model(name="x", provider=provider, model="x", base_url="http://localhost:1/v1")
                    with mock.patch.object(llm, "_client", side_effect=lambda m: clients[m.provider]), \
                         mock.patch.object(llm.STOP, "wait", return_value=False):
                        with self.assertRaises(raised):
                            llm.complete(model, "hi")
                    calls = {
                        "openai": clients["openai"].chat.completions.create,
                        "vllm": clients["vllm"].chat.completions.create,
                        "anthropic": clients["anthropic"].messages.stream,
                        "gemini": clients["gemini"].models.generate_content,
                    }[provider]
                    self.assertEqual(calls.call_count, attempts)


class ScoringExactTest(unittest.TestCase):
    def test_bootstrap_endpoints_with_a_fixed_resample_sequence(self):
        draws = iter([[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]])

        class Fixed:
            def __init__(self, seed):
                pass

            def choices(self, values, k):
                return next(draws)

        with mock.patch.object(scoring.random, "Random", Fixed):
            interval = scoring.bootstrap([0.0, 1.0], resamples=5)
        # Draw means sorted: 0, 0, 0.5, 0.5, 1; 2.5% and 97.5% points interpolate over 4 gaps.
        self.assertAlmostEqual(interval["lower"], 0.0)
        self.assertAlmostEqual(interval["upper"], 0.5 + (1 - 0.5) * (0.975 * 4 - 3))
        self.assertAlmostEqual(interval["mean"], 0.5)

    def test_unequal_family_sizes_and_partially_overlapping_pairs(self):
        def row(model, case_id, task, hit):
            return {"model": model, "case": case_id, "task": task, "claims": ["x"], "reference_count": 1,
                    "edges": [(1, "R1", "right")] if hit else []}

        rows = [row("a", "1", "t1", True), row("a", "2", "t1", True), row("a", "3", "t1", False), row("a", "4", "t2", False),
                row("b", "1", "t1", False), row("b", "4", "t2", True), row("b", "5", "t2", True)]
        cells = {c["model"]: c for c in scoring.curriculum_table(rows, reference_model="a")}
        self.assertAlmostEqual(cells["a"]["f1"], (2 / 3 + 0) / 2)
        self.assertAlmostEqual(cells["b"]["f1"], (0 + 1) / 2)
        # Paired on the shared cases 1 (t1) and 4 (t2): differences 1 and -1, one per family.
        self.assertAlmostEqual(cells["b"]["paired_difference"]["mean"], 0.0)
        self.assertEqual(cells["b"]["paired_difference"]["n"], 2)

    def test_macro_recall_differs_from_pooled_recall(self):
        rows = [
            {"source": "s", "task": "t", "model": "m", "case": "a", "claims": ["x"], "reference_count": 1,
             "edges": [(1, "R1", "right")]},
            {"source": "s", "task": "t", "model": "m", "case": "b", "claims": ["y"], "reference_count": 3, "edges": []},
        ]
        strict = next(c for c in scoring.interest_table(rows) if c["rule"] == "strict")
        self.assertAlmostEqual(strict["recall"], 0.5)
        self.assertNotAlmostEqual(strict["recall"], 1 / 4)

    def test_rank_scores_use_the_pool_size(self):
        cell = scoring.rank_table([{"model": "m", "rank": 4, "options": 15}])[0]
        self.assertAlmostEqual(cell["score"], 11 / 14)
        short = scoring.rank_table([{"model": "m", "rank": 2, "options": 8}])[0]
        self.assertAlmostEqual(short["score"], 6 / 7)


@unittest.skipUnless(
    all(__import__("importlib").util.find_spec(m) for m in ("torch", "transformers")), "needs the train extra"
)
class TrainingMaskTest(unittest.TestCase):
    def test_loss_covers_target_tokens_only_on_a_mixed_length_batch(self):
        from test_end_to_end import write_tiny_model
        from transformers import AutoTokenizer

        from biollm import training

        with tempfile.TemporaryDirectory() as tmp:
            write_tiny_model(Path(tmp))
            tokenizer = AutoTokenizer.from_pretrained(tmp)
            rows = [training.encode(tokenizer, {"prompt": "List the user's interests", "target": "Golf"}),
                    training.encode(tokenizer, {"prompt": "Interests", "target": "Golf and baking"})]
            batch = training.collate(rows, tokenizer.pad_token_id)
        for row, labels, mask in zip(rows, batch["labels"].tolist(), batch["attention_mask"].tolist(), strict=True):
            prompt_length = row["labels"].count(-100)
            length = len(row["input_ids"])
            self.assertEqual(labels[:prompt_length], [-100] * prompt_length)
            self.assertEqual(labels[prompt_length:length], row["input_ids"][prompt_length:])
            self.assertTrue(all(v == -100 for v in labels[length:]))
            self.assertEqual(mask, [1] * length + [0] * (len(mask) - length))
        self.assertNotEqual(len(rows[0]["input_ids"]), len(rows[1]["input_ids"]))


class PrivacyRuleTest(unittest.TestCase):
    def test_gender_non_answers_are_left_out(self):
        for value in ("Prefer not to say", "unknown", "N/A", "not specified"):
            self.assertEqual(data.coarse_gender(value), "", value)
        self.assertEqual(data.coarse_gender("transgender woman, lesbian"), "female")
        self.assertEqual(data.coarse_gender("genderfluid"), "another gender")

    def test_more_sensitive_subjects_are_skipped(self):
        for text in ("@ai more trans rights content", "@ai more election coverage", "@ai stop political content",
                     "@ai more abortion debate", "@ai more suicide prevention", "@ai more eating disorder recovery",
                     "@ai more immigration news", "@ai more nonbinary fashion", "@ai more ADHD tips",
                     "@ai more wheelchair life"):
            self.assertTrue(data.sensitive(text), text)
        self.assertFalse(data.sensitive("@ai more rescue dogs and shelter adoption"))

    def test_users_of_the_same_dataset_sharing_popular_items_still_train(self):
        held = [{"id": str(i)} for i in range(10)]
        loaded = {
            "gistbench": {1: (held, None), 2: ([{"id": "3"}, {"id": "99"}, {"id": "98"}, {"id": "97"}], None)},
            "personamem": {7: ([{"id": "1"}, {"id": "2"}, {"id": "50"}], None), 8: ([{"id": "1"}, {"id": "60"}, {"id": "61"}], None)},
        }
        blocked = data.users_sharing_items(loaded, {("gistbench", 1)})
        self.assertEqual(blocked, {("gistbench", 1), ("personamem", 7)})

    def test_item_overlap_is_compared_within_an_item_namespace(self):
        shared = [{"id": "777"}]
        self.assertEqual(data.interacted_items(shared, "gistbench"), data.interacted_items(shared, "personamem"))
        self.assertFalse(data.interacted_items(shared, "kuairec") & data.interacted_items(shared, "gistbench"))


if __name__ == "__main__":
    unittest.main()
