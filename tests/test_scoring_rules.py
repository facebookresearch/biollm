# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Scoring rules from the task specification: per-level scores, structured rows, citations,
rank agreement and exact counts, plus request filtering, eligibility and retry boundaries."""

import json
import re
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from biollm import data, judges, llm, references, scoring
from biollm.cli import main
from biollm.files import read_json, read_jsonl, write_json, write_jsonl
from biollm.llm import CallError, Model
from biollm.spec import TASKS

sys.path.insert(0, str(Path(__file__).resolve().parent))
from helpers import activity, evidence, negative  # noqa: E402

MODEL = Model(name="m", provider="command", command=["true"])


def case_with(task: str, records: list[dict], source: str = "personamem", **extra) -> dict:
    """A case with the given records, in the answer format and count named in ``extra``."""
    made = data.make_case(f"{data.PREFIX[source]}1_{task}", task, evidence(records, source))
    return {**made, **extra}


def judge_by_text(candidates_and_references_equal: bool = True):
    """A judge that matches candidate and reference rows with the same text (ignoring case)."""

    def reply(model, prompt):
        if '{"accept"' in prompt:
            return json.dumps({"accept": re.findall(r"^(D\d+):", prompt, re.M)})
        candidates = dict(re.findall(r"^(C\d+): (.*)$", prompt.split("Reference claims:")[0], re.M))
        refs = dict(re.findall(r"^(R\d+): (.*)$", prompt.split("Reference claims:")[1], re.M))
        edges = []
        for c, text in candidates.items():
            for r, ref in refs.items():
                key = lambda t: re.sub(r"\b(count|found)=\S+", "", t).casefold().strip(" |")  # noqa: E731
                if key(text) == key(ref):
                    edges.append({"candidate": c, "reference": r, "relation": "right"})
        return json.dumps({"edges": edges})

    return reply


def run_judge(root: Path, cases: list[dict], answers: dict[str, str], refs: dict[str, list[str]]) -> list[dict]:
    write_jsonl(root / "cases.jsonl", cases)
    write_jsonl(root / "answers.jsonl", [
        {"id": f"m:{c['id']}", "case": c["id"], "model": "m", "response": answers[c["id"]]} for c in cases
    ])
    write_jsonl(root / "refs.jsonl", [
        {"id": c["id"], "claims": [{"id": f"R{i}", "text": t} for i, t in enumerate(refs[c["id"]], 1)]} for c in cases
    ])
    write_json(root / "config.json", {"models": {"m": {"provider": "command", "command": ["true"]}},
                                      "roles": {"judges": ["m"], "chair": "m", "extractor": "m"}})
    with mock.patch.object(judges, "complete", side_effect=judge_by_text()):
        main(["judge", "--cases", str(root / "cases.jsonl"), "--answers", str(root / "answers.jsonl"),
              "--references", str(root / "refs.jsonl"), "--config", str(root / "config.json"),
              "--out", str(root / "judged.jsonl")])
    return read_jsonl(root / "judged.jsonl")


class PerLevelTest(unittest.TestCase):
    def test_avoided_topics_average_the_three_level_scores(self):
        records = negative(3, "explicit", verb="hid")
        case = case_with("avoided_topics", records, answer_format="json", count="open")
        answer = json.dumps({
            "domains": [{"domain": "Kitchen & Table", "reasoning": "r", "confidence": "high", "feedback": ["hid"]}],
            "categories": [{"category": "Mukbang", "reasoning": "r", "confidence": "high", "feedback": []}],
            "topics": [{"topic": f"wrong{i}", "reasoning": "r", "confidence": "low", "feedback": []} for i in range(4)],
        })
        refs = ["domain: Kitchen & Table", "category: Mukbang", *[f"topic: right{i}" for i in range(4)]]
        with tempfile.TemporaryDirectory() as tmp:
            row = run_judge(Path(tmp), [case], {case["id"]: answer}, {case["id"]: refs})[0]
        self.assertEqual(row["claim_levels"], ["domain", "category", "topic", "topic", "topic", "topic"])
        self.assertEqual(set(row["reference_levels"].values()), {"domain", "category", "topic"})
        self.assertAlmostEqual(scoring.judged_scores(row)["strict"]["f1"], 2 / 3)
        pooled = scoring.score_claims(row["claims"], row["reference_count"], row["edges"])["strict"]["f1"]
        self.assertAlmostEqual(pooled, 1 / 3)

    def test_feedback_must_be_shown_and_reasoning_reaches_the_support_judge(self):
        case = case_with("avoided_topics", negative(2, "explicit", verb="hid"), answer_format="json", count="open")
        answer = json.dumps({
            "domains": [{"domain": "Kitchen & Table", "reasoning": "Food posts were hidden.", "confidence": "high",
                         "feedback": ["hid"]}],
            "categories": [{"category": "Mukbang", "reasoning": "r", "confidence": "low", "feedback": ["muted creator"]}],
            "topics": [],
        })
        claims, _, checks = judges.candidate_claims(case, answer, MODEL)
        self.assertEqual(claims, ["domain: Kitchen & Table", "category: Mukbang"])
        self.assertEqual(checks, [True, False])
        self.assertEqual(judges.support_claims(case, answer, MODEL)[0], "domain: Kitchen & Table: Food posts were hidden.")


class StructuredRowTest(unittest.TestCase):
    def matrix_case(self):
        records = [{**r, "platform": "instagram" if i % 2 else "facebook"} for i, r in enumerate(activity(20))]
        return case_with("platform_comparison", records, answer_format="list", count=None)

    def test_matrix_rows_become_cells_and_follow_the_row_rules(self):
        case = self.matrix_case()
        answer = "\n".join([
            "- dogs | A=0 | B=3",      # two valid cells, one of them zero
            "- cats | A=2",            # missing a platform: both... the row is incomplete
            "- dogs | A=1 | B=1",      # repeats the dogs row
            "- birds | A=x | B=1",     # count is not an integer
        ])
        claims, _, checks = judges.candidate_claims(case, answer, MODEL)
        self.assertEqual(claims[:2], ["topic=dogs | platform=A | count=0", "topic=dogs | platform=B | count=3"])
        self.assertEqual(checks, [True, True, False, False, False, False, True])

    def test_creator_cap_counts_handles_and_citations_must_exist(self):
        records = activity(6)
        for r, handle in zip(records, ["@a", "@a", "@b", "@b", "@c", "@c"], strict=True):
            r["handle"] = handle
        case = case_with("creator_roster", records, answer_format="list", count="creators:2")
        answer = "- @a | nfl | 2 [E1, E2]\n- @a | football | 2\n- @b | pasta | 2 [E99]\n- @c | garden | 2"
        _, _, checks = judges.candidate_claims(case, answer, MODEL)
        self.assertEqual(checks, [True, True, False, False])

    def test_cross_signal_citations_come_from_the_compared_block(self):
        records = activity(12) + negative(3, "explicit")
        case = case_with("cross_signal", records, answer_format="list", count=None)
        answer = "\n".join([
            "- nfl | 4 | negative_signals | yes [N1]",
            "- pasta | 4 | negative_signals | yes [E1]",
            "- garden | 4 | negative_signals | no [N2]",
            "- cats | 4 | nowhere | no",
            "- travel | 4 | negative_signals | maybe",
        ])
        _, _, checks = judges.candidate_claims(case, answer, MODEL)
        self.assertEqual(checks, [True, False, False, False, False])
        schema = TASKS["cross_signal"]["output_schema"]["properties"]["checks"]["items"]["properties"]["records"]
        self.assertIn("empty when found is false", schema["description"])

    def test_matrix_scoring_credits_zero_versus_nonzero_and_reports_exact_counts(self):
        case = self.matrix_case()
        answer = "- dogs | A=0 | B=3\n- cats | A=2 | B=0\n- birds | A=1 | B=1"
        refs = ["topic=dogs | platform=A | count=0", "topic=dogs | platform=B | count=2",
                "topic=cats | platform=A | count=0", "topic=cats | platform=B | count=0"]
        with tempfile.TemporaryDirectory() as tmp:
            row = run_judge(Path(tmp), [case], {case["id"]: answer}, {case["id"]: refs})[0]
        # dogs A (0 vs 0) and dogs B (3 vs 2, both non-zero) and cats B agree; cats A (2 vs 0) does not.
        self.assertEqual(sorted(r for _, r, _ in row["edges"]), ["R1", "R2", "R4"])
        self.assertEqual(scoring.count_agreement(row), (2, 3))
        table = scoring.curriculum_table([row])[0]
        self.assertEqual(table["count_agreement"]["platform_comparison"], {"share": 2 / 3, "cells": 3})
        f1 = scoring.judged_scores(row)["strict"]
        self.assertAlmostEqual(f1["precision"], 3 / 6)
        self.assertAlmostEqual(f1["recall"], 3 / 4)

    def test_creator_roster_credits_exact_counts_only(self):
        records = activity(6)
        for r, handle in zip(records, ["@a", "@a", "@b", "@b", "@c", "@c"], strict=True):
            r["handle"] = handle
        case = case_with("creator_roster", records, answer_format="json", count="creators:6")
        answer = json.dumps({"creators": [
            {"handle": "@a", "recurring_topics": [{"topic": "nfl", "count": 2}, {"topic": "football", "count": 3}]},
        ]})
        refs = ["handle=@a | topic=nfl | count=2", "handle=@a | topic=football | count=2"]
        with tempfile.TemporaryDirectory() as tmp:
            row = run_judge(Path(tmp), [case], {case["id"]: answer}, {case["id"]: refs})[0]
        self.assertEqual([r for _, r, _ in row["edges"]], ["R1"])


class RankAgreementTest(unittest.TestCase):
    def test_kendall_tau_b(self):
        self.assertAlmostEqual(scoring.kendall_tau_b([1, 2, 3], [1, 2, 3]), 1.0)
        self.assertAlmostEqual(scoring.kendall_tau_b([1, 2, 3], [3, 2, 1]), -1.0)
        self.assertAlmostEqual(scoring.kendall_tau_b([1, 2, 3, 4], [1, 3, 2, 4]), 4 / 6)
        self.assertAlmostEqual(scoring.kendall_tau_b([1, 1, 2], [1, 2, 3]), 2 / (3 * 2) ** 0.5)
        self.assertIsNone(scoring.kendall_tau_b([1], [1]))

    def test_ranked_specifics_report_rank_agreement(self):
        case = case_with("specifics_by_support", activity(20), source="gistbench", answer_format="json", count=None)
        answer = json.dumps({"ranking": [
            {"rank": 1, "interest": "nfl", "support": 4}, {"rank": 2, "interest": "pasta", "support": 4},
            {"rank": 3, "interest": "garden", "support": 4}, {"rank": 4, "interest": "unknown", "support": 2},
        ]})
        refs = ["pasta", "nfl", "garden"]
        with tempfile.TemporaryDirectory() as tmp:
            row = run_judge(Path(tmp), [case], {case["id"]: answer}, {case["id"]: refs})[0]
        self.assertEqual(row["claim_ranks"], [1, 2, 3, 4])
        self.assertAlmostEqual(scoring.rank_agreement(row), 1 / 3)
        table = scoring.curriculum_table([row])[0]
        self.assertEqual(table["rank_agreement"]["specifics_by_support"]["n"], 1)

    def test_domain_caps_apply_only_when_set(self):
        answer = json.dumps({"items": [{"domain": "Athletics & Competition", "interest": f"team {i}", "support": 1}
                                       for i in range(6)]})
        for count, expected in (("per_domain:4", [True] * 4 + [False] * 2), ("open", [True] * 6)):
            case = case_with("domains_to_specifics", activity(20), source="gistbench", answer_format="json", count=count)
            self.assertEqual(judges.candidate_claims(case, answer, MODEL)[2], expected)


class ReferenceCitationTest(unittest.TestCase):
    def test_writer_citations_must_name_records_shown(self):
        case = case_with("interests_from_activity", activity(20), source="gistbench")
        replies = {
            "write": json.dumps({"claims": [{"text": "NFL", "evidence": ["E1", "E999"]},
                                            {"text": "Ghost", "evidence": ["E999"]}, "Plain"]}),
        }

        def reply(model, prompt):
            if "Decide every proposal" in prompt:
                return json.dumps({"decisions": [{"proposal": p, "action": "retain"}
                                                 for p in re.findall(r"^(P\d+):", prompt, re.M)]})
            if "Report decisions" in prompt:
                return '{"wrong": [], "missing": [{"text": "Missing", "evidence": ["X1"]}]}'
            return replies["write"]

        with mock.patch.object(references, "complete", side_effect=reply):
            result = references.build_reference(case, [MODEL], MODEL, MODEL)
        # Invalid citations are dropped; the checker decides uncited claims against the evidence.
        self.assertEqual(sorted((c["text"], tuple(c["evidence"])) for c in result["claims"]),
                         [("Ghost", ()), ("Missing", ()), ("NFL", ("E1",)), ("Plain", ())])
        self.assertEqual({c["text"] for c in result["claims"]}, {"NFL", "Ghost", "Plain", "Missing"})
        self.assertEqual({c["text"] for c in result["invalid_citations"]}, {"NFL", "Ghost", "Missing"})
        self.assertEqual(list(case["evidence"]), ["block 1"])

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
            case = case_with(task, activity(20), source="gistbench")
            with mock.patch.object(references, "complete", side_effect=reply):
                references.build_reference(case, [MODEL], MODEL, MODEL)
            self.assertGreaterEqual(len(prompts), 3)
            self.assertTrue(all(("<taxonomy>" in p) == shown for p in prompts), task)

    def test_a_writer_reply_cut_off_after_retries_keeps_its_complete_claims(self):
        case = case_with("interests_from_activity", activity(20), source="gistbench")
        cut = '{"claims": [{"text": "NFL", "evidence": ["E1"]}, {"text": "Pas'

        def fake_complete(model, prompt, retries=4, cut_off_ok=False, system=None):
            if "Decide every proposal" in prompt:
                return json.dumps({"decisions": [{"proposal": p, "action": "retain"}
                                                 for p in re.findall(r"^(P\d+):", prompt, re.M)]})
            if "Report decisions" in prompt:
                return '{"wrong": [], "missing": []}'
            if not cut_off_ok:
                raise CallError("writer: reply cut off at the token limit")
            return cut

        with mock.patch.object(references, "complete", side_effect=fake_complete):
            result = references.build_reference(case, [MODEL], MODEL, MODEL)
        self.assertEqual([c["text"] for c in result["claims"]], ["NFL"])
        self.assertEqual(result["failed_writers"], [])

    def test_citation_required_units_need_a_valid_citation(self):
        case = case_with("interests_from_activity", activity(20), source="gistbench", answer_format="json",
                         citation_mode="required", count="open")
        answer = '{"interests": [{"interest": "NFL", "records": ["E1"]}, {"interest": "Pasta", "records": []}]}'
        self.assertEqual(judges.candidate_claims(case, answer, MODEL)[2], [True, False])
        case["citation_mode"] = "disabled"
        self.assertEqual(judges.candidate_claims(case, '{"interests": [{"interest": "NFL"}]}', MODEL)[2], [True])

    def test_candidate_units_keep_their_citations(self):
        task = TASKS["interests_from_activity"]
        from biollm.parsing import scored_units

        units = scored_units(task, "json", '{"interests": [{"interest": "NFL", "records": ["E1", "E3"]}]}')
        self.assertEqual(units[0]["records"], ["E1", "E3"])
        units = scored_units(task, "list", "- NFL | American Football [E2, E5]")
        self.assertEqual(units[0]["records"], ["E2", "E5"])


class SensitiveRequestTest(unittest.TestCase):
    def test_normalised_matching(self):
        for text in ("@ai more break-up advice", "@ai more breakups", "@ai Break Up stories", "@ai more BREAKUP!!"):
            self.assertTrue(data.sensitive(text), text)
        self.assertTrue(data.sensitive("@ai more of these", ["#GetExBack"]))
        self.assertFalse(data.sensitive("@ai more next-level dunks"))

    def test_stop_requests_follow_the_action_id_not_the_display_value(self):
        from test_evidence import persona_item, write_persona

        actions = json.loads(json.dumps(data.ACTIONS))
        actions["PersonaMem-v3_negative"]["at_ai_stop_recommending"] = "asked to halt"
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(data, "ACTIONS", actions):
            folder = Path(tmp) / "1"
            write_persona(folder, {"instagram": [
                persona_item("at_ai_stop_recommending", "explicit_negative", tags=["#Drama"], message="@ai stop crime drama"),
                persona_item("at_ai_stop_recommending", "explicit_negative", hours=1, tags=["#Tips"],
                             message="@ai stop the break-up content"),
            ]})
            records, _ = data.personamem_evidence(folder)
        self.assertEqual([(r["verb"], r.get("topic")) for r in records], [("asked to halt", "crime drama")])


class EligibilityTest(unittest.TestCase):
    def test_platform_comparison_counts_records_shown(self):
        records = [{**r, "platform": "instagram"} for r in activity(10)]
        extra = [{**r, "id": 900 + i, "platform": "facebook", "topics": []} for i, r in enumerate(activity(9))]
        extra.append({**activity(1)[0], "id": 999, "platform": "facebook"})
        self.assertFalse(data.eligible("platform_comparison", evidence(records + extra, "personamem")))
        shown = [{**r, "id": 700 + i, "platform": "facebook"} for i, r in enumerate(activity(8))]
        self.assertTrue(data.eligible("platform_comparison", evidence(records + shown, "personamem")))

    def test_next_item_with_tied_times_keeps_earlier_records(self):
        records = activity(25)
        tied = records[-1]["time"]
        for r in records[-5:]:
            r["time"] = tied
        cut, held = data.hold_out_newest("gistbench", 1, records, "")
        self.assertEqual(len(cut["records"]), 24)
        self.assertTrue(data.eligible("next_item_caption", cut))
        lines = data.view(cut, ["activity"])[0]["activity"]
        self.assertTrue(lines[0].startswith("E1 | days_ago=0"))


class OverlapTest(unittest.TestCase):
    def test_users_whose_history_is_drawn_from_a_held_out_user_never_train(self):
        """A persona built from a subset of a held-out GISTBench user's items is excluded, without
        any assumption that the two datasets' user IDs correspond."""
        from test_end_to_end import write_datasets

        from biollm import curriculum

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_datasets(root)
            loaded = {"gistbench": data.load("gistbench", root)}
            borrowed = sorted(data.interacted_items(loaded["gistbench"][5][0]))
            folder = root / "personamem" / "2"
            for app in ("instagram", "facebook", "threads"):
                items = json.loads((folder / f"{app}.json").read_text())
                for n, item in enumerate(items):  # the persona's history is drawn from user 5's
                    item["source_object_id"] = borrowed[n % len(borrowed)]
                (folder / f"{app}.json").write_text(json.dumps(items))
            rows = [{"id": i["interface_id"], "configuration": i["configuration_id"], "template": i["task"]["instruction"]}
                    for i in curriculum.interfaces() if i["configuration_id"] == "creator_portrait.json.required"]
            write_jsonl(root / "templates.jsonl", rows)
            examples = curriculum.build_examples(root, root / "templates.jsonl", {("gistbench", 5)}, 10, 0, 0, 0)
            users = {r["id"].rsplit("-", 1)[-1] for r in examples}
            self.assertNotIn("pm2", users)
            self.assertIn("pm1", users)
            blocked = data.users_sharing_items({"personamem": data.load("personamem", root)}, {("gistbench", 5)}, root)
            self.assertEqual(blocked, {("personamem", 2)})
            cases = data.build_cases("creator_portrait", None, root, 5, root / "cases.jsonl", exclude={("gistbench", 5)})
            self.assertNotIn(2, [c["user"] for c in cases])


class SameIdTest(unittest.TestCase):
    def test_a_held_out_id_in_one_dataset_does_not_exclude_the_same_id_in_another(self):
        from test_end_to_end import write_datasets

        from biollm import curriculum

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_datasets(root)
            rows = [{"id": i["interface_id"], "configuration": i["configuration_id"], "template": i["task"]["instruction"]}
                    for i in curriculum.interfaces() if i["configuration_id"] == "activity_pattern.json.required"]
            write_jsonl(root / "templates.jsonl", rows)
            examples = curriculum.build_examples(root, root / "templates.jsonl", {("gistbench", 3)}, 50, 0, 0, 0)
        users = {r["id"].rsplit("-", 1)[-1] for r in examples}
        self.assertIn("pm3", users)
        self.assertNotIn("gb3", users)
        self.assertIn("gb4", users)


class RankResumeTest(unittest.TestCase):
    def test_a_changed_case_is_ranked_again(self):
        case = case_with("next_item_caption", activity(22), source="gistbench", answer_format="prose")
        calls = []

        def reply(model, prompt):
            calls.append(prompt)
            return json.dumps({"choice": re.findall(r"^(V\d{3}):", prompt, re.M)[0]})

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_jsonl(root / "answers.jsonl", [{"id": "m:c", "case": case["id"], "model": "m", "response": "A clip."}])
            write_jsonl(root / "pools.jsonl", [{"id": case["id"], "captions": ["a", "b"], "short": True}])
            write_json(root / "config.json", {"models": {"m": {"provider": "command", "command": ["true"]}},
                                              "roles": {"ranker": "m"}})
            args = ["rank", "--cases", str(root / "cases.jsonl"), "--answers", str(root / "answers.jsonl"),
                    "--pools", str(root / "pools.jsonl"), "--config", str(root / "config.json"),
                    "--out", str(root / "ranked.jsonl")]
            with mock.patch.object(judges, "complete", side_effect=reply):
                write_jsonl(root / "cases.jsonl", [case])
                main(args)
                first = len(calls)
                main(args)
                self.assertEqual(len(calls), first)
                changed = case_with("next_item_caption", activity(23), source="gistbench", answer_format="prose")
                write_jsonl(root / "cases.jsonl", [{**changed, "id": case["id"]}])
                main(args)
            self.assertGreater(len(calls), first)


class RetryBoundaryTest(unittest.TestCase):
    """The SDK clients do not retry, so a failing endpoint sees exactly the wrapper's attempts."""

    def serve(self, status: int):
        hits = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                hits.append(self.path)
                self.rfile.read(int(self.headers.get("content-length", 0)))
                self.send_response(status)
                self.send_header("content-type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"error": {"message": "unavailable", "type": "overloaded_error"}}')

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_address[1]}", hits

    def test_openai_compatible_and_anthropic_endpoints(self):
        for provider, suffix in (("vllm", "/v1"), ("anthropic", "")):
            with self.subTest(provider=provider):
                url, hits = self.serve(503)
                model = Model(name=provider, provider=provider, model="x", base_url=url + suffix, timeout=10)
                with mock.patch.dict("os.environ", {"ANTHROPIC_API_KEY": "test"}), \
                     mock.patch.object(llm.STOP, "wait", return_value=False), \
                     mock.patch.object(llm, "_client", llm._clients()):
                    with self.assertRaises(CallError):
                        llm.complete(model, "hi")
                self.assertEqual(len(hits), 4)
                url, hits = self.serve(400)
                model = Model(name=provider, provider=provider, model="x", base_url=url + suffix, timeout=10)
                with mock.patch.dict("os.environ", {"ANTHROPIC_API_KEY": "test"}), \
                     mock.patch.object(llm, "_client", llm._clients()):
                    with self.assertRaises(Exception):
                        llm.complete(model, "hi")
                self.assertEqual(len(hits), 1)


class BootstrapTest(unittest.TestCase):
    def test_both_endpoints_interpolate_between_draws(self):
        draws = iter([[0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 1], [0, 1, 1, 1], [1, 1, 1, 1]])

        class Fixed:
            def __init__(self, seed):
                pass

            def choices(self, values, k):
                return next(draws)

        with mock.patch.object(scoring.random, "Random", Fixed):
            interval = scoring.bootstrap([0.0, 1.0, 0.0, 1.0], resamples=5)
        # Sorted draw means 0, .25, .5, .75, 1: the 2.5% point is 0.1 of the way from 0 to .25 and
        # the 97.5% point 0.9 of the way from .75 to 1.
        self.assertAlmostEqual(interval["lower"], 0.025)
        self.assertAlmostEqual(interval["upper"], 0.975)


class CreatorCountTest(unittest.TestCase):
    def test_engagement_counts_cover_the_records_shown(self):
        records = activity(130)
        for r in records:
            r["handle"] = "@old" if r["id"] < 30 else "@new"
        blocks, _ = data.view(evidence(records, "personamem"), ["creators"])
        counts = {data.record_fields(line)["handle"]: int(data.record_fields(line)["engagements"]) for line in blocks["creators"]}
        # Only the newest 120 activity records are shown: 100 by @new and 20 by @old.
        self.assertEqual(counts, {"@new": 100, "@old": 20})


class PlatformNameTest(unittest.TestCase):
    def test_kuairec_platform_names_and_creator_handles(self):
        self.assertEqual(data.topics(["#快手热门", "#KuaishouLive", "#猫", "#fblifestyle"]), ["猫", "fblifestyle"])
        self.assertTrue(data.handle_names_platform("@instagram.daily"))
        self.assertTrue(data.handle_names_platform("@threadsofhope"))
        self.assertFalse(data.handle_names_platform("@catnaps"))

    def test_extended_sensitive_topics(self):
        for text in ("@ai more paternity test reveals", "@ai more weight-loss journeys", "@ai more race and ethnicity talk",
                     "@ai more thirst traps", "@ai family secrets please"):
            self.assertTrue(data.sensitive(text), text)
        self.assertFalse(data.sensitive("@ai more weightlifting form tips"))


class DownloadRetryTest(unittest.TestCase):
    def test_rate_limits_and_server_errors_are_retried(self):
        import io
        import urllib.error

        responses = [urllib.error.HTTPError("u", 503, "busy", {}, None), urllib.error.HTTPError("u", 429, "slow", {}, None),
                     io.BytesIO(b"data")]

        def opener(url, timeout):
            item = responses.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

        with tempfile.TemporaryDirectory() as tmp, mock.patch("urllib.request.urlopen", side_effect=opener), \
             mock.patch.object(data.time, "sleep") as slept:
            path = data._fetch("https://example.invalid/f", Path(tmp) / "f")
            self.assertEqual(path.read_bytes(), b"data")
        self.assertEqual([c.args[0] for c in slept.call_args_list], [5, 10])
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch("urllib.request.urlopen", side_effect=urllib.error.HTTPError("u", 404, "gone", {}, None)), \
             mock.patch.object(data.time, "sleep") as slept:
            with self.assertRaises(urllib.error.HTTPError):
                data._fetch("https://example.invalid/f", Path(tmp) / "f")
        slept.assert_not_called()


class TeacherTemperatureTest(unittest.TestCase):
    def test_targets_run_the_teacher_at_temperature_zero(self):
        from biollm import curriculum

        seen = []
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_jsonl(root / "examples.jsonl", [{"id": "x", "family": "f", "prompt": "p"}])
            write_json(root / "config.json", {"models": {"t": {"provider": "command", "command": ["true"], "temperature": 0.7}},
                                              "roles": {"teacher": "t"}})
            with mock.patch.object(curriculum, "complete", side_effect=lambda m, p: seen.append(m.temperature) or "target"):
                main(["targets", "--examples", str(root / "examples.jsonl"), "--config", str(root / "config.json"),
                      "--out", str(root / "targets.jsonl"), "--train", str(root / "train.jsonl")])
        self.assertEqual(seen, [0.0])

    def test_a_teacher_reply_cut_off_at_the_token_limit_is_left_out(self):
        from biollm import curriculum
        from biollm.llm import CallError

        def reply(model, prompt):
            if prompt == "long":
                raise CallError("t: reply cut off at the token limit")
            return "target"

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_jsonl(root / "examples.jsonl", [{"id": "x", "family": "f", "prompt": "long"}, {"id": "y", "family": "f", "prompt": "p"}])
            write_json(root / "config.json", {"models": {"t": {"provider": "command", "command": ["true"]}}, "roles": {"teacher": "t"}})
            with mock.patch.object(curriculum, "complete", side_effect=reply):
                main(["targets", "--examples", str(root / "examples.jsonl"), "--config", str(root / "config.json"),
                      "--out", str(root / "targets.jsonl"), "--train", str(root / "train.jsonl")])
            self.assertEqual([r["prompt"] for r in read_jsonl(root / "train.jsonl")], ["p"])

    def test_training_data_is_not_distilled_from_openai_anthropic_or_google(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_jsonl(root / "examples.jsonl", [{"id": "x", "family": "f", "prompt": "p"}])
            teachers = [
                {"provider": "openai", "model": "gpt-5.6"},
                {"provider": "anthropic", "model": "claude-opus-5-5"},
                {"provider": "gemini", "model": "gemini-2.5-pro"},
                {"provider": "command", "command": ["claude", "-p"]},
                {"provider": "command", "command": ["sh", "-c", "codex exec - 2>/dev/null"]},
            ]
            for spec in teachers:
                write_json(root / "config.json", {"models": {"t": spec}, "roles": {"teacher": "t"}})
                for argv in (["targets", "--examples", str(root / "examples.jsonl"), "--out", str(root / "t.jsonl"), "--train", str(root / "p.jsonl")],
                             ["templates", "--out", str(root / "templates.jsonl")]):
                    with self.assertRaises(SystemExit) as raised:
                        main([*argv, "--config", str(root / "config.json")])
                    self.assertIn("not distilled", str(raised.exception), spec)


class ConfigTest(unittest.TestCase):
    def test_version_and_training_defaults(self):
        import biollm

        repo = Path(__file__).resolve().parents[1]
        self.assertEqual(biollm.__version__, "1.0.0")
        self.assertIn('version = "1.0.0"', (repo / "pyproject.toml").read_text())
        train = read_json(repo / "configs" / "train.json")
        self.assertEqual((train["batch_size"], train["gradient_accumulation_steps"], train["logging_steps"]), (2, 8, 25))
        self.assertEqual((train["learning_rate"], train["warmup_steps"], train["epochs"]), (5e-6, 100, 3))

    def test_candidate_token_limits(self):
        self.assertEqual(Model(name="x", provider="vllm").max_tokens, 6000)


if __name__ == "__main__":
    unittest.main()
