# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Claim scores under the three credit rules, per-level and structured scores, tables and bootstrap intervals."""

import json
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from biollm import scoring
from biollm.scoring import (
    bootstrap,
    curriculum_table,
    interest_table,
    maximum_matching,
    rank_table,
    score_claims,
    support_table,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from helpers import activity, case_with, negative, run_judge


class FixedRandom:
    """Stands in for ``random.Random`` in ``bootstrap``: each draw returns the next sample given."""

    def __init__(self, draws):
        self.draws = iter(draws)

    def __call__(self, seed):
        return self

    def choices(self, values, k):
        return next(self.draws)


class ScoreClaimsTest(unittest.TestCase):
    def test_rules_credit_their_relations(self):
        edges = [(1, "R1", "right"), (2, "R2", "too_specific"), (3, "R3", "too_broad")]
        scores = score_claims(["a", "b", "c", "d"], 5, edges)
        self.assertEqual([scores[r]["matches"] for r in ("strict", "narrower", "broader")], [1, 2, 2])
        self.assertAlmostEqual(scores["narrower"]["precision"], 0.5)
        self.assertAlmostEqual(scores["narrower"]["recall"], 0.4)

    def test_each_rule_takes_its_own_one_to_one_assignment(self):
        edges = [(1, "R1", "too_specific"), (2, "R1", "right"), (2, "R2", "too_broad"), (3, "R2", "too_specific")]
        scores = score_claims(["a", "b", "c"], 2, edges)
        self.assertEqual(scores["strict"]["matches"], 1)
        self.assertEqual(scores["narrower"]["matches"], 2)
        self.assertEqual(scores["broader"]["matches"], 1)
        self.assertAlmostEqual(scores["narrower"]["f1"], 2 * (2 / 3) * 1.0 / (2 / 3 + 1.0))

    def test_matching_is_maximum_and_one_to_one(self):
        self.assertEqual(maximum_matching([(1, "A"), (1, "B"), (2, "A")]), 2)
        self.assertEqual(score_claims(["a", "b"], 1, [(1, "R1", "right"), (2, "R1", "right")])["strict"]["matches"], 1)

    def test_equivalent_predictions_share_one_match(self):
        edges = [(1, "R1", "right"), (2, "R1", "right"), (2, "R2", "too_broad")]
        self.assertEqual(score_claims(["a", "b"], 2, edges)["broader"]["matches"], 1)

    def test_repeated_labels_share_one_match_but_count_in_precision(self):
        labels = ["Fashion trends", "Recipes", " fashion  TRENDS "]
        edges = [
            (1, "R1", "too_broad"),
            (1, "R2", "too_broad"),
            (2, "R3", "right"),
            (3, "R1", "too_broad"),
            (3, "R2", "too_broad"),
        ]
        scores = score_claims(labels, 4, edges)
        self.assertEqual(scores["broader"]["matches"], 2)
        self.assertAlmostEqual(scores["broader"]["precision"], 2 / 3)

    def test_failed_extraction_and_empty_reference_score_zero(self):
        for claims, refs in ((None, 3), (["a"], 0)):
            self.assertTrue(all(v["f1"] == 0 for v in score_claims(claims, refs, []).values()))

    def test_no_claims_no_references_or_no_edges_score_zero(self):
        for claims, references, edges in ((None, 2, []), ([], 2, []), (["a"], 0, []), (["a"], 2, [])):
            with self.subTest(claims=claims, references=references):
                self.assertTrue(all(v["f1"] == 0 for v in score_claims(claims, references, edges).values()))


class TaskRuleTest(unittest.TestCase):
    """Per-level scores, structured rows, rank agreement and exact counts."""

    def test_avoided_topics_average_the_three_level_scores(self):
        records = negative(3, "explicit", verb="hid")
        made = case_with("avoided_topics", records, answer_format="json", count="open")
        answer = json.dumps(
            {
                "domains": [{"domain": "Kitchen & Table", "reasoning": "r", "confidence": "high", "feedback": ["hid"]}],
                "categories": [{"category": "Mukbang", "reasoning": "r", "confidence": "high", "feedback": []}],
                "topics": [
                    {"topic": f"wrong{i}", "reasoning": "r", "confidence": "low", "feedback": []} for i in range(4)
                ],
            }
        )
        refs = ["domain: Kitchen & Table", "category: Mukbang", *[f"topic: right{i}" for i in range(4)]]
        with tempfile.TemporaryDirectory() as tmp:
            row = run_judge(Path(tmp), [made], {made["id"]: answer}, {made["id"]: refs})[0]
        self.assertEqual(row["claim_levels"], ["domain", "category", "topic", "topic", "topic", "topic"])
        self.assertEqual(set(row["reference_levels"].values()), {"domain", "category", "topic"})
        self.assertAlmostEqual(scoring.judged_scores(row)["strict"]["f1"], 2 / 3)
        pooled = scoring.score_claims(row["claims"], row["reference_count"], row["edges"])["strict"]["f1"]
        self.assertAlmostEqual(pooled, 1 / 3)

    def test_matrix_scoring_credits_zero_versus_nonzero_and_reports_exact_counts(self):
        records = [{**r, "platform": "instagram" if i % 2 else "facebook"} for i, r in enumerate(activity(20))]
        made = case_with("platform_comparison", records, answer_format="list", count=None)
        answer = "- dogs | A=0 | B=3\n- cats | A=2 | B=0\n- birds | A=1 | B=1"
        refs = [
            "topic=dogs | platform=A | count=0",
            "topic=dogs | platform=B | count=2",
            "topic=cats | platform=A | count=0",
            "topic=cats | platform=B | count=0",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            row = run_judge(Path(tmp), [made], {made["id"]: answer}, {made["id"]: refs})[0]
        # dogs A (0 vs 0) and dogs B (3 vs 2, both non-zero) and cats B agree; cats A (2 vs 0) does not.
        self.assertEqual(sorted(r for _, r, _ in row["edges"]), ["R1", "R2", "R4"])
        self.assertEqual(scoring.count_agreement(row), (2, 3))
        table = scoring.curriculum_table([row])[0]
        self.assertEqual(table["count_agreement"]["platform_comparison"], {"share": 2 / 3, "cells": 3})
        f1 = scoring.judged_scores(row)["strict"]
        self.assertAlmostEqual(f1["precision"], 3 / 6)
        self.assertAlmostEqual(f1["recall"], 3 / 4)

    def test_kendall_tau_b_handles_ties_and_undefined_rankings(self):
        self.assertAlmostEqual(scoring.kendall_tau_b([1, 2, 3], [1, 2, 3]), 1.0)
        self.assertAlmostEqual(scoring.kendall_tau_b([1, 2, 3], [3, 2, 1]), -1.0)
        self.assertAlmostEqual(scoring.kendall_tau_b([1, 2, 3, 4], [1, 3, 2, 4]), 4 / 6)
        self.assertAlmostEqual(scoring.kendall_tau_b([1, 1, 2], [1, 2, 3]), 2 / (3 * 2) ** 0.5)
        self.assertIsNone(scoring.kendall_tau_b([1], [1]))

    def test_ranked_specifics_report_rank_agreement(self):
        made = case_with("specifics_by_support", activity(20), source="gistbench", answer_format="json", count=None)
        answer = json.dumps(
            {
                "ranking": [
                    {"rank": 1, "interest": "nfl", "support": 4},
                    {"rank": 2, "interest": "pasta", "support": 4},
                    {"rank": 3, "interest": "garden", "support": 4},
                    {"rank": 4, "interest": "unknown", "support": 2},
                ]
            }
        )
        refs = ["pasta", "nfl", "garden"]
        with tempfile.TemporaryDirectory() as tmp:
            row = run_judge(Path(tmp), [made], {made["id"]: answer}, {made["id"]: refs})[0]
        self.assertEqual(row["claim_ranks"], [1, 2, 3, 4])
        self.assertAlmostEqual(scoring.rank_agreement(row), 1 / 3)
        table = scoring.curriculum_table([row])[0]
        self.assertEqual(table["rank_agreement"]["specifics_by_support"]["n"], 1)


class TableTest(unittest.TestCase):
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

    def test_recall_is_averaged_per_case_not_pooled(self):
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
            {"source": "s", "task": "t", "model": "m", "case": "b", "claims": ["y"], "reference_count": 3, "edges": []},
        ]
        strict = next(c for c in scoring.interest_table(rows) if c["rule"] == "strict")
        self.assertAlmostEqual(strict["recall"], 0.5)
        self.assertNotAlmostEqual(strict["recall"], 1 / 4)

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

    def test_paired_differences_use_shared_cases_with_unequal_family_sizes(self):
        def row(model, case_id, task, hit):
            return {
                "model": model,
                "case": case_id,
                "task": task,
                "claims": ["x"],
                "reference_count": 1,
                "edges": [(1, "R1", "right")] if hit else [],
            }

        rows = [
            row("a", "1", "t1", True),
            row("a", "2", "t1", True),
            row("a", "3", "t1", False),
            row("a", "4", "t2", False),
            row("b", "1", "t1", False),
            row("b", "4", "t2", True),
            row("b", "5", "t2", True),
        ]
        cells = {c["model"]: c for c in scoring.curriculum_table(rows, reference_model="a")}
        self.assertAlmostEqual(cells["a"]["f1"], (2 / 3 + 0) / 2)
        self.assertAlmostEqual(cells["b"]["f1"], (0 + 1) / 2)
        # Paired on the shared cases 1 (t1) and 4 (t2): differences 1 and -1, one per family.
        self.assertAlmostEqual(cells["b"]["paired_difference"]["mean"], 0.0)
        self.assertEqual(cells["b"]["paired_difference"]["n"], 2)

    def test_next_item_rank_score_is_normalized_by_the_options(self):
        cell = rank_table([{"model": "m", "rank": 4, "options": 16}, {"model": "m", "rank": 16, "options": 16}])[0]
        self.assertAlmostEqual(cell["score"], ((16 - 4) / 15 + 0) / 2)
        self.assertAlmostEqual(cell["rank"], 10)

    def test_rank_scores_use_the_pool_size(self):
        cell = scoring.rank_table([{"model": "m", "rank": 4, "options": 15}])[0]
        self.assertAlmostEqual(cell["score"], 11 / 14)
        short = scoring.rank_table([{"model": "m", "rank": 2, "options": 8}])[0]
        self.assertAlmostEqual(short["score"], 6 / 7)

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

    def test_tables_for_interest_curriculum_support_and_rank(self):
        row = {
            "source": "gistbench",
            "model": "m",
            "claims": ["a"],
            "reference_count": 1,
            "edges": [(1, "R1", "right")],
            "case": "c1",
            "task": "domains_to_specifics",
        }
        self.assertAlmostEqual(interest_table([row])[0]["f1"], 1.0)
        other = {**row, "model": "n", "edges": []}
        cells = {c["model"]: c for c in curriculum_table([row, other], reference_model="m")}
        self.assertAlmostEqual(cells["n"]["paired_difference"]["mean"], 1.0)
        judged = [
            {
                "model": "m",
                "judgments": [
                    {"verdict": "supported", "substantive": True},
                    {"verdict": "not_established", "substantive": True},
                    {"verdict": "supported", "substantive": False},
                ],
            }
        ]
        self.assertAlmostEqual(support_table(judged)[0]["precision"], 0.5)
        self.assertAlmostEqual(rank_table([{"model": "m", "rank": 1, "options": 16}])[0]["score"], 1.0)

    def test_tables_do_not_depend_on_row_order(self):
        rows = [
            {
                "model": "m",
                "case": f"c{n}",
                "task": f"t{n % 3}",
                "source": "s",
                "claims": ["a"],
                "reference_count": 1 + n % 4,
                "edges": [(1, "R1", "right")] if n % 2 else [],
            }
            for n in range(30)
        ]
        shuffled = rows[:]
        random.Random(1).shuffle(shuffled)
        self.assertEqual(scoring.interest_table(rows), scoring.interest_table(shuffled))
        self.assertEqual(scoring.curriculum_table(rows), scoring.curriculum_table(shuffled))


class BootstrapTest(unittest.TestCase):
    def test_bootstrap_is_deterministic_for_a_seed(self):
        rng = random.Random(1)
        values = [rng.random() for _ in range(50)]
        self.assertEqual(bootstrap(values, resamples=300, seed=7), bootstrap(values, resamples=300, seed=7))
        self.assertNotEqual(bootstrap(values, resamples=300, seed=7), bootstrap(values, resamples=300, seed=8))
        self.assertEqual(bootstrap([])["n"], 0)

    def test_bootstrap_brackets_mean_and_strata_weight_equally(self):
        interval = bootstrap([0.0, 1.0, 1.0, 1.0], resamples=500)
        self.assertLessEqual(interval["lower"], interval["mean"])
        self.assertGreaterEqual(interval["upper"], interval["mean"])
        self.assertAlmostEqual(bootstrap([0.0, 0.0, 0.0, 1.0], strata="aaab", resamples=10)["mean"], 0.5)

    def test_interval_endpoints_with_a_fixed_resample_sequence(self):
        draws = [[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]]
        with mock.patch.object(scoring.random, "Random", FixedRandom(draws)):
            interval = scoring.bootstrap([0.0, 1.0], resamples=5)
        # Draw means sorted: 0, 0, 0.5, 0.5, 1; 2.5% and 97.5% points interpolate over 4 gaps.
        self.assertAlmostEqual(interval["lower"], 0.0)
        self.assertAlmostEqual(interval["upper"], 0.5 + (1 - 0.5) * (0.975 * 4 - 3))
        self.assertAlmostEqual(interval["mean"], 0.5)

    def test_both_endpoints_interpolate_between_draws(self):
        draws = [[0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 1], [0, 1, 1, 1], [1, 1, 1, 1]]
        with mock.patch.object(scoring.random, "Random", FixedRandom(draws)):
            interval = scoring.bootstrap([0.0, 1.0, 0.0, 1.0], resamples=5)
        # Sorted draw means 0, .25, .5, .75, 1: the 2.5% point is 0.1 of the way from 0 to .25 and
        # the 97.5% point 0.9 of the way from .75 to 1.
        self.assertAlmostEqual(interval["lower"], 0.025)
        self.assertAlmostEqual(interval["upper"], 0.975)


if __name__ == "__main__":
    unittest.main()
