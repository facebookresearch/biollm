# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import unittest

from biollm.scoring import (
    bootstrap,
    curriculum_table,
    interest_table,
    maximum_matching,
    rank_table,
    score_claims,
    support_table,
)


class ScoreClaimsTest(unittest.TestCase):
    def test_rules_credit_their_relations(self):
        edges = [(1, "R1", "right"), (2, "R2", "too_specific"), (3, "R3", "too_broad")]
        scores = score_claims(["a", "b", "c", "d"], 5, edges)
        self.assertEqual([scores[r]["matches"] for r in ("strict", "narrower", "broader")], [1, 2, 2])
        self.assertAlmostEqual(scores["narrower"]["precision"], 0.5)
        self.assertAlmostEqual(scores["narrower"]["recall"], 0.4)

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


class TablesTest(unittest.TestCase):
    def test_bootstrap_brackets_mean_and_strata_weight_equally(self):
        interval = bootstrap([0.0, 1.0, 1.0, 1.0], resamples=500)
        self.assertLessEqual(interval["lower"], interval["mean"])
        self.assertGreaterEqual(interval["upper"], interval["mean"])
        self.assertAlmostEqual(bootstrap([0.0, 0.0, 0.0, 1.0], strata="aaab", resamples=10)["mean"], 0.5)

    def test_tables(self):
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


if __name__ == "__main__":
    unittest.main()
