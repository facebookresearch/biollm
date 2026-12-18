# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Reading model replies: JSON repair, scored units of JSON and list answers, spans and citations."""

import unittest

from biollm.parsing import extract_json, json_units, scored_units
from biollm.spec import MAIN_TASK, TASKS

MAIN = TASKS[MAIN_TASK]


class ExtractJsonTest(unittest.TestCase):
    def test_a_malformed_object_with_the_key_is_an_error_not_its_inner_object(self):
        bad = '{"decisions": [{"proposal": "P1", "action": "retain", "reason": "x "y" z"}]}'
        with self.assertRaises(ValueError):
            extract_json(bad, "decisions")
        self.assertEqual([u["text"] for u in json_units(MAIN, 'Signal [3]: {"interests": [{"interest": "x"}]}')], ["x"])

    def test_json_is_found_after_prose_with_brackets_and_escaped_quotes(self):
        self.assertEqual(extract_json('Based on [E014] and [3]: {"claims": ["x"]}', "claims"), {"claims": ["x"]})
        self.assertEqual(extract_json(r'{"claims": ["say \"x,]\" ok"]}', "claims"), {"claims": ['say "x,]" ok']})
        self.assertEqual(extract_json('[{"a": 1}, {"b":'), [{"a": 1}])
        self.assertEqual(json_units(MAIN, '{"interests": [], "note": ["liked NFL"]}'), [])
        self.assertEqual(
            [u["text"] for u in json_units(MAIN, '{"interests": [{"interest": "NFL", "records": ["E1"]}]}')], ["NFL"]
        )


class ScoredUnitTest(unittest.TestCase):
    def test_scored_units_repair_fences_trailing_commas_and_truncation(self):
        text = '```json\n{"interests": [{"interest": "NFL"}, {"interest": "Golf",},\n{"interest": "Ten'
        self.assertEqual([u["text"] for u in json_units(MAIN, text)], ["NFL", "Golf"])
        self.assertIsNone(json_units(MAIN, "no json here"))
        self.assertEqual(extract_json('Answer: {"a": [1, 2,]}'), {"a": [1, 2]})

    def test_scored_units_skip_stray_quotes_and_thinking_blocks(self):
        units = json_units(MAIN, 'a 12" record. {"interests": [{"interest": "a"}, {"interest": "b"},]}')
        self.assertEqual([u["text"] for u in units], ["a", "b"])
        thinking = '<think>{"interests": [{"interest": "wrong"}]}</think>{"interests": [{"interest": "right"}]}'
        self.assertEqual([u["text"] for u in json_units(MAIN, thinking)], ["right"])

    def test_json_and_list_units_keep_their_cited_records(self):
        task = TASKS["interests_from_activity"]
        units = scored_units(task, "json", '{"interests": [{"interest": "NFL", "records": ["E1", "E3"]}]}')
        self.assertEqual(units[0]["records"], ["E1", "E3"])
        units = scored_units(task, "list", "- NFL | American Football [E2, E5]")
        self.assertEqual(units[0]["records"], ["E2", "E5"])


if __name__ == "__main__":
    unittest.main()
