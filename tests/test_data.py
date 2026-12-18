# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import tempfile
import unittest
from pathlib import Path

from biollm.files import read_jsonl, write_jsonl
from biollm.llm import run_jsonl


class FilesTest(unittest.TestCase):
    def test_jsonl_keeps_unicode_separators_and_skips_a_truncated_last_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.jsonl"
            write_jsonl(path, [{"id": "a", "text": "one two\x85three"}])
            with path.open("a") as handle:
                handle.write('{"id": "b", "te')
            self.assertEqual(read_jsonl(path), [{"id": "a", "text": "one two\x85three"}])

    def test_run_jsonl_resumes_and_exits_nonzero_while_items_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out.jsonl"
            items = [{"id": "a"}, {"id": "b"}]

            def flaky(item):
                if item["id"] == "b":
                    raise RuntimeError("down")
                return {"value": 1}

            with self.assertRaises(SystemExit):
                run_jsonl(items, flaky, out, workers=1)
            calls = []
            rows = run_jsonl(items, lambda item: calls.append(item["id"]) or {"value": 2}, out, workers=1)
            self.assertEqual(calls, ["b"])
            self.assertEqual(sorted(r["value"] for r in rows), [1, 2])
            self.assertEqual(len(run_jsonl(items[:1], flaky, out, workers=1)), 1)


if __name__ == "__main__":
    unittest.main()
