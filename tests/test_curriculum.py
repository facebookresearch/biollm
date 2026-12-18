# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Teacher templates, filled training prompts, teacher targets, training pairs and the open-weights teacher guard."""

import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from biollm import curriculum
from biollm.cli import main
from biollm.files import read_jsonl, write_json, write_jsonl
from biollm.llm import CallError, Model, model_spec
from biollm.spec import MAIN_TASK, SPEC

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixtures import write_datasets


class TemplateTest(unittest.TestCase):
    def test_teacher_request_fills_only_its_variables(self):
        for interface in curriculum.interfaces()[:40]:
            request = curriculum.teacher_request(interface)
            leftover = set(re.findall(r"\{\{(\w+)\}\}", request))
            allowed = {"taxonomy", "platform_list", "count_clause", "citation_clause", "format_clause"}
            self.assertLessEqual(leftover, allowed, interface["interface_id"])
            self.assertIn(interface["configuration_id"], request)
            self.assertIn(interface["task"]["instruction"], request)

    def test_citation_line_keeps_mode_and_syntax_as_separate_sentences(self):
        interface = next(
            i for i in curriculum.interfaces() if i["configuration_id"] == "categories_from_list.json.required.open"
        )
        request = curriculum.teacher_request(interface)
        mode = SPEC["conventions"]["citation"]["modes"]["required"]
        syntax = SPEC["conventions"]["citation"]["syntax"]["json"]
        self.assertIn(f"Citation mode: required. {mode} Citation syntax: {syntax}.", request)
        disabled = next(
            i for i in curriculum.interfaces() if i["configuration_id"] == "categories_from_list.json.disabled.open"
        )
        self.assertNotIn("Citation syntax:", curriculum.teacher_request(disabled))

    def test_acceptance_checks_flag_placeholders_length_pattern_count_and_unguarded_blocks(self):
        interface = next(
            i for i in curriculum.interfaces() if i["configuration_id"] == "creator_roster.list.required.creators6"
        )
        good = (
            "Go through {{ref:creators}} in order and use {{ref:activity}}. " * 12
            + "Cover at most 6 creators. Return lines `- <@handle> | <topic as written> | <count> [<record IDs>]`."
        )
        self.assertEqual(curriculum.template_problems(good, interface), [])
        problems = curriculum.template_problems("Use {{ref:profile_context}}. Short.", interface)
        self.assertTrue(any("not allowed" in p for p in problems))
        self.assertTrue(any("words" in p for p in problems))
        self.assertTrue(any("list pattern" in p for p in problems))
        self.assertTrue(any("count" in p for p in problems))
        optional = next(
            i for i in curriculum.interfaces() if i["family"] == "activity_pattern" and i["answer_format"] == "json"
        )
        text = "Use {{ref:activity}} and {{ref:negative_signals}}. Describe one item. {{format_clause}} " + "word " * 80
        self.assertTrue(any("outside" in p for p in curriculum.template_problems(text, optional)))
        guarded = (
            "Use {{ref:activity}}{{#if negative_signals}} and {{ref:negative_signals}}{{/if}}. Describe one item. "
            "{{format_clause}} " + "word " * 80
        )
        self.assertEqual(curriculum.template_problems(guarded, optional), [])

    def test_failing_templates_are_asked_once_more_and_a_new_teacher_redoes_them(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "templates.jsonl"
            calls = []

            def reply(model, prompt, system=None):
                calls.append(model.name)
                return "template"

            with mock.patch.object(curriculum, "complete", side_effect=reply):
                for name in ("a", "a", "b"):
                    teacher = Model(name=name, provider="command", command=["true"])
                    with self.assertRaises(SystemExit):
                        curriculum.write_templates(teacher, out, workers=4, salt=model_spec(teacher))
            # A reply that is not a template is asked for once more, then the interface fails and is
            # retried on the next run; a changed teacher redoes every interface.
            n = len(curriculum.interfaces())
            self.assertEqual((calls.count("a"), calls.count("b")), (4 * n, 2 * n))


class ExamplesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        write_datasets(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def templates(self, families):
        rows = [
            {"id": i["interface_id"], "configuration": i["configuration_id"], "template": i["task"]["instruction"]}
            for i in curriculum.interfaces()
            if i["family"] in families
        ]
        path = self.root / "templates.jsonl"
        write_jsonl(path, rows)
        return path, len(rows)

    def test_single_task_examples_reach_the_requested_count(self):
        rows = curriculum.build_examples(self.root, None, {("gistbench", 1)}, 1, 0, 11, 0)
        self.assertEqual(len(rows), 11)
        self.assertEqual(len({r["id"] for r in rows}), 11)
        self.assertNotIn(f"{MAIN_TASK}-gb1", {r["id"] for r in rows})

    def test_zero_per_interface_gives_no_interface_examples(self):
        path, _ = self.templates({"activity_pattern"})
        self.assertEqual(curriculum.build_examples(self.root, path, set(), 0, 0, 0, 0), [])

    def test_held_out_users_are_excluded_per_dataset_in_both_arms(self):
        path, _ = self.templates({"activity_pattern", "creator_portrait"})
        exclude = {("gistbench", u) for u in range(1, 8)} | {("personamem", 1), ("personamem", 2)}
        mixture = curriculum.build_examples(self.root, path, exclude, 3, 5, 0, 0)
        single = curriculum.build_examples(self.root, None, exclude, 0, 0, 4, 0)
        used = {r["id"].rsplit("-", 1)[-1] if r["family"] != MAIN_TASK else r["id"].split("-")[1] for r in mixture}
        self.assertTrue(used)
        self.assertLessEqual(used, {"gb8", "pm3"})
        self.assertTrue(all(r["id"].split("-")[1] == "gb8" for r in single))

    def test_filled_training_prompts_carry_taxonomy_and_records(self):
        path, n = self.templates({"categories_from_list"})
        rows = curriculum.build_examples(self.root, path, set(), 1, 0, 0, 0)
        self.assertEqual(len(rows), n)
        for row in rows:
            self.assertIn("Creatures & Companions: ", row["prompt"])
            self.assertIn("E1 | days_ago=", row["prompt"])
            self.assertNotIn("{{", row["prompt"])

    def test_interfaces_without_an_accepted_template_are_skipped(self):
        path, n = self.templates({"activity_pattern"})
        rows = curriculum.build_examples(self.root, path, set(), 1, 0, 0, 0)
        self.assertEqual(len(rows), n)
        with mock.patch("builtins.print") as printed:
            curriculum.build_examples(self.root, path, set(), 1, 0, 0, 0)
        self.assertTrue(any("no accepted template" in str(c) for c in printed.call_args_list))


class TargetTest(unittest.TestCase):
    def test_targets_run_the_teacher_at_temperature_zero(self):
        seen = []
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_jsonl(root / "examples.jsonl", [{"id": "x", "family": "f", "prompt": "p"}])
            write_json(
                root / "config.json",
                {
                    "models": {"t": {"provider": "command", "command": ["true"], "temperature": 0.7}},
                    "roles": {"teacher": "t"},
                },
            )
            with mock.patch.object(
                curriculum, "complete", side_effect=lambda m, p: seen.append(m.temperature) or "target"
            ):
                main(
                    [
                        "targets",
                        "--examples",
                        str(root / "examples.jsonl"),
                        "--config",
                        str(root / "config.json"),
                        "--out",
                        str(root / "targets.jsonl"),
                        "--train",
                        str(root / "train.jsonl"),
                    ]
                )
        self.assertEqual(seen, [0.0])

    def test_a_teacher_reply_cut_off_at_the_token_limit_is_left_out(self):
        def reply(model, prompt):
            if prompt == "long":
                raise CallError("t: reply cut off at the token limit")
            return "target"

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_jsonl(
                root / "examples.jsonl",
                [{"id": "x", "family": "f", "prompt": "long"}, {"id": "y", "family": "f", "prompt": "p"}],
            )
            write_json(
                root / "config.json",
                {"models": {"t": {"provider": "command", "command": ["true"]}}, "roles": {"teacher": "t"}},
            )
            with mock.patch.object(curriculum, "complete", side_effect=reply):
                main(
                    [
                        "targets",
                        "--examples",
                        str(root / "examples.jsonl"),
                        "--config",
                        str(root / "config.json"),
                        "--out",
                        str(root / "targets.jsonl"),
                        "--train",
                        str(root / "train.jsonl"),
                    ]
                )
            self.assertEqual([r["prompt"] for r in read_jsonl(root / "train.jsonl")], ["p"])

    def test_exported_training_pairs_match_a_requested_size_after_empty_targets(self):
        rows = [{"prompt": f"p{n}", "target": "" if n % 3 == 0 else f"t{n}", "family": "f"} for n in range(12)]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "pairs.jsonl"
            self.assertEqual(curriculum.export(rows, out, size=5), 5)
            self.assertEqual([r["target"] for r in read_jsonl(out)], ["t1", "t2", "t4", "t5", "t7"])
            with self.assertRaises(SystemExit):
                curriculum.export(rows, out, size=9)


class TeacherGuardTest(unittest.TestCase):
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
                for argv in (
                    [
                        "targets",
                        "--examples",
                        str(root / "examples.jsonl"),
                        "--out",
                        str(root / "t.jsonl"),
                        "--train",
                        str(root / "p.jsonl"),
                    ],
                    ["templates", "--out", str(root / "templates.jsonl")],
                ):
                    with self.assertRaises(SystemExit) as raised:
                        main([*argv, "--config", str(root / "config.json")])
                    self.assertIn("not distilled", str(raised.exception), spec)


if __name__ == "__main__":
    unittest.main()
