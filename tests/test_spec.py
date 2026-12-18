# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Consistency of the task specification and the prompt renderer built on it."""

import hashlib
import json
import re
import unittest
from collections import Counter
from pathlib import Path

from biollm import curriculum, spec
from biollm.llm import load_config
from biollm.spec import CATEGORIES, DOMAINS, MAIN_TASK, NEXT_TASK, SPEC, TAG_ORDER, TAGS, TASKS

REPO = Path(__file__).resolve().parents[1]
# The published GISTBench category list: gistbench/assets/categories.csv at commit f3c1526.
GISTBENCH_COMMIT = "f3c1526de977d9197f63705b348d04093ec85b52"
CATEGORIES_CSV_SHA256 = "6067fd464d39305ba443b2a2c6aa611158e267e75d1bec61ee20a1a50a834962"
# SHA-256 of the 325 labels joined with newlines, in CSV order.
CATEGORIES_DIGEST = "42ee002cae31d3424dc62de5f6890f8715aece4292880e3391168e477d93efc3"


def every_view(task: dict):
    """Presence patterns to fill an instruction with: required blocks only, and all blocks."""
    required = task["evidence"]["required"]
    yield required
    yield required + task["evidence"]["optional"]


class TaxonomyTest(unittest.TestCase):
    def test_fine_labels_are_the_published_gistbench_categories(self):
        self.assertEqual(len(CATEGORIES), 325)
        self.assertEqual(len(set(CATEGORIES)), 325)
        self.assertEqual(hashlib.sha256("\n".join(CATEGORIES).encode()).hexdigest(), CATEGORIES_DIGEST)

    def test_notice_cites_the_source_of_the_labels(self):
        notice = (REPO / "NOTICE.md").read_text()
        for pinned in (GISTBENCH_COMMIT, CATEGORIES_CSV_SHA256, "arXiv:2603.29112v2", "CC BY-NC 4.0"):
            self.assertIn(pinned, notice)
        self.assertTrue((REPO / "licenses" / "GISTBench-CC-BY-NC-4.0.txt").exists())

    def test_every_label_belongs_to_exactly_one_domain_in_csv_order(self):
        placed = [c for labels in DOMAINS.values() for c in labels]
        self.assertEqual(sorted(placed), sorted(CATEGORIES))
        self.assertEqual(len(placed), len(set(placed)))
        order = {c: i for i, c in enumerate(CATEGORIES)}
        for labels in DOMAINS.values():
            self.assertEqual([order[c] for c in labels], sorted(order[c] for c in labels))

    def test_grouping_procedure_reproduces_the_domains(self):
        procedure = SPEC["taxonomy"]["grouping_procedure"]
        names = {d["id"]: d["name"] for d in SPEC["taxonomy"]["domains"]}
        exceptions = {e["category"]: e["domain"] for e in procedure["exceptions"]}
        assigned = {}
        for label in CATEGORIES:
            domain = exceptions.get(label) or next(
                (c["domain"] for c in procedure["ordered_cues"] if re.search(c["cue_regex"], label, re.I)), None
            )
            assigned.setdefault(names[domain], []).append(label)
        self.assertEqual(assigned, DOMAINS)

    def test_grouping_script_reproduces_the_bundled_domains(self):
        import csv
        import subprocess
        import sys
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "categories.csv"
            with path.open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["category_id", "category_name"])
                writer.writerows([i, label] for i, label in enumerate(CATEGORIES, 1))
            result = subprocess.run([sys.executable, str(REPO / "scripts" / "group_domains.py"), str(path)],
                                    capture_output=True, text=True, check=True, timeout=60)
        produced = json.loads(result.stdout)
        bundled = [{"id": d["id"], "name": d["name"], "categories": d["categories"]} for d in SPEC["taxonomy"]["domains"]]
        self.assertEqual(produced, bundled)

    def test_taxonomy_list_in_prompts(self):
        tagged = spec.taxonomy_list("tagged")
        for domain, labels in DOMAINS.items():
            self.assertIn(f"\n{domain}: {' | '.join(labels)}\n", tagged + "\n")
        self.assertTrue(tagged.startswith("<taxonomy>\n") and tagged.endswith("\n</taxonomy>"))
        self.assertTrue(spec.taxonomy_list("natural").startswith(SPEC["taxonomy"]["prompt_rendering"]["natural_heading"]))


class CurriculumSpecTest(unittest.TestCase):
    def test_configurations_follow_the_grid_rule_and_counts(self):
        families = SPEC["curriculum"]["families"]
        expected = Counter()
        for family in families:
            for answer_format in family["answer_formats"]:
                for count in family["count_options"]:
                    for mode in ("required", "disabled"):
                        if family["id"] == NEXT_TASK and answer_format == "prose" and mode != "disabled":
                            continue
                        expected[(family["id"], answer_format, mode, count)] += 1
            expected[(family["id"], family["answer_formats"][0], "not_required", family["count_options"][0])] += 1
        found = Counter((c["family"], c["answer_format"], c["citation_mode"], c["count"]) for c in spec.configurations())
        self.assertEqual(found, expected)
        counts = SPEC["curriculum"]["counts"]
        self.assertEqual((len(families), len(spec.configurations()), len(spec.interfaces())),
                         (counts["families"], counts["configurations"], counts["interfaces"]))

    def test_interfaces_have_contiguous_ids_and_both_renderings(self):
        rows = spec.interfaces()
        self.assertEqual([i["interface_id"] for i in rows], [f"T{n:03d}" for n in range(1, len(rows) + 1)])
        renderings = Counter(i["configuration_id"] for i in rows)
        self.assertEqual(set(renderings.values()), {2})
        self.assertEqual({i["rendering"] for i in rows}, set(spec.RENDERINGS))

    def test_every_task_is_a_family_with_an_evaluation_configuration(self):
        self.assertEqual({f["id"] for f in SPEC["curriculum"]["families"]}, set(TASKS))
        self.assertIn(MAIN_TASK, TASKS)
        self.assertIn(NEXT_TASK, TASKS)
        for task in TASKS:
            configuration = spec.evaluation_configuration(task)
            self.assertEqual(configuration["citation_mode"], "disabled")
        self.assertEqual(spec.evaluation_configuration(NEXT_TASK)["answer_format"], "prose")

    def test_tasks_use_declared_blocks_and_scored_fields_exist(self):
        for name, task in TASKS.items():
            with self.subTest(task=name):
                blocks = task["evidence"]["required"] + task["evidence"]["optional"]
                self.assertLessEqual(set(blocks), set(TAGS))
                refs = set(re.findall(r"\{\{ref:(\w+)\}\}", task["instruction"]))
                self.assertLessEqual(refs, set(blocks))
                for field in task["scored_fields"]:
                    node = task["output_schema"]
                    for part in re.split(r"\.|(\[\])", field):
                        if part:
                            node = node["items"] if part == "[]" else node["properties"][part]
                    self.assertIn("type", node)
                self.assertIn(name, spec.RUNTIME["eligibility"])
                self.assertTrue(set(spec.RUNTIME["eligibility"][name]["sources"]) <= {"gistbench", "kuairec", "personamem"})


class FillTest(unittest.TestCase):
    def test_every_configuration_fills_without_leftover_placeholders(self):
        for configuration in spec.configurations():
            task = configuration["task"]
            for rendering in spec.RENDERINGS:
                for present in every_view(task):
                    for platforms in ([], ["A", "B"]):
                        with self.subTest(configuration=configuration["id"], rendering=rendering, present=present):
                            text = spec.fill(task["instruction"], configuration, rendering, present, platforms)
                            self.assertNotIn("{{", text)
                            self.assertNotIn("}}", text)
                            if rendering == "natural":
                                self.assertNotRegex(text, r"<(" + "|".join(TAG_ORDER) + r"|taxonomy)>")
                            for tag in task["evidence"]["optional"]:
                                if tag not in present:
                                    self.assertNotIn(spec.reference(tag, rendering), text)

    def test_clauses_follow_the_configuration(self):
        configuration = spec.configuration("categories_from_list", "json", "required", "cap:12")
        text = spec.fill(configuration["task"]["instruction"], configuration, "tagged", ["activity"], [])
        self.assertIn("Give at most 12 categories, choosing the best supported.", text)
        self.assertIn('"records": ["E1", "E2"]', text)
        disabled = spec.configuration("categories_from_list", "list", "disabled", "open")
        text = spec.fill(disabled["task"]["instruction"], disabled, "natural", ["activity"], [])
        self.assertIn("Answer without record IDs or quotations of the records.", text)
        self.assertIn("`- <exact category name>`", text)
        self.assertNotIn("[<record IDs>]", text)

    def test_platform_list_and_conditional_sections(self):
        configuration = spec.evaluation_configuration("interest_profile")
        task = configuration["task"]
        text = spec.fill(task["instruction"], configuration, "tagged", ["activity"], ["A", "B", "C"])
        self.assertIn("and across platforms", text)
        self.assertEqual(spec.join_and(["Platform A", "Platform B", "Platform C"]), "Platform A, Platform B and Platform C")
        single = spec.fill(task["instruction"], configuration, "tagged", ["activity"], [])
        self.assertNotIn("across platforms", single)
        self.assertNotIn(spec.reference("negative_signals", "tagged"), single)

    def test_prompt_layout(self):
        configuration = spec.evaluation_configuration(MAIN_TASK)
        blocks = {"activity": ["E1 | days_ago=0 | did=liked | item=video | topics=nfl"]}
        prompt = spec.assemble("Do the task.", configuration["task"], blocks, "tagged", [])
        parts = prompt.split("\n\n")
        self.assertEqual(parts[0], "Do the task.")
        self.assertTrue(parts[1].startswith("<taxonomy>"))
        self.assertEqual(parts[2], f"<activity>\n{TAGS['activity']['description']}\n{blocks['activity'][0]}\n</activity>")
        self.assertEqual(parts[3], spec.closing_line())
        multi = spec.assemble("Do the task.", configuration["task"], blocks, "natural", ["A", "B"])
        self.assertIn(f"{TAGS['activity']['natural_heading']}\n{TAGS['activity']['description']} Platforms are labeled", multi)
        self.assertNotIn("<activity>", multi)


class TeacherTest(unittest.TestCase):
    def test_teacher_request_fills_only_its_variables(self):
        for interface in curriculum.interfaces()[:40]:
            request = curriculum.teacher_request(interface)
            leftover = set(re.findall(r"\{\{(\w+)\}\}", request))
            allowed = {"taxonomy", "platform_list", "count_clause", "citation_clause", "format_clause"}
            self.assertLessEqual(leftover, allowed, interface["interface_id"])
            self.assertIn(interface["configuration_id"], request)
            self.assertIn(interface["task"]["instruction"], request)

    def test_citation_line_keeps_mode_and_syntax_as_separate_sentences(self):
        interface = next(i for i in curriculum.interfaces() if i["configuration_id"] == "categories_from_list.json.required.open")
        request = curriculum.teacher_request(interface)
        mode = SPEC["conventions"]["citation"]["modes"]["required"]
        syntax = SPEC["conventions"]["citation"]["syntax"]["json"]
        self.assertIn(f"Citation mode: required. {mode} Citation syntax: {syntax}.", request)
        disabled = next(i for i in curriculum.interfaces() if i["configuration_id"] == "categories_from_list.json.disabled.open")
        self.assertNotIn("Citation syntax:", curriculum.teacher_request(disabled))

    def test_acceptance_checks(self):
        interface = next(i for i in curriculum.interfaces() if i["configuration_id"] == "creator_roster.list.required.creators6")
        good = ("Go through {{ref:creators}} in order and use {{ref:activity}}. " * 12
                + "Cover at most 6 creators. Return lines `- <@handle> | <topic as written> | <count> [<record IDs>]`.")
        self.assertEqual(curriculum.template_problems(good, interface), [])
        problems = curriculum.template_problems("Use {{ref:profile_context}}. Short.", interface)
        self.assertTrue(any("not allowed" in p for p in problems))
        self.assertTrue(any("words" in p for p in problems))
        self.assertTrue(any("list pattern" in p for p in problems))
        self.assertTrue(any("count" in p for p in problems))
        optional = next(i for i in curriculum.interfaces() if i["family"] == "activity_pattern" and i["answer_format"] == "json")
        text = "Use {{ref:activity}} and {{ref:negative_signals}}. Describe one item. {{format_clause}} " + "word " * 80
        self.assertTrue(any("outside" in p for p in curriculum.template_problems(text, optional)))
        guarded = ("Use {{ref:activity}}{{#if negative_signals}} and {{ref:negative_signals}}{{/if}}. Describe one item. "
                   "{{format_clause}} " + "word " * 80)
        self.assertEqual(curriculum.template_problems(guarded, optional), [])


class ConfigTest(unittest.TestCase):
    def test_checker_chair_and_open_teacher_are_configured(self):
        models, roles = load_config(REPO / "configs" / "models.json")
        for role in ("checker", "chair", "teacher"):
            self.assertIn(roles[role], models)
        teacher = models[roles["teacher"]]
        self.assertEqual((teacher.provider, teacher.model), ("vllm", "Qwen/Qwen3-235B-A22B-Instruct-2507"))

    def test_the_ci_wheel_smoke_check_runs(self):
        """The exact snippet the CI wheel job runs against the installed wheel."""
        import subprocess
        import sys

        workflow = (REPO / ".github" / "workflows" / "tests.yml").read_text()
        snippets = re.findall(r'/bin/python -c "([^"]+)"', workflow)
        self.assertTrue(snippets)
        for snippet in snippets:
            subprocess.run([sys.executable, "-c", snippet], check=True, cwd=REPO.parent, timeout=120,
                           env={"PYTHONPATH": str(REPO), "PATH": "/usr/bin:/bin"})

    def test_python_versions_and_workflow_settings_agree(self):
        pyproject = (REPO / "pyproject.toml").read_text()
        minimum = re.search(r'requires-python = ">=(3\.\d+)"', pyproject).group(1)
        workflow = (REPO / ".github" / "workflows" / "tests.yml").read_text()
        self.assertIn(f'"{minimum}"', workflow)
        self.assertIn(f"Python {minimum} or later", (REPO / "CONTRIBUTING.md").read_text())
        self.assertIn("permissions:\n  contents: read", workflow)
        self.assertTrue(all(re.search(r"@[0-9a-f]{40}\b", line) for line in workflow.splitlines() if "uses:" in line))


if __name__ == "__main__":
    unittest.main()
