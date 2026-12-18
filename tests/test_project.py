# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Shipped configuration, package metadata and the CI workflow agree with each other."""

import re
import subprocess
import sys
import unittest
from pathlib import Path

import biollm
from biollm.files import read_json
from biollm.llm import load_config

REPO = Path(__file__).resolve().parents[1]


class ConfigTest(unittest.TestCase):
    def test_shipped_config_assigns_checker_chair_and_an_open_weights_teacher(self):
        models, roles = load_config(REPO / "configs" / "models.json")
        for role in ("checker", "chair", "teacher"):
            self.assertIn(roles[role], models)
        teacher = models[roles["teacher"]]
        self.assertEqual((teacher.provider, teacher.model), ("vllm", "Qwen/Qwen3-235B-A22B-Instruct-2507"))

    def test_package_version_and_training_defaults(self):
        self.assertEqual(biollm.__version__, "1.0.0")
        self.assertIn('version = "1.0.0"', (REPO / "pyproject.toml").read_text())
        train = read_json(REPO / "configs" / "train.json")
        self.assertEqual(
            (train["batch_size"], train["gradient_accumulation_steps"], train["logging_steps"]), (2, 8, 25)
        )
        self.assertEqual((train["learning_rate"], train["warmup_steps"], train["epochs"]), (5e-6, 100, 3))


class WorkflowTest(unittest.TestCase):
    def test_ci_wheel_smoke_check_passes_against_the_source_tree(self):
        """The exact snippet the CI wheel job runs against the installed wheel."""
        workflow = (REPO / ".github" / "workflows" / "tests.yml").read_text()
        snippets = re.findall(r'/bin/python -c "([^"]+)"', workflow)
        self.assertTrue(snippets)
        for snippet in snippets:
            subprocess.run(
                [sys.executable, "-c", snippet],
                check=True,
                cwd=REPO.parent,
                timeout=120,
                env={"PYTHONPATH": str(REPO), "PATH": "/usr/bin:/bin"},
            )

    def test_python_versions_permissions_and_action_pins_agree(self):
        pyproject = (REPO / "pyproject.toml").read_text()
        minimum = re.search(r'requires-python = ">=(3\.\d+)"', pyproject).group(1)
        workflow = (REPO / ".github" / "workflows" / "tests.yml").read_text()
        self.assertIn(f'"{minimum}"', workflow)
        self.assertIn(f"Python {minimum} or later", (REPO / "CONTRIBUTING.md").read_text())
        self.assertIn("permissions:\n  contents: read", workflow)
        self.assertTrue(all(re.search(r"@[0-9a-f]{40}\b", line) for line in workflow.splitlines() if "uses:" in line))

    def test_lint_targets_the_minimum_python_and_runs_in_ci(self):
        pyproject = (REPO / "pyproject.toml").read_text()
        minimum = re.search(r'requires-python = ">=3\.(\d+)"', pyproject).group(1)
        self.assertIn(f'target-version = "py3{minimum}"', pyproject)
        workflow = (REPO / ".github" / "workflows" / "tests.yml").read_text()
        self.assertIn("ruff check", workflow)
        self.assertIn("ruff format --check", workflow)


if __name__ == "__main__":
    unittest.main()
