# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Every command end to end on small synthetic datasets with scripted models, and scripts/reproduce.sh.

The data stage runs the same commands as ``scripts/reproduce.sh data`` in process, with the
datasets already on disk and the question-answering datasets replaced by small stand-ins.
The evaluate and score stages run ``scripts/reproduce.sh`` itself.
"""

import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from biollm.cli import main
from biollm.curriculum import interfaces
from biollm.files import read_json, read_jsonl, write_jsonl
from biollm.llm import LIST_ROLES, ROLES
from biollm.spec import MAIN_TASK, NEXT_TASK, TASKS

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixtures import TESTS, Server, data_stage, errors, reproduce, scripted, write_config
from helpers import case


class CommandPipelineTest(unittest.TestCase):
    """Every CLI step with scripted command-line models; needs no optional extras."""

    def test_interest_steps_with_one_scripted_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            config = {
                "models": {
                    "fake": {
                        "provider": "command",
                        "command": [sys.executable, str(TESTS / "fake_model.py")],
                        "timeout": 120,
                    }
                },
                "roles": {
                    r: ["fake", "fake"] if r in ("writers", "judges") else "fake"
                    for r in (
                        "writers",
                        "checker",
                        "auditor",
                        "judges",
                        "chair",
                        "extractor",
                        "support_judge",
                        "ranker",
                        "teacher",
                    )
                },
            }
            (tmp / "models.json").write_text(json.dumps(config))
            made = case()
            write_jsonl(tmp / "cases.jsonl", [made])
            args = ["--config", str(tmp / "models.json"), "--workers", "1"]
            main(
                ["answer", "--cases", str(tmp / "cases.jsonl"), "--model", "fake", "--out", str(tmp / "a.jsonl"), *args]
            )
            main(["references", "--cases", str(tmp / "cases.jsonl"), "--out", str(tmp / "r.jsonl"), *args])
            main(
                [
                    "judge",
                    "--cases",
                    str(tmp / "cases.jsonl"),
                    "--answers",
                    str(tmp / "a.jsonl"),
                    "--references",
                    str(tmp / "r.jsonl"),
                    "--out",
                    str(tmp / "j.jsonl"),
                    *args,
                ]
            )
            main(["score", "interest", "--input", str(tmp / "j.jsonl"), "--out", str(tmp / "t.json")])
            judged = read_jsonl(tmp / "j.jsonl")[0]
            self.assertEqual(judged["claims"], ["NFL", "Cooking"])
            cells = {c["rule"]: c for c in read_json(tmp / "t.json")}
            self.assertAlmostEqual(cells["strict"]["precision"], 0.5)
            self.assertAlmostEqual(cells["strict"]["recall"], 0.5)

    def test_cli_steps_for_every_metric_and_the_training_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            out = tmp / "runs"
            data_stage(tmp / "data", out)
            write_config(tmp / "models.json", {"a": scripted(), "b": scripted("alt")})
            cases = out / "cases"
            models = ["--config", str(tmp / "models.json"), "--workers", "2"]

            def evaluate(name: str) -> list[Path]:
                answers = []
                for m in ("a", "b"):
                    answers.append(out / name / f"{m}.jsonl")
                    main(
                        [
                            "answer",
                            "--cases",
                            str(cases / f"{name}.jsonl"),
                            "--model",
                            m,
                            "--out",
                            str(answers[-1]),
                            *models,
                        ]
                    )
                return answers

            for name, metric in (("gistbench_interest", "interest"), ("curriculum", "curriculum")):
                answers = evaluate(name)
                main(
                    [
                        "references",
                        "--cases",
                        str(cases / f"{name}.jsonl"),
                        "--out",
                        str(out / name / "refs.jsonl"),
                        *models,
                    ]
                )
                main(
                    [
                        "judge",
                        "--cases",
                        str(cases / f"{name}.jsonl"),
                        "--answers",
                        *map(str, answers),
                        "--references",
                        str(out / name / "refs.jsonl"),
                        "--out",
                        str(out / name / "judged.jsonl"),
                        *models,
                    ]
                )
                main(
                    ["score", metric, "--input", str(out / name / "judged.jsonl"), "--out", str(out / f"{metric}.json")]
                )
            main(
                [
                    "support",
                    "--cases",
                    str(cases / "curriculum.jsonl"),
                    "--answers",
                    *map(str, evaluate("curriculum")),
                    "--claims",
                    str(out / "curriculum" / "judged.jsonl"),
                    "--out",
                    str(out / "support.jsonl"),
                    *models,
                ]
            )
            main(["score", "support", "--input", str(out / "support.jsonl"), "--out", str(out / "support.json")])
            answers = evaluate("gistbench_next_item")
            main(
                [
                    "references",
                    "--pool",
                    "--cases",
                    str(cases / "gistbench_next_item.jsonl"),
                    "--out",
                    str(out / "pools.jsonl"),
                    *models,
                ]
            )
            main(
                [
                    "rank",
                    "--cases",
                    str(cases / "gistbench_next_item.jsonl"),
                    "--answers",
                    *map(str, answers),
                    "--pools",
                    str(out / "pools.jsonl"),
                    "--out",
                    str(out / "ranked.jsonl"),
                    *models,
                ]
            )
            main(["score", "rank", "--input", str(out / "ranked.jsonl"), "--out", str(out / "rank.json")])
            self.assertEqual(errors(out), [])

            interest = {(c["model"], c["rule"]): c for c in read_json(out / "interest.json")}
            self.assertAlmostEqual(interest[("a", "strict")]["f1"], 0.5)
            self.assertEqual({m for m, _ in interest}, {"a", "b"})
            curriculum = {c["model"]: c for c in read_json(out / "curriculum.json")}
            self.assertEqual(set(curriculum["a"]["families"]), set(TASKS) - {MAIN_TASK, NEXT_TASK})
            self.assertEqual({c["model"] for c in read_json(out / "support.json")}, {"a", "b"})
            ranks = read_jsonl(out / "ranked.jsonl")
            self.assertTrue(all(r["options"] == 16 and 1 <= r["rank"] <= 16 for r in ranks))
            self.assertEqual({c["model"] for c in read_json(out / "rank.json")}, {"a", "b"})

            held = [str(p) for p in sorted(cases.glob("*.jsonl"))]
            main(["templates", "--out", str(out / "train" / "templates.jsonl"), *models])
            main(
                [
                    "examples",
                    "--templates",
                    str(out / "train" / "templates.jsonl"),
                    "--exclude",
                    *held,
                    "--per-interface",
                    "1",
                    "--main-extra",
                    "2",
                    "--root",
                    str(tmp / "data"),
                    "--out",
                    str(out / "train" / "prompts.jsonl"),
                ]
            )
            main(
                [
                    "targets",
                    "--examples",
                    str(out / "train" / "prompts.jsonl"),
                    "--out",
                    str(out / "train" / "targets.jsonl"),
                    "--train",
                    str(out / "train" / "pairs.jsonl"),
                    *models,
                ]
            )
            pairs = read_jsonl(out / "train" / "pairs.jsonl")
            prompts = read_jsonl(out / "train" / "prompts.jsonl")
            self.assertEqual(len(read_jsonl(out / "train" / "templates.jsonl")), len(interfaces()))
            self.assertEqual(len(pairs), len(prompts))
            self.assertTrue(all(p["prompt"] and p["target"] for p in pairs))
            self.assertIn(MAIN_TASK, {p["family"] for p in pairs})


class RobustnessTest(unittest.TestCase):
    """Weak role models (malformed JSON, undecided proposals, short caption pools) do not stop a run."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.data_out = root / "runs"
        data_stage(root / "data", cls.data_out)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_steps(self, roles: dict[str, list[str]], out: Path, references: str = "gistbench_interest") -> dict:
        """Answer, reference, judge, support, pool, rank and score with the given role variants."""
        models = {"a": scripted(), "b": scripted("alt")}
        names = {}
        for role in ROLES:
            flags = roles.get(role, [])
            names[role] = []
            for i, extra in enumerate(["", "b"] if role in LIST_ROLES else [""]):
                name = f"{role}{i}"
                models[name] = scripted(*flags, *([extra] if extra else []))
                names[role].append(name)
        config = {"models": models, "roles": {r: n if r in LIST_ROLES else n[0] for r, n in names.items()}}
        (out / "models.json").parent.mkdir(parents=True, exist_ok=True)
        (out / "models.json").write_text(json.dumps(config))
        cases = self.data_out / "cases"
        common = ["--config", str(out / "models.json"), "--workers", "2"]
        tables = {}

        def answers(name):
            paths = []
            for m in ("a", "b"):
                paths.append(str(out / name / f"{m}.jsonl"))
                main(["answer", "--cases", str(cases / f"{name}.jsonl"), "--model", m, "--out", paths[-1], *common])
            return paths

        for name, metric in ((references, "interest"), ("curriculum", "curriculum")):
            given = answers(name)
            refs = str(out / name / "refs.jsonl")
            main(["references", "--cases", str(cases / f"{name}.jsonl"), "--out", refs, *common])
            judged = str(out / name / "judged.jsonl")
            main(
                [
                    "judge",
                    "--cases",
                    str(cases / f"{name}.jsonl"),
                    "--answers",
                    *given,
                    "--references",
                    refs,
                    "--out",
                    judged,
                    *common,
                ]
            )
            main(["score", metric, "--input", judged, "--out", str(out / f"{metric}.json")])
            tables[metric] = read_json(out / f"{metric}.json")
        given = answers("curriculum")
        main(
            [
                "support",
                "--cases",
                str(cases / "curriculum.jsonl"),
                "--answers",
                *given,
                "--out",
                str(out / "s.jsonl"),
                *common,
            ]
        )
        main(["score", "support", "--input", str(out / "s.jsonl"), "--out", str(out / "support.json")])
        tables["support"] = read_json(out / "support.json")
        given = answers("gistbench_next_item")
        pools = str(out / "pools.jsonl")
        main(["references", "--pool", "--cases", str(cases / "gistbench_next_item.jsonl"), "--out", pools, *common])
        main(
            [
                "rank",
                "--cases",
                str(cases / "gistbench_next_item.jsonl"),
                "--answers",
                *given,
                "--pools",
                pools,
                "--out",
                str(out / "ranked.jsonl"),
                *common,
            ]
        )
        main(["score", "rank", "--input", str(out / "ranked.jsonl"), "--out", str(out / "rank.json")])
        tables["rank"] = read_json(out / "rank.json")
        self.assertEqual(errors(out), [])
        return tables

    def test_malformed_replies_from_every_role_complete_and_score_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            roles = {r: ["broken"] for r in ROLES if r != "teacher"}
            tables = self.run_steps(roles, out)
            self.assertTrue(all(c["f1"] == 0 for c in tables["interest"]))
            self.assertTrue(all(c["f1"] == 0 for c in tables["curriculum"]))
            self.assertTrue(all(c["precision"] == 0 for c in tables["support"]))
            self.assertTrue(all(c["score"] == 0 for c in tables["rank"]))
            refs = read_jsonl(out / "gistbench_interest" / "refs.jsonl")
            self.assertTrue(refs and all(r["claims"] == [] and r["failed_writers"] for r in refs))
            self.assertTrue(all(r["judgments"] == [] for r in read_jsonl(out / "s.jsonl")))
            pools = read_jsonl(out / "pools.jsonl")
            self.assertTrue(all(p["captions"] == [] and p["short"] for p in pools))

    def test_replies_that_parse_on_a_retry_give_the_normal_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            with mock.patch.dict(os.environ, {"FAKE_MODEL_STATE": str(out / "state.txt")}):
                tables = self.run_steps({r: ["flaky"] for r in ROLES if r != "teacher"}, out / "flaky")
            normal = self.run_steps({}, out / "normal")
            self.assertEqual(tables, normal)
            strict = {c["model"]: c["f1"] for c in tables["interest"] if c["rule"] == "strict"}
            self.assertAlmostEqual(strict["a"], 0.5)

    def test_undecided_proposals_short_pools_and_missing_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            tables = self.run_steps({"checker": ["lazy"], "writers": ["few"]}, out, references="kuairec_interest")
            refs = read_jsonl(out / "kuairec_interest" / "refs.jsonl")
            self.assertTrue(all(len(r["claims"]) == 1 for r in refs))
            undecided = [
                d for r in refs for d in r["decisions"].values() if d["reason"] == "no decision from the checker"
            ]
            self.assertTrue(undecided and all(d["action"] == "reject" for d in undecided))
            pools = read_jsonl(out / "pools.jsonl")
            # Two writers with seven captions each: 14 distinct captions, asked for again and kept short.
            self.assertTrue(all(len(p["captions"]) == 14 and p["short"] for p in pools))
            ranked = read_jsonl(out / "ranked.jsonl")
            self.assertTrue(all(r["options"] == 15 for r in ranked))
            self.assertTrue(all(0 <= c["score"] <= 1 for c in tables["rank"]))

            # A step whose references or pools are missing for some cases proceeds and scores them zero.
            cases = self.data_out / "cases"
            first = read_jsonl(out / "kuairec_interest" / "refs.jsonl")[:1]
            (out / "partial_refs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in first))
            given = [str(out / "kuairec_interest" / f"{m}.jsonl") for m in ("a", "b")]
            main(
                [
                    "judge",
                    "--cases",
                    str(cases / "kuairec_interest.jsonl"),
                    "--answers",
                    *given,
                    "--references",
                    str(out / "partial_refs.jsonl"),
                    "--config",
                    str(out / "models.json"),
                    "--out",
                    str(out / "partial_judged.jsonl"),
                ]
            )
            judged = read_jsonl(out / "partial_judged.jsonl")
            self.assertEqual(len(judged), 4)
            self.assertEqual(sum(bool(r.get("reference_missing")) for r in judged), 2)
            (out / "partial_pools.jsonl").write_text(json.dumps(read_jsonl(out / "pools.jsonl")[0]) + "\n")
            given = [str(out / "gistbench_next_item" / f"{m}.jsonl") for m in ("a", "b")]
            main(
                [
                    "rank",
                    "--cases",
                    str(cases / "gistbench_next_item.jsonl"),
                    "--answers",
                    *given,
                    "--pools",
                    str(out / "partial_pools.jsonl"),
                    "--config",
                    str(out / "models.json"),
                    "--out",
                    str(out / "partial_ranked.jsonl"),
                ]
            )
            ranked = read_jsonl(out / "partial_ranked.jsonl")
            missing = [r for r in ranked if r.get("pool_missing")]
            self.assertEqual(len(missing), 2)
            self.assertTrue(all(r["rank"] == r["options"] == 16 for r in missing))


@unittest.skipUnless(importlib.util.find_spec("openai"), "needs the api extra")
class ReproduceTest(unittest.TestCase):
    def test_evaluate_and_score_then_resume_without_model_calls(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            out, log = tmp / "runs", tmp / "calls.log"
            data_stage(tmp / "data", out)
            server = Server(log)
            url = server.__enter__()
            self.addCleanup(server.__exit__)
            # BioLLM is served like a vLLM checkpoint; the base model is a command-line model.
            candidates = {"biollm": {"provider": "vllm", "model": "biollm", "base_url": url}, "base": scripted("alt")}
            write_config(tmp / "models.json", candidates)
            env = {
                "CONFIG": str(tmp / "models.json"),
                "OUT": str(out),
                "CANDIDATES": "biollm base",
                "QA_MODELS": "biollm base",
                "REFERENCE": "biollm",
                "FAKE_MODEL_LOG": str(log),
            }
            reproduce("evaluate", tmp, **env)
            reproduce("score", tmp, **env)
            self.assertEqual(errors(out), [])

            interest = read_json(out / "tables" / "interest.json")
            cells = {(c["source"], c["model"], c["rule"]) for c in interest}
            for source in ("gistbench", "kuairec"):
                for model in ("biollm", "base"):
                    for rule in ("strict", "narrower", "broader"):
                        self.assertIn((source, model, rule), cells)
            curriculum = read_json(out / "tables" / "curriculum.json")
            self.assertTrue(any(c["model"] == "base" for c in curriculum))
            self.assertTrue(read_json(out / "tables" / "source_support.json"))
            self.assertEqual({c["model"] for c in read_json(out / "tables" / "next_item.json")}, {"biollm", "base"})
            qa = {(c["model"], c["suite"]): c for c in read_json(out / "tables" / "general_qa.json")}
            self.assertEqual(len(qa), 10)
            self.assertEqual(qa[("biollm", "biollm_qa")]["accuracy"], 1.0)
            judged = read_jsonl(out / "curriculum" / "judged.jsonl")
            self.assertEqual(len(judged), 2 * len(read_jsonl(out / "cases" / "curriculum.jsonl")))
            self.assertEqual(len(judged) // 2, len(TASKS) - 2)

            before = {p: p.read_text() for p in out.rglob("*.json*") if p.suffix in (".json", ".jsonl")}
            log.write_text("")
            reproduce("evaluate", tmp, **env)
            self.assertEqual(log.read_text(), "", "a rerun repeated finished model calls")
            self.assertEqual({p: p.read_text() for p in before}, before)


if __name__ == "__main__":
    unittest.main()
