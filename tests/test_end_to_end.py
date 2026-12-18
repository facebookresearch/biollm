# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""The whole pipeline on small synthetic datasets with scripted models.

The data stage runs the same commands as ``scripts/reproduce.sh data`` in process, with the
datasets already on disk and the question-answering datasets replaced by small stand-ins.
The train, evaluate and score stages run ``scripts/reproduce.sh`` itself.
"""

import datetime as dt
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from biollm.cli import main
from biollm.curriculum import interfaces
from biollm.files import read_json, read_jsonl
from biollm.llm import LIST_ROLES, ROLES
from biollm.spec import MAIN_TASK, NEXT_TASK, TASKS

REPO = Path(__file__).resolve().parents[1]
TESTS = Path(__file__).resolve().parent
TAGS = ["#nfl #football #sports", "#cooking #pasta #food", "#garden #plants", "#cats #pets", "#travel #italy"]


def write_datasets(root: Path) -> None:
    """Small files in the formats of the GISTBench, KuaiRec and PersonaMem-v3 downloads, with
    enough history for every task's eligibility rule."""
    import pandas as pd

    start = dt.datetime(2026, 4, 1, 12)
    (root / "gistbench").mkdir(parents=True)
    rows = []
    for user in range(1, 9):
        for i in range(25):
            rows.append({
                "user_id": user,
                "object_id": 1000 * user + i,
                "interaction_type": "explicit_positive" if i % 2 else "implicit_positive",
                "interaction_time": (start + dt.timedelta(days=i)).isoformat(),
                "object_text": TAGS[i % len(TAGS)],
            })
        for i, kind in enumerate(["implicit_negative"] * 3 + ["explicit_negative"] * 2):
            rows.append({
                "user_id": user,
                "object_id": 1000 * user + 100 + i,
                "interaction_type": kind,
                "interaction_time": (start + dt.timedelta(hours=6 * i + 3)).isoformat(),
                "object_text": "#crypto #trading",
            })
    pd.DataFrame(rows).to_parquet(root / "gistbench" / "uu_dataset.parquet")

    (root / "kuairec").mkdir()
    topics = ["['足球']", "['美食']", "['花园']", "['猫']", "[]"]
    pd.DataFrame(
        {
            "video_id": [str(i) for i in range(25)],
            "topic_tag": [topics[i % 5] for i in range(25)],
            "caption": [f"视频 {i}" for i in range(25)],
            "first_level_category_name": ["体育"] * 25,
            "second_level_category_name": ["UNKNOWN"] * 25,
            "third_level_category_name": ["UNKNOWN"] * 25,
            "synthetic": [False] * 25,
        }
    ).to_parquet(root / "kuairec" / "item_caption_category.parquet")
    pd.DataFrame(
        [
            {
                "user_id": str(user),
                "video_id": str(i),
                "play_duration": "20000",
                "video_duration": "20000",
                "timestamp": str(1593878900.0 + 86400 * i),
                "synthetic": False,
            }
            for user in range(4)
            for i in range(25)
        ]
    ).to_parquet(root / "kuairec" / "interactions_big.parquet")

    handles = ["@catnaps", "@gardenhub", "@gridironfan", "@pastaqueen"]
    for user in range(1, 4):
        folder = root / "personamem" / str(user)
        folder.mkdir(parents=True)
        (folder / "profile.json").write_text(json.dumps({"gender": "cisgender female, heterosexual"}))
        for a, app in enumerate(("instagram", "facebook", "threads")):
            items = []
            for i in range(10):
                items.append({
                    "source_object_id": 900000 + 10000 * user + 1000 * a + i,
                    "source_timestamp": 1775184701 - 36000 * (10 * a + i),
                    "source_hashtags": TAGS[i % len(TAGS)].split(),
                    "event_location": {"city": "Austin", "region": "TX", "country": "USA"},
                    "source_interaction_type": "explicit_positive" if i % 2 else "implicit_positive",
                    "interaction_format": {"app": app.title(), "action": "liked" if i % 2 else "lingered_on_post"},
                    "relationship": "public",
                    "content_type": "short_video",
                    "content": {"title": "A short clip", "metadata": {"creator_handle": handles[i % len(handles)]}},
                })
            items.append({
                "source_object_id": 900000 + 10000 * user + 1000 * a + 50,
                "source_timestamp": 1775184701 - 7200,
                "source_hashtags": ["#Cats"],
                "source_interaction_type": "explicit_positive",
                "interaction_format": {"app": app.title(), "action": "at_ai_focus_topic",
                                       "user_message": "@ai more sleepy cat videos please"},
                "relationship": "public",
                "content_type": "short_video",
                "content": {"title": "Cat nap"},
            })
            for i in range(2):
                items.append({
                    "source_object_id": 900000 + 10000 * user + 1000 * a + 60 + i,
                    "source_timestamp": 1775184701 - 5000 - i,
                    "source_hashtags": ["#Crypto"],
                    "source_interaction_type": "explicit_negative",
                    "interaction_format": {"app": app.title(), "action": "not_interested"},
                    "relationship": "public",
                    "content_type": "text",
                    "content": {"title": "Coins"},
                })
            items.append({
                "source_object_id": 900000 + 10000 * user + 1000 * a + 70,
                "source_timestamp": 1775184701 - 9000,
                "source_hashtags": ["#Gossip"],
                "source_interaction_type": "implicit_negative",
                "interaction_format": {"app": app.title(), "action": "skipped_post"},
                "relationship": "public",
            })
            items.append({
                "source_object_id": 900000 + 10000 * user + 1000 * a + 80,
                "source_timestamp": 1775184701 - 100,
                "source_hashtags": ["#Selfie"],
                "source_interaction_type": "explicit_positive",
                "interaction_format": {"app": app.title(), "action": "posted_image"},
                "relationship": "self",
                "is_self_authored": True,
                "content_type": "image",
                "content": {"title": "Me"},
            })
            (folder / f"{app}.json").write_text(json.dumps(items))


def fake_datasets() -> types.ModuleType:
    """Stand-in for the ``datasets`` package with a few hundred rows per benchmark."""

    def load_dataset(name, config, split, revision):
        n = 300
        if name == "allenai/ai2_arc":
            choices = {"text": ["a", "b", "c", "d"], "label": ["A", "B", "C", "D"]}
            return [{"question": f"Question {i}?", "choices": choices, "answerKey": "A"} for i in range(n)]
        if name == "google/boolq":
            return [{"passage": f"Passage {i}.", "question": f"is it {i}", "answer": True} for i in range(n)]
        if name == "cais/mmlu":
            return [{"question": f"Question {i}?", "choices": ["a", "b", "c", "d"], "answer": 0} for i in range(n)]
        return [
            {"question": f"Question {i}?", "mc1_targets": {"choices": ["a", "b"], "labels": [1, 0]}} for i in range(n)
        ]

    module = types.ModuleType("datasets")
    module.load_dataset = load_dataset
    return module


def data_stage(root: Path, out: Path) -> None:
    """The data stage's commands at test scale; downloads find their files already present."""
    write_datasets(root)
    with mock.patch("urllib.request.urlopen", side_effect=AssertionError("tests must not download")):
        for dataset in ("gistbench", "kuairec"):
            main(["download", dataset, "--root", str(root)])
        main(["download", "personamem", "--root", str(root), "--users", "3"])
    cases = out / "cases"
    for task, source, extra, name in (
        (MAIN_TASK, ["--source", "gistbench"], ["--users", "2"], "gistbench_interest"),
        (MAIN_TASK, ["--source", "kuairec"], ["--users", "2"], "kuairec_interest"),
        (NEXT_TASK, ["--source", "gistbench"], ["--users", "2"], "gistbench_next_item"),
        ("curriculum", [], ["--users", "1"], "curriculum"),
        (MAIN_TASK, ["--source", "gistbench"], ["--skip", "2", "--users", "1"], "validation_interest"),
    ):
        main(["cases", "--task", task, *source, "--root", str(root), *extra, "--out", str(cases / f"{name}.jsonl")])
    with mock.patch.dict(sys.modules, {"datasets": fake_datasets()}):
        main(["qa-cases", "--out", str(cases / "qa")])
    for suite in (cases / "qa").glob("*.jsonl"):
        suite.write_text("".join(suite.read_text().splitlines(keepends=True)[:3]))


def scripted(*args: str) -> dict:
    """A command-line model running the scripted replies."""
    return {"provider": "command", "command": [sys.executable, str(TESTS / "fake_model.py"), *args], "timeout": 120}


def write_config(path: Path, candidates: dict[str, dict]) -> None:
    """Candidate models plus every role played by two scripted judges."""
    models = {**candidates, "judge": scripted(), "judge_b": scripted("b")}
    roles = {role: ["judge", "judge_b"] if role in LIST_ROLES else "judge" for role in ROLES}
    path.write_text(json.dumps({"models": models, "roles": roles}))


class Server:
    """An OpenAI-compatible chat endpoint, as vLLM serves, that answers with the scripted model."""

    def __init__(self, log: Path):
        log_env = {**os.environ, "FAKE_MODEL_LOG": str(log)}

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                reply = subprocess.run(
                    [sys.executable, str(TESTS / "fake_model.py")],
                    input=body["messages"][-1]["content"],
                    capture_output=True,
                    text=True,
                    check=True,
                    env=log_env,
                    timeout=120,
                ).stdout
                message = {"role": "assistant", "content": reply}
                choice = {"index": 0, "message": message, "finish_reason": "stop"}
                data = json.dumps(
                    {"id": "1", "object": "chat.completion", "created": 0, "model": body["model"], "choices": [choice]}
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)

    def __enter__(self) -> str:
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{self.server.server_port}/v1"

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()


def reproduce(stage: str, tmp: Path, **env: str) -> str:
    """Run one stage of scripts/reproduce.sh in ``tmp`` (data in tmp/data) with this interpreter and package."""
    bin_dir = tmp / "bin"
    bin_dir.mkdir(exist_ok=True)
    (bin_dir / "python").write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    (bin_dir / "python").chmod(0o755)
    path = f"{bin_dir}{os.pathsep}{os.environ['PATH']}"
    local = f"127.0.0.1,localhost,{os.environ.get('NO_PROXY', '')}"
    environment = {**os.environ, "PATH": path, "PYTHONPATH": str(REPO), "NO_PROXY": local, "no_proxy": local, **env}
    result = subprocess.run(
        ["bash", str(REPO / "scripts" / "reproduce.sh"), stage],
        cwd=tmp,
        env=environment,
        capture_output=True,
        text=True,
        timeout=1800,
    )
    if result.returncode:
        raise AssertionError(
            f"reproduce.sh {stage} exited {result.returncode}:\n{result.stdout[-3000:]}{result.stderr[-3000:]}"
        )
    return result.stdout


def errors(out: Path) -> list[str]:
    return [f"{p}: {r['error']}" for p in out.rglob("*.jsonl") for r in read_jsonl(p) if "error" in r]


class CommandPipelineTest(unittest.TestCase):
    """Every CLI step with scripted command-line models; needs no optional extras."""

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


@unittest.skipUnless(
    all(importlib.util.find_spec(m) for m in ("torch", "transformers", "accelerate")), "needs the train extra"
)
class TrainTest(unittest.TestCase):
    def test_train_stage_produces_checkpoints_that_answer(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            out = tmp / "runs"
            data_stage(tmp / "data", out)
            write_config(tmp / "models.json", {})
            model = tmp / "tiny-model"
            write_tiny_model(model)
            (tmp / "train.json").write_text(
                json.dumps(
                    {
                        "model": str(model),
                        "learning_rate": 1e-3,
                        "warmup_steps": 0,
                        "epochs": 1,
                        "weight_decay": 0.0,
                        "max_grad_norm": 1.0,
                        "max_length": 4096,
                        "batch_size": 1,
                        "gradient_accumulation_steps": 8,
                        "save_steps": 100000,
                        "seed": 0,
                    }
                )
            )
            env = {"CONFIG": str(tmp / "models.json"), "TRAIN_CONFIG": str(tmp / "train.json"), "OUT": str(out)}
            reproduce("train", tmp, **env)
            self.assertEqual(errors(out), [])
            for arm in ("biollm", "single_task"):
                pairs = read_jsonl(out / "train" / f"{arm}.jsonl")
                self.assertTrue(pairs and all(p["prompt"] and p["target"] for p in pairs))
                checkpoints = sorted((out / "checkpoints" / arm).glob("checkpoint-*"))
                self.assertTrue(checkpoints, f"no checkpoint for {arm}")

            checkpoint = sorted((out / "checkpoints" / "biollm").glob("checkpoint-*"))[-1]
            command = [sys.executable, str(TESTS / "hf_model.py"), str(checkpoint)]
            write_config(tmp / "trained.json", {"biollm": {"provider": "command", "command": command}})

            answers = tmp / "answers.jsonl"
            main(
                [
                    "answer",
                    "--cases",
                    str(out / "cases" / "gistbench_interest.jsonl"),
                    "--model",
                    "biollm",
                    "--config",
                    str(tmp / "trained.json"),
                    "--out",
                    str(answers),
                ]
            )
            self.assertEqual(len(read_jsonl(answers)), 2)


def write_tiny_model(path: Path) -> None:
    """A randomly initialized one-layer Llama with a word-level tokenizer and a chat template."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    split = pre_tokenizers.Whitespace()
    words = {w for task in TASKS.values() for w, _ in split.pre_tokenize_str(task["instruction"])}
    specials = ["[UNK]", "</s>", "<|user|>", "<|assistant|>"]
    vocab = {w: i for i, w in enumerate(specials + sorted(words - set(specials)))}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = split
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="[UNK]",
        eos_token="</s>",
        pad_token="</s>",
        additional_special_tokens=["<|user|>", "<|assistant|>"],
    )
    fast.chat_template = (
        "{% for m in messages %}<|{{ m['role'] }}|> {{ m['content'] }} {% endfor %}"
        "{% if add_generation_prompt %}<|assistant|> {% endif %}"
    )
    fast.save_pretrained(path)
    config = LlamaConfig(
        vocab_size=len(vocab),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=4096,
        eos_token_id=vocab["</s>"],
        pad_token_id=vocab["</s>"],
    )
    LlamaForCausalLM(config).save_pretrained(path)


if __name__ == "__main__":
    unittest.main()
