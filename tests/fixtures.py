# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Synthetic datasets in the download formats, scripted model configurations, an
OpenAI-compatible test server, a ``scripts/reproduce.sh`` runner and a tiny trainable model."""

import datetime as dt
import json
import os
import subprocess
import sys
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from biollm.cli import main
from biollm.files import read_jsonl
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
            rows.append(
                {
                    "user_id": user,
                    "object_id": 1000 * user + i,
                    "interaction_type": "explicit_positive" if i % 2 else "implicit_positive",
                    "interaction_time": (start + dt.timedelta(days=i)).isoformat(),
                    "object_text": TAGS[i % len(TAGS)],
                }
            )
        for i, kind in enumerate(["implicit_negative"] * 3 + ["explicit_negative"] * 2):
            rows.append(
                {
                    "user_id": user,
                    "object_id": 1000 * user + 100 + i,
                    "interaction_type": kind,
                    "interaction_time": (start + dt.timedelta(hours=6 * i + 3)).isoformat(),
                    "object_text": "#crypto #trading",
                }
            )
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
                items.append(
                    {
                        "source_object_id": 900000 + 10000 * user + 1000 * a + i,
                        "source_timestamp": 1775184701 - 36000 * (10 * a + i),
                        "source_hashtags": TAGS[i % len(TAGS)].split(),
                        "event_location": {"city": "Austin", "region": "TX", "country": "USA"},
                        "source_interaction_type": "explicit_positive" if i % 2 else "implicit_positive",
                        "interaction_format": {"app": app.title(), "action": "liked" if i % 2 else "lingered_on_post"},
                        "relationship": "public",
                        "content_type": "short_video",
                        "content": {"title": "A short clip", "metadata": {"creator_handle": handles[i % len(handles)]}},
                    }
                )
            items.append(
                {
                    "source_object_id": 900000 + 10000 * user + 1000 * a + 50,
                    "source_timestamp": 1775184701 - 7200,
                    "source_hashtags": ["#Cats"],
                    "source_interaction_type": "explicit_positive",
                    "interaction_format": {
                        "app": app.title(),
                        "action": "at_ai_focus_topic",
                        "user_message": "@ai more sleepy cat videos please",
                    },
                    "relationship": "public",
                    "content_type": "short_video",
                    "content": {"title": "Cat nap"},
                }
            )
            for i in range(2):
                items.append(
                    {
                        "source_object_id": 900000 + 10000 * user + 1000 * a + 60 + i,
                        "source_timestamp": 1775184701 - 5000 - i,
                        "source_hashtags": ["#Crypto"],
                        "source_interaction_type": "explicit_negative",
                        "interaction_format": {"app": app.title(), "action": "not_interested"},
                        "relationship": "public",
                        "content_type": "text",
                        "content": {"title": "Coins"},
                    }
                )
            items.append(
                {
                    "source_object_id": 900000 + 10000 * user + 1000 * a + 70,
                    "source_timestamp": 1775184701 - 9000,
                    "source_hashtags": ["#Gossip"],
                    "source_interaction_type": "implicit_negative",
                    "interaction_format": {"app": app.title(), "action": "skipped_post"},
                    "relationship": "public",
                }
            )
            items.append(
                {
                    "source_object_id": 900000 + 10000 * user + 1000 * a + 80,
                    "source_timestamp": 1775184701 - 100,
                    "source_hashtags": ["#Selfie"],
                    "source_interaction_type": "explicit_positive",
                    "interaction_format": {"app": app.title(), "action": "posted_image"},
                    "relationship": "self",
                    "is_self_authored": True,
                    "content_type": "image",
                    "content": {"title": "Me"},
                }
            )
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
    """The errors recorded in every JSONL file under ``out``."""
    return [f"{p}: {r['error']}" for p in out.rglob("*.jsonl") for r in read_jsonl(p) if "error" in r]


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
