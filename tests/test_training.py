# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Supervised fine-tuning: the target-only loss mask and the train stage of scripts/reproduce.sh (train extra)."""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

from biollm.cli import main
from biollm.files import read_jsonl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixtures import TESTS, data_stage, errors, reproduce, write_config, write_tiny_model


@unittest.skipUnless(all(importlib.util.find_spec(m) for m in ("torch", "transformers")), "needs the train extra")
class TrainingMaskTest(unittest.TestCase):
    def test_loss_covers_target_tokens_only_on_a_mixed_length_batch(self):
        from transformers import AutoTokenizer

        from biollm import training

        with tempfile.TemporaryDirectory() as tmp:
            write_tiny_model(Path(tmp))
            tokenizer = AutoTokenizer.from_pretrained(tmp)
            rows = [
                training.encode(tokenizer, {"prompt": "List the user's interests", "target": "Golf"}),
                training.encode(tokenizer, {"prompt": "Interests", "target": "Golf and baking"}),
            ]
            batch = training.collate(rows, tokenizer.pad_token_id)
        for row, labels, mask in zip(rows, batch["labels"].tolist(), batch["attention_mask"].tolist(), strict=True):
            prompt_length = row["labels"].count(-100)
            length = len(row["input_ids"])
            self.assertEqual(labels[:prompt_length], [-100] * prompt_length)
            self.assertEqual(labels[prompt_length:length], row["input_ids"][prompt_length:])
            self.assertTrue(all(v == -100 for v in labels[length:]))
            self.assertEqual(mask, [1] * length + [0] * (len(mask) - length))
        self.assertNotEqual(len(rows[0]["input_ids"]), len(rows[1]["input_ids"]))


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


if __name__ == "__main__":
    unittest.main()
