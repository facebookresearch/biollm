# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Supervised fine-tuning with next-token loss on target tokens only."""

from __future__ import annotations

from pathlib import Path

from .files import read_json, read_jsonl


def encode(tokenizer, row: dict) -> dict:
    """Token IDs for a prompt and target pair; labels mask the prompt with -100 so that only
    target tokens (and the end-of-sequence token) carry loss."""
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": row["prompt"]}], tokenize=False, add_generation_prompt=True
    )
    prompt = tokenizer(text, add_special_tokens=False)["input_ids"]
    target = tokenizer(row["target"] + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
    return {"input_ids": prompt + target, "labels": [-100] * len(prompt) + target}


def collate(batch: list[dict], pad: int):
    """Right-pad a batch; padding is masked from attention and from the loss."""
    import torch

    width = max(len(r["input_ids"]) for r in batch)
    return {
        "input_ids": torch.tensor([r["input_ids"] + [pad] * (width - len(r["input_ids"])) for r in batch]),
        "labels": torch.tensor([r["labels"] + [-100] * (width - len(r["labels"])) for r in batch]),
        "attention_mask": torch.tensor(
            [[1] * len(r["input_ids"]) + [0] * (width - len(r["input_ids"])) for r in batch]
        ),
    }


def train(data: Path, config: Path, out: Path) -> None:
    """Fine-tune ``config["model"]`` on prompt and target pairs and save checkpoints in ``out``.

    Prompts go through the model's chat template; loss is computed only on target tokens.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

    settings = read_json(config)
    tokenizer = AutoTokenizer.from_pretrained(settings["model"])
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    max_length = settings["max_length"]
    source = read_jsonl(data)
    if not source:
        raise SystemExit(f"{data} has no training examples")
    encoded = [encode(tokenizer, r) for r in source]
    rows = [r for r in encoded if len(r["input_ids"]) <= max_length]
    print(f"{len(rows)} of {len(source)} examples fit in {max_length} tokens and are used")
    if len(rows) < 0.95 * len(source):
        raise SystemExit(f"more than 5% of examples exceed max_length {max_length}; raise it in {config}")

    # fp32 master weights with bf16 compute: small learning-rate updates would round away in bf16 weights.
    model = AutoModelForCausalLM.from_pretrained(settings["model"]).float()
    model.gradient_checkpointing_enable()
    arguments = TrainingArguments(
        output_dir=str(out),
        learning_rate=settings["learning_rate"],
        warmup_steps=settings["warmup_steps"],
        lr_scheduler_type="cosine",
        num_train_epochs=settings["epochs"],
        weight_decay=settings["weight_decay"],
        max_grad_norm=settings["max_grad_norm"],
        per_device_train_batch_size=settings["batch_size"],
        gradient_accumulation_steps=settings["gradient_accumulation_steps"],
        bf16=True,
        use_cpu=not torch.cuda.is_available(),
        save_steps=settings["save_steps"],
        logging_steps=settings.get("logging_steps", 25),
        report_to=[],
        remove_unused_columns=False,
        seed=settings.get("seed", 0),
    )
    Trainer(
        model=model,
        args=arguments,
        train_dataset=rows,
        data_collator=lambda batch: collate(batch, tokenizer.pad_token_id),
        processing_class=tokenizer,
    ).train(resume_from_checkpoint=any(Path(out).glob("checkpoint-*")))
    model.save_pretrained(out / "final")
    tokenizer.save_pretrained(out / "final")
