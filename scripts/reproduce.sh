#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Runs the public-data reference pipeline. Run the stages in order:
#   scripts/reproduce.sh data      download datasets and build evaluation cases
#   scripts/reproduce.sh train     build training data and fine-tune BioLLM and Single-task
#   (the default teacher is Qwen3-235B-A22B-Instruct-2507 served with vLLM on port 8003, e.g.
#    vllm serve Qwen/Qwen3-235B-A22B-Instruct-2507 --port 8003 --tensor-parallel-size 8)
#   (select each arm's checkpoint by Interest Prediction strict F1 on runs/cases/validation_interest.jsonl,
#    writing each checkpoint's answers and judgments to its own files, as in docs/evaluation.md, then serve the three 3B checkpoints with vLLM on the ports in configs/models.json, e.g.
#    vllm serve runs/checkpoints/biollm/checkpoint-N --served-model-name biollm --port 8000 --max-model-len 32768
#    vllm serve runs/checkpoints/single_task/checkpoint-N --served-model-name single_task --port 8001 --max-model-len 32768
#    vllm serve meta-llama/Llama-3.2-3B-Instruct --port 8002 --max-model-len 32768)
#   scripts/reproduce.sh evaluate  answers, references and judgments
#   scripts/reproduce.sh score     result tables in runs/tables
# Each step resumes from its output, so rerunning a stage after an interruption continues
# where it stopped. Model steps exit non-zero while any item is failing.
# Export OPENAI_API_KEY, ANTHROPIC_API_KEY and GEMINI_API_KEY for the evaluate stage.
set -euo pipefail

CONFIG=${CONFIG:-configs/models.json}
TRAIN_CONFIG=${TRAIN_CONFIG:-configs/train.json}
OUT=${OUT:-runs}
CANDIDATES=${CANDIDATES:-"biollm single_task base gemini_flash gemini_2_5_pro claude_4_6 gpt_5"}
QA_MODELS=${QA_MODELS:-"biollm single_task base gemini_flash"}
REFERENCE=${REFERENCE:-biollm}
STAGE=${1:-}
case $STAGE in data|train|evaluate|score) ;; *) echo "usage: scripts/reproduce.sh data|train|evaluate|score" >&2; exit 2 ;; esac
mkdir -p "$OUT"
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT/reproduce.log"; }
biollm() { python -m biollm "$@" 2>&1 | tee -a "$OUT/reproduce.log"; }

if [[ $STAGE == data ]]; then
  log "download datasets"
  for d in gistbench kuairec personamem; do biollm download "$d"; done
  log "build cases"
  biollm cases --task main --source gistbench --out "$OUT/cases/gistbench_interest.jsonl"
  biollm cases --task main --source kuairec --out "$OUT/cases/kuairec_interest.jsonl"
  biollm cases --task next_item --source gistbench --out "$OUT/cases/gistbench_next_item.jsonl"
  biollm cases --task curriculum --users 10 --out "$OUT/cases/curriculum.jsonl"
  # Validation users exclude evaluation users and users whose histories overlap theirs.
  biollm cases --task main --source gistbench --skip 150 --users 50 \
    --exclude "$OUT"/cases/{gistbench_interest,kuairec_interest,gistbench_next_item,curriculum}.jsonl \
    --out "$OUT/cases/validation_interest.jsonl"
  biollm qa-cases --out "$OUT/cases/qa"
fi

if [[ $STAGE == train ]]; then
  log "build training data and train BioLLM and Single-task"
  shopt -s nullglob
  held=("$OUT"/cases/*.jsonl)
  shopt -u nullglob
  (( ${#held[@]} >= 5 )) || { echo "run the data stage with OUT=$OUT first" >&2; exit 1; }
  biollm templates --config "$CONFIG" --out "$OUT/train/templates.jsonl"
  biollm examples --templates "$OUT/train/templates.jsonl" --exclude "${held[@]}" --main-extra 500 \
    --out "$OUT/train/biollm_prompts.jsonl"
  biollm targets --examples "$OUT/train/biollm_prompts.jsonl" --config "$CONFIG" \
    --out "$OUT/train/biollm_targets.jsonl" --train "$OUT/train/biollm.jsonl"
  # Single-task gets exactly as many training pairs as BioLLM kept after empty targets were dropped;
  # a few extra prompts cover empty Single-task targets.
  total=$(wc -l < "$OUT/train/biollm.jsonl")
  biollm examples --exclude "${held[@]}" --single-task $(( total + total / 20 + 10 )) \
    --out "$OUT/train/single_task_prompts.jsonl"
  biollm targets --examples "$OUT/train/single_task_prompts.jsonl" --config "$CONFIG" \
    --out "$OUT/train/single_task_targets.jsonl" --train "$OUT/train/single_task.jsonl" --size "$total"
  for arm in biollm single_task; do
    biollm train --data "$OUT/train/${arm}.jsonl" --config "$TRAIN_CONFIG" --out "$OUT/checkpoints/$arm"
  done
fi

if [[ $STAGE == evaluate ]]; then
  for task in gistbench_interest kuairec_interest curriculum; do
    log "$task: answers, references, judgments"
    for m in $CANDIDATES; do
      biollm answer --cases "$OUT/cases/$task.jsonl" --model "$m" --config "$CONFIG" --out "$OUT/$task/answers/$m.jsonl"
    done
    biollm references --cases "$OUT/cases/$task.jsonl" --config "$CONFIG" --out "$OUT/$task/references.jsonl"
    answers=(); for m in $CANDIDATES; do answers+=("$OUT/$task/answers/$m.jsonl"); done
    biollm judge --cases "$OUT/cases/$task.jsonl" --answers "${answers[@]}" \
      --references "$OUT/$task/references.jsonl" --config "$CONFIG" --out "$OUT/$task/judged.jsonl"
  done
  log "source support"
  answers=(); for m in $CANDIDATES; do answers+=("$OUT/curriculum/answers/$m.jsonl"); done
  biollm support --cases "$OUT/cases/curriculum.jsonl" --answers "${answers[@]}" \
    --claims "$OUT/curriculum/judged.jsonl" --config "$CONFIG" --out "$OUT/curriculum/support.jsonl"
  log "next-item ranking"
  for m in $CANDIDATES; do
    biollm answer --cases "$OUT/cases/gistbench_next_item.jsonl" --model "$m" --config "$CONFIG" \
      --out "$OUT/next_item/answers/$m.jsonl"
  done
  biollm references --pool --cases "$OUT/cases/gistbench_next_item.jsonl" --config "$CONFIG" --out "$OUT/next_item/pools.jsonl"
  answers=(); for m in $CANDIDATES; do answers+=("$OUT/next_item/answers/$m.jsonl"); done
  biollm rank --cases "$OUT/cases/gistbench_next_item.jsonl" --answers "${answers[@]}" \
    --pools "$OUT/next_item/pools.jsonl" --config "$CONFIG" --out "$OUT/next_item/ranked.jsonl"
  log "general question answering"
  for m in $QA_MODELS; do
    for suite in "$OUT"/cases/qa/*.jsonl; do
      biollm answer --cases "$suite" --model "$m" --config "$CONFIG" --out "$OUT/qa/answers/$m/$(basename "$suite")"
    done
  done
  answers=(); for m in $QA_MODELS; do answers+=("$OUT"/qa/answers/"$m"/*.jsonl); done
  biollm grade-qa --cases "$OUT/cases/qa" --answers "${answers[@]}" --out "$OUT/qa/graded.json"
fi

if [[ $STAGE == score ]]; then
  log "tables"
  biollm score interest --input "$OUT/gistbench_interest/judged.jsonl" "$OUT/kuairec_interest/judged.jsonl" \
    --out "$OUT/tables/interest.json"
  paired=()
  if [[ " $CANDIDATES " == *" $REFERENCE "* ]]; then paired=(--reference-model "$REFERENCE"); else log "no paired differences: $REFERENCE is not a candidate"; fi
  biollm score curriculum --input "$OUT/curriculum/judged.jsonl" ${paired[@]+"${paired[@]}"} --out "$OUT/tables/curriculum.json"
  biollm score support --input "$OUT/curriculum/support.jsonl" --out "$OUT/tables/source_support.json"
  biollm score rank --input "$OUT/next_item/ranked.jsonl" --out "$OUT/tables/next_item.json"
  biollm score qa --input "$OUT/qa/graded.json" --out "$OUT/tables/general_qa.json"
fi
log "done: $STAGE"
