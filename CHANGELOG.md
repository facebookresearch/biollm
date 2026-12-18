# Changelog

## 1.0.0 — initial public release

- `biollm` command-line interface for the public-data reference pipeline: `download`, `cases`, `qa-cases`, `answer`, `references`, `judge`, `support`, `rank`, `grade-qa`, `score`, `templates`, `examples`, `targets` and `train`, plus `scripts/reproduce.sh` to run the data, train, evaluate and score stages.
- Task specification in `biollm/resources/tasks.json`: 16 task families, 103 configurations and 206 interfaces, the 325 GISTBench interest categories grouped into 15 domains, evidence rendering rules and the teacher prompt.
- Evaluation cases from GISTBench, KuaiRec and PersonaMem-v3, with privacy rules for what prompts may show and hold-outs that keep evaluation users out of training.
- Candidate-blind references (independent writers, a checker and an omission audit), judging under strict, narrower and broader credit rules, source support, next-item ranking and general question answering, with bootstrap confidence intervals.
- Training data from an open-weights teacher (Qwen3-235B-A22B-Instruct-2507 by default) and supervised fine-tuning of Llama 3.2 3B Instruct.
- Model providers for OpenAI, Anthropic, Gemini, OpenAI-compatible servers such as vLLM, and local command-line programs, with retries and resumable steps.
