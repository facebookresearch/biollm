# Attribution

BioLLM's original code and documentation are licensed under CC BY-NC 4.0 (see `LICENSE`).

## Taxonomy

The 325 fine-grained category labels in `biollm/resources/tasks.json` (`taxonomy.categories`) are reproduced verbatim, in their published order, from GISTBench: Iordanis Fostiropoulos, Muhammad Rafay Azhar, Abdalaziz Sawwan, et al., [GISTBench: Evaluating LLM User Understanding via Evidence-Based Interest Verification](https://arxiv.org/abs/2603.29112v2), arXiv:2603.29112v2, 2026 (Appendix A, Tables 8–9). They were taken from `gistbench/assets/categories.csv` in the [GISTBench repository](https://github.com/facebookresearch/GISTBench) at commit `f3c1526de977d9197f63705b348d04093ec85b52` (file SHA-256 `6067fd464d39305ba443b2a2c6aa611158e267e75d1bec61ee20a1a50a834962`). The GISTBench materials are CC BY-NC 4.0; see `licenses/GISTBench-CC-BY-NC-4.0.txt`. The arXiv appendix abbreviates two of the labels ("Entrepreneurship & Small Business", "Furniture, Home Appliances & Goods"); this release uses the CSV's spellings at the pinned commit ("Entrepreneurship & Small Business Ownership", "Furniture, Home Appliances & Household Goods").

The grouping of those labels into 15 broad domains (`taxonomy.domains`) was created for this release and is not part of GISTBench. It follows the rule in `taxonomy.grouping_procedure`, which `scripts/group_domains.py` reproduces from `categories.csv`.

## Other material

`CODE_OF_CONDUCT.md` is adapted from [Contributor Covenant 1.4](https://www.contributor-covenant.org/version/1/4/code-of-conduct.html), separately attributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Datasets are downloaded at run time and are not part of this repository:

- GISTBench, https://huggingface.co/datasets/facebook/gistbench (revision `efb5cbf74c172d6fdda83492737594662f503a24`), CC BY-NC 4.0. Per GISTBench's README, its `object_text` field consists of outputs of Llama 3.2 and is subject to the [Llama 3.2 Community License](https://github.com/meta-llama/llama-models/blob/main/models/llama3_2/LICENSE).
- PersonaMem-v3, https://huggingface.co/datasets/bowen-upenn/PersonaMem-v3 (revision `7b00a090b35b7293e6efeeb19494207f32b5a9ee`), CC BY-NC 4.0.
- KuaiRec (Gao et al., 2022, https://kuairec.com/), CC BY-SA 4.0, downloaded from an unofficial Parquet mirror of the original release, https://huggingface.co/datasets/valeriol29/KuaiRec (revision `dc658a7928af7eec258ab3ba12ee0280513db238`), also CC BY-SA 4.0.
- ARC-Easy, https://huggingface.co/datasets/allenai/ai2_arc (revision `210d026faf9955653af8916fad021475a3f00453`), CC BY-SA 4.0.
- BoolQ, https://huggingface.co/datasets/google/boolq (revision `35b264d03638db9f4ce671b711558bf7ff0f80d5`), CC BY-SA 3.0.
- MMLU, https://huggingface.co/datasets/cais/mmlu (revision `c30699e8356da336a370243923dbaf21066bb9fe`), MIT.
- TruthfulQA, https://huggingface.co/datasets/truthfulqa/truthful_qa (revision `741b8276f2d1982aa3d5b832d3ee81ed3b896490`), Apache-2.0.

Models the code uses but does not bundle:

- Llama 3.2 3B Instruct (https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct), the fine-tuning base and the Base model, under the [Llama 3.2 Community License](https://github.com/meta-llama/llama-models/blob/main/models/llama3_2/LICENSE).
- Qwen3-235B-A22B-Instruct-2507 (https://huggingface.co/Qwen/Qwen3-235B-A22B-Instruct-2507), the default teacher, under the Apache License 2.0.

Models trained or fine-tuned on Llama materials or outputs, here the Llama 3.2 3B Instruct base and GISTBench `object_text`, are subject to the Llama 3.2 Community License if distributed: among other terms, the model name must begin with "Llama" and "Built with Llama" must be displayed. The datasets' licenses (CC BY-NC 4.0 for GISTBench and PersonaMem-v3) also apply.
