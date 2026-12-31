<div align="center">

# kinex-astra-qwen-distill

### Long-Context Multimodal Full-SFT Distillation of Embodied Agent Trajectories into Qwen3.5-4B

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Backbone](https://img.shields.io/badge/Backbone-Qwen3.5--4B%20(Full--SFT)-1F4E79)](#overview)
[![Context](https://img.shields.io/badge/Context-16K%20%7C%208%20Views-1B9E77)](#training-setup)
[![License](https://img.shields.io/badge/License-MIT-1B9E77.svg)](LICENSE)

</div>

---

## Overview

**kinex-astra-qwen-distill** implements a full-parameter Supervised Fine-Tuning (SFT) and LIBERO diagnostic pipeline that distills multi-turn embodied tool-calling trajectories into **Qwen3.5-4B** under long multimodal contexts (`16,384` tokens, up to `8` visual observations per decision step).

- **Assistant & Tool-Call Only Supervision**: Strictly masks system prompts, user turns, and tool execution responses (`mask_system`, `mask_user`, `mask_tool_result`), optimizing cross-entropy exclusively on assistant reasoning and tool-call tokens.
- **Memory-Efficient Full-SFT on BF16**: Combines gradient checkpointing, dynamic batching, and **BF16 optimizer states** (resolving the 60.96 GB FP32 AdamW OOM bottleneck on 64 GB accelerators).
- **Iterative Data Recipes (`d1`–`d1v7`) & LIBERO Probes**: Includes motion formatting (`build_d1v3_motion.py`), localization supervision (`build_localization_supervision.py`), vision-dependence probes, and LIBERO NPU/GPU evaluators.

---

## Training Convergence Across Data Recipes

<div align="center">
  <img src="assets/fig_training_dynamics.png" width="96%" alt="kinex-astra-qwen-distill Training Convergence" />
</div>

| Recipe | Config | Steps | Wall Time | Tail-3 Window Mean Loss ↓ | Best Window Loss ↓ | Reduction vs. Base |
|---|---|:---:|:---:|:---:|:---:|:---:|
| Base (`formal_run1`) | `configs/train.yaml` | 135 | 1,724 s | 0.595 | 0.219 | — |
| D1 (`formal_run_d1`) | `configs_d1/train_d1.yaml` | 57 | 917 s | 0.306 | 0.224 | −48.6% tail |
| **D1v2 (`formal_run_d1v2`)** | `configs_d1/train_d1v2.yaml` | 111 | 1,145 s | **0.283** | **0.117** | **−52.5% tail / −46.5% best** |

> **Scope Note**: The figures above summarize verified Ascend 910B3 full-SFT training logs (`formal_run1`, `formal_run_d1`, `formal_run_d1v2`). Environment replay fidelity (`12/40` vs. teacher `34/40`, documented in `docs/existing_experiments.md`) is kept strictly separate from learned-policy closed-loop success rates.

---

## Repository Structure

```text
kinex-astra-qwen-distill/
├── assets/                  # Publication figures (300 DPI PNG & SVG)
├── code/
│   ├── data_processing/     # Session parsing, D1/D1v3 motion builders, tokenization & validation
│   ├── training/            # Full-SFT trainer, smoke checks, memory & shape diagnostics
│   └── evaluation/          # LIBERO adapter, NPU/GPU eval, localization & vision-dependence probes
├── configs/                 # Base full-SFT configuration (train.yaml)
├── configs_d1/              # Iterative D1–D1v7 recipe configurations
├── docs/                    # Data audit, training plan, and evaluation plan
├── requirements.txt
└── LICENSE
```

---

## Quick Start

### Installation

```bash
pip install -r requirements.txt
```

### Data Preparation & Full-SFT Training

1. Configure `model.path`, `data.release_root`, `data.processed_dir`, and `training.output_dir` in `configs/train.yaml` or `configs_d1/train_d1v2.yaml`.
2. Build and validate the tokenized SFT dataset:

```bash
python code/data_processing/build_sft_dataset_d1.py
python code/data_processing/validate_dataset.py
```

3. Run memory diagnostics and launch Full-SFT:

```bash
python code/training/smoke_full_sft.py --config configs_d1/train_d1v2.yaml
python code/training/train_full_sft.py --config configs_d1/train_d1v2.yaml
```

4. Evaluate on LIBERO:

```bash
python code/evaluation/eval_libero.py --help
```

---

## Citation

```bibtex
@misc{kinex_astra_qwen_distill_2026,
  title  = {kinex-astra-qwen-distill: Long-Context Multimodal Full-SFT Distillation into Qwen3.5-4B},
  author = {dcsnkj},
  year   = {2026},
  url    = {https://github.com/dcsnkj/kinex-astra-qwen-distill}
}
```

## License

Released under the [MIT License](LICENSE).
