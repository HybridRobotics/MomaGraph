# [MomaGraph <img src="assets/logo.png" alt="MomaGraph Logo" width="50px" style="vertical-align: middle;">: State-Aware Unified Scene Graphs with Vision-Language Models for Embodied Task Planning](/)

[![arXiv](https://img.shields.io/badge/arXiv-2512.16909-b31b1b.svg)](https://arxiv.org/abs/2512.16909)
[![MomaGraph-Bench](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Dataset-blue)](https://huggingface.co/datasets/cheryyunl/MomaGraph-Bench)
[![MomaGraph-R1](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-blue)](https://huggingface.co/cheryyunl/MomaGraph-R1)
[![ICLR 2026 Oral](https://img.shields.io/badge/ICLR%202026-Oral%20%7C%20Top%201%25-c1121f)](#)


<div align="center">
  <img src="assets/Teaser.png" alt="MomaGraph Teaser" width="100%">
</div>


This is the official implementation and benchmark evaluation repository of **MomaGraph**, focusing on evaluating the model's capability in **embodied task planning** by leveraging **state-aware unified scene graphs**.

## Overview

We provide two evaluation modes to assess the effectiveness of the generated scene graphs on **MomaGraph-Bench**:

1.  **Graph-then-Plan (`eval.py`)**: Requires the model to first generate a structured Scene Graph (JSON format) as a Chain-of-Thought (CoT) before answering the multiple-choice question. This validates whether the model can ground its reasoning in the scene structure.
2.  **Direct QA Evaluation (`eval_direct.py`)**: A baseline mode where the model answers the question directly without explicit scene graph generation.

## Setup

Ensure you have `vllm` and `datasets` installed:

```bash
pip install vllm datasets
```

## Usage

### 1. Graph-then-Plan (Main Method)

Run the evaluation with Scene Graph generation on MomaGraph-Bench:

```bash
python3 eval.py --model_path /path/to/your/model --dataset_name cheryyunl/momagraph-bench
```

- **Input**: Multi-view images + Task Instruction + Question.
- **Output**: A JSONL file containing the generated scene graph, final choice, and accuracy metrics.
- **Logic**: The model is prompted to analyze objects, spatial relations, and functional relationships before making a decision.

### 2. Direct QA Baseline

Run the direct baseline for comparison:

```bash
python3 eval_direct.py --model_path /path/to/your/model --dataset_name cheryyunl/momagraph-bench
```

## Citation

```bibtex
@article{ju2025momagraph,
  title={MomaGraph: State-Aware Unified Scene Graphs with Vision-Language Model for Embodied Task Planning},
  author={Ju, Yuanchen and Liang, Yongyuan and Wang, Yen-Jen and Gireesh, Nandiraju and Ju, Yuanliang and Lee, Seungjae and Gu, Qiao and Hsieh, Elvis and Huang, Furong and Sreenath, Koushil},
  journal={International Conference on Learning Representations},
  year={2026}
}
```
