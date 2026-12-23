# TysonLM - Rebirth

![License](https://img.shields.io/badge/license-MIT-blue)
![Status](https://img.shields.io/badge/status-experimental-orange)
![Platform](https://img.shields.io/badge/platform-Windows-blue)
![Hardware](https://img.shields.io/badge/hardware-CPU-green)

## Overview

TysonLM is an experimental local AI research project
developed by Kevin with AI-assisted engineering.

Its objective is to explore accessible artificial
intelligence on consumer hardware, combining original
neural networks, local language models, literary
knowledge, document retrieval and linguistic tools.

## Architecture

- Native: custom PyTorch language models trained from scratch.
- TITAN: local inference using Qwen2.5-3B-Instruct.
- Rebirth: unified browser-based interface.
- Alexandria: literary knowledge and retrieval.
- TysonLex: lexical and linguistic services.
- TysonTrainer: training and evaluation tools.
- Genesis: contextual and literary routing.
- Semantic Engine: embedding-based document retrieval.
- Mobile: experimental private remote access.

## Research and development

Historical development milestones include:

- Native Transformer with 2,969,423 parameters.
- Character-level and experimental subword tokenization.
- Historical native validation suite: 92 passing tests.
- TITAN Genesis training experiments.
- 71,814 indexed semantic passages in the local library.
- Local conversation history and context management.
- CPU-only hybrid inference.

These are historical local development results,
not independently reproduced benchmarks.

## Development hardware

- Dell Latitude 5410
- Intel Core i5-10310U
- 8 GB RAM
- CPU-only inference and training

## Repository status

This is an experimental source-code preview.

Model weights, private databases, conversation history,
large datasets and personal configuration files are
not distributed with this repository.

Some historical training scripts and resources are
not yet included.

A complete clean installation has not yet been validated.
The dependency manifests document the development environment.

## Third-party technologies

TysonLM integrates PyTorch, Qwen2.5, llama.cpp,
llama-cpp-python, FastEmbed, spaCy, Grammalecte,
DSPy and SQLite.

These technologies retain their respective licenses.
TysonLM does not claim authorship of third-party models.

## License

Original TysonLM code is released under the MIT License.
Third-party components, models and datasets remain
subject to their respective licenses.

## Maintainer

Kevin - barthelemykevin93-coder

Built through iterative experimentation and
AI-assisted software development.

## Neural model portfolio

| Model | Scale | Origin |
|---|---:|---|
| TysonLM D | 2,969,423 parameters | Trained from scratch |
| TITAN Genesis I-IV | 98,040,320 stored weight elements | Trained from scratch |
| TITAN Hybrid | Approximately 3 billion parameters | Qwen2.5-3B-Instruct |

### TITAN Genesis

- Vocabulary: 8,192 tokens
- Embedding dimension: 768
- Positional context: 512
- Weight precision: FP32
- Weight size: 373.99 MiB
- Four historical training generations
- Six locally preserved checkpoints

The stored weight count was verified directly from
the PyTorch checkpoints. The unique trainable parameter
count remains to be independently verified.

### TITAN Hybrid

- Base model: Qwen2.5-3B-Instruct
- Format: GGUF
- Quantization: Q4_K_M
- Local model size: 2,007.42 MiB
- CPU inference through llama.cpp

TITAN Hybrid integrates a third-party pretrained model.
It was not trained from scratch by TysonLM.

### Model distribution

Native model weights are currently preserved locally.
Future downloadable checkpoints may be distributed
through GitHub Releases after licensing and
reproducibility checks.
