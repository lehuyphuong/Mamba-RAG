# MambaRALM — Mamba-Chat RAG Inference Pipeline

A production inference pipeline using **Mamba-Chat 2.8B** as the backbone LLM inside a Retrieval-Augmented Generation (RAG) system. Adapted from the original research project by Jaskowski, Bridges & Barton (Georgia Tech, 2024).

---

## Table of Contents

- [What is this?](#what-is-this)
- [Architecture Overview](#architecture-overview)
- [Why Mamba instead of a Transformer?](#why-mamba-instead-of-a-transformer)
- [Hardware Requirements](#hardware-requirements)
- [Project Structure](#project-structure)
- [Setup Guide](#setup-guide)
- [Running the Pipeline](#running-the-pipeline)
- [Troubleshooting](#troubleshooting)
- [Key Design Decisions](#key-design-decisions)
- [References](#references)

---

## What is this?

This is an **inference-only** RAG pipeline. It takes your `.txt` documents, indexes them into a FAISS vector store, and uses Mamba-Chat to answer natural language questions grounded in that document knowledge.

It is converted and cleaned from the original [MambaRALM](https://github.com/abarton51/MambaRALM) research notebook, which compared Mamba-based and Transformer-based RALMs on the TriviaQA benchmark. This version strips out all evaluation/experiment code and runs as a clean, standalone inference server.

---

## Architecture Overview

The pipeline has two phases:

### Phase 1 — Offline Indexing (run once)
```
Raw .txt documents
  → DirectoryLoader         (load all .txt files from ./documents/)
  → CharacterTextSplitter   (chunk size=1000, overlap=30)
  → HuggingFaceEmbeddings   (BAAI/bge-small-en-v1.5)
  → FAISS vector index      (saved to ./vector_stores/mamba_rag_store/)
```

### Phase 2 — Online Inference (every query)
```
User query
  → HuggingFaceEmbeddings   (same model, embed the query)
  → FAISS similarity search (top-k chunks by cosine similarity)
  → Prompt builder          (system message + context + user question)
  → apply_chat_template()   (tokenize as message list)
  → MambaLMHeadModel        (Mamba-Chat 2.8B, float16, cuda:0)
  → format_output()         (extract assistant reply)
  → Answer
```

---

## Why Mamba instead of a Transformer?

Mamba is a **State Space Model (SSM)** architecture introduced by Gu & Dao (2023). Key differences from Transformers that matter for RAG:

| Property | Transformer | Mamba |
|---|---|---|
| Complexity | O(n²) — quadratic in sequence length | O(n) — linear |
| Context limit | Hard limit (e.g. 2048 tokens for Dolly) | No explicit limit |
| KV-cache | Required, grows with context | Not needed |
| Inference speed | 1× baseline | ~5× faster than same-size Transformer |
| RAG with high k | Degrades sharply past context limit | Degrades gracefully |

**Key finding from the original paper:** At k≤7 retrieved chunks, Mamba-Chat and Dolly-v2-3B perform similarly (~44% vs ~47% on TriviaQA). But at k=10, Mamba-Chat achieves **29.6%** while Dolly collapses to **10.7%** — because Dolly hits its context window limit. Mamba can even run at k=20 (21.5%) which is impossible for Dolly.

---

## Hardware Requirements

This pipeline was tested on:

| Component | Spec |
|---|---|
| GPU | NVIDIA GeForce RTX 5090 |
| VRAM | 33.7 GB |
| CUDA Driver | 580.126.09 |
| CUDA Version | 13.0 |
| Python | 3.12 |
| OS | Ubuntu 24.04 |
| Platform | vast.ai cloud GPU |

Minimum requirements: any CUDA-capable GPU with **8+ GB VRAM** (Mamba-Chat 2.8B in float16 uses ~6 GB).

---

## Project Structure

```
MambaRALM/
├── mamba_rag_inference.py   # Main inference script
├── requirements.txt         # Python dependencies
├── documents/               # Your .txt knowledge base (add files here)
├── vector_stores/
│   └── mamba_rag_store/     # FAISS index (auto-created on first run)
└── src/                     # Original research source code (reference only)
    ├── mamba_ralm.py        # Original MambaRALM class
    ├── ralm.py              # Base RALM class
    ├── vector_store.py      # Original RAGVectorStore class
    ├── dolly_ralm.py        # Dolly (Transformer baseline)
    ├── config.py            # Device config
    └── triviaqa_evaluation.py  # Evaluation scripts (not used in inference)
```

---

## Setup Guide

### Step 1 — Provision a vast.ai instance

When creating your instance, use this Docker image:
```
cuda-13.0.2-cudnn-devel-ubuntu24.04-py312-2026-03-26
```
> **Important:** Do NOT use `vastai/base-image:cuda-13.1.1-auto` or any cu130 nightly image — they ship with a broken pre-installed torch that conflicts with mamba-ssm compilation.

### Step 2 — Clone or upload the project
```bash
cd /workspace
# Upload mamba_rag_inference.py and requirements.txt via vast.ai file manager
# or clone your repo
```

### Step 3 — Install PyTorch (nightly cu130)
```bash
pip install numpy
pip install torch torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/nightly/cu130 \
    --no-cache-dir
```

Verify:
```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
# Expected: torch version with cu130, True
```

### Step 4 — Install mamba-ssm (must use --no-build-isolation)

> This is the most critical step. Without `--no-build-isolation`, pip creates an isolated build environment that picks up the wrong torch version and the CUDA kernel compilation fails.

```bash
# Install causal-conv1d first (dependency of mamba-ssm)
CAUSAL_CONV1D_FORCE_BUILD=TRUE \
CAUSAL_CONV1D_SKIP_CUDA_BUILD=FALSE \
pip install causal-conv1d --no-cache-dir --no-build-isolation

# Then mamba-ssm
MAMBA_FORCE_BUILD=TRUE \
MAMBA_SKIP_CUDA_BUILD=FALSE \
pip install mamba-ssm --no-cache-dir --no-build-isolation
```

Verify:
```bash
python -c "
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel
print('mamba-ssm: OK')
"
```

### Step 5 — Install remaining dependencies
```bash
pip install -r requirements.txt
pip install -U langchain-huggingface
```

### Step 6 — Add your documents
```bash
mkdir -p documents
# Copy your .txt knowledge base files into ./documents/
# Example:
echo "Japan is an island country in East Asia..." > documents/japan.txt
```

### Step 7 — Build the FAISS index (first time only)
```bash
python mamba_rag_inference.py --build_db --mode interactive
```

The index is saved to `./vector_stores/mamba_rag_store/` and loads automatically on all future runs.

---

## Running the Pipeline

### Interactive mode (recommended for exploration)
```bash
python mamba_rag_inference.py --mode interactive
```

Example session:
```
Query > where is japan?
Answer : Japan is an island country located in East Asia...
[k=4 | retrieve=0.378s | generate=15.785s | total=16.164s]

Query > k=7
[Config] top_k set to 7

Query > what are the main islands of japan?
Answer : The five main islands of Japan are Hokkaido, Honshu...
```

### Single query mode
```bash
python mamba_rag_inference.py --mode single \
    --query "Where is Japan located?"
```

### Batch mode
Create a `queries.json` file:
```json
["Where is Japan?", "What is the population of Japan?", "Who is the emperor of Japan?"]
```

Run:
```bash
python mamba_rag_inference.py --mode batch \
    --queries_file queries.json \
    --output_file results.json
```

### Rebuild the index (after adding new documents)
```bash
python mamba_rag_inference.py --build_db --mode interactive
```

### All available arguments
```bash
python mamba_rag_inference.py --help
```

| Argument | Default | Description |
|---|---|---|
| `--mode` | `interactive` | `interactive`, `single`, or `batch` |
| `--query` | None | Query string for `single` mode only |
| `--queries_file` | `queries.json` | Input JSON list of queries for `batch` mode |
| `--output_file` | `results.json` | Output file for batch results |
| `--top_k` | `4` | Number of chunks to retrieve per query |
| `--max_response_length` | `150` | Max new tokens to generate |
| `--build_db` | False | Force rebuild FAISS index from `./documents/` |

---

## Key Design Decisions

**Why `MambaLMHeadModel` and not `AutoModelForCausalLM`?**
Mamba-Chat uses a custom architecture from the `mamba_ssm` package. `AutoModelForCausalLM` from HuggingFace transformers does not support it. You must import `MambaLMHeadModel` from `mamba_ssm.models.mixer_seq_simple` directly.

**Why `max_length` and not `max_new_tokens`?**
The original `src/mamba_ralm.py` uses `max_length = input_ids.shape[1] + max_response_length`. This is a total token budget, not a new-token budget. Using `max_new_tokens` instead would generate a different (usually shorter) output.

**Why borrow the chat template from another tokenizer?**
The original code borrowed `chat_template` from `BAAI/bge-small-en-v1.5` because `mamba-chat`'s tokenizer doesn't define one. Newer versions of that tokenizer no longer have one either, so we define the Jinja2 template string directly from the official mamba-chat repository.

**Why `--no-build-isolation` for mamba-ssm?**
`pip` creates an isolated build environment in `/tmp/pip-build-env-*/` when compiling CUDA extensions. This isolated environment finds the system-level torch (which may be a different version) instead of your venv's torch, causing CUDA ABI mismatches. `--no-build-isolation` forces compilation against your active venv directly.

---

## References

- Jaskowski, S., Bridges, N., Barton, A. (2024). *Analyzing RALMs with Selective State Space and Attention based Architectures for Long Sequence Modeling*. Georgia Institute of Technology. [GitHub](https://github.com/abarton51/MambaRALM)
- Gu, A., & Dao, T. (2023). *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*. [arXiv:2312.00752](https://arxiv.org/abs/2312.00752)
- Dao, T., & Gu, A. (2024). *Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality (Mamba-2)*. ICML 2024. [arXiv:2405.21060](https://arxiv.org/abs/2405.21060)
- Lewis, P. et al. (2021). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*. NeurIPS 2020.
- mamba-chat official repo: [https://github.com/redotvideo/mamba-chat](https://github.com/redotvideo/mamba-chat)
- mamba-ssm official repo: [https://github.com/state-spaces/mamba](https://github.com/state-spaces/mamba)
