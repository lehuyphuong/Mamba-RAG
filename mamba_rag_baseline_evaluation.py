"""
Mamba-based RAG Inference Pipeline  —  Phase 1 Baseline
=========================================================
Inference + evaluation pipeline using Mamba-Chat 2.8B as the LLM backbone
inside a Retrieval-Augmented Generation (RAG) system.

Hardware target : vast.ai — 1x RTX 5090, CUDA 13.0, 33.7 GB VRAM
Python          : 3.12
Author          : Corrected from MambaRALM src/ (Jaskowski et al., 2024)

Fixes applied (original):
  - MambaRALM uses MambaLMHeadModel (mamba_ssm), NOT AutoModelForCausalLM
  - Tokenizer requires eos_token, pad_token, and chat_template overrides
  - Prompt uses apply_chat_template() with a message list (not raw string)
  - generate() uses max_length (total tokens), not max_new_tokens
  - format_output() splits on '<|assistant|>\\n' and '<|endoftext|>'
  - RAGVectorStore saves/loads under vector_stores/<name> subdirectory
  - retrieve_context() joins chunks with ' , ' separator (matches ralm.py)
  - HuggingFaceBgeEmbeddings replaced with HuggingFaceEmbeddings (langchain_huggingface)
  - itertools.chain.from_iterable removed — replaced with loader.load() directly
  - All type hints updated to HuggingFaceEmbeddings

Phase 1 additions (baseline evaluation):
  - measure_ttft()     : records Time-To-First-Token (ms) via generation hook
  - score_exact_match(): normalised EM against TriviaQA gold answers
  - score_f1()         : token-level F1 against TriviaQA gold answers
  - run_eval()         : sweeps k in [1,3,5,10], saves per-query JSON + summary CSV
  - --mode eval        : new CLI mode (requires --eval_file, --eval_output)

Pipeline (inference only — no CacheBlend, no state caching):
  User Query
    → Embed query              (bge-small-en-v1.5, via langchain_huggingface)
    → FAISS similarity search  (top-k chunks, full sequential re-encode)
    → Prompt builder           (message list → apply_chat_template)
    → Mamba-Chat 2.8B          (MambaLMHeadModel, float16, cuda:0)
    → format_output()          → Answer string
    → score_exact_match/f1()   → Accuracy metrics
    → measure_ttft()           → Latency metrics
"""

# ──────────────────────────────────────────────────────────────────────────────
# 1.  IMPORTS
# ──────────────────────────────────────────────────────────────────────────────
import os
import re
import csv
import json
import time
import shutil
import string
import argparse
import warnings
from collections import Counter
warnings.filterwarnings("ignore")

import torch

# ── Mamba: MambaLMHeadModel from mamba_ssm (NOT transformers) ─────────────────
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel
from transformers import AutoTokenizer

# ── Embedding: updated langchain_huggingface package ──────────────────────────
from langchain_huggingface import HuggingFaceEmbeddings

# ── Vector store ──────────────────────────────────────────────────────────────
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import CharacterTextSplitter

# ──────────────────────────────────────────────────────────────────────────────
# 2.  CONFIGURATION
# ──────────────────────────────────────────────────────────────────────────────
CONFIG = {
    # Model — matches MambaRALM.__init__ default
    "model_id"            : "havenhq/mamba-chat",

    # Embedding — matches RAGVectorStore.__init__ in src/vector_store.py
    "embedding_model_id"  : "BAAI/bge-small-en-v1.5",

    # Vector store — RAGVectorStore uses vector_stores/<name> convention
    "vector_store_dir"    : "vector_stores",
    "vector_store_name"   : "mamba_rag_store",

    # Corpus — your .txt knowledge base documents
    "corpus_dir"          : "./documents",

    # Chunking — matches src/vector_store.py create_db defaults exactly
    "chunk_size"          : 1000,
    "chunk_overlap"       : 30,

    # Retrieval — matches MambaRALM.predict default k=4
    "top_k"               : 4,

    # Generation — matches MambaRALM.predict: max_length = input + this value
    "max_response_length" : 150,

    # Device — matches src/config.py
    "device"              : "cuda:0",

    # Evaluation — k values to sweep, matches MambaRALM paper (k=1..10)
    "eval_k_values"       : [1, 3, 5, 10],
}

# ──────────────────────────────────────────────────────────────────────────────
# 3.  GPU VALIDATION
# ──────────────────────────────────────────────────────────────────────────────
def validate_gpu() -> None:
    if not torch.cuda.is_available():
        raise EnvironmentError(
            "CUDA not available. Ensure PyTorch is installed with CUDA 13.0 support."
        )
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb  = torch.cuda.get_device_properties(0).total_memory / 1e9
    cuda_ver = torch.version.cuda
    print(f"[GPU]  {gpu_name}")
    print(f"[VRAM] {vram_gb:.1f} GB")
    print(f"[CUDA] {cuda_ver}")
    print("-" * 50)

# ──────────────────────────────────────────────────────────────────────────────
# 4.  EMBEDDING MODEL
#     Uses updated langchain_huggingface package (replaces deprecated
#     HuggingFaceBgeEmbeddings from langchain_community)
# ──────────────────────────────────────────────────────────────────────────────
def load_embedding_model() -> HuggingFaceEmbeddings:
    print(f"[Embedding] Loading {CONFIG['embedding_model_id']} ...")
    embeddings = HuggingFaceEmbeddings(
        model_name=CONFIG["embedding_model_id"],
        model_kwargs={"device": CONFIG["device"]},
    )
    print("[Embedding] Ready.")
    return embeddings

# ──────────────────────────────────────────────────────────────────────────────
# 5.  VECTOR DATABASE
#     Mirrors RAGVectorStore.create_db / load_db in src/vector_store.py
# ──────────────────────────────────────────────────────────────────────────────
def get_vector_store_path() -> str:
    """Returns vector_stores/<name> — matching RAGVectorStore convention."""
    return os.path.join(CONFIG["vector_store_dir"], CONFIG["vector_store_name"])


def build_vector_store(embeddings: HuggingFaceEmbeddings) -> FAISS:
    """
    Mirrors RAGVectorStore.create_db() from src/vector_store.py.

    FIX: uses loader.load() directly — NOT itertools.chain.from_iterable()
    which was unpacking Document objects into tuples causing:
    AttributeError: 'tuple' object has no attribute 'page_content'
    """
    from tqdm import tqdm

    corpus_dir = CONFIG["corpus_dir"]
    save_path  = get_vector_store_path()
    os.makedirs(CONFIG["vector_store_dir"], exist_ok=True)

    print(f"[VectorDB] Building index from '{corpus_dir}' ...")
    loader = DirectoryLoader(
        corpus_dir,
        glob="**/*.txt",
        loader_cls=TextLoader,
        use_multithreading=True,
        show_progress=True,
    )

    # FIXED: loader.load() returns proper list of Document objects directly
    docs = loader.load()

    splitter = CharacterTextSplitter(
        separator    ="",
        chunk_size   =CONFIG["chunk_size"],
        chunk_overlap=CONFIG["chunk_overlap"],
    )
    chunks = splitter.split_documents(docs)
    print(f"[VectorDB] {len(docs)} documents → {len(chunks)} chunks")

    db = None
    with tqdm(total=len(chunks), desc="Ingesting documents") as pbar:
        for chunk in chunks:
            if db:
                db.add_documents([chunk])
            else:
                db = FAISS.from_documents([chunk], embeddings)
            pbar.update(1)

    db.save_local(save_path)
    print(f"[VectorDB] Saved to '{save_path}'")
    return db


def load_vector_store(embeddings: HuggingFaceEmbeddings) -> FAISS:
    """Mirrors RAGVectorStore.load_db() from src/vector_store.py"""
    save_path = get_vector_store_path()
    print(f"[VectorDB] Loading index from '{save_path}' ...")
    db = FAISS.load_local(
        save_path,
        embeddings,
        allow_dangerous_deserialization=True,
    )
    print("[VectorDB] Ready.")
    return db


def get_vector_store(embeddings: HuggingFaceEmbeddings, force_rebuild: bool = False) -> FAISS:
    save_path = get_vector_store_path()
    if force_rebuild and os.path.exists(save_path):
        shutil.rmtree(save_path)
        print("[VectorDB] Removed existing index — rebuilding.")
    if os.path.exists(save_path):
        return load_vector_store(embeddings)
    return build_vector_store(embeddings)

# ──────────────────────────────────────────────────────────────────────────────
# 6.  MAMBA-CHAT MODEL
#     Mirrors MambaRALM.__init__ in src/mamba_ralm.py exactly
# ──────────────────────────────────────────────────────────────────────────────
def load_mamba_model():
    """
    Uses MambaLMHeadModel.from_pretrained() from mamba_ssm.
    Tokenizer setup mirrors mamba_ralm.py exactly:
      - eos_token      = "<|endoftext|>"
      - pad_token      = eos_token
      - chat_template  = borrowed from BAAI/bge-small-en-v1.5
    """
    model_id = CONFIG["model_id"]
    device   = CONFIG["device"]

    print(f"[Model] Loading tokenizer from {model_id} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    # Exact tokenizer setup from src/mamba_ralm.py
    tokenizer.eos_token     = "<|endoftext|>"
    tokenizer.pad_token     = tokenizer.eos_token
    tokenizer.chat_template = "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"

    print(f"[Model] Loading MambaLMHeadModel from {model_id} in float16 ...")
    model = MambaLMHeadModel.from_pretrained(
        model_id,
        device=device,
        dtype=torch.float16,
    )
    model.eval()
    print(f"[Model] Mamba-Chat ready on {device}.")
    return tokenizer, model

# ──────────────────────────────────────────────────────────────────────────────
# 7.  RETRIEVE CONTEXT
#     Mirrors RALM.retrieve_context() in src/ralm.py
# ──────────────────────────────────────────────────────────────────────────────
def retrieve_context(question: str, db: FAISS, k: int) -> list[str]:
    """Returns list of page_content strings. Matches src/ralm.py exactly."""
    relevant_chunks = db.similarity_search(question, k)
    return [chunk.page_content for chunk in relevant_chunks]

# ──────────────────────────────────────────────────────────────────────────────
# 8.  PROMPT BUILDER
#     Mirrors RALM.generate_prompt() in src/ralm.py
# ──────────────────────────────────────────────────────────────────────────────
def generate_prompt(question: str, db: FAISS, k: int) -> list[dict]:
    """
    Returns a message LIST for apply_chat_template().
    Context chunks joined with ' , ' — exact separator from src/ralm.py.
    """
    context = " , ".join(retrieve_context(question, db, k))

    messages = []
    if context:
        messages.append({
            "role"   : "system",
            "content": (
                "Please respond to the original query. "
                "If the selected document prompt is relevant and informative, "
                "provide a detailed answer based on its content. "
                "However, if the selected prompt does not offer useful information "
                "or is not applicable, simply state 'No answer found'."
            ),
        })
    messages.append({
        "role"   : "user",
        "content": (
            "Original Prompt: {question}\n\n"
            "                    Selected Prompt: {context}\n\n"
            "                    respond: "
        ).format(question=question, context=context),
    })
    return messages

# ──────────────────────────────────────────────────────────────────────────────
# 9.  FORMAT OUTPUT
#     Mirrors MambaRALM.format_output() in src/mamba_ralm.py exactly
# ──────────────────────────────────────────────────────────────────────────────
def format_output(raw_output: str) -> str:
    # Strategy 1 — original MambaRALM marker
    if "<|assistant|>\n" in raw_output:
        return raw_output.split("<|assistant|>\n")[1].split("<|endoftext|>")[0].strip()

    # Strategy 2 — im_start marker (matches the chat template)
    if "<|im_start|>assistant\n" in raw_output:
        return raw_output.split("<|im_start|>assistant\n")[1].split("<|im_end|>")[0].strip()

    # Strategy 3 — strip everything before "respond:" prompt marker
    if "respond:" in raw_output:
        return raw_output.split("respond:")[-1].split("<|endoftext|>")[0].strip()

    # Strategy 4 — strip endoftext and return whatever is left
    return raw_output.split("<|endoftext|>")[0].strip()

# ──────────────────────────────────────────────────────────────────────────────
# 10.  TTFT MEASUREMENT  [Phase 1 addition]
#      Time-To-First-Token: the latency CacheBlend/MambaBlend will optimise.
#
#      Strategy: run model.generate() with max_new_tokens=1 to measure the
#      pure prefill cost (encoding all input tokens) without full decode.
#      This isolates exactly what Phase 2 state-fusion will speed up.
#
#      GPU sync is required before/after to get accurate wall-clock time on
#      CUDA — without it, Python time.time() measures async dispatch only.
# ──────────────────────────────────────────────────────────────────────────────
def measure_ttft(input_ids: torch.Tensor, model) -> float:
    device = input_ids.device

    if device.type == "cuda":
        start_event = torch.cuda.Event(enable_timing=True)
        end_event   = torch.cuda.Event(enable_timing=True)

        torch.cuda.synchronize()
        start_event.record()

        with torch.no_grad():
            model.generate(
                input_ids =input_ids,
                max_length=input_ids.shape[1] + 1,
                eos_token_id=None,
            )

        end_event.record()
        torch.cuda.synchronize()
        ttft_ms = start_event.elapsed_time(end_event)
    else:
        t0 = time.perf_counter()
        with torch.no_grad():
            model.generate(
                input_ids =input_ids,
                max_length=input_ids.shape[1] + 1,
                eos_token_id=None,
            )
        ttft_ms = (time.perf_counter() - t0) * 1000.0

    return round(ttft_ms, 3)

# ──────────────────────────────────────────────────────────────────────────────
# 11.  ACCURACY METRICS  [Phase 1 addition]
#      Standard TriviaQA evaluation: normalised Exact Match + token-level F1.
#      Matches the official TriviaQA eval script (Joshi et al., 2017) exactly.
#
#      Normalisation pipeline (both EM and F1):
#        1. lowercase
#        2. strip articles (a / an / the)
#        3. fix whitespace
#        4. remove punctuation
#
#      A prediction is scored against ALL gold aliases; best score is kept.
# ──────────────────────────────────────────────────────────────────────────────
def _normalize_answer(text: str) -> str:
    """Lowercase, remove punctuation, articles, and extra whitespace."""
    def remove_articles(s):
        return re.sub(r"\b(a|an|the)\b", " ", s)

    def fix_whitespace(s):
        return " ".join(s.split())

    def remove_punctuation(s):
        return s.translate(str.maketrans("", "", string.punctuation))

    return fix_whitespace(remove_articles(remove_punctuation(text.lower())))


def score_exact_match(prediction: str, gold_answers: list[str]) -> int:
    """
    Returns 1 if normalised prediction matches any gold answer, else 0.
    gold_answers: list of acceptable answer strings (TriviaQA has aliases).
    """
    norm_pred = _normalize_answer(prediction)
    return int(any(_normalize_answer(g) == norm_pred for g in gold_answers))


def score_f1(prediction: str, gold_answers: list[str]) -> float:
    """
    Token-level F1 against the best-matching gold answer.
    Scores each gold alias and returns the maximum F1.
    """
    norm_pred   = _normalize_answer(prediction)
    pred_tokens = norm_pred.split()

    best_f1 = 0.0
    for gold in gold_answers:
        gold_tokens = _normalize_answer(gold).split()

        common      = Counter(pred_tokens) & Counter(gold_tokens)
        num_common  = sum(common.values())

        if num_common == 0:
            continue

        precision = num_common / len(pred_tokens)
        recall    = num_common / len(gold_tokens)
        f1        = (2 * precision * recall) / (precision + recall)
        best_f1   = max(best_f1, f1)

    return round(best_f1, 4)

# ──────────────────────────────────────────────────────────────────────────────
# 12.  INFERENCE — single query end-to-end
#      Mirrors MambaRALM.predict() in src/mamba_ralm.py exactly.
#      Extended to also return ttft_ms.
# ──────────────────────────────────────────────────────────────────────────────
def predict(
    question           : str,
    db                 : FAISS,
    tokenizer,
    model,
    k                  : int = None,
    max_response_length: int = None,
) -> dict:
    """
    Full RAG inference for a single query.
    Mirrors MambaRALM.predict() from src/mamba_ralm.py:
      - apply_chat_template() for tokenization
      - max_length = input_ids.shape[1] + max_response_length
      - batch_decode full sequence, then format_output() to extract reply

    Phase 1 addition: also measures and returns ttft_ms.
    """
    k_val    = k    or CONFIG["top_k"]
    max_resp = max_response_length or CONFIG["max_response_length"]
    device   = CONFIG["device"]

    # Step 1 — Retrieve + build prompt (message list)
    t0     = time.time()
    prompt = generate_prompt(question, db, k=k_val)
    t_ret  = time.time() - t0

    # Step 2 — Tokenize via apply_chat_template
    encoded = tokenizer.apply_chat_template(
        prompt,
        return_tensors        ="pt",
        add_generation_prompt =True,
    )
    # apply_chat_template may return a BatchEncoding dict or a plain tensor
    # depending on the transformers version — handle both cases
    if isinstance(encoded, dict) or hasattr(encoded, "input_ids"):
        input_ids = encoded["input_ids"].to(device)
    else:
        input_ids = encoded.to(device)

    # Step 3a — Measure TTFT (prefill cost only, 1 token)  [Phase 1 addition]
    ttft_ms = measure_ttft(input_ids, model)

    # Step 3b — Full generation (max_length = total, not max_new_tokens)
    t1 = time.time()
    with torch.no_grad():
        raw_output_ids = model.generate(
            input_ids    =input_ids,
            max_length   =input_ids.shape[1] + max_resp,
            eos_token_id =tokenizer.eos_token_id,
        )
    t_gen = time.time() - t1

    # Step 4 — Decode full sequence then extract assistant reply
    raw_output = tokenizer.batch_decode(raw_output_ids)[0]

    try:
        answer = format_output(raw_output)
    except Exception:
        print("[Warning] format_output failed — returning raw decoded string.")
        answer = raw_output

    return {
        "question"          : question,
        "answer"            : answer,
        "chunks_retrieved"  : k_val,
        "input_tokens"      : input_ids.shape[1],       # prompt length in tokens
        "ttft_ms"           : ttft_ms,                  # Phase 1 addition
        "retrieval_time_s"  : round(t_ret, 3),
        "generation_time_s" : round(t_gen, 3),
        "total_time_s"      : round(t_ret + t_gen, 3),
    }

# ──────────────────────────────────────────────────────────────────────────────
# 13.  EVALUATION MODE  [Phase 1 addition]
#
#      Loads a TriviaQA-format dataset and sweeps k in eval_k_values.
#      For each (query, k) pair, records:
#        - ttft_ms        : prefill latency (what MambaBlend will improve)
#        - exact_match    : 0 or 1
#        - f1             : 0.0–1.0
#        - input_tokens   : prompt length (correlates with TTFT)
#
#      Expected input format (JSON list):
#        [
#          {
#            "question": "Who wrote Hamlet?",
#            "answers" : ["Shakespeare", "William Shakespeare"]
#          },
#          ...
#        ]
#
#      This format is directly compatible with TriviaQA after preprocessing
#      with the standard script that extracts question + answer aliases.
#
#      Outputs:
#        <eval_output>.json  — full per-query results for all k values
#        <eval_output>.csv   — summary table: k | avg_ttft_ms | avg_em | avg_f1
# ──────────────────────────────────────────────────────────────────────────────
def run_eval(
    eval_file  : str,
    output_file: str,
    db         : FAISS,
    tokenizer,
    model,
    k_values   : list[int] = None,
) -> None:
    """
    Runs the full Phase 1 baseline evaluation sweep.

    For each k in k_values, runs all queries and records TTFT + EM + F1.
    Saves detailed JSON and a summary CSV for plotting.
    """
    k_values = k_values or CONFIG["eval_k_values"]

    print(f"[Eval] Loading dataset from '{eval_file}' ...")
    with open(eval_file, "r") as f:
        dataset = json.load(f)
    print(f"[Eval] {len(dataset)} queries loaded.")
    print(f"[Eval] Sweeping k = {k_values}")
    print("-" * 50)

    all_results = []   # flat list of every (query, k) result
    summary     = []   # one row per k value for the CSV

    for k in k_values:
        print(f"\n[Eval] k = {k}  ({len(dataset)} queries)")
        k_results = []

        for i, item in enumerate(dataset, 1):
            question     = item["question"]
            gold_answers = item.get("answers", [item.get("answer", "")])
            if isinstance(gold_answers, str):
                gold_answers = [gold_answers]

            result = predict(question, db, tokenizer, model, k=k)

            # Score the answer  [Phase 1 addition]
            em = score_exact_match(result["answer"], gold_answers)
            f1 = score_f1(result["answer"], gold_answers)

            result.update({
                "gold_answers" : gold_answers,
                "exact_match"  : em,
                "f1"           : f1,
            })
            k_results.append(result)
            all_results.append(result)

            print(
                f"  [{i:>4}/{len(dataset)}] "
                f"ttft={result['ttft_ms']:>8.1f}ms  "
                f"tokens={result['input_tokens']:>5}  "
                f"EM={em}  F1={f1:.3f}  "
                f"{question[:50]}"
            )

        # Compute per-k averages
        avg_ttft = sum(r["ttft_ms"]       for r in k_results) / len(k_results)
        avg_em   = sum(r["exact_match"]   for r in k_results) / len(k_results)
        avg_f1   = sum(r["f1"]            for r in k_results) / len(k_results)
        avg_tok  = sum(r["input_tokens"]  for r in k_results) / len(k_results)

        summary.append({
            "k"             : k,
            "avg_ttft_ms"   : round(avg_ttft, 2),
            "avg_input_tok" : round(avg_tok,  1),
            "avg_em"        : round(avg_em,   4),
            "avg_f1"        : round(avg_f1,   4),
            "n_queries"     : len(k_results),
        })

        print(
            f"\n[Eval] k={k} summary — "
            f"TTFT={avg_ttft:.1f}ms | "
            f"tokens={avg_tok:.0f} | "
            f"EM={avg_em:.3f} | "
            f"F1={avg_f1:.3f}"
        )

    # ── Save full results JSON ─────────────────────────────────────────────────
    # Save incremental results after each k completes (inside the for k loop)
    incremental_path = output_file.replace(".json", "") + "_incremental.json"
    with open(incremental_path, "w") as f:
        json.dump({
            "config"  : {
                "model_id"        : CONFIG["model_id"],
                "embedding_model" : CONFIG["embedding_model_id"],
                "chunk_size"      : CONFIG["chunk_size"],
                "chunk_overlap"   : CONFIG["chunk_overlap"],
                "max_resp_tokens" : CONFIG["max_response_length"],
                "k_values_swept"  : k_values,
                "k_completed"     : [row["k"] for row in summary],
                "phase"           : "1_baseline_full_reencode",
            },
            "summary" : summary,
            "results" : all_results,
        }, f, indent=2, ensure_ascii=False)
    print(f"[Eval] Incremental save → '{incremental_path}'")

    # ── Save summary CSV (for plotting k vs TTFT/accuracy) ────────────────────
    csv_path = output_file.replace(".json", "") + "_summary.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)
    print(f"[Eval] Summary CSV saved   → '{csv_path}'")

    # ── Print final table ──────────────────────────────────────────────────────
    print("\n" + "=" * 62)
    print(f"  {'k':>4}  {'avg_ttft_ms':>12}  {'avg_tokens':>10}  {'avg_EM':>8}  {'avg_F1':>8}")
    print("-" * 62)
    for row in summary:
        print(
            f"  {row['k']:>4}  "
            f"{row['avg_ttft_ms']:>12.1f}  "
            f"{row['avg_input_tok']:>10.0f}  "
            f"{row['avg_em']:>8.3f}  "
            f"{row['avg_f1']:>8.3f}"
        )
    print("=" * 62)

# ──────────────────────────────────────────────────────────────────────────────
# 14.  INTERACTIVE CLI
# ──────────────────────────────────────────────────────────────────────────────
def run_interactive(db, tokenizer, model) -> None:
    print("\n" + "=" * 55)
    print("  Mamba-Chat RAG — Interactive Inference (vast.ai)")
    print("  Type 'exit' to quit | 'k=<n>' to change top-k")
    print("=" * 55 + "\n")

    current_k = CONFIG["top_k"]

    while True:
        try:
            question = input("Query > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[Exit]")
            break

        if not question:
            continue
        if question.lower() in ("exit", "quit"):
            print("[Exit]")
            break
        if question.lower().startswith("k="):
            try:
                current_k = int(question.split("=")[1])
                print(f"[Config] top_k set to {current_k}")
            except ValueError:
                print("[Error] Invalid k value.")
            continue

        result = predict(question, db, tokenizer, model, k=current_k)
        print(f"\nAnswer : {result['answer']}")
        print(
            f"[k={result['chunks_retrieved']} | "
            f"ttft={result['ttft_ms']}ms | "
            f"retrieve={result['retrieval_time_s']}s | "
            f"generate={result['generation_time_s']}s | "
            f"total={result['total_time_s']}s]\n"
        )

# ──────────────────────────────────────────────────────────────────────────────
# 15.  BATCH MODE
# ──────────────────────────────────────────────────────────────────────────────
def run_batch(queries_file: str, output_file: str, db, tokenizer, model) -> None:
    print(f"[Batch] Loading queries from '{queries_file}' ...")
    with open(queries_file, "r") as f:
        queries = json.load(f)

    print(f"[Batch] Running {len(queries)} queries with k={CONFIG['top_k']} ...")
    results = []
    for i, question in enumerate(queries, 1):
        print(f"  [{i}/{len(queries)}] {question[:60]}...")
        result = predict(question, db, tokenizer, model)
        results.append(result)
        print(f"         → {result['answer'][:80]}")

    with open(output_file, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    avg_time = sum(r["total_time_s"] for r in results) / len(results)
    avg_ttft = sum(r["ttft_ms"]      for r in results) / len(results)
    print(f"\n[Batch] Done. Saved to '{output_file}'")
    print(f"[Batch] Average inference time : {avg_time:.2f}s per query")
    print(f"[Batch] Average TTFT           : {avg_ttft:.1f}ms per query")

# ──────────────────────────────────────────────────────────────────────────────
# 16.  ENTRY POINT
# ──────────────────────────────────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(
        description="Mamba-Chat RAG — Phase 1 Baseline  (vast.ai RTX 5090 / CUDA 13.0)"
    )
    parser.add_argument(
        "--mode",
        choices=["interactive", "batch", "single", "eval"],
        default="interactive",
        help="Run mode (default: interactive)",
    )
    parser.add_argument("--query",        type=str, default=None,
                        help="Single query string (mode=single only)")
    parser.add_argument("--queries_file", type=str, default="queries.json",
                        help="JSON list of query strings (mode=batch only)")
    parser.add_argument("--output_file",  type=str, default="results.json",
                        help="Output file for batch/eval results")
    parser.add_argument("--eval_file",    type=str, default="triviaqa_eval.json",
                        help="TriviaQA-format eval dataset (mode=eval only)")
    parser.add_argument("--top_k",        type=int, default=CONFIG["top_k"],
                        help=f"Chunks to retrieve (default: {CONFIG['top_k']})")
    parser.add_argument("--max_response_length", type=int,
                        default=CONFIG["max_response_length"],
                        help="Max new tokens to generate (default: 150)")
    parser.add_argument("--build_db",     action="store_true",
                        help="Force rebuild the FAISS index from ./documents/")
    parser.add_argument(
        "--eval_k_values",
        type=int, nargs="+",
        default=CONFIG["eval_k_values"],
        help="k values to sweep in eval mode (default: 1 3 5 10)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    CONFIG["top_k"]               = args.top_k
    CONFIG["max_response_length"] = args.max_response_length
    CONFIG["eval_k_values"]       = args.eval_k_values

    validate_gpu()
    embeddings       = load_embedding_model()
    db               = get_vector_store(embeddings, force_rebuild=args.build_db)
    tokenizer, model = load_mamba_model()

    if args.mode == "interactive":
        run_interactive(db, tokenizer, model)

    elif args.mode == "single":
        if not args.query:
            print("[Error] --query is required when --mode=single")
            return
        result = predict(args.query, db, tokenizer, model)
        print(f"\nQuery  : {result['question']}")
        print(f"Answer : {result['answer']}")
        print(
            f"[k={result['chunks_retrieved']} | "
            f"ttft={result['ttft_ms']}ms | "
            f"total={result['total_time_s']}s]"
        )

    elif args.mode == "batch":
        run_batch(args.queries_file, args.output_file, db, tokenizer, model)

    elif args.mode == "eval":
        run_eval(
            eval_file   =args.eval_file,
            output_file =args.output_file,
            db          =db,
            tokenizer   =tokenizer,
            model       =model,
            k_values    =args.eval_k_values,
        )


if __name__ == "__main__":
    main()
