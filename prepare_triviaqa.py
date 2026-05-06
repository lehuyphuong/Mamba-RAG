"""
TriviaQA Dataset Preparation — Phase 1 Baseline
================================================
Downloads 500 validation samples from TriviaQA (rc.nocontext split)
via HuggingFace datasets and converts them into the format expected
by run_eval() in mamba_rag_inference.py.

Output format:
  [
    {
      "question": "Who wrote Hamlet?",
      "answers" : ["Shakespeare", "William Shakespeare", ...]
    },
    ...
  ]

Usage:
  pip install datasets
  python prepare_triviaqa.py
  python prepare_triviaqa.py --n_samples 200 --output my_eval.json --split test

Notes:
  - Uses rc.nocontext split (no document context provided) — the model
    must rely entirely on retrieved chunks, matching the RAG evaluation
    setting used in Jaskowski et al. (MambaRALM, 2024).
  - Shuffles with a fixed seed (42) for reproducibility before selecting
    n_samples, so results are comparable across runs.
  - Saves a human-readable preview of the first 5 questions to stdout.
"""

import json
import argparse


# ──────────────────────────────────────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────────────────────────────────────
DEFAULTS = {
    "n_samples"  : 500,
    "output"     : "triviaqa_eval.json",
    "split"      : "validation",
    "seed"       : 42,
}


# ──────────────────────────────────────────────────────────────────────────────
# DOWNLOAD + CONVERT
# ──────────────────────────────────────────────────────────────────────────────
def prepare(n_samples: int, output: str, split: str, seed: int) -> None:

    # ── 1. Import check ───────────────────────────────────────────────────────
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError(
            "\n[Error] 'datasets' package not found.\n"
            "Install it with:  pip install datasets\n"
        )

    # ── 2. Download ───────────────────────────────────────────────────────────
    print(f"[TriviaQA] Downloading split='{split}' (rc.nocontext) ...")
    print("[TriviaQA] This may take a moment on first run (cached after).")
    ds = load_dataset("trivia_qa", "rc.nocontext", split=split)
    print(f"[TriviaQA] Full split size: {len(ds)} samples")

    # ── 3. Shuffle + select ───────────────────────────────────────────────────
    ds = ds.shuffle(seed=seed)
    ds = ds.select(range(min(n_samples, len(ds))))
    print(f"[TriviaQA] Selected {len(ds)} samples (seed={seed})")

    # ── 4. Convert to eval format ─────────────────────────────────────────────
    # TriviaQA answer field structure:
    #   item["answer"] = {
    #       "value"           : "primary answer string",
    #       "aliases"         : ["alias1", "alias2", ...],
    #       "normalized_value": "...",
    #       "normalized_aliases": [...],
    #   }
    # We use "aliases" which includes the primary value plus all valid variants.
    # This matches the official TriviaQA eval script behaviour.
    eval_data = []
    for item in ds:
        aliases = item["answer"].get("aliases", [])

        # Fallback: if aliases is empty, use the primary value
        if not aliases:
            primary = item["answer"].get("value", "")
            aliases = [primary] if primary else []

        eval_data.append({
            "question": item["question"],
            "answers" : aliases,
        })

    # ── 5. Save ───────────────────────────────────────────────────────────────
    with open(output, "w", encoding="utf-8") as f:
        json.dump(eval_data, f, indent=2, ensure_ascii=False)

    print(f"[TriviaQA] Saved {len(eval_data)} questions → '{output}'")

    # ── 6. Sanity stats ───────────────────────────────────────────────────────
    alias_counts = [len(item["answers"]) for item in eval_data]
    avg_aliases  = sum(alias_counts) / len(alias_counts)
    min_aliases  = min(alias_counts)
    max_aliases  = max(alias_counts)
    avg_q_len    = sum(len(item["question"].split()) for item in eval_data) / len(eval_data)

    print(f"\n[Stats] Avg aliases per question : {avg_aliases:.1f}")
    print(f"[Stats] Min / max aliases        : {min_aliases} / {max_aliases}")
    print(f"[Stats] Avg question length      : {avg_q_len:.1f} words")

    # ── 7. Preview ────────────────────────────────────────────────────────────
    print("\n[Preview] First 5 questions:")
    print("-" * 60)
    for i, item in enumerate(eval_data[:5], 1):
        answers_preview = ", ".join(item["answers"][:3])
        if len(item["answers"]) > 3:
            answers_preview += f" ... (+{len(item['answers']) - 3} more)"
        print(f"  Q{i}: {item['question']}")
        print(f"      → {answers_preview}")
    print("-" * 60)

    print(f"\n[Done] Run evaluation with:")
    print(f"  python mamba_rag_inference.py \\")
    print(f"      --mode eval \\")
    print(f"      --eval_file {output} \\")
    print(f"      --output_file baseline_results \\")
    print(f"      --eval_k_values 1 3 5 10")


# ──────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ──────────────────────────────────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(
        description="Download and prepare TriviaQA eval set for Phase 1 baseline"
    )
    parser.add_argument(
        "--n_samples", type=int, default=DEFAULTS["n_samples"],
        help=f"Number of questions to sample (default: {DEFAULTS['n_samples']})",
    )
    parser.add_argument(
        "--output", type=str, default=DEFAULTS["output"],
        help=f"Output JSON file path (default: {DEFAULTS['output']})",
    )
    parser.add_argument(
        "--split", type=str, default=DEFAULTS["split"],
        choices=["validation", "train", "test"],
        help=f"Dataset split to use (default: {DEFAULTS['split']})",
    )
    parser.add_argument(
        "--seed", type=int, default=DEFAULTS["seed"],
        help=f"Random seed for shuffling (default: {DEFAULTS['seed']})",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    prepare(
        n_samples=args.n_samples,
        output   =args.output,
        split    =args.split,
        seed     =args.seed,
    )
