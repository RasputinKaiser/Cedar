---
name: tokenization-representations
description: "Compare tokenizers, multilingual coverage, compression, context encodings, or memory representations."
---

# Tokenization Representations

1. Freeze text bytes and split by source first. Sample scripts, languages, markup, code, Unicode normalization, numbers, and rare strings. Measure bits per byte, characters or bytes per token, unknown/fallback or truncation rates, encode throughput, and exact round-trip behavior.

2. For a tokenizer change, test special-token collisions, correct padding/masking, and document boundaries. Compare at matched raw data and separately matched compute. Avoid claiming BPT across different tokenizers without a common unit.

3. For long context, sweep real occupied lengths and report TTFT, decode rate, memory, and retrieval accuracy with distractors, corrected facts, and delay. Compare direct context against a memory variant using deletion, reversal, and source fidelity. Keep representations separate from claims about reasoning.

4. Deliver a compatibility map and an adoption decision that identifies which checkpoints can be resumed and which need retraining.

Use the [run receipt](../../assets/run-receipt.md) for consequential experiments. Report only verified outcomes as results; name any unavailable tool, source, or measurement.
