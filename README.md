# Cedar native research
Versioned research harness and aggregate results for a native, randomly initialized local language model. This is not the HemlockOS runtime or a model release. No credentials, model weights, private conversations, external review text, local datasets, or environment binaries are tracked.

## Current status and research handoff

**December 21, 2026 update.** The native 517.6M scratch model completed 75,001,856 text-token exposures at optimizer step 18,311, then saved a continuation at 75,157,504 exposures. Its seven repeatedly viewed development panels improved from mean 4.5450 to 4.3936 bits/token between the 50M and 75M checkpoints. This does not establish held-out generalization, game competence, or superiority to the older 251.8M model; no 100M milestone or final evaluation is claimed. See [aggregate receipts](docs/TRAINING_STATUS_2026-12-21.md) and [reproduction and release scope](docs/REPRODUCIBILITY.md).

Inspect the actual width-pair architecture without weights or private data: `python -m cedar_width.model` (requires PyTorch). It verifies parameter counts on the meta device, rather than training or benchmarking.

- The native 251.8M model completed **250,003,456 total token exposures**. The separate new-text test scored **3.6824 bits/token**; CPython retention regressed, so text loss alone is not the promotion criterion.
- Two scripted missed-grip setups passed in Kin & Timber. The clean RGB-vs-blank native recovery benchmark is a separate experiment. Two small physics adapters did not establish robust generalization and were not promoted.
- See **[Cedar research handoff](docs/RESEARCH_HANDOFF.md)** for exact metrics, what went wrong, source licenses and held-out groups, and a short research brief for Gemini or another reviewer. No weights, raw data, or private working files are included.

## Experiments
- Native Cedar 251.8M scratch fit: 8,192 updates, 33,554,432 sampled positions over 9,750,197 source positions, 26m 50s measured fit time on RTX 3090 Ti. Effective batch 4,096 positions. Final saved checkpoint verified; no capability/Level 10 claim from token prediction.
- Order-sensitive SFT: compare isolated operations and composition separately from ranking or generating programs. Report direct, reversed and both-correct scores. Neither variant qualified for release.
- Contrastive study: positive-only vs paired positive/negative loss, same base, sequences, steps, sample draws and measured label count. The older ten-choice panel improved on paired ranking; new wording and families did not. No promotion.
- 7.19M optimizer pilot: serial Muon-style hidden-matrix updates halved much of the state cost but ran slower than fused AdamW. Split-gate variant did not earn promotion. Batching grouped matrix work; equal-wall loss approximately tied.
- 251.8M optimizer continuation: two seeds, fixed data, fixed-token and wall comparisons. Macro held-out bits/token (lower is better): untouched 4.1864; AdamW 4.2314 at ~10.86s; Muon-style two iterations 4.2142 at ~19.34s; five iterations 4.2239 at ~28.91s. Two-step Muon had about half the optimizer-state bytes but slightly higher peak allocated VRAM. At lower learning rate, AdamW 4.1936 and two-step Muon 4.1913 on seed 30247. These are small replay continuations, not from-scratch optimizer claims. None earned promotion.
- Decode audit: 50/50 joined tokenization sequences differ from separately encoded prompt/answer IDs at the header seam. The post-training harness uses separate encoding; this finding doesn't prove a mismatch between training and decoding. Early-stop re-run found the marker in 50/50 control outputs; 48/50 hit unbound names. Indentation prefill 0/50, assignment scaffold 2/50. Do not count scaffolded generation as a native unassisted win.

## Reproducibility
The historical scripts use a local lab directory convention and depend on local verified checkpoint/tokenizer files, the seeded training and test partitions, PyTorch 2.8 CUDA, NumPy and tokenizers. Some benchmark helpers expect the isolated, vetted HumanEvalPack-derived six-case panel and restricted interpreter from that lab. This repository is a code/results record; a clone does not download, redistribute or supply those inputs. Keep local corpora and learned weights outside Git. Checkpoint hashes in aggregate results are integrity identifiers, not links to files. The grader interprets a bounded Python AST and does not execute model output as arbitrary code.

## Related primary sources
- [Muon implementation and motivation](https://kellerjordan.github.io/posts/muon/)
- [Muon is Scalable for LLM Training](https://arxiv.org/abs/2502.16982)
- [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556)

## License

Original Cedar source code and associated original software documentation in this tree are available under the [MIT License](LICENSE). See [NOTICE](NOTICE) for third-party and artifact boundaries. No model weights, raw datasets, tokenizer artifacts, or game assets are distributed or licensed by this source release.
