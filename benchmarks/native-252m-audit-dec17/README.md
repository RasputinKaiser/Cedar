# Native Cedar 252M audit

These are research diagnostics, not Level 10 scores. No model was promoted.

- `identifier_counterfactual.py`: evaluates the original code and a narrowly repaired AST side by side. Only one free value name may be mapped to the supplied argument; multiple plausible names or unsupported code produce no repair. Uses the local familiar-format cases and prefix rollout; generated source is never executed. Reports direct, reversed, and both-correct separately.
- `scratch_run_accounting.py`: replays the exact sampler and checks the final saved RNG. Distinct source positions are positions in the stored arrays, not deduplicated text. The FLOP estimate counts modeled matrix arithmetic, not hardware counters.
- `copy_probe.py`: same-words counterfactual pairs swap two candidate continuations. A frequency-only choice cannot get both right. Bypassing every attention output is a coarse ablation and cannot identify induction heads or date a training transition. The bootstrap intervals summarize per-panel paired margins without a multiple-comparison correction.
- `context_footprint.py`: CUDA training-memory profile with one sequence per microbatch and learning rate zero. It measures allocation, not trained context length or recall quality.

Run the two scripts that import `train_250m` with the training directory on `PYTHONPATH`. Run the probe with the local frozen-checkpoint helpers available. As elsewhere in this repo, raw cases, training data, checkpoints, and dependencies are not bundled. Aggregate JSON results sit next to each script.
