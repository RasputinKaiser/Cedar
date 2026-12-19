---
name: optimization-training-dynamics
description: "Diagnose training instability or compare optimizers, schedules, normalization, and initialization."
---

# Optimization Training Dynamics

1. Start from a reproducible FP32-state AdamW or documented project baseline. Keep batch, tokens, data seed, initialization, and weight decay semantics paired. Set separate tuned learning-rate budgets for each optimizer and test resumption with saved optimizer and scheduler state.

2. Log pre/post-clipping gradient norm, update-to-weight ratios, overflow/skipped steps, loss spikes, learning rate, loss by domain, wall time, and peak memory. Compare optimizer precision and fused kernels as separate switches. Test tiny-model equivalence and numerics before allocating the long run.

3. Read curves: low train loss with poor sealed recovery is not a gain. Compare both equal tokens and equal wall time with repeated seeds or paired uncertainty. Stop on nonfinite state, leak or agreed compute limit. Preserve the last stable checkpoint.

4. Deliver a reproducible recipe, a rate/stability table, and a rollback threshold.

Use the [run receipt](../../assets/run-receipt.md) for consequential experiments. Report only verified outcomes as results; name any unavailable tool, source, or measurement.
