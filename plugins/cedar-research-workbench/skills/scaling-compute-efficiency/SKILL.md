---
name: scaling-compute-efficiency
description: "Choose model size or compare sparsity, distillation, quantization, parallelism, and capability per compute."
---

# Scaling Compute Efficiency

1. Record total and active parameters, unique data, exposures, training FLOPs estimate, hardware hours, disk and peak memory. Compare matched token and matched hardware-hour curves. Treat scaling-law extrapolations as ranges, not run guarantees.

2. For distillation use permitted sources with evidence and audit teacher errors. Quantize in isolation, vary prompt and decode lengths, and compare capability and tail latency at the actual deployment setting. For sparsity or parallelism include loading/communication overhead and accuracy.

3. For Cedar, hold the scratch 252M baseline intact and separate the initialized challenger from a trained checkpoint. Start with BF16 memory and continuation smoke tests, not a commitment to a width. Report which domains saturate or regress as well as overall movement.

4. Deliver a Pareto table with wins, regressions, hardware fit, uncached and cached cost, and a scale-up decision.

Use the [run receipt](../../assets/run-receipt.md) for consequential experiments. Report only verified outcomes as results; name any unavailable tool, source, or measurement.
