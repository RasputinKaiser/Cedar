---
name: model-architecture
description: "Design and compare attention alternatives, experts, state-space models, recurrence, memory modules, and hybrids."
---

# Model Architecture

1. Write the failure the architecture is meant to fix. Establish matched parameters, data order and optimizer, then compare equal tokens and equal compute separately. Track total versus active parameters, routing load, state size, activation memory, and actual throughput.

2. Before fitting check shapes, masking, prefix invariance, resets, cache/streaming parity, finite gradients and checkpoint serialization. For loops compare shared and unshared control, recurrence depth, and compute per token. For memory use source switching and ablate the read path to show causal use.

3. Use realistic delayed corrections and unseen worlds as well as synthetic probes. For native Cedar, preserve the current checkpoint, log exact lineage and parameter count, and distinguish a trained change from a controller or inference-time helper.

4. Deliver the dependency graph, verified unit tests, matched ablation table, resource cost, and disposition.

Use the [run receipt](../../assets/run-receipt.md) for consequential experiments. Report only verified outcomes as results; name any unavailable tool, source, or measurement.
