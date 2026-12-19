---
name: reproducible-research
description: "Reproduce published findings, run small controlled experiments, and leave an auditable handoff."
---

# Reproducible Research

1. State the claim, strongest alternative explanation, and the smallest fair experiment that would change the decision. Pin paper/revision, dependencies, hardware, seeds and exact inputs. Audit licensing and provenance, and record frozen split hashes and how metrics are computed.

2. Get a positive and negative control working; record failures and exclude setup errors with reasons. For stochastic effects use paired seeds and uncertainty. Preserve raw outputs, independent checks, code, and a recipe that can be rerun without private logs. A planned run is not a result.

3. For synthetic environments prove causality only inside the controlled simulation. For Cedar gameplay verify actual inputs and timestamps in an untouched world; do not present diagrams or screenshots as live play.

4. Deliver a brief run receipt, side-by-side outcomes, artifact hashes, and the next decision. Share no private internal monologue.

Use the [run receipt](../../assets/run-receipt.md) for consequential experiments. Report only verified outcomes as results; name any unavailable tool, source, or measurement.
