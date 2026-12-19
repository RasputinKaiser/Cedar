---
name: mathematics-formal-proof
description: "Explore benign mathematical conjectures and counterexamples, verify proofs in Lean and Mathlib, and distill reusable lemmas."
---

# Mathematics Formal Proof

1. State hypotheses, definitions, quantifiers, convention, and exact claim. Enumerate small examples and edge cases; separate computational evidence from proof. For algebraic geometry, number theory, and PDEs track dependencies and specify domains, regularity, and any boundary conditions.

2. Break candidates into reusable lemmas. Check the mathematical arguments separately from compilation. Pin Lean and Mathlib, record theorem signatures and imports, check for sorry/admit or unintended axioms, and report print axioms output where appropriate. Link each nontrivial informal step to checked lemmas. If model orchestration is authorized, keep discovery and independent checking distinct.

3. Use permitted public papers and sources for precedents; do not assume novelty from a passing proof. For cryptography, limit work to defensive implementation, protocol correctness/interoperability, and permitted security proofs. Do not conduct cryptanalysis, develop attacks, weaken schemes, or research the hardness of underlying cryptographic problems.

4. Deliver the concise human proof or precise gap, reproducible formal artifact, explicit dependencies, and candidate reusable abstractions.

Use the [run receipt](../../assets/run-receipt.md) for consequential experiments. Report only verified outcomes as results; name any unavailable tool, source, or measurement.
