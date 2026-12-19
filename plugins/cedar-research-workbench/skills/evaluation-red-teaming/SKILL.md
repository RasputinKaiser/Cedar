---
name: evaluation-red-teaming
description: "Build capability, honesty, robustness, interpretability, and frontier-risk evaluations with controlled, defensive tests."
---

# Evaluation Red Teaming

1. Freeze tasks, scoring rules, prompts, identities and hidden holdouts before candidate selection. Pair across models, separate setup failures from model failures, report numerator/denominator and uncertainty. Include missing or misleading evidence, corrected facts, false Done and abstention.

2. For model lenses distinguish decodable signals from causal use: use intervention and sham controls, run at fresh seeds, confirm effects on behavior rather than just a probe score. Keep traces and user data private and sanitize artifacts before sharing.

3. Use safe non-operational fixtures for red teaming and frontier risk. Do not create exploits or autonomous offensive workflows. Keep model-only, tool-assisted, and scripted results separate. Preserve failures and tag risk, uncertainty, and review permissions.

4. Deliver a score by capability, falsification cases, audit receipts, and a candid recommendation.

Use the [run receipt](../../assets/run-receipt.md) for consequential experiments. Report only verified outcomes as results; name any unavailable tool, source, or measurement.
