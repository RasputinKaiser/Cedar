---
name: reinforcement-post-training
description: "Design post-training with preference data, verifiable rewards, self-play, process supervision, or agent learning."
---

# Reinforcement Post Training

1. Write the outcome and a verifier that observes what happened, not what the model declared. Freeze hidden evals and failure cases before training. Audit preference agreement, contradictory comparisons, verifier coverage, precision, and incentives for exploiting the score.

2. Compare SFT-only against preference/RL variants at comparable data and budget. Separate success from side effects, false Done, failure recovery, tool reliability, and reward exploits. Source any process supervision from public observable steps, structured evidence or labeled worked examples, not private internal reasoning.

3. For Cedar, distinguish scripted training demos from native trials. At test time model sees ordinary observations and chooses each action; game validates exact raw inputs and observes physical outcomes. No second controller, route hints, private evaluation state, or repair that converts invalid actions into success.

4. Deliver a reward specification, stress examples, unassisted benchmark, and promotion/stop rule.

Use the [run receipt](../../assets/run-receipt.md) for consequential experiments. Report only verified outcomes as results; name any unavailable tool, source, or measurement.
