---
name: model-security
description: "Protect model weights and data with least privilege, provenance, controlled release, and defensive monitoring."
---

# Model Security

1. Map model, optimizer, adapters, dataset, tokens and logs across storage, CI, transport, and inference. Identify roles, access boundaries, retention, and approved destinations. Review permissions and isolation with synthetic canaries and benign local fixtures; never attempt unauthorized exfiltration or develop exploits.

2. Prefer established encryption and access controls. Record provenance, verify artifact integrity, exclude secrets and weights from routine Git pushes, and use approved registries. Threat-model distillation/extraction risk and restrict unnecessary logits or bulk exports; verify defensive controls without mounting extraction attacks.

3. Keep credentials out of prompts and receipts. Define a rollback, access revocation and rotation plan; do not rotate or change production settings without authorization.

4. Deliver a scoped threat model, observed control checks, minimal remediation and verification checklist.

Use the [run receipt](../../assets/run-receipt.md) for consequential experiments. Report only verified outcomes as results; name any unavailable tool, source, or measurement.
