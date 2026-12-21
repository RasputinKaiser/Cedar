# Cedar research handoff

**Historical snapshot: December 19, 2026.** For the subsequent 517.6M text-training milestones and development evaluation, see [December 21 aggregate receipts](TRAINING_STATUS_2026-12-21.md). This is a project and evidence brief, not a model release, a claim of general competence, or instructions to access a workstation. The GitHub repository shares source and aggregate results. It does not carry raw datasets, saved weights, private logs, credentials, or tool permissions.

## What Cedar is

- **Native Cedar** is a local model trained from random initialization. The completed text model has 251,781,120 parameters, a 4,096-entry BPE tokenizer, and a 512-token pretraining context. Its 18 gated convolution blocks are interleaved with five causal attention blocks using rotary positions.
- **Kin & Timber** is the target game. The game runs the physical world; Cedar is meant to choose the controls live using player-facing inputs. The intended progression is walk, gather, handle objects, recover from mistakes, and build. Benchmarks and teacher demos are not gameplay by Cedar.
- **Qwen** proposes cases and reviews data. **Astra** helps build and review experiments. Neither chooses actions for native Cedar during a live test. At this historical snapshot, the 518M scratch challenger had been initialized and forward-tested but had no training exposures. The December 21 update supersedes that training status.

## Completed training and measured results

### Native text continuation

The scratch stage used 33,554,432 sampled positions. At the completed 252M continuation endpoint the total was **250,003,456 token exposures in 61,036 total updates**. The continuation from the scratch endpoint took 10,839.49 measured seconds on one RTX 3090 Ti (about 3 hours), excluding some setup/checkpoint and validation overhead. It used 194,804,736 targets from sequentially visited FineWeb-Edu blocks in a fixed shuffle and 21,644,288 replay targets. Exposures are not unique tokens or document counts.

| Evaluation at the 250M endpoint | Bits/token, lower is better |
| --- | ---: |
| New-text validation | 3.6641 |
| Wikipedia retention | 3.9378 |
| General Python retention | 3.6401 |
| Stories retention | 2.2739 |
| CPython retention | 2.9848 |
| Separate new-text test | 3.6824 |

Compared with the starting checkpoint, the large English improvement came with a CPython regression (about 2.75 to 2.98 bits/token). Do not convert per-token loss into coding or in-game success. The English data used exact normalized-document digest separation, not a verified cross-corpus near-duplicate purge.

**Next text run:** a separate English-only continuation using 20,971,520 previously unread target positions from 40,960 blocks. CPU inventory found 49,164 eligible single-document blocks in the original training permutation suffix. Proposed training uses no repeated block and excludes mixed-document blocks and both text holdouts. The first chunk has begun, with optimizer steps observed; the original checkpoint stays unchanged. The full 21M is a target, not a completed result. This is not the broader 1B mix: the planned science, math, physics, materials physics, and robotics buckets do not have enough verified packed targets. Do not fill quotas by repeating tiny datasets, counting video frames as text, or promoting provisional rows.

### Qwen-generated physics cases

Qwen suggested configurations; MuJoCo outcomes, not Qwen's guesses, supplied the labels. A separate 252M adapter trained on simulated examples improved a simple held quiz from **585/1,170 to 836/1,170**. A one-feature rule scored **1,170/1,170**, so this does not establish physics reasoning. A new challenge put cues in conflict and held out larger object widths. With the same parent and 512 updates per arm, single-cue training scored **793/1,536** and mixed conflicting-cue training scored **777/1,536**. Neither adapter was promoted.

On another matched task (2,048 training cases, 768 held cases, five head seeds), the median mean error for stopping distance was **11.66 cm** for Cedar text, **3.53 cm** for text plus structured numbers, and **0.99 cm** for a small numeric-only head. The ideal analytic comparison was **0.29 cm**. All are results in the same simulator, not predictions of real-world friction. Keep engine calculations in the engine; test whether typed, player-available signals improve Cedar's decisions.

## Kin & Timber: what the grip test actually establishes

1. **Live game, scripted setup:** under one pinned Godot and .NET build, the left hand closed too shallow on a yellow column and the right hand closed too low on a red cube. The targets did not move between the observed pre-close and lift samples. No latch occurred; both object identities stayed unchanged. These are two scripted misses on one familiar stationary rack layout, not two Cedar failures or a demonstrated Cedar recovery.
2. **Shortcut found:** an old evaluator copied the scripted reach into the model's recent-controls prompt. A CPU surrogate could copy that reach and lift both objects **29 cm** without any visual input. The scripted oracle also deposited them, but the history-copy baseline did not. Earlier unclean recovery results must not substantiate a visual claim.
3. **Clean benchmark:** compare actual game vision with a blank input from a fresh, separately qualified version of the same physical setup. Both arms begin with empty action history and the same control legend. Only the RGB arm gets the last post-miss frame. No earlier correct reach, object coordinates, grader telemetry, teacher, route generator, repaired action or extra policy call enters the model. Twenty-two CPU test groups passed on independent rerun; that is a harness result, not a live score.
4. **Score:** log the exact model output and current image before dispatch. Verify hand latch and object identity from the game, then actual lift and sustained placement as separate endpoints. An invalid action, early finish, or legal miss is not a success. Unqualified setup, missing evidence and broken recording are not model action failures. A recorded clip supports the physical trace; it does not replace it. Require a new layout and a held-out object before claiming generalization.

The first guarded RGB attempt stopped during startup because the telemetry freshness check failed, before a model call or game action. The pair is not complete. Neither a recovery nor a model failure can be scored from this attempt. The relevant development layouts and sealed final scenes are excluded from training. Treat the earlier 7 scripted recovery and 18 ordinary pickups as a small reviewed set of demonstrations, not independent native wins.

## Data ledger: acquired, not trained

| Domain / source | What has been checked | Limits and holdout |
| --- | --- | --- |
| **Materials Physics:** [5G-TIMBER scratch workbooks](https://doi.org/10.5281/zenodo.10044833), CC BY 4.0 | Two publisher files; ten sheets; includes friction summaries by grain direction and 4, 10, and 20 N loads | Numeric cells are not independent trials. Still review-only; group by specimen and condition before any split or packing. Do not use as universal game constants. |
| **Materials Physics:** [Palma and Wydler timber connection tests](https://doi.org/10.5281/zenodo.14870762), CC BY 4.0 | Steel-dowel/spruce-LVL archive staged, 36 measured friction curves reviewed | Narrow experimental setup. Provisional summaries are not certified training targets. |
| **Robotics:** [CRISP uSkin slip data](https://github.com/ARQ-CRISP/slip_detection_dataset_2021/tree/a536ee3301af0566218782b00de334b6a6630979), BSD-3-Clause | 90 real trials, 228,521 aligned touch samples; 46 causal 30 Hz review windows with 8 samples over 233 ms | Entire screwdriver object (30 trials) held out. One whole pose of each other object is development. Only six clean onset positives in the candidate training split; do not count adjacent frames as independent events. Label 0 can mean either no hold or stationary hold. |
| **Robotics:** [TacDexterUCL](https://huggingface.co/datasets/RDLwicked/TacDexterUCL_OXT/tree/4b65e291bb40f8f7eb5d9d5db6bcc1003fd6705d), CC BY 4.0 | Two checked archives, 99 teleoperated trials, 19,877 aligned time slots; wrist RGB, 12 hand joints and five 10x12 fingertip grids at about 30 Hz | Orange-pickup task held out (all 50 trials). Mustard is the raw-review pool; exclude a documented faulted episode. Tactile values are uncalibrated and can be nonzero without touch. Whole-episode baseline correction and command interpolation can look ahead; do not use those values as causal policy inputs without review. Preset blended grips, not free independent control. |
| **Robotics:** ALOHA cube transfer and PushT | Full candidate captures aligned by episode, 256 episodes and 45,650 frames combined | Useful for motion/contact; not Kin & Timber controls. Other robot data stays in separate modality and object partitions. |

Keep Science, English, Code, Robotics, Physics, Math, and Materials Physics explicit. Store source license and attribution, revision/digest, eligibility, split unit, actual training usage, and failure reason. Keep measured, simulator, and game data separate; no raw files or licensed assets in Git. Do not use final evaluation families for fitting, selection, or prompt tuning.

## Most useful next work for another research assistant

1. **Design a fresh recovery dataset, not just a prettier benchmark.** Propose matched same-object successful holds, approach misses, slip during carry, and regrasp/deposit demonstrations, on whole layouts disjoint from evaluation. Include empty closure, lookalikes, moving secure holds, and ambiguous contact. Specify one labeling rule that cannot be satisfied by passing the correct reach through prompt history.
2. **Design the smallest useful tactile observation.** Compare vision alone, vision with current contact, and vision with 4/8 causal contact samples at 30 Hz. Privileged object position, identity and contact truth may grade, not inform the controller. Compare against simple contact-loss and motion baselines; report false alarms during secure carry and detection delay, not just frame accuracy.
3. **Find data that earns its place.** Prioritize measured wood behavior (friction, deformation, moisture and failure), robots with synchronized finger/contact/action data, and trustworthy sources that fill the actual missing categories. Return stable publisher links, scope of the license, useful fields/units, exclusion rules, and a split plan. Mark downloads, verified examples, and exposures separately.
4. **Compare scale honestly.** A 518M candidate is not an improvement until it beats the 252M parent on matched data. Compare both matched exposure counts and matched GPU time while measuring general-text and CPython retention, independent game skill, latency, and failure rates. Do not promote a result from one familiar fixture.

A good review returns **one prioritized change**, a matched baseline and candidate, the data or artifact needed, pass/fail criteria and one plausible shortcut or failure. Highlight where the evidence is simulation-only. Do not run on other accounts, push more changes, or infer permission from this file.
