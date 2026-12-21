# Native Cedar text-training status: December 21, 2026

Cedar is an independently initialized research model. The 517,566,976 parameter challenger uses width 1472, a 4096-token vocabulary, 512-token context, 18 gated convolution blocks and 5 causal attention blocks. The 251,781,120 parameter width-1024 reference uses the same block pattern. The source for the width-pair architecture is in [cedar_width/model.py](../cedar_width/model.py); its inspection entry point does not allocate weights or require the original tokenizer.

## Actual saved training

| Checkpoint | Step | Cumulative sampled target exposures | Cumulative optimizer time |
| --- | ---: | ---: | ---: |
| 75M | 18,311 | 75,001,856 | 8,508.282 s |
| Subsequent saved continuation | 18,349 | 75,157,504 | 8,529.735 s |

The second entry is an intermediate saved checkpoint, not completion of the planned 100M stage. Neither run performed gameplay training. Exposures are sampled target positions, not unique documents or tokens.

## Development evaluation

The identical seven development panels were repeatedly consulted during research. Each panel uses 96 windows. Lower bits/token is better:

| Domain | 50M | 75M |
| --- | ---: | ---: |
| Wiki | 5.6884 | 5.4285 |
| Python | 3.9104 | 3.8044 |
| Stories | 4.2658 | 4.0838 |
| CPython | 4.0976 | 4.0743 |
| English test | 4.7982 | 4.6282 |
| English validation | 4.8350 | 4.6729 |
| Gutenberg | 4.2199 | 4.0629 |

Unweighted panel mean: **4.5450 → 4.3936** bits/token. Improvement was observed on 594 of 672 paired development windows. These windows were used for research feedback; despite the historical panel labels, they are not an untouched final acceptance benchmark. Results at the 75M stage are not width-matched against the stronger-trained 252M checkpoint, and do not establish general competence or embodied-gameplay ability. There is no new evaluation of the intermediate 75,157,504-token checkpoint.

The [aggregate machine-readable receipt](evidence/cedar-width-75m-aggregate.json) contains the exact reported quantities and original receipt digests. Digests identify the private integrity records and weights; they do not make those files available. The aggregate extraction is a public-facing evidence summary, not a cryptographically verifiable replacement for unavailable originals.

## Interpretation

Cedar chooses game controls in a separate embodied research track. Text loss alone cannot promote a gameplay policy. Use matched exposure and compute trials, disjoint whole-world tests, native actions without teacher assistance or privileged observations, and measured perception-to-action latency. Retain failures and separate simulator labels from real-world observations. No model weights, raw corpora, or final held-out examples are distributed here.
