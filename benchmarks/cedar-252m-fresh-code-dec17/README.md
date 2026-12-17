# Native Cedar 252M fresh-source continuation

This one-seed matched experiment starts both arms from the same immutable scratch weights and saved fused AdamW moments. It uses 4,194,304 next-token targets per arm. Short fresh Python source windows replace 1,048,576 old-code targets while the shared replay stays byte-identical. Package evaluation is separate from training and development. BPT means bits per target token, where lower is better.

The fresh-code arm improved next-token prediction on both held packages with no loss increase on the four original retention domains. It did not pass any of the 12 authored blind edit tasks. The original default was not replaced; this result identifies a better research checkpoint for continued testing, not a release.

Only runner code and aggregate outcomes are tracked. The held test prompts, source corpora, token indices, credentials, and checkpoint bytes are not in this repository. Running these scripts requires locally authorized archives and the frozen Windows CUDA checkpoint and evaluation helpers.
