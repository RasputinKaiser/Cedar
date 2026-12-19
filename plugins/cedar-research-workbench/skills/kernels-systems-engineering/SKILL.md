---
name: kernels-systems-engineering
description: "Profile and optimize CUDA/Triton kernels, compiler graphs, memory use, or distributed training."
---

# Kernels Systems Engineering

1. Profile a pinned baseline under real batch, lengths, dtype, driver, and device. Separate cold compilation and loading from warm runs. Record synchronization boundaries, GPU memory, transfer/communication, compile time, and several repetitions with median and tails.

2. Correctness first: compare reference output and gradients with dtype-aware tolerances, unusual strides and shapes, small/maximum sizes, nonfinite behavior, and fallback. Check numerical and restart parity. Bench synthetic microkernels, then full training/inference, including input stalls, before claiming speedup.

3. For multi-GPU include communication overlap and actual global batch. Preserve original implementations and use an isolated branch. Do not change drivers or other running workloads without appropriate authority.

4. Deliver repro commands or recipes, profile traces without private data, exact conditions, and a measured improvement table.

Use the [run receipt](../../assets/run-receipt.md) for consequential experiments. Report only verified outcomes as results; name any unavailable tool, source, or measurement.
