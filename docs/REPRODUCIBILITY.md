# Reproduction scope and release checklist

This repository is a source and aggregate-results record, not a downloadable model release. It can demonstrate architecture and inspect reported metrics without a training workstation. Training weights, exact local token blocks, tokenizer artifacts, optimizer states, game assets, original logs, and private eval fixtures are not bundled.

## Clean inspection

Python 3.11+ and PyTorch 2.8 (or a compatible release) are needed for the architecture check. In an isolated environment, install PyTorch using its official platform-specific instructions; no model download is required. The tests below write no checkpoints and do not require a GPU.

```sh
python -m cedar_width.model
python -m unittest discover -s tests -v
python tools/check_release.py
```

The release scanner is a standard-library-only heuristic. It audits all reachable Git history plus the current index, rejects non-source/binary artifacts, and reports rule names and Git paths only, never secret contents. It does not certify the absence of undiscovered secrets or establish rights to publish content. The architecture check verifies model parameter counts, and the aggregate check checks exposure arithmetic and paired-panel aggregation; neither retrains the model.

## Historical experiments

The historical scripts under `benchmarks/`, `native-width-dec17/` and `cedar-250m-dec17/` refer to a local lab layout and private checkpoints, inputs and sometimes additional evaluation helper modules. They document experimental procedures, not one-command clean-clone reproduction. Independently reproduce only after obtaining authorized data and reconstructing matching versioned inputs and splits with checksum verification. Do not substitute different corpora while claiming identical results. GPU experiments used PyTorch 2.8 CUDA; NumPy and tokenizers are historical dependencies. Keep the frozen evaluation families out of training and model selection.

## Publication boundary

- Publish source and approved aggregate results only. No credentials, model weights, training input arrays, raw logs, recordings with personal context, private paths, or original held-out examples.
- Existing source references are cited for research context. Source datasets are not redistributed here. Follow the dataset license and attribution rules individually if acquiring data.
- The original Cedar code and associated original software documentation in this tree are MIT-licensed. See [LICENSE](../LICENSE) and [NOTICE](../NOTICE) for the scope. Third-party rights stay separate; this license is not a license for any data, weights, or external model. Older branches need independent review.
- Before visibility changes, rerun the scan against every branch, tag and any release, issue, pull request, wiki or other GitHub metadata added since the last review. Inspect author identities and commit messages for personal information. Do not expose an old branch simply because a newer branch is clean.
- Where history contains private content, a newly initialized, audited public export is safer than simply deleting files or making the original repository public. Credential rotation and history remediation are separate tasks, not substitutes for a fresh review.
- Keep any model or dataset release separate from source publication. Verify applicable rights, data consent, contamination controls, and privacy checks before releasing either.

Do not submit private data or live credentials in public bug reports.
