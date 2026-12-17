# Native Cedar role-margin pilot

Matched full-weight trials started at the frozen 251,781,120-parameter scratch checkpoint. Both arms saw the same sampled pairs, replay, positions, and supervised labels. Role margin adds a penalty at the first differing token when the correct variable name is not preferred over the swapped assignment. This is separate from semantic program success.

Run `fit.py` in the CUDA environment with the local frozen-eval helpers/data, then `name_transfer.py` on the resulting local candidates. Candidate weights are not included. Scoring uses restricted integer AST arithmetic, not execution of generated Python. Expression completion begins after a supplied function signature and `return`. Candidate preference is a distinct assisted score. The three columns are direct, swapped and both. `seen` refers to training families and name pool, not the exact sampled briefs. Transfer uses held names and task domains; novel also changes formula families. The follow-up changes only the names in the transfer panel.

Neither candidate passed the fresh behavior or retention bar. The extra margin improves name use on the familiar families, but it is not a replacement for the plain fit.
